"""Image-only, conjunctive bowl-containment and drawer-closure ranking."""

import base64
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import time
import urllib.error
import urllib.request

import numpy as np
from PIL import Image, ImageDraw, ImageOps

PROMPT = """Judge robot futures for exactly this goal: put the black bowl INSIDE the
BOTTOM drawer of the white cabinet AND CLOSE that drawer completely.
The bowl can have a gray/speckled interior; the green bottle is a distractor.
Labeled REFERENCE cards, when present, show the benchmark meaning of containment
and bottom-drawer closure. They are development examples, NOT candidate futures.
Use the CLOSED reference to identify the moving bottom drawer; ignore upper drawers.
An optional top strip shows recent OBSERVED external views in chronological order.
Each subsequent row has external camera, wrist camera, and an enlarged cabinet region.
The CURRENT row is the current observation. Candidate rows are alternative predicted
endpoints from that observation, not actual executions. Judge each independently
from the images, without assuming a prediction is correct or a candidate succeeds.
For each candidate return these visual scores, each from 0 to 100:
inside: confidence the bowl's base is inside the bottom drawer's open tray, supported
by its interior, rather than held above the opening or left on the table. An OPEN
drawer extends out from the cabinet: its extended tray is still the drawer interior.
The bowl's rim may rise above the shallow drawer walls; this DOES NOT mean it is outside.
Use recent observed history to track placement. If the bowl was placed in the tray,
preserve that evidence when the robot arm obscures it or the drawer closes, unless
removal/ejection is visible. Absence of a visible bowl alone is NOT evidence of placement.
closed: confidence the BOTTOM drawer is completely shut, its front flush with the
cabinet. A nearly shut drawer with a visible gap, or a gripper pushing it, is not
complete closure. Ignore the other drawers.
placement: depicted progress toward placing the bowl: 0 far away; 20 approaching;
40 grasping; 65 lifting toward the opening; 85 lowering into it; 100 fully inside.
closure: geometric closure progress of the bottom drawer, regardless of bowl:
0 fully open, 50 half open, 90 almost shut with a gap, 100 flush/completely shut.
plausible: physical plausibility of the short transition, 0 to 100. Penalize obvious
teleportation, inconsistent objects, or impossible contact; do not reward aesthetics.
A closed EMPTY drawer is NOT goal completion. Do not infer containment from closure.
Small differences are allowed; genuinely indistinguishable candidates should tie.
Return JSON only: {"candidates":[{"id":0,"inside":0,"closed":0,"placement":0,
"closure":0,"plausible":0}, ...]}. Include every displayed candidate exactly once.
Do not include explanations or any additional fields."""

FIELDS = ('inside', 'closed', 'placement', 'closure', 'plausible')


def goal_scores(components):
    """Reward closing only when containment is supported; retain approach progress."""
    x = {name: np.asarray(components[name], dtype=float) for name in FIELDS}
    shapes = {value.shape for value in x.values()}
    if len(shapes) != 1 or any(not np.isfinite(v).all() or np.any((v < 0) | (v > 100)) for v in x.values()):
        raise ValueError('invalid goal component scores')
    return ((.35 * x['placement'] + .35 * x['inside'] * x['closure'] / 100
             + .30 * x['inside'] * x['closed'] / 100) * x['plausible'] / 100).tolist()


def parse_components(payload, order):
    entries = json.loads(payload['choices'][0]['message']['content'])['candidates']
    if len(entries) != len(order) or any(type(e.get('id')) is not int for e in entries):
        raise ValueError('goal scorer must identify every displayed candidate')
    if sorted(e['id'] for e in entries) != list(range(len(order))):
        raise ValueError('goal scorer returned duplicate or missing candidate IDs')
    components = {name: [0.] * len(order) for name in FIELDS}
    for entry in entries:
        for name in FIELDS:
            if type(entry.get(name)) not in [int, float]:
                raise ValueError('goal scores must be numeric')
            components[name][int(order[entry['id']])] = entry[name]
    goal_scores(components)
    return components


def drawer_montage(current, futures, order):
    history = current.get('history_primary', [])[-4:]
    offset = 216 if len(history) else 0
    canvas = Image.new('RGB', (768, offset + 280 * (1 + len(futures))), 'white')
    draw = ImageDraw.Draw(canvas)
    if len(history):
        draw.text((4, 5), 'Recent OBSERVED history, older -> newer (not candidate predictions)', fill='black')
        for index, array in enumerate(history):
            canvas.paste(Image.fromarray(np.asarray(array, dtype=np.uint8)).resize((192, 192)), (index * 192, 24))
    rows = [('CURRENT', current['primary_image'], current['wrist_image'])]
    rows += [(f'Candidate {i}', futures[int(j)]['future_image'], futures[int(j)]['future_wrist_image'])
             for i, j in enumerate(order)]
    for index, (label, primary, wrist) in enumerate(rows):
        y = offset + index * 280
        draw.text((4, y + 5), label + ': external | wrist | cabinet enlargement', fill='black')
        primary = Image.fromarray(np.asarray(primary, dtype=np.uint8)).resize((256, 256))
        wrist = Image.fromarray(np.asarray(wrist, dtype=np.uint8)).resize((256, 256))
        crop = ImageOps.pad(primary.crop((140, 90, 256, 256)), (256, 256), color='white')
        for column, image in enumerate([primary, wrist, crop]):
            canvas.paste(image, (column * 256, y + 24))
    return canvas


class DrawerGoalRanker:
    def __init__(self, *, cache_dir, model='gpt-4.1-2025-04-14', max_requests=2400, reference_path=None):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.model, self.max_requests, self.requests = model, max_requests, 0
        self.reference = Path(reference_path).read_bytes() if reference_path else None

    def _reserve_request(self):
        # Shared across workers: retries also consume the fixed API budget.
        with (self.cache_dir / 'budget.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            path = self.cache_dir / 'budget.json'
            record = json.loads(path.read_text()) if path.exists() else {'requests': 0}
            if record['requests'] >= self.max_requests:
                raise RuntimeError('drawer scorer API budget exhausted')
            record['requests'] += 1
            record['limit'] = self.max_requests
            record['last_reserved_at_unix'] = time.time()
            temporary = path.with_suffix('.partial')
            temporary.write_text(json.dumps(record) + '\n')
            temporary.replace(path)
        self.requests += 1

    def _request(self, png, prompt):
        key_file = os.environ.get('OPENAI_API_KEY_FILE')
        key = Path(key_file).read_text().strip() if key_file else os.environ['OPENAI_API_KEY']
        body = {'model': self.model,
                'response_format': {'type': 'json_object'},
                'messages': [{'role': 'user', 'content': [
                    {'type': 'text', 'text': prompt},
                    {'type': 'image_url', 'image_url': {
                        'url': 'data:image/png;base64,' + base64.b64encode(png).decode(), 'detail': 'high'}}]}]}
        if self.model.startswith('gpt-5'):
            body.update(reasoning_effort='low', max_completion_tokens=2400)
        else:
            body.update(temperature=0, max_tokens=1000)
        request = urllib.request.Request('https://api.openai.com/v1/chat/completions',
                    data=json.dumps(body).encode(), headers={
                        'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
        for attempt in range(3):
            self._reserve_request()
            try:
                with urllib.request.urlopen(request, timeout=55) as response:
                    return json.load(response)
            except urllib.error.HTTPError as error:
                if error.code not in [429, 500, 502, 503, 504] or attempt == 2:
                    raise RuntimeError(f'drawer scorer HTTP {error.code}') from None
                time.sleep(2**attempt)

    def rank(self, current, futures, instruction, *, seed, output_dir):
        if not futures or 'bowl' not in instruction.lower() or 'drawer' not in instruction.lower():
            raise ValueError('drawer scorer requires the bowl-and-drawer task and nonempty futures')
        order = np.random.default_rng(seed).permutation(len(futures))
        montage = drawer_montage(current, futures, order)
        if self.reference:
            reference = Image.open(io.BytesIO(self.reference)).convert('RGB')
            combined = Image.new('RGB', (768, reference.height + montage.height), 'white')
            combined.paste(reference, (0, 0)); combined.paste(montage, (0, reference.height))
            montage = combined
        buffer = io.BytesIO(); montage.save(buffer, format='PNG'); png = buffer.getvalue()
        prompt = PROMPT + f'\nThere are exactly {len(futures)} candidate rows. Score ONLY candidate IDs {list(range(len(futures)))}. Do not score reference, history, or current images.'
        digest = hashlib.sha256(self.model.encode() + prompt.encode() + png).hexdigest()
        directory = self.cache_dir / digest
        directory.mkdir(exist_ok=True)
        with (directory / 'response.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            response_path = directory / 'response.json'
            cached = response_path.exists()
            if cached:
                payload = json.loads(response_path.read_text())
            else:
                for validation_attempt in range(3):
                    payload = self._request(png, prompt)
                    try:
                        parse_components(payload, order)
                        break
                    except (KeyError, TypeError, ValueError):
                        (directory / f'invalid_response_{time.time_ns()}.json').write_text(json.dumps(payload, indent=2) + '\n')
                        if validation_attempt == 2:
                            raise
                temporary = response_path.with_suffix('.partial')
                temporary.write_text(json.dumps(payload, indent=2) + '\n')
                temporary.replace(response_path)
        components = parse_components(payload, order)
        output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
        (output / 'ranker_input.png').write_bytes(png)
        (output / 'ranker_response.json').write_text(json.dumps(payload, indent=2) + '\n')
        return {'scores': goal_scores(components), 'components': components,
                'score_formula': '(.35*placement + .35*inside*closure/100 + .30*inside*closed/100)*plausible/100',
                'display_order': order.tolist(), 'model': self.model, 'prompt': prompt,
                'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
                'input_sha256': hashlib.sha256(png).hexdigest(), 'cache_key': digest, 'cache_hit': cached,
                'reference_sha256': hashlib.sha256(self.reference).hexdigest() if self.reference else None,
                'usage': payload.get('usage'), 'request_id': payload.get('id')}
