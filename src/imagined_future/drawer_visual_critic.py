"""Frozen image features and ridge probes for the two explicit drawer goals."""
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


def drawer_goal_score(components):
    """Containment gates both closure terms; scores are not calibrated probabilities."""
    inside, closed, closure = (float(components[name]) / 100 for name in ['inside', 'closed', 'closure'])
    if not all(np.isfinite(v) and 0 <= v <= 1 for v in [inside, closed, closure]):
        raise ValueError('goal components must be finite and between zero and 100')
    return 100 * inside * (.35 + .35 * closure + .30 * closed)


def image_features(primary, wrist, blur=0.):
    primary = Image.fromarray(np.asarray(primary, dtype=np.uint8)).resize((256, 256))
    wrist = Image.fromarray(np.asarray(wrist, dtype=np.uint8)).resize((256, 256))
    if blur:
        primary = primary.filter(ImageFilter.GaussianBlur(blur))
        wrist = wrist.filter(ImageFilter.GaussianBlur(blur))
    images = [primary.resize((16, 16)), primary.crop((140, 90, 256, 256)).resize((20, 20)),
              wrist.resize((8, 8))]
    return np.concatenate([np.asarray(image, dtype=np.float64).reshape(-1) / 255 for image in images])


class DrawerVisualCritic:
    def __init__(self, path):
        path = Path(path)
        self.sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path, allow_pickle=False) as data:
            self.mean, self.scale, self.weights = (data[name].copy() for name in ['mean', 'scale', 'weights'])
        if (self.mean.shape != (2160,) or self.scale.shape != (2160,)
                or self.weights.shape != (2161, 3)
                or not all(np.isfinite(x).all() for x in [self.mean, self.scale, self.weights])
                or np.any(self.scale <= 0)):
            raise ValueError('invalid visual critic weights')

    def predict(self, primary, wrist):
        features = (image_features(primary, wrist) - self.mean) / self.scale
        scores = np.clip(np.r_[features, 1.] @ self.weights, 0, 1) * 100
        return dict(zip(['inside', 'closed', 'closure'], scores.tolist()))

    def rank(self, futures):
        components = [self.predict(f['future_image'], f['future_wrist_image']) for f in futures]
        return {'scorer': 'historical_rgb_ridge_drawer_goals', 'weights_sha256': self.sha256,
                'formula': 'inside * (0.35 + 0.35 * closure/100 + 0.30 * closed/100)',
                'components': components, 'scores': [drawer_goal_score(row) for row in components],
                'uses_online_simulator_state': False, 'uses_candidate_actions': False}


class DrawerHybridCritic:
    """Language vision for containment/placement; validated RGB probe for closure."""
    def __init__(self, visual, language):
        self.visual, self.language = visual, language

    def combine(self, language_record, futures):
        from imagined_future.drawer_ranker import goal_scores
        visual_components = [self.visual.predict(f['future_image'], f['future_wrist_image']) for f in futures]
        components = {k:list(v) for k,v in language_record['components'].items()}
        components['closed'] = [row['closed'] for row in visual_components]
        components['closure'] = [row['closure'] for row in visual_components]
        return {'scorer': 'hybrid_explicit_drawer_goals', 'weights_sha256': self.visual.sha256,
                'formula': '(0.35*placement + 0.35*inside*closure/100 + 0.30*inside*closed/100)*plausible/100',
                'components': components, 'scores': goal_scores(components),
                'language': language_record, 'visual_components': visual_components,
                'uses_online_simulator_state': False, 'uses_candidate_actions': False}

    def rank(self, observation, futures, instruction, *, seed, output_dir):
        language_record = self.language.rank(observation, futures, instruction, seed=seed, output_dir=output_dir)
        return self.combine(language_record, futures)
