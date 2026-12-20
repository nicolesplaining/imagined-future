import json

import pytest

from imagined_future.drawer_ranker import DrawerGoalRanker, goal_scores, parse_components


def test_empty_closed_drawer_cannot_earn_completion_reward():
    scores = goal_scores({'inside': [0, 100, 100], 'closed': [100, 0, 100],
                         'placement': [0, 100, 100], 'closure': [100, 0, 100], 'plausible': [100]*3})
    assert scores == [0, 35, 100]


def test_parse_restores_candidate_ids_and_rejects_invalid_scores():
    rows = [dict(id=i, inside=100*i, closed=0, placement=100*i, closure=0, plausible=100) for i in range(2)]
    payload = {'choices': [{'message': {'content': json.dumps({'candidates': rows})}}]}
    assert parse_components(payload, [1, 0])['inside'] == [100, 0]
    rows[0]['inside'] = 101
    payload['choices'][0]['message']['content'] = json.dumps({'candidates': rows})
    with pytest.raises(ValueError, match='invalid'):
        parse_components(payload, [1, 0])


def test_budget_is_shared_between_ranker_instances(tmp_path):
    first = DrawerGoalRanker(cache_dir=tmp_path, max_requests=2)
    second = DrawerGoalRanker(cache_dir=tmp_path, max_requests=2)
    first._reserve_request(); second._reserve_request()
    with pytest.raises(RuntimeError, match='budget'):
        first._reserve_request()
def test_identical_queries_reuse_validated_response(tmp_path, monkeypatch):
    import json
    import numpy as np
    from imagined_future.drawer_ranker import DrawerGoalRanker
    ranker=DrawerGoalRanker(cache_dir=tmp_path/'cache',max_requests=3)
    calls=[]
    def request(png,prompt):
        calls.append(1)
        return {'choices':[{'message':{'content':json.dumps({'candidates':[{
            'id':0,'inside':0,'closed':100,'placement':0,'closure':100,'plausible':100}]})}}]}
    monkeypatch.setattr(ranker,'_request',request)
    picture=np.zeros((256,256,3),dtype=np.uint8)
    observation={'primary_image':picture,'wrist_image':picture}
    futures=[{'future_image':picture,'future_wrist_image':picture}]
    first=ranker.rank(observation,futures,'bowl in drawer',seed=7,output_dir=tmp_path/'first')
    second=ranker.rank(observation,futures,'bowl in drawer',seed=7,output_dir=tmp_path/'second')
    assert len(calls)==1 and first['cache_hit'] is False and second['cache_hit'] is True
    assert first['components']==second['components'] and first['scores']==[0.]
