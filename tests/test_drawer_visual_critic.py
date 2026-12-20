import numpy as np
import pytest

from imagined_future.drawer_visual_critic import DrawerHybridCritic, DrawerVisualCritic, drawer_goal_score


def test_containment_gates_closure_credit():
    assert drawer_goal_score(dict(inside=0, closed=100, closure=100)) == 0
    assert drawer_goal_score(dict(inside=100, closed=0, closure=0)) == 35
    assert drawer_goal_score(dict(inside=100, closed=100, closure=100)) == 100
    with pytest.raises(ValueError):
        drawer_goal_score(dict(inside=float('nan'), closed=100, closure=100))


def test_critic_ranking_uses_images_and_validates_artifact(tmp_path):
    weights = np.zeros((2161, 3)); weights[-1] = [.8, .7, .9]
    path = tmp_path / 'weights.npz'
    np.savez(path, mean=np.zeros(2160), scale=np.ones(2160), weights=weights)
    critic = DrawerVisualCritic(path)
    image = np.zeros((256, 256, 3), dtype=np.uint8)
    record = critic.rank([dict(future_image=image, future_wrist_image=image)] * 2)
    assert record['scores'] == pytest.approx([70., 70.])
    assert record['uses_online_simulator_state'] is False
    np.savez(path, mean=np.zeros(2160), scale=np.zeros(2160), weights=weights)
    with pytest.raises(ValueError):
        DrawerVisualCritic(path)


def test_hybrid_does_not_use_rgb_containment_shortcut(tmp_path):
    weights=np.zeros((2161,3));weights[-1]=[1,1,1]
    path=tmp_path/'weights.npz';np.savez(path,mean=np.zeros(2160),scale=np.ones(2160),weights=weights)
    hybrid=DrawerHybridCritic(DrawerVisualCritic(path),None)
    image=np.zeros((256,256,3),dtype=np.uint8)
    language={'components':{'inside':[0], 'closed':[100], 'placement':[0], 'closure':[100], 'plausible':[100]}}
    result=hybrid.combine(language,[dict(future_image=image,future_wrist_image=image)])
    assert result['scores']==[0.]
    assert result['visual_components'][0]['inside']==100
    assert result['components']['inside']==[0]
