import numpy as np
import torch

from imagined_future.placement_recovery import patch_future_coordinates
from imagined_future.release_recovery import evaluate_grip_gate,grip_metrics,grip_target,release_trigger


CONFIG={'minimum_prior_closed_steps':8,'maximum_observed_aperture_m':.03,
        'eef_xyz_bounds':[[-.09,.05],[.07,.19],[.94,1.06]]}


def test_trigger_follows_release_and_does_not_fire_during_approach():
    p=np.array([.003,-.003,-.03,.12,1.,1.,0.,0.,0.]);history=np.zeros((16,7));history[:,6]=1
    actions=history.copy()
    assert not release_trigger(p,actions,history,CONFIG)['triggered']
    actions[9:,6]=-1
    assert release_trigger(p,actions,history,CONFIG)['native_grip']['first_open_step']==9
    assert release_trigger(p,actions,history,CONFIG)['triggered']
    assert not release_trigger(p,actions,[],CONFIG)['triggered']
    outside=p.copy();outside[3]=-.08
    assert not release_trigger(outside,actions,history,CONFIG)['triggered']
    actions[:,6]=-1
    assert release_trigger(p,actions,history,CONFIG)['triggered']  # Release begins at next chunk's first step.


def test_grip_edit_preserves_all_pose_and_image_coordinates():
    original=torch.randn(1,2,8,3,4)
    recipient={'generated_latent':original,'data_batch':{'future_proprio_latent_idx':torch.tensor([5])}}
    values=np.arange(9)*.05;donor,audit=patch_future_coordinates(recipient,values,[0,1])
    old=original[:,:,5].flatten();new=donor['generated_latent'][:,:,5].flatten()
    for c in range(9):
        if c>1:assert torch.equal(old[c::9],new[c::9])
        else:assert torch.allclose(new[c::9],torch.full_like(new[c::9],values[c]))
    assert torch.equal(original[:,:,:5],donor['generated_latent'][:,:,:5])
    assert torch.equal(original[:,:,6:],donor['generated_latent'][:,:,6:])
    assert audit['modified_proprio_coordinates']==[0,1]
    p=np.arange(9,dtype=float);assert np.array_equal(grip_target(p,'hold'),p)
    assert np.array_equal(grip_target(p,'open')[2:],p[2:])


def test_gate_rejects_one_lucky_case_and_any_earlier_release():
    def case(seed,delay):
        arms={'future_self':{'first_open_step':8,'closed_steps':8},
              'future_hold':{'first_open_step':8+delay,'closed_steps':8+delay},
              'future_open':{'first_open_step':5,'closed_steps':5}}
        return {'seed':seed,'arms':arms}
    assert not evaluate_grip_gate([case(0,2),case(1,0),case(2,0),case(3,0)])['passed']
    assert evaluate_grip_gate([case(0,2),case(1,2),case(2,2),case(3,0)])['passed']
    assert not evaluate_grip_gate([case(0,2),case(1,2),case(2,2),case(3,-1)])['passed']
    assert not evaluate_grip_gate([case(0,2),case(1,2)])['passed']
