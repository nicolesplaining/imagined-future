import numpy as np
import torch

from imagined_future.placement_recovery import direct_placement_actions,patch_future_placement,placement_target


def test_future_patch_changes_only_selected_coordinates_even_for_noncontiguous_frame():
    original=torch.arange(1*2*9*3*4,dtype=torch.float32).reshape(1,2,9,3,4)
    recipient={'generated_latent':original,'data_batch':{'future_proprio_latent_idx':torch.tensor([5])}}
    values=np.arange(9)*.1
    donor,audit=patch_future_placement(recipient,values)
    for frame in range(9):
        if frame!=5:assert torch.equal(donor['generated_latent'][:,:,frame],original[:,:,frame])
    old=original[:,:,5].flatten();new=donor['generated_latent'][:,:,5].flatten()
    for coordinate in range(9):
        if coordinate in [0,1,3]:assert torch.allclose(new[coordinate::9],torch.full_like(new[coordinate::9],values[coordinate]))
        else:assert torch.equal(new[coordinate::9],old[coordinate::9])
    assert audit['maximum_unselected_latent_error']==0
    assert torch.equal(original,recipient['generated_latent'])


def test_direct_control_preserves_other_actions_and_holds_gripper():
    actions=np.zeros((16,7));actions[:,1]=.95;actions[:,6]=-1
    changed=direct_placement_actions(actions,'deeper_hold')
    assert np.all(changed[:,1]==1) and np.all(changed[:,6]==1)
    assert np.array_equal(changed[:,[0,2,3,4,5]],actions[:,[0,2,3,4,5]])
    state=np.arange(9,dtype=float);target=placement_target(state)
    assert target[3]==state[3]+.025 and np.array_equal(target[:3],state[:3])
