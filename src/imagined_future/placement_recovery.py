"""Small, explicit interventions for retaining and seating a bowl before release."""
import numpy as np
import torch

from imagined_future.frames import future_frame_modalities


def placement_target(observed_proprio, depth_m=.025):
    target=np.asarray(observed_proprio,dtype=np.float64).copy()
    if target.shape!=(9,) or not np.isfinite(target).all() or not 0<depth_m<=.04:
        raise ValueError('invalid proprioception or placement depth')
    target[3]+=depth_m  # LIBERO world +y is inward for this fixed drawer.
    return target


def patch_future_coordinates(recipient, normalized_target, coordinates):
    """Edit selected coordinates of the tiled future proprio frame only."""
    coordinates=tuple(coordinates)
    if not coordinates or len(set(coordinates))!=len(coordinates) or any(c not in range(9) for c in coordinates):
        raise ValueError('invalid future proprio coordinate selection')
    frames=future_frame_modalities(recipient['data_batch'])['proprio']
    if len(frames)!=1:raise ValueError('one future proprio frame is required')
    original=recipient['generated_latent'];target=original.detach().clone();frame=frames[0]
    values=torch.as_tensor(normalized_target,device=target.device,dtype=target.dtype).reshape(1,9)
    if target.shape[0]!=1 or not torch.isfinite(values).all():raise ValueError('single finite target required')
    flat=target[:,:,frame].reshape(1,-1).clone();mask=torch.zeros_like(flat,dtype=torch.bool)
    for coordinate in coordinates:
        flat[:,coordinate::9]=values[:,coordinate:coordinate+1];mask[:,coordinate::9]=True
    target[:,:,frame]=flat.reshape_as(target[:,:,frame])
    changed=torch.zeros_like(target,dtype=torch.bool);changed[:,:,frame]=mask.reshape_as(changed[:,:,frame])
    outside=float((target-original)[~changed].abs().max().cpu())
    if outside!=0:raise RuntimeError('placement patch changed an unselected coordinate')
    donor=dict(recipient,generated_latent=target)
    return donor,{'future_frame':frame,'modified_proprio_coordinates':list(coordinates),
                  'normalized_target':values.detach().float().cpu().tolist()[0],
                  'maximum_unselected_latent_error':outside,
                  'target_delta_l2':float(torch.linalg.vector_norm(target-original).cpu())}


def patch_future_placement(recipient, normalized_target):
    """Change future finger coordinates and inward position; preserve all else."""
    return patch_future_coordinates(recipient,normalized_target,[0,1,3])


def direct_placement_actions(actions, arm, inward_bias=.15):
    output=np.asarray(actions,dtype=np.float64).copy()
    if output.ndim!=2 or output.shape[1]!=7 or not np.isfinite(output).all():raise ValueError('invalid actions')
    if arm not in ['hold_gripper','deeper_hold']:raise ValueError('unknown direct placement intervention')
    output[:,6]=1.
    if arm=='deeper_hold':output[:,1]=np.clip(output[:,1]+inward_bias,-1,1)
    return output
