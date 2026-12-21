"""Observable release triggers and prespecified grip-control manipulation checks."""
import numpy as np


def grip_metrics(actions):
    actions=np.asarray(actions)
    if actions.ndim!=2 or actions.shape[1]!=7 or not np.isfinite(actions).all():
        raise ValueError('expected finite seven-channel actions')
    opening=np.flatnonzero(actions[:,6]<=0)
    return {'first_open_step':int(opening[0]) if len(opening) else len(actions),
            'closed_steps':int((actions[:,6]>0).sum()),'chunk_steps':len(actions)}


def release_trigger(proprio, actions, previous_actions, config):
    """Use observed fingers/EEF and action history, never simulator goal labels."""
    p=np.asarray(proprio);history=np.asarray(previous_actions).reshape(-1,7)
    if p.shape!=(9,) or not np.isfinite(p).all():raise ValueError('invalid observed proprioception')
    metrics=grip_metrics(actions);count=config['minimum_prior_closed_steps']
    held=len(history)>=count and bool(np.all(history[-count:,6]>0))
    aperture=float(abs(p[0])+abs(p[1]))
    in_zone=all(lo<=p[2+i]<=hi for i,(lo,hi) in enumerate(config['eef_xyz_bounds']))
    active=held and aperture<=config['maximum_observed_aperture_m'] and in_zone and metrics['first_open_step']<len(actions)
    return {'triggered':bool(active),'prior_closed_history':held,'observed_aperture_m':aperture,
            'eef_in_placement_zone':bool(in_zone),'native_grip':metrics}


def grip_target(proprio, direction):
    target=np.asarray(proprio,dtype=np.float64).copy()
    if target.shape!=(9,) or not np.isfinite(target).all():raise ValueError('invalid observed proprioception')
    if direction=='open':target[:2]=[.04,-.04]
    elif direction!='hold':raise ValueError('unknown grip target')
    return target


def evaluate_grip_gate(probes, required_cases=3, minimum_delay=2, expected_cases=4):
    """Gate on intended action changes, not simulator outcomes of the probes."""
    rows=[]
    for case in probes:
        arms=case['arms'];baseline=arms['future_self'];hold=arms['future_hold'];opposite=arms['future_open']
        rows.append({'seed':case['seed'],
                     'delayed_release':hold['first_open_step']>=baseline['first_open_step']+minimum_delay,
                     'more_closed_steps':hold['closed_steps']>=baseline['closed_steps']+minimum_delay,
                     'directional_separation':hold['closed_steps']>=opposite['closed_steps']+minimum_delay,
                     'no_earlier_release':hold['first_open_step']>=baseline['first_open_step']})
    counts={key:sum(r[key] for r in rows) for key in ['delayed_release','more_closed_steps','directional_separation','no_earlier_release']}
    complete=len(rows)==expected_cases
    passed=complete and all(counts[k]>=required_cases for k in ['delayed_release','more_closed_steps','directional_separation']) and counts['no_earlier_release']==expected_cases
    return {'passed':bool(passed),'complete':complete,'counts':counts,'cases':rows,
            'required_cases':required_cases,'minimum_delay_steps':minimum_delay,
            'rule':'At least3/4 cases delay release and increase closed-gripper commands by2 steps versus self; at least3/4 separate from opposite grip; none release earlier than self.'}
