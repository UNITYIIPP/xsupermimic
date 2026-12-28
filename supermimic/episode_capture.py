"""Opt-in capture of one real training failure without rendering inside the simulator."""
from pathlib import Path

import numpy as np
import torch

from .mdp import STATE_DIM, flatten_state, unflatten_state
from .motion import CONTROL_DT
from .robot import JOINT_NAMES


class FailureCapture:
    """Keep the current episode of each watched environment until one fails."""

    def __init__(self, env, count, min_steps, log_dir):
        self.env = env
        self.path = Path(log_dir) / 'failure_episode.npz'
        self.min_steps = min_steps
        self.count = min(count, env.N)
        if not 1 <= min_steps <= env.max_episode_steps:
            raise ValueError(f'Expected 1 <= record_failure_min_steps <= {env.max_episode_steps}')
        self.ids = torch.arange(self.count, device=env.device)
        self.states = torch.empty((self.count, env.max_episode_steps, STATE_DIM), device=env.device)

    @torch.no_grad()
    def add(self, out, iteration):
        # step() may already have reset the env. Its transition still contains the
        # pre-action state (including step 0) and the pre-reset terminal state.
        steps = out['ep_step'][:self.count]
        self.states[self.ids, steps] = out['s'][:self.count]
        if 'ep_len' not in out:
            return False
        failed = out['term'][:self.count] & (steps + 1 >= self.min_steps)
        ids = failed.nonzero().flatten()
        if not len(ids):
            return False
        i = ids[0].item()
        length = steps[i].item() + 1
        states = torch.cat((self.states[i, :length], out['s1'][i:i + 1]))
        motion, mdp = self.env.motion, self.env.mdp
        frames = out['f'][i] + 1 + torch.arange(-length, 1, device=self.env.device)
        clip = motion.clip_id[frames[0]].item()
        ref = flatten_state(motion.ref_state(frames))
        errors = mdp._termination_errors(unflatten_state(states), frames)
        labels = [k for k in ('height', 'feet_z', 'tilt', 'ori') if getattr(mdp.cfg, 'term_' + k)]
        values = np.column_stack([e.cpu().numpy() for e, _, _ in errors]) if errors else np.empty((length + 1, 0))
        thresholds = np.array([float(th) for _, th, _ in errors])
        np.savez(self.path, states=states.cpu().numpy(), reference=ref.cpu().numpy(), joint_names=JOINT_NAMES,
                 clip=motion.names[clip], frames=(frames - motion.clip_start[clip]).cpu().numpy(), dt=CONTROL_DT,
                 env_id=i, iteration=iteration, error_names=np.asarray(labels, dtype=str), errors=values,
                 thresholds=thresholds, relative_height=mdp.cfg.relative_height_term)
        print(f'[capture] {self.path}: env {i}, {motion.names[clip]}, reset through failure at step {length}', flush=True)
        return True
