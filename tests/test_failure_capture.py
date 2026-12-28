"""CPU checks for reset-to-terminal alignment and signed cylinder distances."""
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from supermimic.episode_capture import FailureCapture
from supermimic.mdp import STATE_DIM, unflatten_state
from tools.render_failure import sole_mm


class CaptureTest(unittest.TestCase):
    def test_sole_projects_radius_and_half_length(self):
        # Horizontal left cylinder, vertical right cylinder. Lower than zero = penetration.
        ids = np.array([[0], [1]])
        model = SimpleNamespace(geom_size=np.array([[.012, .11], [.012, .11]]))
        data = SimpleNamespace(geom_xpos=np.array([[0, 0, .015], [0, 0, .10]]), geom_xmat=np.zeros((2, 9)))
        data.geom_xmat[1, 8] = 1
        np.testing.assert_allclose(sole_mm(model, data, ids), [3, -10])
        data.geom_xmat[1, 8] = -.6
        self.assertAlmostEqual(sole_mm(model, data, ids)[1], 100 - .6 * 110 - .8 * 12)

    def test_episode_does_not_include_previous_timeout_or_next_reset(self):
        def states(x):
            s = torch.zeros(1, STATE_DIM)
            s[:, 0], s[:, 3] = x, 1.
            return s

        motion = SimpleNamespace(clip_id=torch.zeros(25, dtype=torch.long), clip_start=torch.tensor([10]),
                                 names=['test'], ref_state=lambda f: unflatten_state(states(0).expand(len(f), -1)))
        cfg = SimpleNamespace(term_height=.25, term_feet_z=0, term_tilt=0, term_ori=0, relative_height_term=False)
        mdp = SimpleNamespace(cfg=cfg, _termination_errors=lambda s, f: [(s[0][:, 0], .25, .02)])
        env = SimpleNamespace(motion=motion, mdp=mdp, N=1, max_episode_steps=2, device='cpu')
        with tempfile.TemporaryDirectory() as tmp:
            rec = FailureCapture(env, count=1, min_steps=2, log_dir=tmp)

            def step(n, frame, x, fail):
                return rec.add(dict(s=states(x), s1=states(x + 1), ep_step=torch.tensor([n]), f=torch.tensor([frame]),
                                    ep_len=torch.tensor([n + 1]), term=torch.tensor([fail])), 77)

            self.assertFalse(step(0, 11, 88, False))
            self.assertFalse(step(0, 12, 99, True))  # too short
            self.assertFalse(step(0, 18, 0, False))
            self.assertTrue(step(1, 19, 1, True))
            with np.load(rec.path) as d:
                np.testing.assert_array_equal(d['frames'], [8, 9, 10])
                np.testing.assert_array_equal(d['states'][:, 0], [0, 1, 2])
                np.testing.assert_array_equal(d['errors'][:, 0], [0, 1, 2])
                self.assertEqual(d['iteration'], 77)
