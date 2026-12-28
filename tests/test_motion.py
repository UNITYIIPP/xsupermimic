"""CPU regression tests for compact and full-body reference motions."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from supermimic.kinematics import RobotKinematics
from supermimic.motion import MotionLib, _load_npz
from supermimic.robot import JOINT_NAMES


def compact(frames):
    q = np.arange(frames * len(JOINT_NAMES), dtype=np.float32).reshape(frames, -1) / 1000
    return dict(root_body='pelvis', quaternion_order='wxyz', velocity_frame='world_link_origin',
                fps=50., root_pos_w=q[:, :3], root_quat_w=np.tile([1., 0., 0., 0.], (frames, 1)),
                root_lin_vel_w=q[:, 3:6], root_ang_vel_w=q[:, 6:9], joint_names=JOINT_NAMES[::-1],
                joint_pos=q[:, ::-1], joint_vel=-q[:, ::-1])


class MotionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kin = RobotKinematics('cpu', tracked=None)

    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.folder = Path(td.name)

    def test_mixed_formats_and_manifest(self):
        data = compact(1941)  # Resampling via floor(duration / dt) used to drop a frame here.
        np.savez(self.folder / 'evt.npz', **data)
        body = {k: data[k] for k in ('joint_names', 'joint_pos', 'joint_vel')}
        for field in ('pos_w', 'quat_w', 'lin_vel_w', 'ang_vel_w'):
            body['body_' + field] = data['root_' + field][:, None, :]
        np.savez(self.folder / 'original.npz', fps=[100], **body)
        manifest = self.folder / 'clips.txt'
        manifest.write_text(f"evt.npz\n\n{self.folder / 'original.npz'}\n")
        m = MotionLib.from_dir(manifest, self.kin, 'cpu', goal_height=True, actor_no_root=True)
        self.assertEqual(m.clip_len.tolist(), [1941, 971])
        np.testing.assert_array_equal(m.q[:1941].numpy(), data['joint_pos'][:, ::-1])
        torch.testing.assert_close(m.qd, -m.q)
        torch.testing.assert_close(m.q[1941:], m.q[:1941:2])
        self.assertEqual(m.policy_goal(m.clip_start, 10).shape, (2, 640))
        self.assertEqual(m.goal(m.clip_start, 10).shape, (2, 740))
        self.assertEqual(MotionLib.from_dir(manifest, self.kin, 'cpu', rank=1, world=2).names, ['original'])

    def test_terminal_frame_never_starts_a_bin(self):
        for n in (2, 50, 51, 52, 101):
            np.savez(self.folder / f'{n}.npz', **compact(n))
        m = MotionLib.from_dir(self.folder, self.kin, 'cpu')
        self.assertTrue((m.bin_start < m.clip_end[m.bin_clip]).all())
        torch.testing.assert_close(m.bin_clip[m.frame_bin], m.clip_id)
        torch.testing.assert_close(m.future_frames(m.clip_end, 1).flatten(), m.clip_end)

    def test_invalid_compact_data(self):
        path = self.folder / 'bad.npz'
        for key, value in [('quaternion_order', 'xyzw'), ('root_body', 'torso'), ('velocity_frame', 'local'),
                           ('joint_names', ['invalid'] * 29), ('root_pos_w', np.zeros((2, 3))),
                           ('joint_vel', np.zeros((3, 28))), ('root_quat_w', np.zeros((3, 4))), ('fps', np.nan)]:
            with self.subTest(field=key):
                np.savez(path, **{**compact(3), key: value})
                with self.assertRaises(ValueError):
                    _load_npz(path)
        np.savez(self.folder / 'bad2.npz', **{**compact(3), 'fps': 0})
        with self.assertRaisesRegex(ValueError, 'No valid motion clips'):
            MotionLib.from_dir(self.folder, self.kin, 'cpu')
