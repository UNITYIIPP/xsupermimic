"""Packed AllMimic motion compatibility and rank-local loading (CPU only)."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from supermimic.kinematics import RobotKinematics
from supermimic.motion import MotionLib
from supermimic.packed_motion import PackedShard
from supermimic.robot import JOINT_NAMES


def packed():
    lengths = np.array([2, 51, 3, 7, 4])
    n = lengths.sum()
    pos = np.zeros((n, 36), dtype=np.float32)
    pos[:, :3] = np.arange(n)[:, None]
    pos[:, 3:7] = [0.5, 0.5, 0.5, 0.5]
    # Deliberately exceed joint position and velocity limits; raw mode must preserve both.
    pos[:, 7:] = np.arange(n * 29).reshape(n, 29) / 10
    vel = np.arange(n * 35, dtype=np.float32).reshape(n, 35) / -10
    return dict(names=['walk', 'skip', 'jump', 'stand', 'run'], lengths=lengths, starts=np.r_[0, lengths.cumsum()[:-1]],
                robot='evt', fps=50., joint_names=JOINT_NAMES[::-1], qpos=pos, qvel=vel)


class PackedMotionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kin = RobotKinematics('cpu', tracked=None)

    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.path = Path(td.name) / 'packed.npz'
        self.data = packed()
        np.savez(self.path, **self.data)

    def load(self, **kwargs):
        return MotionLib.from_dir(self.path, self.kin, 'cpu', goal_height=True, actor_no_root=True, **kwargs)

    def test_raw_matches_single_clip_loader(self):
        m = self.load()
        self.assertEqual(m.names, self.data['names'])
        self.assertEqual(m.clip_len.tolist(), self.data['lengths'].tolist())
        p, v = self.data['qpos'], self.data['qvel']
        np.testing.assert_array_equal(m.q.numpy(), p[:, 7:][:, ::-1])
        np.testing.assert_array_equal(m.qd.numpy(), v[:, 6:][:, ::-1])
        np.testing.assert_array_equal(m.root_w.numpy(), v[:, 3:6])
        self.assertTrue((m.future_frames(m.clip_end, 10) == m.clip_end[:, None]).all())
        torch.testing.assert_close(m.bin_clip[m.frame_bin], m.clip_id)
        # Compare one actual clip to the legacy compact NPZ path, including its FK and goals.
        s = slice(2, 53)
        single = self.path.with_name('skip.npz')
        np.savez(single, fps=50., joint_names=self.data['joint_names'], root_body='pelvis', quaternion_order='wxyz',
                 velocity_frame='world_link_origin', root_pos_w=p[s, :3], root_quat_w=p[s, 3:7], joint_pos=p[s, 7:],
                 root_lin_vel_w=v[s, :3], root_ang_vel_w=v[s, 3:6], joint_vel=v[s, 6:])
        ref = MotionLib.from_dir(single, self.kin, 'cpu', goal_height=True, actor_no_root=True)
        frames = torch.arange(51)
        torch.testing.assert_close(m.ref_bodies(frames + 2), ref.ref_bodies(frames))
        torch.testing.assert_close(m.goal(frames + 2, 10), ref.goal(frames, 10))
        torch.testing.assert_close(m.policy_goal(frames + 2, 10), ref.policy_goal(frames, 10))

    def test_filter_then_shard(self):
        a, b = [self.load(rank=r, world=2, exclude='^skip$') for r in range(2)]
        self.assertEqual(a.names, ['walk', 'stand'])
        self.assertEqual(b.names, ['jump', 'run'])
        self.assertEqual(a.clip_start.tolist(), [0, 2])
        self.assertEqual(b.clip_start.tolist(), [0, 3])
        self.assertEqual(a.root_p[:, 0].tolist(), [0, 1, *range(56, 63)])
        self.assertEqual(b.root_p[:, 0].tolist(), [53, 54, 55, *range(63, 67)])
        self.assertEqual(self.load(rank=3, world=4, exclude='^(?!walk$)').names, ['walk'])
        with self.assertRaisesRegex(ValueError, 'motion_exclude'):
            self.load(exclude='.*')

    def test_mapped_blocks_can_split_clips(self):
        shard = PackedShard.open(self.path, JOINT_NAMES, 50., 1, 2, None)
        self.assertIsInstance(shard.qpos, np.memmap)
        self.assertIsInstance(shard.qvel, np.memmap)
        blocks = list(shard.batches(batch_size=5))
        ix = np.r_[2:53, 56:63]
        for col, key in [(1, 'qpos'), (2, 'qvel')]:
            np.testing.assert_array_equal(np.concatenate([b[col] for b in blocks]), self.data[key][ix])

    def test_only_validate_selected_frames(self):
        self.data['qvel'][2, 10] = np.nan
        np.savez(self.path, **self.data)
        self.assertEqual(self.load(rank=0, world=2).names, ['walk', 'jump', 'run'])
        with self.assertRaisesRegex(ValueError, 'Nonfinite'):
            self.load(rank=1, world=2)

    def test_bad_metadata_and_shapes(self):
        for key, value in [('starts', [0, 3, 53, 56, 63]), ('lengths', [2, 51, 3, 7, 1]), ('fps', 30.),
                           ('robot', 'g1'), ('joint_names', ['invalid'] * 29), ('velocity_frame', 'local'),
                           ('qpos', self.data['qpos'][:-1]), ('qvel', self.data['qvel'][:, :-1]),
                           ('qpos', np.zeros_like(self.data['qpos']))]:
            with self.subTest(key=key):
                np.savez(self.path, **{**self.data, key: value})
                with self.assertRaises(ValueError):
                    self.load()

    def test_small_compressed_archive(self):
        np.savez_compressed(self.path, **self.data)
        self.assertEqual(self.load().names, self.data['names'])
