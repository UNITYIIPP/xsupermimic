"""Read AllMimic's packed EVT motion library without materializing other ranks' frames."""

from __future__ import annotations

from dataclasses import dataclass
import os
import re
import struct
import zipfile

import numpy as np


def _frame_table(data, path, key, shape):
    """Map a ZIP_STORED NPY payload. np.load(..., mmap_mode=...) does not map NPZ members."""
    info = data.zip.getinfo(key + '.npy')
    if info.compress_type != zipfile.ZIP_STORED:
        # Small compressed fixtures/libraries are fine, but never inflate a large table per rank.
        if info.file_size > 256 * 2**20:
            raise ValueError(f'{key} is compressed; use np.savez (ZIP_STORED) for large packed motions')
        table = data[key]
    else:
        with open(path, 'rb') as stream:
            # ZIP local headers can have different extra fields from the central directory (e.g. ZIP64).
            stream.seek(info.header_offset)
            magic, name_len, extra_len = struct.unpack('<4s22xHH', stream.read(30))
            if magic != b'PK\x03\x04' or info.flag_bits & 1:
                raise ValueError(f'Invalid or encrypted ZIP member: {key}')
            stream.seek(name_len + extra_len, os.SEEK_CUR)
            start = stream.tell()
            version = np.lib.format.read_magic(stream)
            if version == (1, 0):
                header = np.lib.format.read_array_header_1_0(stream)
            elif version == (2, 0):
                header = np.lib.format.read_array_header_2_0(stream)
            else:
                raise ValueError(f'Unsupported NPY version for {key}: {version}')
            dims, fortran, dtype = header
            size = stream.tell() - start + shape[0] * shape[1] * dtype.itemsize
            if dims != shape or dtype.kind != 'f' or size != info.file_size:
                raise ValueError(f'Invalid packed {key}: expected floating-point array of shape {shape}')
            table = np.memmap(stream, dtype=dtype, mode='r', offset=stream.tell(), shape=shape, order='F' if fortran else 'C')
    if table.shape != shape or table.dtype.kind != 'f':
        raise ValueError(f'Invalid packed {key}: expected floating-point array of shape {shape}')
    return table


@dataclass
class PackedShard:
    names: list[str]
    starts: np.ndarray  # offsets in the source file, not the compacted rank-local table
    lengths: list[int]
    order: list[int]
    qpos: np.ndarray
    qvel: np.ndarray

    @classmethod
    def open(cls, path, joint_names, fps, rank, world, exclude):
        """Return None for a conventional single-clip NPZ. Filter before sharding, as for files."""
        with np.load(path, allow_pickle=False) as data:
            keys = set(data.files)
            if 'joint_pos' in keys or not {'starts', 'lengths', 'names'} <= keys:
                return None
            missing = {'robot', 'joint_names', 'fps', 'qpos', 'qvel'} - keys
            if missing:
                raise ValueError(f'Packed EVT motion missing fields: {sorted(missing)}')
            if not 0 <= rank < world:
                raise ValueError(f'Invalid rank {rank} for world size {world}')
            if data['robot'].item() != 'evt' or data['fps'].item() != fps:
                raise ValueError(f'Expected packed EVT motions (robot=evt, fps={fps:g})')
            for key, expected in [('root_body', 'pelvis'), ('quaternion_order', 'wxyz'), ('velocity_frame', 'world_link_origin')]:
                if key in keys and data[key].item() != expected:
                    raise ValueError(f'Expected {key}={expected} for packed EVT motion')
            joints = data['joint_names']
            if joints.shape != (len(joint_names),) or set(joints.tolist()) != set(joint_names):
                raise ValueError('Packed motion joint_names do not match the robot')
            source_names = joints.tolist()
            order = [source_names.index(n) for n in joint_names]
            names, starts, lengths = data['names'], data['starts'], data['lengths']
            if (names.ndim != 1 or names.dtype.kind != 'U' or not len(names) or starts.shape != names.shape
                    or lengths.shape != names.shape or starts.dtype.kind not in 'iu' or lengths.dtype.kind not in 'iu'):
                raise ValueError('Invalid packed motion names, starts or lengths')
            starts, lengths = starts.astype(np.int64), lengths.astype(np.int64)
            ends = starts + lengths
            if (starts[0] != 0 or np.any(lengths < 2) or np.any(ends <= starts)
                    or not np.array_equal(starts[1:], ends[:-1])):
                raise ValueError('Invalid packed motion clip boundaries')
            ids = np.arange(len(names))
            if exclude:
                pattern = re.compile(exclude)
                ids = ids[[not pattern.search(n) for n in names]]
            if not len(ids):
                raise ValueError(f'No packed motion clips left after --motion_exclude {exclude!r}')
            if len(ids) >= world:
                ids = ids[rank::world]
            total = int(ends[-1])
            return cls(names[ids].tolist(), starts[ids], lengths[ids].tolist(), order,
                       _frame_table(data, path, 'qpos', (total, 7 + len(order))),
                       _frame_table(data, path, 'qvel', (total, 6 + len(order))))

    def batches(self, batch_size=131072):
        """Gather bounded blocks, even when one clip spans several batches. Never clamp q or qd."""
        ends = np.cumsum(self.lengths)
        offsets = self.starts - (ends - self.lengths)
        for start in range(0, int(ends[-1]), batch_size):
            idx = np.arange(start, min(start + batch_size, int(ends[-1])))
            idx += offsets[np.searchsorted(ends, idx, side='right')]
            pos = np.asarray(self.qpos[idx], dtype=np.float32)
            vel = np.asarray(self.qvel[idx], dtype=np.float32)
            if not np.isfinite(pos).all() or not np.isfinite(vel).all():
                raise ValueError(f'Nonfinite packed qpos/qvel in block starting at source frame {idx[0]}')
            if not np.allclose(np.linalg.norm(pos[:, 3:7], axis=1), 1., atol=1e-3):
                raise ValueError(f'Invalid packed root quaternion in block starting at source frame {idx[0]}')
            yield start, pos, vel
