"""Render a --record_failure_envs trajectory and measure signed sole clearances, offline."""
import argparse
import csv
import os
from pathlib import Path
import subprocess

os.environ.setdefault('MUJOCO_GL', 'egl')
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

if __package__:
    from .render import two_robot_xml
else:
    from render import two_robot_xml


def foot_ids(model):
    ids = np.array([[i for i in range(model.ngeom) if model.geom(i).name.startswith(f'foot_{side}_')]
                    for side in ('left', 'right')])
    if ids.shape != (2, 4) or not np.all(model.geom_type[ids] == mj.mjtGeom.mjGEOM_CYLINDER):
        raise ValueError('Expected four Tiangong3 ground-contact cylinders per foot')
    return ids


def sole_mm(model, data, ids):
    """Lowest point of oriented finite cylinders above the z=0 plane (not contact forces)."""
    z = data.geom_xpos[ids, 2]
    axis_z = np.abs(data.geom_xmat[ids, 8]).clip(0, 1)
    radius, half_length = model.geom_size[ids, 0], model.geom_size[ids, 1]
    lowest = z - axis_z * half_length - radius * np.sqrt(1 - axis_z**2)
    return 1000 * lowest.min(axis=1)


def poses(model, states, joint_names):
    x = np.zeros((len(states), 36))
    x[:, :7] = states[:, :7]
    x[:, 3:7] /= np.linalg.norm(x[:, 3:7], axis=1, keepdims=True)
    x[:, [model.joint(str(j)).qposadr[0] for j in joint_names]] = states[:, 13:42]
    return x


def measure(model, qpos):
    data, ids = mj.MjData(model), foot_ids(model)
    values = []
    for q in qpos:
        data.qpos[:] = q
        mj.mj_fwdPosition(model, data)
        values.append(sole_mm(model, data, ids))
    return np.asarray(values)


def render(d, output, azimuth, slow):
    # The two views follow their respective pelvis XY without changing either Z.
    # Use the same camera orientation for both and keep the world floor at zero.
    xml = two_robot_xml(include_ghost=False)
    xml = xml.replace('0.92 0.93 0.94', '0.68 0.74 0.79').replace('0.80 0.82 0.85', '0.51 0.58 0.66')
    model = mj.MjModel.from_xml_string(xml)
    model.vis.headlight.ambient[:] = .29
    model.vis.headlight.diffuse[:] = .36
    data = mj.MjData(model)
    actual, reference = [poses(model, d[k], d['joint_names']) for k in ('states', 'reference')]
    gap, ref_gap = [measure(model, x) for x in (actual, reference)]
    dt, last = float(d['dt']), len(actual) - 1
    errors, thresholds = d['errors'], d['thresholds']
    names = list(d['error_names'])
    with output.with_suffix('.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['step', 'seconds', 'clip_frame', 'left_mm', 'right_mm', 'ref_left_mm', 'ref_right_mm',
                    *names, *(k + '_threshold' for k in names), 'failed'])
        for i in range(last + 1):
            w.writerow([i, round(i * dt, 5), d['frames'][i], *gap[i], *ref_gap[i], *errors[i], *thresholds, int(i == last)])
    print('reset [mm]:', gap[0], 'reference:', ref_gap[0], 'terminal:', dict(zip(names, errors[-1])))
    cam = mj.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = 3.05, azimuth, -10
    font_path = Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    fonts = {n: ImageFont.truetype(str(font_path), n, index=2) for n in (16, 18, 20, 23, 26)}
    navy, muted, red, left, right = '#132a40', '#516778', '#bb3526', '#0068bc', '#a14c00'
    titles = {'height': '骨盆高度误差', 'feet_z': '脚踝高度误差', 'tilt': '倾斜误差', 'ori': '姿态角误差'}
    lo = min(-25, int(np.floor(gap.min() / 10) * 10))
    hi = max(40, int(np.ceil(gap.max() / 20) * 20))
    x = np.linspace(92, 1232, last + 1)
    # Expand the range near ground level so millimetre offsets remain visible during jumps.
    low, high = np.arcsinh(np.array([lo, hi]) / 15)

    def y(h):
        return 742 - (np.arcsinh(h / 15) - low) / (high - low) * 114

    # Fade the unplayed part of the chart. No smoothing or clipping of initial penetration.
    base = Image.new('RGB', (1280, 800), '#eff3f7')
    draw = ImageDraw.Draw(base)

    def text(x, y, s, size=18, color=navy, anchor='lm'):
        draw.text((x, y), s, font=fonts[size], fill=color, anchor=anchor)

    draw.rectangle((0, 0, 1280, 66), fill=navy)
    text(24, 31, f"天工 3   /   {d['clip']}     ·     环境 {d['env_id']}", 23, 'white')
    draw.rounded_rectangle((880, 82, 1260, 550), 14, fill='white')
    text(900, 113, '脚底离地距离  /  mm', 23)
    text(900, 149, '正值离地，负值穿地，零为地面', 16, muted)
    text(1068, 188, '仿真', 18, muted, 'mm'); text(1190, 188, '参考', 18, muted, 'mm')
    for j, color in enumerate((left, right)):
        text(903, 228 + j * 42, ('左脚', '右脚')[j], 20, color)
    draw.line((900, 300, 1240, 300), '#dce4eb', 2)
    text(900, 328, '终止检测  /  当前值与阈值', 20)
    draw.rounded_rectangle((20, 566, 1260, 782), 14, fill='white')
    text(42, 594, '脚底高度  /  mm（近地放大）', 20)
    text(350, 594, '━  左脚', 18, left); text(450, 594, '━  右脚', 18, right)
    text(1230, 594, f'控制频率 {1/dt:.0f} Hz    ·    {slow:g} 倍慢放' if slow != 1 else f'控制频率 {1/dt:.0f} Hz', 16, muted, 'rm')
    draw.rectangle((92, y(0), 1232, y(lo)), '#ffede9')
    for h in ([hi, 100, 0, lo] if hi >= 400 else [hi, 0, lo]):
        draw.line((92, y(h), 1232, y(h)), '#8094a6' if h == 0 else '#d4dde6')
        if h != lo or y(lo) - y(0) > 18:
            text(80, y(h), str(h), 16, muted, 'rm')
    for k in range(5):
        text(92 + 285 * k, 761, f'{last * dt * k / 4:.2f}s', 16, muted, 'mm')
    paths = [list(zip(x, y(v))) for v in gap.T]
    for points in paths:
        draw.line(points, '#c9d4df', 2)
    cmd = ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '1280x800',
           '-r', str(1 / dt / slow), '-i', '-', '-c:v', 'libx264', '-threads', '4', '-pix_fmt', 'yuv420p',
           '-crf', '17', '-movflags', '+faststart', str(output)]
    with mj.Renderer(model, 468, 414) as renderer, subprocess.Popen(cmd, stdin=subprocess.PIPE) as ff:
        for i in range(last + 1):
            img = base.copy()
            draw = ImageDraw.Draw(img)
            status = '初始化' if not i else ('失败终止' if i == last else '跟踪中')
            text(1252, 31, f"{status}     ·     第 {i} / {last} 步     ·     {i * dt:.2f} s", 23,
                 '#ffaea2' if i == last else 'white', 'rm')
            for j, q in enumerate((actual[i], reference[i])):
                data.qpos[:] = q
                mj.mj_fwdPosition(model, data)
                cam.lookat[:] = [q[0], q[1], .84]
                renderer.update_scene(data, camera=cam)
                x0 = 20 + 430 * j
                img.paste(Image.fromarray(renderer.render()), (x0, 82))
                draw.rounded_rectangle((x0+10, 92, x0+162, 128), 7, fill='white')
                text(x0+20, 109, '训练环境' if j == 0 else f"参考帧 {d['frames'][i]}", 18)
                text(1068, 228 + j * 42, f'{gap[i,j]:+.1f}', 23, red if gap[i,j] < -2 else navy, 'mm')
                text(1190, 228 + j * 42, f'{ref_gap[i,j]:+.1f}', 20, muted, 'mm')
                draw.line(paths[j][:i+1], (left, right)[j], 3)
                xx, yy = paths[j][i]
                draw.ellipse((xx-4, yy-4, xx+4, yy+4), fill=(left, right)[j])
            draw.line((x[i], 625, x[i], 742), navy, 1)
            for j, (key, val, limit) in enumerate(zip(names, errors[i], thresholds)):
                color = red if val > limit else navy
                title = titles[key]
                if key in ('height', 'feet_z'):
                    if d['relative_height']:
                        title = '相对' + title
                    label = f'{val*1000:.1f} / {limit*1000:.0f} mm'
                else:
                    label = f'{val:.3f} / {limit:g}' + (' rad' if key == 'ori' else '')
                text(900, 370 + 39*j, title, 18, color)
                text(1238, 370 + 39*j, label, 18, color, 'rm')
            if i == last:
                triggers = [titles[k] for k, v, th in zip(names, errors[i], thresholds) if v > th]
                text(900, 524, '超限：' + '、'.join(triggers) if triggers else '其他异常终止', 16, red)
            if i in (0, last):
                img.save(output.with_suffix('.reset.png' if not i else '.end.png'))
            count = max(1, round((1.2 if not i else 2) / dt / slow)) if i in (0, last) else 1
            for _ in range(count):
                ff.stdin.write(img.tobytes())
        ff.stdin.close()
        if ff.wait():
            raise RuntimeError('ffmpeg failed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('episode', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--azimuth', type=float, default=135.)
    parser.add_argument('--slow', type=float, default=2, help='slowdown factor (1 for real time)')
    args = parser.parse_args()
    if args.slow <= 0:
        parser.error('--slow must be positive')
    with np.load(args.episode, allow_pickle=False) as d:
        render(dict(d), args.out or args.episode.with_suffix('.mp4'), args.azimuth, args.slow)
