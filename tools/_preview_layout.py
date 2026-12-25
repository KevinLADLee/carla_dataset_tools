"""Draw a single presentation frame. Colors are RGB, distances are metres."""
from functools import lru_cache
import math
import re

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 1440, 810
BG = (13, 19, 25)
PANEL = (17, 28, 35)
WHITE = (237, 242, 238)
MUTED = (157, 177, 183)
LINE = (49, 67, 73)
ORANGE = (255, 125, 68)
MINT = (109, 233, 205)
NAMES = {'rt_lens': 'Ray-traced RGB', 'rgb': 'RGB camera', 'depth': 'Depth',
         'rt_lens_distance': 'Ray distance (log, 0–100 m)', 'rt_lens_instance': 'Ray-traced instance IDs',
         'semantic_segmentation': 'Semantic classes', 'instance_segmentation': 'Instance IDs',
         'optical_flow': 'Optical flow', 'dvs': 'Event camera', 'imu': 'Inertial measurement',
         'gnss': 'Satellite navigation', 'v2x': 'Cooperative awareness', 'v2x_custom': 'V2X messages',
         'ray_cast': 'Spinning LiDAR', 'ray_cast_semantic': 'Semantic LiDAR', 'hss_lidar': 'Hybrid solid-state LiDAR',
         'radar': 'Radar returns'}
RAMP = np.array([(255, 142, 66), (255, 211, 116), (102, 231, 200), (74, 185, 212), (122, 154, 234)])
RANGE_COLORS = np.column_stack([np.interp(np.arange(256), np.linspace(0, 255, len(RAMP)), ch)
                                for ch in RAMP.T]).astype(np.uint8)


@lru_cache(maxsize=48)
def font(size, style):
    families = {'body': ['Ubuntu-R.ttf', 'DejaVuSans.ttf'], 'bold': ['Ubuntu-B.ttf', 'DejaVuSans-Bold.ttf'],
                'display': ['Ubuntu-BI.ttf', 'DejaVuSans-BoldOblique.ttf'],
                'mono': ['UbuntuMono-R.ttf', 'DejaVuSansMono.ttf']}
    for face in families[style]:
        try:
            return ImageFont.truetype(face, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def text(draw, x, y, value, size=16, color=WHITE, style='body', anchor='lt'):
    draw.text((x, y), str(value), font=font(size, style), fill=color, anchor=anchor)


def clock(seconds):
    ms = round(seconds * 1000)
    return f'{ms // 60000:02d}:{ms // 1000 % 60:02d}.{ms % 1000:03d}'


def flow_rgb(flow):
    mag, angle = cv2.cartToPolar(flow[:, :, 0], flow[:, :, 1], angleInDegrees=True)
    hsv = np.stack([np.uint8(angle / 2), np.full(mag.shape, 210, np.uint8),
                    np.uint8(255 * np.clip(mag * 10, 0, 1))], axis=-1)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def distance_rgb(metres):
    """Use the same fixed log scale for each frame and view."""
    levels = np.uint8(255 * np.clip(np.log1p(metres) / np.log(101), 0, 1))
    return cv2.cvtColor(cv2.applyColorMap(levels, cv2.COLORMAP_MAGMA), cv2.COLOR_BGR2RGB)


def instance_rgb(tags, ids):
    hue = ((ids.astype(np.uint32) * 61 + tags.astype(np.uint32) * 19) % 180).astype(np.uint8)
    hsv = np.stack([hue, np.full_like(hue, 170), np.full_like(hue, 215)], axis=-1)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def cloud_view(xyz, size, progress, radar=False):
    """Oblique orbit in the sensor's right-handed coordinates; color encodes slant range."""
    w, h = size
    bg = np.empty((h, w, 3), np.uint8)
    bg[:] = np.linspace((11, 23, 32), (18, 33, 38), h)[:, None]
    target = np.array([16, 0, 0])
    angle = math.radians(-28 + 36 * progress)
    eye = target + np.array([-28 * math.cos(angle), 28 * math.sin(angle), 14])
    forward = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    basis = np.array([right, np.cross(right, forward), forward], dtype=np.float32)

    def project(points):
        cam = (points - eye.astype(np.float32)) @ basis.T
        screen = cam[:, :2] * np.array([w * .87, -w * .87]) / np.maximum(cam[:, 2:], .1)
        screen += [w * .49, h * .53]
        return np.clip(screen, -20000, 20000).astype(np.int32), cam[:, 2]

    # Clip grid lines against the near plane before rasterization.
    def grid_line(a, b):
        ends = np.array([a, b], np.float32)
        _, depth = project(ends)
        if depth.max() <= 1:
            return
        if depth.min() < 1:
            i = int(depth.argmin())
            ends[i] += (ends[1-i] - ends[i]) * ((1 - depth[i]) / (depth[1-i] - depth[i]))
        xy, _ = project(ends)
        cv2.line(bg, tuple(xy[0]), tuple(xy[1]), (33, 53, 60), 1, cv2.LINE_AA)

    for k in range(-60, 101, 10):
        grid_line((k, -60, -2), (k, 60, -2))
    for k in range(-60, 61, 10):
        grid_line((-60, k, -2), (100, k, -2))

    pts = xyz[np.isfinite(xyz).all(axis=1)]
    xy, depth = project(pts)
    keep = (depth > 1) & (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
    order = np.flatnonzero(keep)
    order = order[np.argsort(-depth[order])]
    pixels = xy[order]
    colors = RANGE_COLORS[np.uint8(np.clip(np.linalg.norm(pts[order], axis=1) / 60, 0, 1) * 255)]
    layer = np.zeros_like(bg)
    layer[pixels[:, 1], pixels[:, 0]] = colors
    kernel = np.ones((4, 4) if radar else (2, 2), np.uint8)
    dots = cv2.dilate(layer, kernel)
    bg = cv2.addWeighted(np.maximum(bg, dots), 1., cv2.GaussianBlur(dots, (7, 7), 1.8), .22, 0)
    return Image.fromarray(bg)


def series_xy(series, scale, x, y, w, h):
    values = np.asarray(series)
    sample = np.linspace(0, len(values) - 1, min(len(values), w), dtype=int)
    vals = values[sample]
    if not np.isfinite(vals).all():
        return []
    return [(x + int(j * w / max(len(sample) - 1, 1)), y + h - int(v * h / scale))
            for j, v in enumerate(vals)]


def route_view(run, i, size):
    w, h = size
    image = Image.new('RGB', size, PANEL)
    draw = ImageDraw.Draw(image)
    if run.track_bounds is None:
        text(draw, 24, 32, 'No recorded position', 20, MUTED)
        return image
    low, high = run.track_bounds
    mid = (low + high) / 2
    scale = min((w - 90) / max(4, high[0] - low[0]), (h - 100) / max(4, high[1] - low[1]))

    def pixels(points):
        return (points - mid) * [scale, -scale] + [w / 2, h / 2]
    for offset in range(0, w, 40):
        draw.line((offset, 0, offset, h), fill=LINE)
    for offset in range(0, h, 40):
        draw.line((0, offset, w, offset), fill=LINE)
    # Preserve the full route bounds but cap the number of display vertices.
    for stop, color in ((len(run.track), MUTED), (i + 1, MINT)):
        sample = np.linspace(0, stop - 1, min(stop, 2000), dtype=int)
        xy = pixels(run.track[sample])
        points = [tuple(p) for p in xy[np.isfinite(xy).all(axis=1)]]
        if len(points) > 1:
            draw.line(points, fill=color, width=3)
    if np.isfinite(run.track[i]).all():
        x, y = pixels(run.track[i])
        draw.ellipse((x-6, y-6, x+6, y+6), fill=ORANGE)
    text(draw, 16, h-29, 'WORLD XY   /   METRES', 15, MUTED, 'mono')
    return image


def data_view(kind, value, size):
    image = Image.new('RGB', size, PANEL)
    draw = ImageDraw.Draw(image)
    if kind == 'gnss':
        fields = [('LATITUDE', f"{float(value['latitude']):.6f}°"),
                  ('LONGITUDE', f"{float(value['longitude']):.6f}°"),
                  ('ALTITUDE', f"{float(value['altitude']):.2f} m")]
    elif kind == 'imu':
        fields = [(key.title() + '   X / Y / Z', '   '.join(f"{float(value[prefix+'_'+a]):+.2f}" for a in 'xyz'))
                  for key, prefix in [('ACCELERATION  (m/s²)', 'acc'), ('ANGULAR RATE  (rad/s)', 'gyro')]]
    else:
        messages = value['messages']
        stations = sorted({m['header']['Station ID'] for m in messages})
        fields = [('MESSAGES RECEIVED', str(len(messages))),
                  ('SENDER STATION', ', '.join(map(str, stations)) or '—'),
                  ('OBSERVATION', value.get('observation', 'recorded').replace('_', ' '))]
    for n, (key, val) in enumerate(fields):
        y = 38 + n * 115
        text(draw, 26, y, key, 16, MUTED, 'mono')
        text(draw, 26, y + 30, val, 31, MINT, 'mono')
    return image


def panel(canvas, draw, run, stream, value, box, i, progress):
    x, y, w, h = box
    if stream is None:
        title, tag = 'Vehicle trajectory', 'WORLD XY'
        image = route_view(run, i, (w, h))
    elif isinstance(value, dict):
        title, tag = NAMES[stream.kind], stream.name
        image = data_view(stream.kind, value, (w, h))
    elif value.ndim == 2:
        title, tag = NAMES[stream.kind], f'{len(value):,} RETURNS'
        image = cloud_view(value, (w, h), progress, stream.kind == 'radar')
        overlay = ImageDraw.Draw(image)
        overlay.rectangle((12, h-36, 252, h-9), fill=BG)
        text(overlay, 20, h-30, 'RANGE', 13, MUTED, 'mono')
        text(overlay, 72, h-30, '0', 13, WHITE, 'mono')
        image.paste(Image.fromarray(RANGE_COLORS[None]).resize((95, 4)), (88, h-24))
        text(overlay, 190, h-30, '60+ m', 13, WHITE, 'mono')
    else:
        title = NAMES[stream.kind]
        if stream.kind == 'rt_lens' and stream.metadata['camera_info']['camera_model'] == 'kannala_brandt':
            title = 'Fisheye RGB'
        sh, sw = value.shape[:2]
        tag = f'{sw} × {sh}'
        image = Image.new('RGB', (w, h), PANEL)
        factor = min(w / sw, h / sh)
        fit = (max(1, round(sw * factor)), max(1, round(sh * factor)))
        interpolation = cv2.INTER_AREA if factor < 1 else cv2.INTER_LINEAR
        if stream.kind == 'rt_lens_instance':
            interpolation = cv2.INTER_NEAREST
        resized = cv2.resize(value, fit, interpolation=interpolation)
        image.paste(Image.fromarray(resized), ((w-fit[0])//2, (h-fit[1])//2))
    text(draw, x, y-30, title, 21, WHITE, 'bold')
    text(draw, x+w, y-25, tag, 15, MUTED, 'mono', 'rt')
    canvas.paste(image, (x, y))
    draw.rectangle((x, y, x+w-1, y+h-1), outline=LINE)


def compose(run, i, values, state, progress, playback):
    im = Image.new('RGB', (W, H), BG)
    d = ImageDraw.Draw(im)
    for x in (37, 47, 57):
        d.polygon([(x, 40), (x+7, 27), (x+13, 27), (x+6, 40)], fill=ORANGE)
    text(d, 86, 27, 'CARLA   /   SENSOR REPLAY', 18, WHITE, 'mono')
    town = run.meta.get('map', '').rsplit('/', 1)[-1]
    title = re.sub(r'^Town(\d+)$', r'Town \1', town.removesuffix('_Opt')) or 'Sensor replay'
    text(d, 34, 54, title, 53, WHITE, 'display')
    x = 59 + int(d.textlength(title, font=font(53, 'display')))
    d.line((x, 63, x, 101), fill=LINE)
    weather = re.sub(r'(?<=[a-z])(?=[A-Z])', ' ', run.meta.get('weather') or '').upper()
    text(d, x+18, 63, weather or town, 17, WHITE, 'mono')
    text(d, x+18, 86, run.actor, 16, MUTED, 'mono')
    elapsed = run.times[i] - run.times[0]
    text(d, W-36, 27, 'ELAPSED SIM TIME', 15, MUTED, 'mono', 'rt')
    text(d, W-34, 57, clock(elapsed), 42, WHITE, 'mono', 'rt')
    d.line((36, 118, W-36, 118), fill=LINE)
    slots = list(zip(run.streams, values))
    if len(slots) < 2 and run.status:
        slots.append((None, None))
    boxes = [(36, 168, 648, 486), (704, 168, 700, 486)] if len(slots) == 2 else [(36, 168, 1368, 486)]
    for (stream, value), box in zip(slots, boxes):
        panel(im, d, run, stream, value, box, i, progress)

    # The highlighted curve is the measured speed up to the current sensor frame.
    if state:
        text(d, 36, 676, 'SPEED', 15, MUTED, 'mono')
        label = f"{float(state['speed']):.1f}"
        text(d, 34, 701, label, 42, WHITE, 'display')
        text(d, 46 + int(d.textlength(label, font=font(42, 'display'))), 721, 'km/h', 16, MUTED, 'mono')
        pts = series_xy(run.speeds, run.speed_scale, 207, 700, 201, 34)
        if len(pts) > 1:
            d.line(pts, fill=LINE, width=2)
            n = round(i / max(len(run.frames)-1, 1) * (len(pts)-1))
            if n > 0:
                d.line(pts[:n+1], fill=MINT, width=2)
            px, py = pts[n]
            d.ellipse((px-3, py-3, px+3, py+3), fill=MINT)
    else:
        text(d, 36, 676, 'ACTOR TYPE', 15, MUTED, 'mono')
        text(d, 36, 710, run.meta['actors'][run.actor]['type'], 24, WHITE, 'mono')
    d.line((448, 679, 448, 742), fill=LINE)
    if state:
        for n, (field, color) in enumerate([('throttle', MINT), ('brake', ORANGE)]):
            y = 683 + 34*n
            val = min(1., max(0., float(state[field])))
            text(d, 478, y, field.upper(), 16, MUTED, 'mono')
            d.rectangle((574, y+4, 771, y+10), fill=LINE)
            if val:
                d.rectangle((574, y+4, 574+int(val*197), y+10), fill=color)
            text(d, 835, y-1, f'{val:.0%}', 16, WHITE, 'mono', 'rt')
    else:
        text(d, 478, 681, 'SENSOR STREAM', 15, MUTED, 'mono')
        text(d, 478, 714, run.streams[0].name, 20, MINT, 'mono')
    d.line((886, 679, 886, 742), fill=LINE)
    text(d, 916, 677, 'WORLD FRAME', 15, MUTED, 'mono')
    text(d, 914, 706, f"{int(run.frames[i]['frame']):,}", 30, WHITE, 'mono')
    status = run.meta.get('status', 'complete')
    text(d, W-36, 678, 'PLAYBACK' if status == 'complete' else status.upper(), 15, MUTED, 'mono', 'rt')
    text(d, W-36, 708, f'{playback:.2f}×', 25, ORANGE, 'mono', 'rt')
    d.line((36, 770, W-36, 770), fill=LINE, width=2)
    for j in range(21):
        xx = 36 + round((W-72)*j/20)
        d.line((xx, 770, xx, 775 if j%5 else 780), fill=LINE)
    fraction = elapsed / (run.times[-1]-run.times[0]) if len(run.times)>1 else 0.
    xx = 36 + round((W-72)*fraction)
    d.line((36, 770, xx, 770), fill=ORANGE, width=2)
    d.polygon([(xx-4, 764), (xx+4, 764), (xx, 770)], fill=ORANGE)
    text(d, 36, 786, 'T+ 00:00.000', 13, MUTED, 'mono')
    text(d, W-36, 786, 'T+ '+clock(run.times[-1]-run.times[0]), 13, MUTED, 'mono', 'rt')
    return im


def surround(run, i, images, birdseye, state, progress, playback):
    """Display the untouched aspect ratio of every fisheye beside its metric mosaic."""
    im = Image.new('RGB', (W, H), BG)
    d = ImageDraw.Draw(im)
    ipm = run.ipm
    town = run.meta['map'].rsplit('/', 1)[-1].removesuffix('_Opt')
    text(d, 35, 23, f'CARLA  /  {town.upper()}   •   {len(images)} SYNCHRONIZED CAMERAS', 17, MINT, 'mono')
    text(d, 32, 47, 'Surround view', 48, WHITE, 'display')
    text(d, W-34, 26, 'SIMULATION TIME', 15, MUTED, 'mono', 'rt')
    text(d, W-34, 49, clock(run.times[i]-run.times[0]), 38, WHITE, 'mono', 'rt')
    d.line((34, 103, W-34, 103), fill=LINE)

    x, y, size = 421, 149, 598
    tile = birdseye.copy()
    tile[ipm.coverage == 0] = PANEL
    tile[ipm.body] = (33, 51, 58)
    im.paste(Image.fromarray(tile).resize((size, size), Image.Resampling.BILINEAR), (x, y))
    d.rectangle((x, y, x+size-1, y+size-1), outline=LINE)
    text(d, x, 119, 'Ground plane', 21, WHITE, 'bold')
    text(d, x+size, 124, '20 × 20 m   /   IPM', 15, MUTED, 'mono', 'rt')
    midx, midy = x+size//2, y+size//2
    d.polygon([(midx,midy-17), (midx-6,midy-3), (midx,midy-6), (midx+6,midy-3)], fill=MINT)
    text(d, midx, midy+6, 'EGO', 14, WHITE, 'mono', 'mt')
    metre = size / (ipm.size * ipm.metres_per_pixel)
    for step in (-5, 0, 5):
        pos = round(size/2-step*metre)
        d.line((x, y+pos, x+7, y+pos), fill=MINT, width=2)
        d.line((x+pos, y, x+pos, y+7), fill=MINT, width=2)
    d.rectangle((x+12, y+size-36, x+105, y+size-12), fill=BG)
    sx, sy = x+22, y+size-21
    d.line((sx,sy,sx+round(metre),sy), fill=WHITE, width=2)
    text(d, sx+round(metre)+9, sy, '1 m', 14, WHITE, 'mono', 'lm')

    # Clockwise banks, both read from front to rear. Round to avoid 0° wrapping to 360°.
    headings = np.rint(ipm.headings).astype(int) % 360
    ordered = np.argsort(headings, kind='stable')
    half = len(ordered)//2
    for side, indices in enumerate((ordered[:half], ordered[half:][::-1])):
        for row, j in enumerate(indices):
            top = 146 + round(row * (600-180) / max(1, len(indices)-1))
            left = 34 if side == 0 else W-34-240
            image = Image.fromarray(images[j])
            image.thumbnail((240, 180), Image.Resampling.LANCZOS)
            ix, iy = left+(240-image.width)//2, top+(180-image.height)//2
            im.paste(image, (ix, iy))
            d.rectangle((ix, iy, ix+image.width-1, iy+image.height-1), outline=LINE)
            name = run.streams[j].name.removeprefix('fisheye_').replace('_', ' ').upper()
            text(d, left, top-20, name, 15, WHITE, 'mono')
            dialx = left+295 if side == 0 else left-55
            dialy = top+79
            radius = 21
            d.ellipse((dialx-radius,dialy-radius,dialx+radius,dialy+radius), outline=LINE, width=2)
            angle = math.radians(int(headings[j]))
            aim = (dialx-radius*math.sin(angle), dialy-radius*math.cos(angle))
            d.line(((dialx,dialy),aim), fill=MINT, width=3)
            d.ellipse((dialx-2,dialy-2,dialx+2,dialy+2), fill=WHITE)
            text(d, dialx, dialy+33, f'{(int(headings[j])+180)%360-180:+d}°', 16, MUTED, 'mono', 'mt')

    d.line((34, 764, W-34, 764), fill=LINE, width=2)
    d.line((34, 764, 34+round((W-68)*progress), 764), fill=ORANGE, width=3)
    text(d, 34, 778, f"FRAME {int(run.frames[i]['frame']):08d}", 16, WHITE, 'mono')
    if state:
        text(d, W//2, 778, f"{float(state['speed']):.1f} km/h", 16, WHITE, 'mono', 'mt')
    text(d, W-34, 778, f'{run.meta["frame_rate"]:g} Hz SIM   /   {playback:.2f}× REPLAY', 16, MUTED, 'mono', 'rt')
    return im
