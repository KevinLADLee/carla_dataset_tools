"""Draw a single presentation frame. Colors are RGB, distances are metres."""

import math
import re
from functools import lru_cache, partial

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from PIL.Image import Resampling

W, H = 1440, 810
BG, PANEL, WHITE = (13, 19, 25), (17, 28, 35), (237, 242, 238)
MUTED, LINE, ORANGE, MINT = (
    (157, 177, 183),
    (49, 67, 73),
    (255, 125, 68),
    (109, 233, 205),
)
# Insertion order also defines the default preview priority.
NAMES = {
    "rt_lens": "Ray-traced RGB",
    "rgb": "RGB camera",
    "hss_lidar": "Hybrid solid-state LiDAR",
    "ray_cast": "Spinning LiDAR",
    "ray_cast_semantic": "Semantic LiDAR",
    "rt_lens_distance": "Ray distance (log, 0–100 m)",
    "rt_lens_instance": "Ray-traced instance IDs",
    "semantic_segmentation": "Semantic classes",
    "instance_segmentation": "Instance IDs",
    "depth": "Depth",
    "radar": "Radar returns",
    "optical_flow": "Optical flow",
    "dvs": "Event camera",
    "imu": "Inertial measurement",
    "gnss": "Satellite navigation",
    "v2x": "Cooperative awareness",
    "v2x_custom": "V2X messages",
}
RAMP = np.array(
    [(255, 142, 66), (255, 211, 116), (102, 231, 200), (74, 185, 212), (122, 154, 234)]
)
RANGE_COLORS = np.column_stack(
    [np.interp(np.arange(256), np.linspace(0, 255, len(RAMP)), ch) for ch in RAMP.T]
).astype(np.uint8)


@lru_cache(maxsize=48)
def font(size, style):
    families = {
        "body": ["Ubuntu-R.ttf", "DejaVuSans.ttf"],
        "bold": ["Ubuntu-B.ttf", "DejaVuSans-Bold.ttf"],
        "display": ["Ubuntu-BI.ttf", "DejaVuSans-BoldOblique.ttf"],
        "mono": ["UbuntuMono-R.ttf", "DejaVuSansMono.ttf"],
    }
    for face in families[style]:
        try:
            return ImageFont.truetype(face, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def text(draw, x, y, value, size=16, color=WHITE, style="body", anchor="lt"):
    draw.text((x, y), str(value), font=font(size, style), fill=color, anchor=anchor)


def canvas(size=(W, H), color=BG):
    image = Image.new("RGB", size, color)
    draw = ImageDraw.Draw(image)
    return image, draw, partial(text, draw)


def camera_label(name):
    return name.removeprefix("fisheye_").replace("_", " ").upper()


def event_header(elapsed, identity, color, lens, *, instance=False):
    im, draw, label = canvas()
    label(1410, 15, identity, 19 if instance else 20, color, "mono", "rt")
    label(1410, 45 if instance else 44, clock(elapsed), 33, WHITE, "mono", "rt")
    draw.line((28, 96, 1410, 96), fill=LINE)
    if instance:
        detail, cloud = "INSTANCE DETAIL", "HSS  /  POINT CLOUD"
    else:
        detail, cloud = "TARGET DETAIL", "HSS   /   EGO COORDINATES"
    for x, title in zip((28, 532, 836), (lens + "  /  FISHEYE", detail, cloud)):
        label(x, 109, title, 16 if instance else 17, WHITE, "bold")
    return im, draw, label


def event_footer(draw, frame, message, *, instance=False):
    y, separator = (779, "  /  ") if instance else (778, "   /   ")
    text(draw, 28, y, f"WORLD FRAME {frame}", 15, WHITE, "mono")
    text(draw, 720, y, message, 15, MUTED, "mono", "mt")
    caption = "20 Hz" + separator + "SIMULATION TIME"
    text(draw, 1410, y, caption, 15, WHITE, "mono", "rt")


def timeline(draw, shades, cursor, *, instance=False):
    """Preserve subpixel widths for instance evidence and integer ticks for crossings."""
    bottom = 756 if instance else 755
    width = 1380 / len(shades)

    def x(k):
        return 28 + (k * width if instance else round(1380 * k / len(shades)))

    for k, shade in shades.items():
        right = x(k) + width if instance else x(k + 1)
        draw.rectangle((x(k), 750, right, bottom), fill=shade)
    draw.line((x(cursor), 745, x(cursor), bottom + 6), fill=WHITE, width=3)


def detail_bounds(size, center, span, factor, minimum):
    """Clamp the detail crop to the original source without changing the output aspect ratio."""
    h = min(size[1], max(minimum, span[1] * factor, span[0] * factor * 366 / 288))
    half = np.array([h * 288 / 366, h]) / 2
    center = np.clip(center, half, size - half)
    return tuple(map(round, (*(center - half), *(center + half))))


def show_target(im, draw, source, hull, color, *, parked=False):
    # Magnify original RGB. Only the wide shot carries the projected world box.
    pos, size, detail = (
        ((32, 156), (512, 384), (255, 384))
        if parked
        else ((28, 137), (488, 366), (288, 366))
    )
    im.paste(source.resize(size, Resampling.LANCZOS), pos)
    if not hull:
        return
    lo, hi = np.min(hull, axis=0), np.max(hull, axis=0)
    a, b = np.array([lo, hi]) * np.divide(size, source.size) + pos
    draw.rectangle((*(a - 2), *(b + 2)), outline=color, width=2)
    center = (lo + hi) / 2
    if parked:
        h = max(78.0, (hi[1] - lo[1]) * 2.5)
        half = np.array([h * 255 / 384, h]) / 2
        box = tuple(map(round, (*(center - half), *(center + half))))
    else:
        box = detail_bounds(source.size, center, np.maximum(hi - lo, 1), 2.1, 49.0)
    im.paste(
        source.crop(box).resize(detail, Resampling.BICUBIC),
        (560, 156) if parked else (532, 137),
    )


def cloud_plane(points, *, parked=False):
    """HSS x forward, y left. The parked crossing and moving rig use different extents."""
    w, h, ox, oy, scale = (
        (571, 384, 285, 361, 15) if parked else (574, 366, 287, 310, 8.2)
    )
    im = np.full((h, w, 3), PANEL, np.uint8)

    def pixels(xy):
        x = ox - xy[:, 1] * scale
        y = oy - xy[:, 0] * scale
        return np.rint(np.column_stack((x, y))).astype(np.int32)

    # Five-metre grid clipped at the panel edges.
    cols, rows = (
        (range(-15, 20, 5), range(0, 25, 5)) if parked else (range(-35, 45, 5),) * 2
    )
    im[:, [x for n in cols if 0 <= (x := round(ox - n * scale)) < w]] = LINE
    im[[y for n in rows if 0 <= (y := round(oy - n * scale)) < h], :] = LINE
    xy = pixels(points)
    valid = np.all((xy >= 0) & (xy < [w, h]), axis=1)
    pixels_yx = xy[valid, 1], xy[valid, 0]
    if parked:
        im[pixels_yx] = MUTED
    else:
        ranges = np.linalg.norm(points[valid, :2], axis=1)
        levels = np.clip((ranges * 5).astype(int), 0, 255)
        im[pixels_yx] = RANGE_COLORS[levels] * 0.64
    return im, xy, pixels


def matches_clock(run, rows):
    return len(rows) == len(run.frames) and not any(
        row["frame"] != int(frame["frame"]) or abs(row["timestamp"] - time) > 1e-6
        for row, frame, time in zip(rows, run.frames, run.times)
    )


def camera_order(ipm):
    # Round before sorting so headings near 360° join the forward-facing bank.
    return sorted(range(len(ipm.headings)), key=lambda j: round(ipm.headings[j]) % 360)


def fisheye_strip(
    im, draw, images, cameras, order, primary, color, *, border=1, boxes=None
):
    """Show projected boxes in the parked view, or highlight the selected moving camera."""
    if boxes is None:
        left, top, pitch, size = 28, 551, 233, (218, 164)
        label_y, label_size = 722, 14
    else:
        left, top, pitch, size = 33, 583, 231, (216, 162)
        label_y, label_size = 560, 15
    for slot, index in enumerate(order):
        x = left + pitch * slot
        name = cameras[index]
        image = Image.fromarray(images[index])
        im.paste(image.resize(size, Resampling.LANCZOS), (x, top))
        text(draw, x, label_y, camera_label(name), label_size, MUTED, "mono")
        if boxes is None:
            selected = index == primary
            area = (x, top, x + size[0] - 1, top + size[1] - 1)
            outline = color if selected else LINE
            draw.rectangle(area, outline=outline, width=2 if selected else border)
        elif name in boxes:
            xy = np.array(boxes[name]) * np.divide(size, image.size) + [x, top]
            draw.rectangle((*xy.min(axis=0), *xy.max(axis=0)), outline=color)


def clock(seconds):
    ms = round(seconds * 1000)
    return f"{ms // 60000:02d}:{ms // 1000 % 60:02d}.{ms % 1000:03d}"


def _hsv_rgb(hue, saturation, value):
    hsv = np.empty((*hue.shape, 3), np.uint8)
    hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2] = hue, saturation, value
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def flow_rgb(flow):
    mag, angle = cv2.cartToPolar(flow[:, :, 0], flow[:, :, 1], angleInDegrees=True)
    return _hsv_rgb(angle / 2, 210, 255 * np.clip(mag * 10, 0, 1))


def distance_rgb(metres):
    """Use the same fixed log scale for each frame and view."""
    levels = np.uint8(255 * np.clip(np.log1p(metres) / np.log(101), 0, 1))
    colors = cv2.applyColorMap(levels, cv2.COLORMAP_MAGMA)
    return cv2.cvtColor(colors, cv2.COLOR_BGR2RGB)


def instance_rgb(tags, ids):
    hue = (ids.astype(np.uint32) * 61 + tags.astype(np.uint32) * 19) % 180
    return _hsv_rgb(hue, 170, 215)


def cloud_view(xyz, size, progress, radar=False):
    """Oblique orbit in the sensor's right-handed coordinates; color encodes slant range."""
    w, h = size
    gradient = np.linspace((11, 23, 32), (18, 33, 38), h).astype(np.uint8)
    bg = np.repeat(gradient[:, None], w, axis=1)
    target, angle = np.array([16, 0, 0]), math.radians(-28 + 36 * progress)
    eye = target + np.array([-28 * math.cos(angle), 28 * math.sin(angle), 14])
    forward = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    basis = np.array([right, np.cross(right, forward), forward], dtype=np.float32)

    def project(points):
        cam = (points - eye.astype(np.float32)) @ basis.T
        projected = cam[:, :2] * [w * 0.87, -w * 0.87]
        screen = projected / np.maximum(cam[:, 2:], 0.1)
        screen += [w * 0.49, h * 0.53]
        return np.clip(screen, -20000, 20000).astype(np.int32), cam[:, 2]

    # Clip grid lines against the near plane before rasterization.
    def grid_line(a, b):
        ends = np.array([a, b], np.float32)
        _, depth = project(ends)
        if depth.max() <= 1:
            return
        if depth.min() < 1:
            i = int(depth.argmin())
            t = (1 - depth[i]) / (depth[1 - i] - depth[i])
            ends[i] += (ends[1 - i] - ends[i]) * t
        cv2.line(bg, *project(ends)[0], (33, 53, 60), 1, cv2.LINE_AA)

    for k in range(-60, 101, 10):
        grid_line((k, -60, -2), (k, 60, -2))
    for k in range(-60, 61, 10):
        grid_line((-60, k, -2), (100, k, -2))

    pts = xyz[np.isfinite(xyz).all(axis=1)]
    xy, depth = project(pts)
    order = np.flatnonzero((depth > 1) & np.all((xy >= 0) & (xy < [w, h]), axis=1))
    order = order[np.argsort(-depth[order])]
    pixels, layer = xy[order], np.zeros_like(bg)
    ranges = np.linalg.norm(pts[order], axis=1)
    levels = np.uint8(np.clip(ranges / 60, 0, 1) * 255)
    layer[pixels[:, 1], pixels[:, 0]] = RANGE_COLORS[levels]
    dots = cv2.dilate(layer, np.ones((4, 4) if radar else (2, 2), np.uint8))
    halo = cv2.GaussianBlur(dots, (7, 7), 1.8)
    bg = cv2.addWeighted(np.maximum(bg, dots), 1.0, halo, 0.22, 0)
    return Image.fromarray(bg)


def series_xy(series, scale, x, y, w, h):
    values = np.asarray(series)
    sample = np.linspace(0, len(values) - 1, min(len(values), w), dtype=int)
    if not np.isfinite(vals := values[sample]).all():
        return []
    return [
        (x + int(j * w / max(len(sample) - 1, 1)), y + h - int(v * h / scale))
        for j, v in enumerate(vals)
    ]


def route_view(run, i, size):
    w, h = size
    image, draw, label = canvas(size, PANEL)
    if run.track_bounds is None:
        label(24, 32, "No recorded position", 20, MUTED)
        return image
    low, high = run.track_bounds
    dx, dy = np.maximum(high - low, 4)
    scale = min((w - 90) / dx, (h - 100) / dy)

    def pixels(points):
        return (points - (low + high) / 2) * [scale, -scale] + [w / 2, h / 2]

    for offset in range(0, w, 40):
        draw.line((offset, 0, offset, h), fill=LINE)
    for offset in range(0, h, 40):
        draw.line((0, offset, w, offset), fill=LINE)
    # Preserve the full route bounds but cap the number of display vertices.
    for stop, color in ((len(run.track), MUTED), (i + 1, MINT)):
        xy = pixels(run.track[np.linspace(0, stop - 1, min(stop, 2000), dtype=int)])
        points = [tuple(p) for p in xy[np.isfinite(xy).all(axis=1)]]
        if len(points) > 1:
            draw.line(points, fill=color, width=3)
    if np.isfinite(run.track[i]).all():
        x, y = pixels(run.track[i])
        draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=ORANGE)
    label(16, h - 29, "WORLD XY   /   METRES", 15, MUTED, "mono")
    return image


def data_view(kind, value, size):
    image, draw, label = canvas(size, PANEL)
    if kind == "gnss":
        fields = [
            ("LATITUDE", f"{float(value['latitude']):.6f}°"),
            ("LONGITUDE", f"{float(value['longitude']):.6f}°"),
            ("ALTITUDE", f"{float(value['altitude']):.2f} m"),
        ]
    elif kind == "imu":
        fields = []
        for prefix, title in (
            ("acc", "Acceleration  (M/S²)"),
            ("gyro", "Angular Rate  (Rad/S)"),
        ):
            axes = [float(value[f"{prefix}_{a}"]) for a in "xyz"]
            fields.append(
                (title + "   X / Y / Z", "   ".join(f"{v:+.2f}" for v in axes))
            )
    else:
        messages = value["messages"]
        stations = sorted({m["header"]["Station ID"] for m in messages})
        fields = [
            ("MESSAGES RECEIVED", str(len(messages))),
            ("SENDER STATION", ", ".join(map(str, stations)) or "—"),
            ("OBSERVATION", value.get("observation", "recorded").replace("_", " ")),
        ]
    for j, (key, val) in enumerate(fields):
        y = 38 + j * 115
        label(26, y, key, 16, MUTED, "mono")
        label(26, y + 30, val, 31, MINT, "mono")
    return image


def panel(canvas, draw, run, stream, value, box, i, progress):
    x, y, w, h = box
    title = NAMES[stream.kind] if stream is not None else "Vehicle trajectory"
    if stream is None:
        tag, image = "WORLD XY", route_view(run, i, (w, h))
    elif isinstance(value, dict):
        tag, image = stream.name, data_view(stream.kind, value, (w, h))
    elif value.ndim == 2:
        tag = f"{len(value):,} RETURNS"
        image = cloud_view(value, (w, h), progress, stream.kind == "radar")
        overlay = ImageDraw.Draw(image)
        overlay.rectangle((12, h - 36, 252, h - 9), fill=BG)
        for x_pos, value, color in (
            (20, "RANGE", MUTED),
            (72, "0", WHITE),
            (190, "60+ m", WHITE),
        ):
            text(overlay, x_pos, h - 30, value, 13, color, "mono")
        image.paste(Image.fromarray(RANGE_COLORS[None]).resize((95, 4)), (88, h - 24))
    else:
        if (
            stream.kind == "rt_lens"
            and stream.metadata["camera_info"]["camera_model"] == "kannala_brandt"
        ):
            title = "Fisheye RGB"
        sh, sw = value.shape[:2]
        tag, image = f"{sw} × {sh}", Image.new("RGB", (w, h), PANEL)
        factor = min(w / sw, h / sh)
        fit = (max(1, round(sw * factor)), max(1, round(sh * factor)))
        interpolation = cv2.INTER_AREA if factor < 1 else cv2.INTER_LINEAR
        if stream.kind == "rt_lens_instance":
            interpolation = cv2.INTER_NEAREST
        resized = cv2.resize(value, fit, interpolation=interpolation)
        image.paste(Image.fromarray(resized), ((w - fit[0]) // 2, (h - fit[1]) // 2))
    text(draw, x, y - 30, title, 21, WHITE, "bold")
    text(draw, x + w, y - 25, tag, 15, MUTED, "mono", "rt")
    canvas.paste(image, (x, y))
    draw.rectangle((x, y, x + w - 1, y + h - 1), outline=LINE)


def compose(run, i, values, state, progress, playback):
    im, d, show = canvas()
    for x in (37, 47, 57):
        d.polygon([(x, 40), (x + 7, 27), (x + 13, 27), (x + 6, 40)], fill=ORANGE)
    show(86, 27, "CARLA   /   SENSOR REPLAY", 18, WHITE, "mono")
    town = run.meta.get("map", "").rsplit("/", 1)[-1]
    title = (
        re.sub(r"^Town(\d+)$", r"Town \1", town.removesuffix("_Opt")) or "Sensor replay"
    )
    show(34, 54, title, 53, WHITE, "display")
    x = 59 + int(d.textlength(title, font=font(53, "display")))
    d.line((x, 63, x, 101), fill=LINE)
    weather = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", run.meta.get("weather") or "").upper()
    show(x + 18, 63, weather or town, 17, WHITE, "mono")
    show(x + 18, 86, run.actor, 16, MUTED, "mono")
    elapsed = run.times[i] - run.times[0]
    show(W - 36, 27, "ELAPSED SIM TIME", 15, MUTED, "mono", "rt")
    show(W - 34, 57, clock(elapsed), 42, WHITE, "mono", "rt")
    d.line((36, 118, W - 36, 118), fill=LINE)
    slots = list(zip(run.streams, values))
    if len(slots) < 2 and run.status:
        slots.append((None, None))
    boxes = (
        [(36, 168, 648, 486), (704, 168, 700, 486)]
        if len(slots) == 2
        else [(36, 168, 1368, 486)]
    )
    for (stream, value), box in zip(slots, boxes):
        panel(im, d, run, stream, value, box, i, progress)

    # The highlighted curve is the measured speed up to the current sensor frame.
    show(36, 676, "SPEED" if state else "ACTOR TYPE", 15, MUTED, "mono")
    if state:
        label = f"{float(state['speed']):.1f}"
        show(34, 701, label, 42, WHITE, "display")
        unit_x = 46 + int(d.textlength(label, font=font(42, "display")))
        show(unit_x, 721, "km/h", 16, MUTED, "mono")
        pts = series_xy(run.speeds, run.speed_scale, 207, 700, 201, 34)
        if len(pts) > 1:
            d.line(pts, fill=LINE, width=2)
            n = round(i / max(len(run.frames) - 1, 1) * (len(pts) - 1))
            if n > 0:
                d.line(pts[: n + 1], fill=MINT, width=2)
            px, py = pts[n]
            d.ellipse((px - 3, py - 3, px + 3, py + 3), fill=MINT)
        for y, field, color in ((683, "throttle", MINT), (717, "brake", ORANGE)):
            val = min(1.0, max(0.0, float(state[field])))
            show(478, y, field.upper(), 16, MUTED, "mono")
            d.rectangle((574, y + 4, 771, y + 10), fill=LINE)
            if val:
                d.rectangle((574, y + 4, 574 + int(val * 197), y + 10), fill=color)
            show(835, y - 1, f"{val:.0%}", 16, WHITE, "mono", "rt")
    else:
        show(36, 710, run.meta["actors"][run.actor]["type"], 24, WHITE, "mono")
        show(478, 681, "SENSOR STREAM", 15, MUTED, "mono")
        show(478, 714, run.streams[0].name, 20, MINT, "mono")
    for x in (448, 886):
        d.line((x, 679, x, 742), fill=LINE)
    show(916, 677, "WORLD FRAME", 15, MUTED, "mono")
    show(914, 706, f"{int(run.frames[i]['frame']):,}", 30, WHITE, "mono")
    status = run.meta.get("status", "complete")
    heading = "PLAYBACK" if status == "complete" else status.upper()
    show(W - 36, 678, heading, 15, MUTED, "mono", "rt")
    show(W - 36, 708, f"{playback:.2f}×", 25, ORANGE, "mono", "rt")
    d.line((36, 770, W - 36, 770), fill=LINE, width=2)
    for j in range(21):
        xx = 36 + round((W - 72) * j / 20)
        d.line((xx, 770, xx, 775 if j % 5 else 780), fill=LINE)
    duration = run.times[-1] - run.times[0]
    fraction = elapsed / duration if len(run.times) > 1 else 0
    xx = 36 + round((W - 72) * fraction)
    d.line((36, 770, xx, 770), fill=ORANGE, width=2)
    d.polygon([(xx - 4, 764), (xx + 4, 764), (xx, 770)], fill=ORANGE)
    show(36, 786, "T+ 00:00.000", 13, MUTED, "mono")
    show(W - 36, 786, "T+ " + clock(duration), 13, MUTED, "mono", "rt")
    return im


def surround(run, i, images, birdseye, state, progress, playback):
    """Display the untouched aspect ratio of every fisheye beside its metric mosaic."""
    im, d, show = canvas()
    ipm, town = run.ipm, run.meta["map"].rsplit("/", 1)[-1].removesuffix("_Opt")
    caption = f"CARLA  /  {town.upper()}   •   {len(images)} SYNCHRONIZED CAMERAS"
    show(35, 23, caption, 17, MINT, "mono")
    show(32, 47, "Surround view", 48, WHITE, "display")
    show(W - 34, 26, "SIMULATION TIME", 15, MUTED, "mono", "rt")
    show(W - 34, 49, clock(run.times[i] - run.times[0]), 38, WHITE, "mono", "rt")
    d.line((34, 103, W - 34, 103), fill=LINE)

    x, y, size = 421, 149, 598
    tile = birdseye.copy()
    tile[ipm.coverage == 0], tile[ipm.body] = PANEL, (33, 51, 58)
    im.paste(Image.fromarray(tile).resize((size, size), Resampling.BILINEAR), (x, y))
    d.rectangle((x, y, x + size - 1, y + size - 1), outline=LINE)
    show(x, 119, "Ground plane", 21, WHITE, "bold")
    show(x + size, 124, "20 × 20 m   /   IPM", 15, MUTED, "mono", "rt")
    midx, midy = x + size // 2, y + size // 2
    arrow = [(0, -17), (-6, -3), (0, -6), (6, -3)]
    d.polygon([(midx + a, midy + b) for a, b in arrow], fill=MINT)
    show(midx, midy + 6, "EGO", 14, WHITE, "mono", "mt")
    metre = size / (ipm.size * ipm.metres_per_pixel)
    for step in (-5, 0, 5):
        pos = round(size / 2 - step * metre)
        d.line((x, y + pos, x + 7, y + pos), fill=MINT, width=2)
        d.line((x + pos, y, x + pos, y + 7), fill=MINT, width=2)
    d.rectangle((x + 12, y + size - 36, x + 105, y + size - 12), fill=BG)
    sx, sy = x + 22, y + size - 21
    d.line((sx, sy, sx + round(metre), sy), fill=WHITE, width=2)
    show(sx + round(metre) + 9, sy, "1 m", 14, WHITE, "mono", "lm")

    # Both camera banks read from front to rear.
    ordered = camera_order(ipm)
    half = len(ordered) // 2
    for side, indices in enumerate((ordered[:half], ordered[half:][::-1])):
        left = 34 if side == 0 else W - 34 - 240
        for row, j in enumerate(indices):
            top = 146 + round(row * 420 / max(1, len(indices) - 1))
            image = Image.fromarray(images[j])
            image.thumbnail((240, 180), Resampling.LANCZOS)
            ix, iy = left + (240 - image.width) // 2, top + (180 - image.height) // 2
            im.paste(image, (ix, iy))
            d.rectangle(
                (ix, iy, ix + image.width - 1, iy + image.height - 1), outline=LINE
            )
            show(left, top - 20, camera_label(run.streams[j].name), 15, WHITE, "mono")
            dialx, dialy, radius = left + (295 if side == 0 else -55), top + 79, 21
            box = (dialx - radius, dialy - radius, dialx + radius, dialy + radius)
            d.ellipse(box, outline=LINE, width=2)
            heading = round(ipm.headings[j]) % 360
            angle = math.radians(heading)
            aim = (dialx - radius * math.sin(angle), dialy - radius * math.cos(angle))
            d.line(((dialx, dialy), aim), fill=MINT, width=3)
            d.ellipse((dialx - 2, dialy - 2, dialx + 2, dialy + 2), fill=WHITE)
            bearing = (heading + 180) % 360 - 180
            show(dialx, dialy + 33, f"{bearing:+d}°", 16, MUTED, "mono", "mt")

    d.line((34, 764, W - 34, 764), fill=LINE, width=2)
    d.line((34, 764, 34 + round((W - 68) * progress), 764), fill=ORANGE, width=3)
    show(34, 778, f"FRAME {int(run.frames[i]['frame']):08d}", 16, WHITE, "mono")
    if state:
        show(W // 2, 778, f"{float(state['speed']):.1f} km/h", 16, WHITE, "mono", "mt")
    rate = f"{run.meta['frame_rate']:g} Hz SIM   /   {playback:.2f}× REPLAY"
    show(W - 34, 778, rate, 16, MUTED, "mono", "rt")
    return im
