"""Pixel and metric checks for the six-camera Town10HD RT lens experiment."""
import cv2
import numpy as np

from core.batch_plan import atomic_json
from core.rt_lens import RTLens
from core.semantic_palette import TAG_BY_NAME
from core.verification.checks import check
from tools.quality.trajectory import hss_xyz, pose, project


VIEWS = ('front', 'front_left', 'rear_left', 'rear', 'rear_right', 'front_right')
KERNEL = np.ones((3, 3), np.uint8)


def directions(info, step=4):
    """Invert Kannala–Brandt at pixel centres. Unit rays make the multiplier a range, not Z."""
    check(info['camera_model'] == 'kannala_brandt' and info['intrinsics_source'] == 'explicit',
          'Expected calibrated Kannala–Brandt lenses')
    y, x = np.mgrid[0:info['height']:step, 0:info['width']:step]
    u = (x + .5 - info['cx']) / info['fx']
    v = (y + .5 - info['cy']) / info['fy']
    radius = np.hypot(u, v)
    coeffs = [0, 1]
    for k in info['distortion_coeffs']:
        coeffs.extend((0, k))
    mapping = np.polynomial.Polynomial(coeffs)
    derivative = mapping.deriv()
    theta = radius.copy()
    for _ in range(7):
        theta -= (mapping(theta) - radius) / derivative(theta)
    check(np.max(np.abs(mapping(theta) - radius)) < 1e-8 and
          np.rad2deg(theta.max()) < min(info['theta_max_deg'], info['fov'] / 2),
          'Uncalibrated corner rays')
    scale = np.divide(np.sin(theta), radius, out=np.ones_like(theta), where=radius > 0)
    return y, x, np.stack([u * scale, v * scale, np.cos(theta)], axis=-1)


def interior(frame):
    """Reject silhouettes, depth discontinuities and misses without thresholding the residual."""
    d = frame.distance_m
    smooth = cv2.dilate(d, KERNEL) - cv2.erode(d, KERNEL) <= np.maximum(.20, .06 * d)
    for labels in (frame.semantic, frame.instance):
        smooth &= cv2.erode(labels, KERNEL) == cv2.dilate(labels, KERNEL)
    return smooth & frame.valid & ~frame.sky


def alignment(frame):
    """Measure the distance of each class transition to the nearest RGB Canny edge."""
    labels = frame.semantic
    edge = np.zeros_like(labels, dtype=bool)
    edge[:, 1:] |= labels[:, 1:] != labels[:, :-1]
    edge[1:, :] |= labels[1:, :] != labels[:-1, :]
    gray = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2GRAY)
    rgb_edges = cv2.Canny(gray, 35, 90)
    distance = cv2.distanceTransform(255 - rgb_edges, cv2.DIST_L2, 5)[edge]
    check(distance.size and np.any(rgb_edges), f'{frame.frame}: missing label or RGB edges')
    mismatch = int(np.count_nonzero(frame.sky != ~frame.valid))
    return dict(pixels=labels.size, sky=int(frame.sky.sum()), sky_mismatches=mismatch,
                translation_m=frame.max_translation_m, rotation_error=frame.max_rotation_error,
                edges=distance.size, within_3px=int((distance <= 3).sum()), median_px=float(np.median(distance)))


def sample_error(delta):
    error = np.abs(delta)
    return dict(samples=int(error.size), median_m=float(np.median(error)),
                p95_m=float(np.percentile(error, 95)), within_15cm=int(np.count_nonzero(error <= .15)))


def residual(points, target, mask, info, *, source_ids=None, hss_errors=None):
    """Project independent world points into this lens. Include occlusion outliers in the statistics."""
    axes, center = pose(target.pose)
    local = (points - center) @ axes
    uv, visible = project(local, info)
    # A rounded pixel needs its entire 3x3 surface neighborhood inside the image.
    selected = np.flatnonzero(visible & (uv[:, 0] >= 1) & (uv[:, 0] <= info['width'] - 2)
                              & (uv[:, 1] >= 1) & (uv[:, 1] <= info['height'] - 2))
    x, y = np.rint(uv[selected]).astype(int).T
    keep = mask[y, x]
    if source_ids is not None:
        # Compare only the same surfaces, never gate on the range error being measured.
        keep &= target.instance[y, x] == source_ids[selected]
    indices = selected[keep]
    check(indices.size, f'{target.frame}: no interior projection samples')
    ranges = np.linalg.norm(local[indices], axis=1)
    delta = ranges - target.distance_m[y[keep], x[keep]]
    stats = dict(projected=int(selected.size), **sample_error(delta))
    if hss_errors is not None:
        hss_errors.append(delta)
        # Keep only the nearest projected HSS return in each pixel as a visibility proxy.
        # A return hidden from the camera may still be the nearest one from the LiDAR.
        pixels = y[keep] * info['width'] + x[keep]
        nearest = np.full(info['height'] * info['width'], np.inf)
        np.minimum.at(nearest, pixels, ranges)
        stats['frontmost'] = sample_error(delta[ranges == nearest[pixels]])
        # Independent secondary check on locally smooth road surfaces. No residual-based selection.
        tags = target.semantic[y[keep], x[keep]]
        pavement = tags == TAG_BY_NAME['Roads']
        if not pavement.any():
            return stats
        u, v = uv[indices[pavement]].T
        x0, y0 = np.floor(u).astype(int), np.floor(v).astype(int)
        a, b = u - x0, v - y0
        d = target.distance_m
        interpolated = ((1-b) * ((1-a) * d[y0, x0] + a * d[y0, x0+1])
                        + b * ((1-a) * d[y0+1, x0] + a * d[y0+1, x0+1]))
        stats['road'] = sample_error(delta[pavement])
        stats['road_bilinear'] = sample_error(ranges[pavement] - interpolated)
    return stats


def geometry(run, output):
    actor = 'ego_vehicle'
    lenses = {k: RTLens(run, actor, 'fisheye_' + k, 'distance_' + k, 'instance_' + k) for k in VIEWS}
    info = lenses['front'].camera_info
    check(all(lens.camera_info == info for lens in lenses.values()), 'Expected identical surround optics')
    y, x, rays = directions(info)
    rows = []
    errors = []
    hss_errors = []
    for group in run.frame_groups():
        rig = group.actors[actor]
        observations = rig.observations
        frames = {k: lens.read(observations) for k, lens in lenses.items()}
        masks = {k: interior(frame) for k, frame in frames.items()}
        alignment_by_view = {}
        for k, neighbor in zip(VIEWS, VIEWS[1:] + VIEWS[:1], strict=True):
            image = frames[k]
            stats = alignment(image)
            keep = masks[k][y, x]
            axes, center = pose(image.pose)
            local = rays[keep] * image.distance_m[y[keep], x[keep], None]
            stats['neighbor'] = residual(local @ axes.T + center, frames[neighbor], masks[neighbor], info,
                                         source_ids=image.instance[y[keep], x[keep]])
            alignment_by_view[k] = stats
            if stats['sky_mismatches'] > .001 * stats['pixels'] or stats['median_px'] > 3:
                errors.append(f'{group.frame}/{k}: sky or RGB boundary mismatch')
        hss = observations['hss_lidar']
        axes, center = pose(hss.pose)
        points = hss_xyz(hss.path.parent, rig.sensor_index, group.frame)
        metric = residual(points @ axes.T + center, frames['front'], masks['front'], info,
                          hss_errors=hss_errors)
        if metric['samples'] < 100 or metric['median_m'] > .15:
            errors.append(f'{group.frame}: HSS sample count or distance error')
        clock = max(abs(float(obs.pose['timestamp']) - group.timestamp) for obs in observations.values())
        rows.append(dict(frame=group.frame, timestamp=group.timestamp, max_offset_s=clock,
                         cameras=alignment_by_view, hss=metric))
    atomic_json(output, dict(passed=not errors, errors=errors, frames=rows))
    check(not errors, f'{len(errors)} failed checks, first: {errors[:1]}. See {output}')
    cameras = [stats for row in rows for stats in row['cameras'].values()]

    def summarize(items):
        if not items:
            return None
        samples = sum(v['samples'] for v in items)
        return dict(samples=samples, min_samples=min(v['samples'] for v in items),
                    median_of_medians_m=float(np.median([v['median_m'] for v in items])),
                    worst_median_m=max(v['median_m'] for v in items),
                    worst_p95_m=max(v['p95_m'] for v in items),
                    fraction_within_15cm=sum(v['within_15cm'] for v in items) / samples)

    return dict(frames=len(rows), views=len(cameras), pixels=sum(s['pixels'] for s in cameras),
                sky=sum(s['sky'] for s in cameras), sky_mismatches=sum(s['sky_mismatches'] for s in cameras),
                max_pose_delta_m=max(s['translation_m'] for s in cameras),
                max_rotation_error=max(s['rotation_error'] for s in cameras),
                max_offset_s=max(row['max_offset_s'] for row in rows),
                edge_samples=sum(s['edges'] for s in cameras),
                worst_edge_median_px=max(s['median_px'] for s in cameras),
                within_3px=sum(s['within_3px'] for s in cameras) / sum(s['edges'] for s in cameras),
                neighbor=summarize([s['neighbor'] for s in cameras]), hss=summarize([r['hss'] for r in rows]),
                hss_pooled=sample_error(np.concatenate(hss_errors)),
                hss_frontmost=summarize([r['hss']['frontmost'] for r in rows]),
                hss_road=summarize([r['hss']['road'] for r in rows if 'road' in r['hss']]),
                hss_road_bilinear=summarize([r['hss']['road_bilinear'] for r in rows if 'road' in r['hss']]))
