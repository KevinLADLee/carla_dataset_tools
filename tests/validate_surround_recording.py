"""Offline ground-plane and seam checks for the synchronized surround_demo rig."""
import argparse
import json
from itertools import pairwise
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests.sensor_acceptance_cameras import depth_metres
from tools._surround_ipm import optical_pose
from tools.preview_recording import Recording, Stream, at_frame, inside


def reference_map(ground, stream):
    rotation, position = optical_pose(stream.metadata)
    info = stream.metadata['camera_info']
    x, y, z = np.moveaxis((ground-position) @ rotation, -1, 0)
    if np.any(z <= 0):
        raise ValueError(f'{stream.name} must face the ground')
    u = info['cx'] - .5 + info['fx'] * x/z
    v = info['cy'] - .5 + info['fy'] * y/z
    return u.astype('f'), v.astype('f'), z


def correlation_peak(source, target, x, y):
    # Search +/-88 cm around a feature, substantially wider than the 15 cm gate.
    radius, search = 6, 22
    pad = radius + search
    if x < pad or y < pad or x+pad >= source.shape[1] or y+pad >= source.shape[0]:
        return None
    patch = source[y-radius:y+radius+1, x-radius:x+radius+1]
    area = target[y-pad:y+pad+1, x-pad:x+pad+1]
    corr = cv2.matchTemplate(area, patch, cv2.TM_CCOEFF_NORMED)
    _, score, _, peak = cv2.minMaxLoc(corr)
    cv2.circle(corr, peak, 3, -1, -1)
    if score < .70 or score - corr.max() < .035:
        return None
    return (x+peak[0]-search, y+peak[1]-search)


def ground_errors(source, target, mask, metres_per_pixel):
    a, b = (cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in (source, target))
    points = cv2.goodFeaturesToTrack(a, 400, .005, 8, mask=mask.astype('uint8'), blockSize=5)
    errors = []
    if points is None:
        return errors
    for x, y in np.rint(points.reshape(-1, 2)).astype(int):
        found = correlation_peak(a, b, x, y)
        if found is None or not mask[found[1], found[0]]:
            continue
        back = correlation_peak(b, a, *found)
        if back is not None and np.hypot(back[0]-x, back[1]-y) <= 1.5:
            errors.append(float(np.hypot(found[0]-x, found[1]-y) * metres_per_pixel))
    return errors


def summarize(errors):
    return {'matches': len(errors), 'median_m': float(np.median(errors)) if errors else None}


def validate(run):
    ipm = run.ipm
    if ipm is None or len(run.streams) != 6:
        raise ValueError('Expected the six-camera surround_demo rig')
    if len(run.frames) < 3:
        raise ValueError('Need at least three recorded frames')
    rig = run.root / run.actor
    rgb = Stream(rig, 'ipm_reference', 'rgb')
    depth = Stream(rig, 'ipm_reference_depth', 'depth')
    u, v, _ = reference_map(ipm.ground, rgb)
    du, dv, plane_depth = reference_map(ipm.ground, depth)
    radius = np.hypot(ipm.ground[:, :, 0], ipm.ground[:, :, 1])
    ring = (radius >= 3) & (radius <= 8)
    order = np.argsort(ipm.headings)
    pairs = list(pairwise([*order, order[0]]))
    seam_errors = {pair: [] for pair in pairs}
    outer_masks = []
    edge_errors = [[] for _ in run.streams]
    for stream, weight in zip(run.streams, ipm.weights):
        rotation, origin = optical_pose(stream.metadata)
        rays = (ipm.ground-origin) @ rotation
        angles = np.arctan2(np.hypot(rays[:, :, 0], rays[:, :, 1]), rays[:, :, 2])
        outer_masks.append((angles >= np.deg2rad(60)) & (weight > 0))
    first_images = None
    changed = set()
    thirds = set()
    samples = []
    for i in np.linspace(0, len(run.frames)-1, min(19, len(run.frames)), dtype=int):
        frame = int(run.frames[i]['frame'])
        row = at_frame(run.indices, frame, run.times[i], rgb.name)
        images, _ = run.read(i)
        if first_images is None:
            first_images = images
        changed.update(s.name for s, a, b in zip(run.streams, images, first_images)
                       if np.mean(cv2.absdiff(a, b)) > 2)
        reference = cv2.remap(rgb.read(row), u, v, cv2.INTER_LINEAR)
        depth_path = inside(depth.folder, row[depth.name + '_file'])
        if depth_path.stem != f'{frame:010}':
            raise ValueError(f'Misaligned depth reference at frame {frame}')
        packed = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
        if packed is None:
            raise ValueError(f'Cannot read {depth_path}')
        measured = cv2.remap(depth_metres(packed), du, dv, cv2.INTER_NEAREST)
        # Select by independent axial depth before matching. Curbs, cars and
        # banking can put surfaces at the wrong height for a planar IPM.
        flat = ring & (np.abs(measured - plane_depth) < .05)
        errors = ground_errors(reference, ipm.stitch(images), flat, ipm.metres_per_pixel)
        stats = summarize(errors)
        samples.append({'frame': frame, **stats})
        if len(errors) >= 12 and stats['median_m'] <= .15:
            thirds.add(min(2, 3*int(i)//len(run.frames)))
        warps = [cv2.remap(im, *maps, cv2.INTER_LINEAR) for im, maps in zip(images, ipm.maps)]
        for warped, mask, observations in zip(warps, outer_masks, edge_errors):
            observations.extend(ground_errors(reference, warped, flat & mask, ipm.metres_per_pixel))
        for a, b in pairs:
            overlap = flat & (ipm.weights[a] > .001) & (ipm.weights[b] > .001)
            seam_errors[a, b].extend(ground_errors(warps[a], warps[b], overlap, ipm.metres_per_pixel))
    seams = {f'{run.streams[a].name}/{run.streams[b].name}': summarize(values)
             for (a, b), values in seam_errors.items()}
    edges = {stream.name: summarize(errors) for stream, errors in zip(run.streams, edge_errors)}
    azimuths = np.sort(ipm.headings)
    gaps = np.diff(np.r_[azimuths, azimuths[0]+360])
    checks = {
        'all_image_corners_within_lens_field': all(ipm.corners_in_fov),
        'coverage': ipm.stats['one_or_more_fraction'] >= .98 and ipm.stats['two_or_more_fraction'] >= .70,
        'sixty_degree_spacing': bool(np.allclose(gaps, 60, atol=.25)),
        'all_views_change': len(changed) == 6,
        'nadir_check_each_time_third': len(thirds) == 3,
        'all_measurable_nadir_frames_within_tolerance': all(s['median_m'] <= .15 for s in samples if s['matches'] >= 12),
        'all_six_seams': all(s['matches'] >= 3 and s['median_m'] <= .15 for s in seams.values()),
        'outer_rays_vs_nadir': all(s['matches'] >= 3 and s['median_m'] <= .15 for s in edges.values()),
    }
    return {'recording': run.root.name, 'ring': ipm.stats, 'checks': checks, 'samples': samples,
            'seams': seams, 'off_axis_at_least_60_deg': edges}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording', type=Path)
    args = parser.parse_args()
    report = validate(Recording(args.recording))
    print(json.dumps(report, indent=2))
    return 0 if all(report['checks'].values()) else 1


if __name__ == '__main__':
    sys.exit(main())
