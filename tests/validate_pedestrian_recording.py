"""Verify a recorded Town10HD crossing, including matched object, camera and HSS evidence."""
import argparse
import csv
from itertools import product
import json
import math
from pathlib import Path
import pickle
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from transforms3d.euler import euler2mat

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.config_manager import ConfigManager
from tests.validate_sensor_recording import aligned_rows, validate_recording
from tests.sensor_acceptance_cameras import instance_ids
from tools.preview_recording import Recording, Stream, inside


class WorldLabels(pickle.Unpickler):
    def find_class(self, module, name):
        if ((module == 'core.types' and name == 'ObjectLabel') or
                (module == 'core.geometry' and name in {'Transform','Rotation','Location','BoundingBox','Vector3d'})):
            return super().find_class(module, name)
        raise ValueError(f'Unexpected type in world labels: {module}.{name}')


def pose(row):
    r = euler2mat(*np.deg2rad([float(row[k]) for k in ('roll', 'pitch', 'yaw')]))
    return r, np.array([float(row[k]) for k in 'xyz'])


def project(rays, info):
    k = np.array([[info['fx'], 0, info['cx']-.5], [0, info['fy'], info['cy']-.5], [0, 0, 1.]])
    # projectPoints reflects rays in the rear hemisphere, so reject them explicitly.
    angles = np.arctan2(np.hypot(rays[:, 0], rays[:, 1]), rays[:, 2])
    limit = min(85., info['fov']/2, info['theta_max_deg'] or 85.)
    uv, _ = cv2.fisheye.projectPoints(np.ascontiguousarray(rays.reshape(-1, 1, 3)), np.zeros(3), np.zeros(3),
                                      k, np.asarray(info['distortion_coeffs']))
    uv = uv.reshape(-1, 2)
    valid = ((angles < np.deg2rad(limit)) & (uv[:, 0] >= 0) & (uv[:, 0] < info['width'])
             & (uv[:, 1] >= 0) & (uv[:, 1] < info['height']))
    return uv, valid


def check(condition, message):
    if not condition:
        raise ValueError(message)


def analyze(root, name):
    run = Recording(root)
    config = ConfigManager().load_config(run.root/'capture.yaml')
    decoded = validate_recording(run.root, config)
    check(run.meta['map'].rsplit('/',1)[-1] == 'Town10HD_Opt' and run.ipm is not None and len(run.streams) == 6,
          'Expected the Town10HD six-fisheye rig')
    meta = run.meta['pedestrians']
    configured = {c['name']: c['blueprint'] for c in config['pedestrians']['crossings']}
    check(meta['requested'] == len(configured) and
          {key: value['blueprint'] for key, value in meta['actors'].items()} == configured,
          'Configured pedestrians differ from spawned actors')
    plan = next((c for c in config['pedestrians']['crossings'] if c['name'] == name), None)
    check(plan is not None and name in meta['actors'], f'Missing configured crossing {name}')
    actor = meta['actors'][name]['actor_id']
    frames = [int(row['frame']) for row in run.frames]
    times = run.times
    check(any(a.get('name') == run.actor and a.get('parked') for a in config['actors']),
          'The temporal RGB reference requires a parked observer')
    rig_drift = float(np.max(np.linalg.norm(run.track-run.track[0], axis=1)))
    check(rig_drift < .25, 'Parked observer moved by more than 25 cm')
    with inside(run.root, meta['trajectory_file']).open(newline='') as f:
        track = [row for row in csv.DictReader(f) if row['name'] == name]
    check([int(row['frame']) for row in track] == frames, 'Missing, duplicate or out-of-order pedestrian frame')
    rig = run.root/run.actor
    ref = Stream(rig, 'crossing_instance', 'instance_segmentation')
    lidar = Stream(rig, 'hss_lidar', 'hss_lidar')
    cameras = {s.name: s for s in run.streams}
    front = cameras['fisheye_front']
    sensors = [*run.streams, ref, lidar]
    poses = {s.name: aligned_rows(s.folder/'poses.csv', frames, times) for s in sensors}
    idx = list(run.root.glob('*/objects_index.csv'))
    check(len(idx) == 1, 'Expected one world object index')
    objects = aligned_rows(idx[0], frames, times)
    xy = np.array([[float(r[k]) for k in 'xy'] for r in track])
    start, goal = (np.array([plan[key][k] for k in 'xy']) for key in ('start','goal'))
    # This controlled rig is parked. A temporal RGB median measures visible texture
    # change independently of the pinhole instance pass and world labels.
    background = np.median([front.read(run.indices[frames[i]]) for i in
                            np.linspace(0,len(frames)-1,min(11,len(frames)),dtype=int)],axis=0).astype('int16')
    reference_info = ref.metadata['camera_info']
    polygons = [np.array(p, np.float32) for p in meta['map_crosswalks_xy']]
    sign = np.array(list(product((-1, 1), repeat=3)))
    code = None
    current = longest = 0
    result = []
    offsets = []
    lane_indices = []
    crosswalk_frames = 0
    for i, (frame,row,world) in enumerate(zip(frames,track,objects,strict=True)):
        dt = abs(float(row['timestamp']) - times[i])
        offsets.extend([dt, *(abs(float(p[i]['timestamp'])-times[i]) for p in poses.values())])
        check(dt <= 1e-6 and int(row['actor_id']) == actor, f'Pedestrian clock or ID mismatch at {frame}')
        path = inside(idx[0].parent, world['pkl_file'])
        check(path.name == f'{frame:010}.pkl', f'Cross-frame world path at {frame}')
        check(int(world['pedestrian_count']) >= 1, f'World index is missing the pedestrian at {frame}')
        with path.open('rb') as f:
            labels = [v for v in WorldLabels(f).load() if v.carla_id == actor and v.label_type == 'pedestrian']
        check(len(labels) == 1, f'Expected exactly one dynamic target {actor} at {frame}')
        obj = labels[0]
        check(obj.frame == frame and abs(obj.timestamp-times[i]) <= 1e-6, f'World label clock at {frame}')
        r, origin = pose(row)
        sr, so = pose(obj.transform.to_dict())
        check(np.allclose(so,origin,atol=.01,rtol=0) and np.allclose(sr,r,atol=.002,rtol=0),
              f'World label and snapshot pose disagree at {frame}')
        box = obj.bounding_box
        br = r @ box.rotation.get_rotation_matrix()
        center = origin + r @ box.location.get_vector().ravel()
        extent = box.extent.get_vector().ravel()
        check(np.all(extent > 0), 'Invalid actor box')
        corners = (sign*extent) @ br.T + center
        index = run.indices[frame]
        projected = {}
        hull = None
        for s in run.streams:
            camera_r, pos = pose(poses[s.name][i])
            uv, valid = project((corners-pos) @ camera_r, s.metadata['camera_info'])
            if np.all(valid):
                hull_i = cv2.convexHull(uv.astype('float32')).reshape(-1,2)
                projected[s.name] = np.round(hull_i,1).tolist()
                if s is front:
                    hull = hull_i
        rr, ro = pose(poses[ref.name][i])
        fr, fo = pose(poses[front.name][i])
        check(np.linalg.norm(ro-fo) < .02 and np.max(np.abs(rr-fr)) < .002, 'Instance reference is not co-mounted')
        path = inside(ref.folder,index[ref.name+'_file'])
        raw = cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
        ids = instance_ids(raw)
        human = raw[:,:,2] == 12
        # CARLA's instance code is local to the rendered scene and may differ from actor.id.
        # Bind once using an unambiguous pedestrian component and the world-box projection.
        hits = []
        codes = [code] if code is not None else np.unique(ids[human])
        if hull is not None:
            hull_mask = np.zeros(background.shape[:2],np.uint8)
            cv2.fillConvexPoly(hull_mask,np.rint(hull).astype('int32'),1)
            for candidate in codes:
                py,px = np.where(human & (ids == candidate))
                if len(px) < 5:
                    continue
                rays = np.column_stack([(px+.5-reference_info['cx'])/reference_info['fx'],
                                        (py+.5-reference_info['cy'])/reference_info['fy'],np.ones(len(px))])
                uv, valid = project(rays @ rr.T @ fr,front.metadata['camera_info'])
                pixels = np.rint(uv[valid]).astype('int32')
                pixels = pixels[(pixels[:,0]<hull_mask.shape[1]) & (pixels[:,1]<hull_mask.shape[0])]
                frac = float(hull_mask[pixels[:,1],pixels[:,0]].sum()/len(px))
                if code is not None or frac >= .80:
                    hits.append((int(candidate),frac,pixels))
        check(len(hits)<=1, f'Ambiguous instance association at {frame}')
        fraction = contrast = 0.
        pixels_n = 0
        if hits:
            code,fraction,pixels = hits[0]
            pixels_n = len(pixels)
            if pixels_n:
                yy,xx = pixels[:,1],pixels[:,0]
                rgb = front.read(index)[yy,xx].astype('int16')
                contrast = float(np.median(np.abs(rgb-background[yy,xx]).mean(axis=1)))
        lr, lo = pose(poses[lidar.name][i])
        points = lidar.read(index)
        local = (points @ lr.T + lo - center) @ br
        in_box = np.all(np.abs(local) <= extent,axis=1) & (local[:,2] > -extent[2] + .18)
        point_indices = np.flatnonzero(in_box)
        observable = pixels_n >= 5 and fraction >= .8 and contrast >= 8 and len(point_indices) >= 3
        current = current + 1 if observable else 0
        longest = max(longest,current)
        on_lane = bool(int(row['driving_lane']))
        if on_lane:
            lane_indices.append(i)
        on_crosswalk = any(cv2.pointPolygonTest(p,tuple(xy[i]),False)>=0 for p in polygons)
        crosswalk_frames += int(on_crosswalk and on_lane)
        result.append(dict(frame=frame,timestamp=times[i],xy=xy[i].tolist(),on_lane=on_lane,
                           in_crosswalk=on_crosswalk,arrived=bool(int(row['arrived'])),boxes=projected,
                           instance_pixels=pixels_n,instance_in_box=round(fraction,4),
                           rgb_delta=round(contrast,2),hss_indices=point_indices.tolist(),
                           target_lidar=((center-lo) @ lr).tolist(),joint=bool(observable)))
    distances = np.linalg.norm(np.diff(xy,axis=0),axis=1)
    start_error,goal_error = np.linalg.norm(xy[0]-start),np.linalg.norm(xy[-1]-goal)
    check(np.all(np.isfinite(distances)), 'Non-finite track')
    checks = dict(synchronized=max(offsets)<=1e-6,
                  reached_opposite_side=bool(start_error<=1.5 and goal_error<=1.5 and
                       np.linalg.norm(xy[-1]-xy[0])>=5 and result[-1]['arrived'] and lane_indices and
                       0<lane_indices[0]<=lane_indices[-1]<len(track)-1 and crosswalk_frames>0),
                  continuous=bool(np.all(distances<=plan['speed_mps']*np.diff(times)+.15)),
                  joint_rgb_instance_hss=longest>=10)
    return dict(run=run.root.name,actor=actor,name=name,instance_code=code,checks=checks,decoded=decoded,
                parked_rig_drift_m=rig_drift,
                start_error_m=float(start_error),goal_error_m=float(goal_error),distance_m=float(distances.sum()),
                crosswalk_lane_frames=crosswalk_frames,max_clock_offset_s=max(offsets),longest_joint=longest,
                joint_frames=sum(s['joint'] for s in result),frames=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording',type=Path)
    parser.add_argument('--name',default='crossing_01')
    args = parser.parse_args()
    result = analyze(args.recording,args.name)
    report = args.recording/'crossing_acceptance.json'
    with TemporaryDirectory(prefix='.crossing-', dir=report.parent) as temp:
        staged = Path(temp)/report.name
        staged.write_text(json.dumps(result, separators=(',',':'), allow_nan=False)+'\n')
        staged.replace(report)
    print(json.dumps({k:v for k,v in result.items() if k!='frames'},indent=2))
    return 0 if all(result['checks'].values()) else 1


if __name__ == '__main__':
    sys.exit(main())
