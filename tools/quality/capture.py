"""Independent, frame-keyed physics rays for auditing instance reappearance."""
import json
from pathlib import Path

import carla
import numpy as np

from recorder.session import DataRecorder


class QualityRecorder(DataRecorder):
    """Attach physical evidence at the existing sample barrier, without driving a second clock."""

    def __init__(self, options, groups):
        super().__init__(options)
        self.groups = groups

    def setting_world_and_actors(self, config):
        super().setting_world_and_actors(config)
        walkers = self.flow.crossings.actors if self.flow.crossings else {}
        self.reference = VisibilityReference(self.actor_tree, walkers, self.groups, self.base_save_dir, self._cleanup)
        self.index_manager.publish_run(visibility_reference='visibility_rays.jsonl', visibility_probes=self.groups)

    def on_sample(self, snapshot):
        self.reference.observe(snapshot)


class VisibilityReference:
    def __init__(self, tree, walkers, groups, directory, cleanup):
        actors = [n.get_actor() for n in tree.node_list]
        cameras = {f'{a.parent.name}/{a.name}': a for a in actors if a is not None
                   and a.get_type_id() == 'sensor.camera.instance_segmentation'}
        targets = {a.name: a.carla_actor for a in actors if a is not None and a.get_type_id().startswith('vehicle.')}
        targets.update(walkers)
        self.world = tree.world
        self.views = {}
        self.targets = {}
        for group in groups:
            name, *names = group
            if name not in cameras:
                raise ValueError(f'Missing live instance camera {name!r}')
            camera = cameras[name]
            self.views[name] = camera.carla_actor.id, camera.get_camera_info(), names
            for target in names:
                if target not in targets:
                    raise ValueError(f'Unknown visibility target {target!r}')
                actor = targets[target]
                self.targets[target] = actor.id, actor.bounding_box, actor.type_id
        path = Path(directory) / 'visibility_rays.jsonl'
        self.stream = cleanup.enter_context(path.open('x', buffering=1))

    def observe(self, snapshot):
        rows = {}
        for camera, (camera_id, intr, names) in self.views.items():
            pose = snapshot.find(camera_id).get_transform()
            origin = pose.location
            matrix = np.array(pose.get_matrix())
            inverse = np.array(pose.get_inverse_matrix())
            rows[camera] = {}
            for name in names:
                actor_id, box, kind = self.targets[name]
                actor_pose = snapshot.find(actor_id).get_transform()
                walker = kind.startswith('walker.')
                result = dict(actor_id=actor_id, type=kind, rays=[])
                rows[camera][name] = result
                centre = actor_pose.transform(carla.Location(box.location))
                if centre.distance(origin) > 65:
                    continue
                # A body-centred horizontal grid for cars; a torso/shoulder grid for walkers.
                for row in (-.65, 0., .65):
                    for col in (-.6, 0., .6):
                        extent = box.extent
                        offset = (carla.Location(0, col * extent.y, row * extent.z * .65) if walker
                                  else carla.Location(row * extent.x, col * extent.y, 0))
                        site = actor_pose.transform(box.location + offset)
                        x, y, z, _ = inverse @ [site.x, site.y, site.z, 1]
                        if x <= .2:
                            continue
                        u = int(np.floor(intr['cx'] + intr['fx'] * y/x))
                        v = int(np.floor(intr['cy'] - intr['fy'] * z/x))
                        if not (0 <= u < intr['width'] and 0 <= v < intr['height']):
                            continue
                        local = [1, (u + .5 - intr['cx'])/intr['fx'], -(v + .5 - intr['cy'])/intr['fy']]
                        direction = matrix[:3, :3] @ local
                        ray = carla.Vector3D(*(direction / np.linalg.norm(direction)))
                        hit = self.world.project_point(origin, ray, centre.distance(origin) + extent.length() + 1)
                        if hit:
                            p = hit.location
                            result['rays'].append([u, v, int(hit.label), box.contains(p, actor_pose), p.x, p.y, p.z])
                        else:
                            result['rays'].append([u, v, None, False, None, None, None])
        current = self.world.get_snapshot()
        if current.frame != snapshot.frame or current.id != snapshot.id:
            raise RuntimeError(f'World changed from frame {snapshot.frame} to {current.frame} while sampling visibility')
        self.stream.write(json.dumps(dict(frame=snapshot.frame, timestamp=snapshot.timestamp.elapsed_seconds,
                                          cameras=rows), separators=(',', ':'), allow_nan=False) + '\n')
