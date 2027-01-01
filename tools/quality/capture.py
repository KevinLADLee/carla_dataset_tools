"""Independent, frame-keyed physics rays for auditing instance reappearance."""

import json
from itertools import product
from pathlib import Path

import carla
import numpy as np

from core.verification.checks import check
from recorder.session import DataRecorder


class QualityRecorder(DataRecorder):
    """Attach physical evidence at the existing sample barrier, without driving a second clock."""

    def __init__(self, options, groups):
        super().__init__(options)
        self.groups = groups

    def setting_world_and_actors(self, config):
        super().setting_world_and_actors(config)
        walkers = self.flow.crossings.actors if self.flow.crossings else {}
        self.reference = VisibilityReference(
            self.actor_tree, walkers, self.groups, self.base_save_dir, self._cleanup
        )
        self.index_manager.publish_run(
            visibility_reference="visibility_rays.jsonl", visibility_probes=self.groups
        )

    def on_sample(self, snapshot):
        self.reference.observe(snapshot)


class VisibilityReference:
    def __init__(self, tree, walkers, groups, directory, cleanup):
        actors = [a for n in tree.node_list if (a := n.get_actor()) is not None]
        cameras = {
            f"{a.parent.name}/{a.name}": a
            for a in actors
            if a.get_type_id() == "sensor.camera.instance_segmentation"
        }
        targets = {
            a.name: a.carla_actor
            for a in actors
            if a.get_type_id().startswith("vehicle.")
        }
        targets.update(walkers)
        self.world, self.views, self.targets = tree.world, {}, {}
        for name, *names in groups:
            check(name in cameras, f"Missing live instance camera {name!r}")
            camera = cameras[name]
            self.views[name] = camera.carla_actor.id, camera.get_camera_info(), names
            for target in names:
                check(target in targets, f"Unknown visibility target {target!r}")
                actor = targets[target]
                self.targets[target] = actor.id, actor.bounding_box, actor.type_id
        self.stream = cleanup.enter_context(
            (Path(directory) / "visibility_rays.jsonl").open("x", buffering=1)
        )

    def _rays(self, camera, intr, actor_pose, box, walker):
        origin, rotation, inverse = camera
        centre = actor_pose.transform(carla.Location(box.location))
        distance = centre.distance(origin)
        if distance > 65:
            return
        extent = box.extent
        # Probe a horizontal grid in a car or the torso and shoulders of a walker.
        for row, col in product((-0.65, 0.0, 0.65), (-0.6, 0.0, 0.6)):
            if walker:
                offset = carla.Location(0, col * extent.y, row * extent.z * 0.65)
            else:
                offset = carla.Location(row * extent.x, col * extent.y, 0)
            site = actor_pose.transform(box.location + offset)
            x, y, z, _ = inverse @ [site.x, site.y, site.z, 1]
            if x <= 0.2:
                continue
            u = int(np.floor(intr["cx"] + intr["fx"] * y / x))
            v = int(np.floor(intr["cy"] - intr["fy"] * z / x))
            if not (0 <= u < intr["width"] and 0 <= v < intr["height"]):
                continue
            # Match the physics ray to the centre of the same pixel used in the audit.
            right = (u + 0.5 - intr["cx"]) / intr["fx"]
            up = -(v + 0.5 - intr["cy"]) / intr["fy"]
            direction = rotation @ [1, right, up]
            ray = carla.Vector3D(*(direction / np.linalg.norm(direction)))
            hit = self.world.project_point(origin, ray, distance + extent.length() + 1)
            if hit:
                p = hit.location
                yield [u, v, int(hit.label), box.contains(p, actor_pose), p.x, p.y, p.z]
            else:
                yield [u, v, None, False, None, None, None]

    def observe(self, snapshot):
        rows = {}
        for name, (camera_id, intr, targets) in self.views.items():
            pose = snapshot.find(camera_id).get_transform()
            rotation = np.array(pose.get_matrix())[:3, :3]
            camera = pose.location, rotation, np.array(pose.get_inverse_matrix())
            rows[name] = {}
            for target in targets:
                actor_id, box, kind = self.targets[target]
                actor = snapshot.find(actor_id).get_transform()
                rays = self._rays(camera, intr, actor, box, kind.startswith("walker."))
                rows[name][target] = dict(actor_id=actor_id, type=kind, rays=list(rays))
        current = self.world.get_snapshot()
        if current.frame != snapshot.frame or current.id != snapshot.id:
            raise RuntimeError(
                f"World changed from frame {snapshot.frame} to {current.frame} while sampling visibility"
            )
        timestamp = snapshot.timestamp.elapsed_seconds
        sample = dict(frame=snapshot.frame, timestamp=timestamp, cameras=rows)
        line = json.dumps(sample, separators=(",", ":"), allow_nan=False)
        self.stream.write(line + "\n")
