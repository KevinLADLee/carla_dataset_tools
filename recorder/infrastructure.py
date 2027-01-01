import logging
from datetime import datetime

import carla

from core.geometry import Transform
from recorder.actor import PseudoActor, RecordingRig
from recorder.carla_transform import (
    carla_transform_to_transform,
    transform_to_carla_transform,
)

logger = logging.getLogger(__name__)


class Infrastructure(RecordingRig, PseudoActor):
    rig_type, v2x_type = "infrastructure", "RSU"

    def __init__(self, uid, name: str, base_save_dir: str, transform: carla.Transform):
        super().__init__(uid, name, parent=None)
        self.carla_transform = transform
        self._init_rig(base_save_dir, logger)
        self._metadata_saved = False

    def get_carla_transform(self):
        return self.carla_transform

    def sensor_world_transform(self, relative):
        """Compose the full mount pose because a virtual RSU cannot be a CARLA parent."""
        parent, mount = map(
            carla_transform_to_transform, (self.carla_transform, relative)
        )
        matrix = parent.get_matrix() @ mount.get_matrix()
        return transform_to_carla_transform(
            Transform.create_transform_from_matrix(matrix)
        )

    def get_carla_bbox(self):
        return carla.BoundingBox(
            self.carla_transform.location, carla.Vector3D(1.0, 1.0, 1.0)
        )

    def get_type_id(self):
        return "others.infrastructure"

    def control_step(self):
        self._send_v2x_messages()

    def save_to_disk(self, frame_id, timestamp, debug=False):
        if not self._metadata_saved:
            self.save_infrastructure_metadata()
            self._metadata_saved = True
        if debug:
            logger.debug(
                f"Infrastructure status recorded: uid={self.uid} name={self.name}"
            )
        return {"name": self.name, "type": "infrastructure"}

    def save_infrastructure_metadata(self):
        """Record the native CARLA transform once. Virtual rigs have no actor ID."""
        pose = self.carla_transform
        metadata = dict(
            infrastructure_type=self.get_type_id(),
            infrastructure_name=self.name,
            carla_actor_id=None,
            is_virtual=True,
            uid=self.uid,
            coordinate_system="carla_world_left_handed",
            location={axis: float(getattr(pose.location, axis)) for axis in "xyz"},
            rotation={
                axis: float(getattr(pose.rotation, axis))
                for axis in ("roll", "pitch", "yaw")
            },
            created_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        )
        self._write_rig_metadata(metadata, "virtual actor")
