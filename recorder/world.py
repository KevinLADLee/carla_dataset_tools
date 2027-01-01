import logging
import os
import pickle
from collections import Counter

import carla

from core.geometry import Transform
from core.types import ObjectLabel
from recorder.actor import PseudoActor
from recorder.carla_transform import carla_bbox_to_bbox, carla_transform_to_transform

logger = logging.getLogger(__name__)

# Preserve snapshot order for consumers reading environment meshes before live actors.
_ENV_LABELS = dict.fromkeys(
    (
        getattr(carla.CityObjectLabel, kind)
        for kind in ("Car", "Truck", "Bus", "Motorcycle", "Bicycle")
    ),
    "vehicle",
)
_ENV_LABELS[carla.CityObjectLabel.Pedestrians] = "pedestrian"


class WorldActor(PseudoActor):
    def __init__(self, uid, carla_world: carla.World, base_save_dir: str):
        super().__init__(uid, self.get_type_id(), None)
        self.save_dir, self.carla_world = (
            f"{base_save_dir}/{self.name}_{uid}",
            carla_world,
        )

    def save_to_disk(self, frame_id, timestamp, debug=False):
        """Persist the full world snapshot, including an explicit empty list for an empty scene."""
        labels = [
            obj
            for kind in _ENV_LABELS
            for obj in self.get_env_objects_labels(frame_id, timestamp, kind)
        ]
        for actor in self.carla_world.get_actors():
            if actor.type_id.startswith(("vehicle", "walker")):
                transform = carla_transform_to_transform(actor.get_transform())
                bbox = carla_bbox_to_bbox(actor.bounding_box)
                kind = "pedestrian" if actor.type_id.startswith("walker") else "vehicle"
                labels.append(
                    ObjectLabel(frame_id, timestamp, kind, actor.id, transform, bbox)
                )
        counts = Counter(obj.label_type for obj in labels)
        os.makedirs(self.save_dir, exist_ok=True)
        filename = f"{frame_id:0>10d}.pkl"
        with open(f"{self.save_dir}/{filename}", "wb") as stream:
            pickle.dump(labels, stream)
        if debug:
            logger.debug(
                f"WorldObjectsLabel: Frame: {frame_id} Total counts: {len(labels)}"
            )
        return dict(
            type="world",
            name=self.name,
            objects_count=len(labels),
            vehicle_count=counts["vehicle"],
            pedestrian_count=counts["pedestrian"],
            static_count=len(labels) - counts["vehicle"] - counts["pedestrian"],
            file=filename,
        )

    def get_type_id(self):
        return "others.world"

    def get_carla_transform(self) -> carla.Transform:
        return carla.Transform()

    def get_env_objects_labels(
        self, frame, timestamp, object_type: carla.CityObjectLabel
    ) -> list:
        object_labels = []
        label_type = _ENV_LABELS.get(object_type, "any")
        for env_object in self.carla_world.get_environment_objects(
            object_type=object_type
        ):
            transform = carla_transform_to_transform(env_object.transform)
            # Convert world-space mesh boxes into actor-local boxes for ObjectLabel.
            box = carla_bbox_to_bbox(env_object.bounding_box)
            world_box = Transform(box.location, box.rotation)
            local_box = Transform.create_transform_from_matrix(
                transform.get_inverse_matrix() @ world_box.get_matrix()
            )
            box.location, box.rotation = local_box.location, local_box.rotation
            object_labels.append(
                ObjectLabel(frame, timestamp, label_type, env_object.id, transform, box)
            )
        return object_labels
