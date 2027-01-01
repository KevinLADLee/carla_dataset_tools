import pickle
from dataclasses import dataclass

from core.geometry import (
    BoundingBox,
    Transform,
)
from core.geometry import (
    Location as Location,
)
from core.geometry import (
    Rotation as Rotation,
)
from core.geometry import (
    Vector3d as Vector3d,
)


@dataclass
class ObjectLabel(object):
    frame: int
    timestamp: float
    label_type: str
    carla_id: str
    transform: Transform
    bounding_box: BoundingBox

    def __str__(self):
        return (
            f"ObjectLabel(frame={self.frame}, timestamp={self.timestamp}, label_type={self.label_type}, "
            f"carla_id={self.carla_id}, transform={self.transform}, bounding_box={self.bounding_box}"
        )


class WorldLabels(pickle.Unpickler):
    def find_class(self, module, name):
        if (module == "core.types" and name == "ObjectLabel") or (
            module == "core.geometry"
            and name in {"Transform", "Rotation", "Location", "BoundingBox", "Vector3d"}
        ):
            return super().find_class(module, name)
        raise ValueError(f"Unexpected type in world labels: {module}.{name}")
