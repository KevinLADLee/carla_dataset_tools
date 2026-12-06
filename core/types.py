#!/usr/bin/python3

import pickle
from dataclasses import dataclass
from core.geometry import *


@dataclass
class ObjectLabel(object):
    frame: int
    timestamp: float
    label_type: str
    carla_id: str
    transform: Transform
    bounding_box: BoundingBox

    def __str__(self):
        return "ObjectLabel(frame={}, timestamp={}, label_type={}, carla_id={}, transform={}, bounding_box={}".format(
            self.frame,
            self.timestamp,
            self.label_type,
            self.carla_id,
            self.transform,
            self.bounding_box
        )


class WorldLabels(pickle.Unpickler):
    def find_class(self, module, name):
        if ((module == 'core.types' and name == 'ObjectLabel') or
                (module == 'core.geometry' and name in {'Transform','Rotation','Location','BoundingBox','Vector3d'})):
            return super().find_class(module, name)
        raise ValueError(f'Unexpected type in world labels: {module}.{name}')
