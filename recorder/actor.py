import json
import math
import os

import carla

from core.geometry import Location, Transform, Vector3d
from recorder.carla_transform import (
    carla_transform_to_transform,
    carla_vec3d_to_vec3d,
    transform_to_carla_transform,
)


class PseudoActor:
    def __init__(self, uid, name, parent):
        self.uid, self.parent = uid, parent
        self.name = f"{self.get_type_id()}_{uid}" if name == "" else name

    def destroy(self):
        return True

    def get_type_id(self):
        raise NotImplementedError

    def get_carla_actor(self):
        return None

    def get_save_dir(self):
        if not hasattr(self, "save_dir"):
            raise NotImplementedError
        return self.save_dir

    def get_uid(self):
        return self.uid

    def save_to_disk(self, frame_id, timestamp, debug=False):
        return

    def get_carla_transform(self) -> carla.Transform:
        raise NotImplementedError


class Actor(PseudoActor):
    convert_pose = staticmethod(carla_transform_to_transform)

    def __init__(self, uid, name, parent, carla_actor: carla.Actor):
        self.carla_actor = carla_actor
        super().__init__(uid, name, parent)

    def destroy(self):
        if self.carla_actor is not None:
            try:
                return self.carla_actor.destroy()
            except RuntimeError:
                return False

    def get_transform(self) -> Transform:
        return self.convert_pose(self.carla_actor.get_transform())

    def set_transform(self, transform: Transform):
        self.carla_actor.set_transform(transform_to_carla_transform(transform))

    def _local_vector(self, vector):
        """Rotate a CARLA world vector into the right-handed actor frame."""
        world, trans = carla_vec3d_to_vec3d(vector), self.get_transform()
        trans.location = Location(0, 0, 0)
        return trans.inv_transform(world)

    def get_acceleration(self) -> Vector3d:
        return self._local_vector(self.carla_actor.get_acceleration())

    def get_velocity(self) -> Vector3d:
        return self._local_vector(self.carla_actor.get_velocity())

    def get_speed(self):
        """Return vehicle speed in km/h."""
        v = self.carla_actor.get_velocity()
        return 3.6 * math.sqrt(v.x * v.x + v.y * v.y + v.z * v.z)

    def get_type_id(self):
        return self.carla_actor.type_id

    def get_actor_id(self):
        return self.carla_actor.id

    def get_carla_actor(self):
        return self.carla_actor

    def get_carla_transform(self):
        return self.carla_actor.get_transform()


class RecordingRig:
    """Shared metadata and custom V2X broadcasts for vehicles and virtual RSUs."""

    get_save_dir = PseudoActor.get_save_dir

    def _init_rig(self, base_save_dir, logger):
        self.save_dir, self._logger = f"{base_save_dir}/{self.name}", logger
        self.v2x_custom_sensors, self._control_step_count = [], 0

    def register_v2x_sensor(self, v2x_sensor):
        self.v2x_custom_sensors.append(v2x_sensor)
        self._logger.info(
            f"✓ Registered V2X sensor '{v2x_sensor.name}' to {self.rig_type} '{self.name}'"
        )

    def _generate_v2x_message(self):
        """Encode the CARLA world location in metres with millimetre precision."""
        point = self.get_carla_transform().location
        location = {axis: round(getattr(point, axis), 3) for axis in "xyz"}
        payload = dict(type=self.v2x_type, name=self.name, location=location)
        return json.dumps(payload, separators=(",", ":"), ensure_ascii=False)

    def _send_v2x_messages(self):
        if not self.v2x_custom_sensors:
            return
        self._control_step_count += 1
        log = self._control_step_count % 10 == 1
        label = f"{self.rig_type.capitalize()} '{self.name}'"
        if log:
            self._logger.info(
                "%s broadcasting V2X (count: %d)", label, self._control_step_count
            )
        message = self._generate_v2x_message()
        for sensor in self.v2x_custom_sensors:
            try:
                sensor.send_text(message)
                if log:
                    self._logger.info("%s sent V2X message: %.60s...", label, message)
            except Exception as exc:
                raise RuntimeError(
                    f"{self.name}/{sensor.name}: V2X send failed: {exc}"
                ) from exc

    def _write_rig_metadata(self, metadata, description):
        os.makedirs(self.save_dir, exist_ok=True)
        path = f"{self.save_dir}/{self.rig_type}_metadata.json"
        try:
            with open(path, "w", encoding="utf-8") as stream:
                json.dump(metadata, stream, indent=2, ensure_ascii=False)
        except Exception:
            self._logger.exception("Failed to save metadata to %s", path)
            raise
        self._logger.debug("Saved %s (%s)", path, description)
