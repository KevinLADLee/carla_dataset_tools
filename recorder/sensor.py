import json
import logging
import math
import os
import queue
import time
import weakref

import carla

from core.csv_utils import safe_append_to_csv
from core.geometry import POSE_FIELDS, Transform
from param import FRAME_TIMEOUT_SECONDS
from recorder.actor import Actor
from recorder.carla_transform import carla_transform_to_transform

logger = logging.getLogger(__name__)


class _MeasurementQueue(queue.Queue):
    """Measure depth at enqueue time, before a waiting writer can consume the item."""

    _peak = 0

    def _put(self, item):
        # Queue.put already holds the queue mutex here, including for put_nowait.
        super()._put(item)
        self._peak = max(self._peak, self._qsize())

    @property
    def peak(self):
        with self.mutex:
            return self._peak


class Sensor(Actor):
    measurement_timeout = FRAME_TIMEOUT_SECONDS

    def __init__(
        self, uid, name: str, base_save_dir: str, parent, carla_actor: carla.Sensor
    ):
        super().__init__(uid, name, parent, carla_actor)
        self.sensor_type = self.get_type_id()
        self.save_dir = f"{base_save_dir}/{name}"
        self.queue = _MeasurementQueue()
        self._warmup = self._schedule = self._overflow_frame = None
        weak_self = weakref.ref(self)
        self.carla_actor.listen(lambda data: Sensor.data_callback(weak_self, data))
        self.csv_fieldnames = ["frame", "timestamp", *POSE_FIELDS]
        self._first_frame = True

    def begin_warmup(self):
        self._warmup = queue.Queue(maxsize=1)

    def warmup_frame(self):
        try:
            return self._warmup.get(timeout=FRAME_TIMEOUT_SECONDS)
        except queue.Empty as exc:
            raise TimeoutError(
                f"{self.name}: no measurement during sensor warm-up"
            ) from exc

    def begin_sampling(self, first_frame, step):
        # Buffer same-tick bursts without blocking callbacks or retaining skipped images.
        self.queue = _MeasurementQueue(maxsize=8)
        self._schedule = first_frame, step
        self._warmup = None

    @staticmethod
    def data_callback(weak_self, sensor_data):
        if (sensor := weak_self()) is None:
            return
        if (warmup := sensor._warmup) is not None:
            try:
                warmup.put_nowait(sensor_data.frame)
            except queue.Full:
                pass  # The first observed frame already determines the phase.
            return
        if sensor._schedule is not None:
            first, step = sensor._schedule
            if sensor_data.frame < first or (sensor_data.frame - first) % step:
                return
        try:
            sensor.queue.put_nowait(sensor_data)
        except queue.Full:
            sensor._overflow_frame = sensor_data.frame

    def next_measurement(self, timeout):
        if self._overflow_frame is not None:
            raise RuntimeError(
                f"{self.name}: sensor queue overflow at frame {self._overflow_frame}"
            )
        return self.queue.get(timeout=timeout)

    def save_to_disk(self, frame_id, timestamp, debug=False):
        """Skip stale packets within one deadline and never publish an incomplete frame."""
        deadline = time.monotonic() + self.measurement_timeout
        received = None
        while True:
            try:
                sample = self.next_measurement(max(0.0, deadline - time.monotonic()))
            except queue.Empty as exc:
                message = (
                    f"Sensor {self.name} timeout waiting for frame {frame_id} ({self.measurement_timeout}s). "
                    f"Last received frame: {received}. Possible causes: CARLA running too slow, "
                    "sensor stopped responding, or system I/O bottleneck."
                )
                logger.error(message)
                raise TimeoutError(message) from exc
            received = sample.frame
            if received >= frame_id:
                break
            logger.debug(f"{self.name}: dropping {received}, waiting for {frame_id}")
        label = f"Sensor {self.name}"
        if received > frame_id:
            raise RuntimeError(
                f"{label}: expected frame {frame_id}, received {received}"
            )
        if not math.isclose(sample.timestamp, timestamp, rel_tol=0, abs_tol=1e-6):
            raise RuntimeError(
                f"{label} frame {frame_id}: measurement timestamp "
                f"{sample.timestamp} differs from world timestamp {timestamp}"
            )
        os.makedirs(self.save_dir, exist_ok=True)
        saved = self.save_to_disk_impl(self.save_dir, sample)
        if (
            not isinstance(saved, dict)
            or not saved.get("success")
            or not saved.get("file")
        ):
            detail = saved
            if isinstance(saved, dict):
                detail = saved.get("error", "no saved observation")
            raise OSError(f"{label} failed to save frame {frame_id}: {detail}")
        pose = self.convert_pose(sample.transform)
        result = self._finish_frame(frame_id, sample.timestamp, pose, saved)
        if debug:
            self.print_debug_info(sample.frame, sample)
        return result

    def _finish_frame(self, frame_id, timestamp, pose, saved):
        self.save_pose(frame_id, timestamp, pose)
        self._first_frame = False
        info = dict(type="sensor", name=self.name, sensor_type=self.sensor_type)
        info.update(pose=pose.to_dict(), timestamp=timestamp)
        return info | saved

    def save_to_disk_impl(self, save_dir, sensor_data) -> dict:
        """Write a CARLA measurement and return success, relative filename and sensor-specific fields."""
        raise NotImplementedError

    def print_debug_info(self, data_frame_id, sensor_data):
        logger.debug(
            f"Parent uid: {self.parent.uid}, Frame: {data_frame_id}, uid={self.uid}, data: {sensor_data}"
        )

    def is_first_frame(self):
        return self._first_frame

    def _append_csv(self, path, fields, row, *, failure=None):
        result = safe_append_to_csv(
            str(path),
            fields,
            row,
            is_first_write=self.is_first_frame(),
            logger_name=f"{type(self).__name__}_{self.uid}",
        )

        if failure and not result["success"]:
            raise OSError(f"{failure}: {result['error']}")
        return result

    def save_pose(self, frame_id, timestamp, pose=None):
        """Append the measurement pose, falling back to the live transform for direct calls."""
        if pose is None:
            pose = self.get_transform()
        row = dict(pose.to_dict(), frame=frame_id, timestamp=timestamp)
        path = f"{self.save_dir}/poses.csv"
        failure = f"Failed to save pose for {self.name} frame {frame_id}"
        self._append_csv(path, self.csv_fieldnames, row, failure=failure)

    @staticmethod
    def _write_metadata(save_dir, metadata):
        with open(f"{save_dir}/sensor_metadata.json", "w", encoding="utf-8") as stream:
            json.dump(metadata, stream, indent=2)

    def save_sensor_metadata(self, save_dir, additional_metadata=None):
        sensor_pose = self.get_transform()
        parent_pose = carla_transform_to_transform(self.parent.get_carla_transform())
        mount = Transform.create_transform_from_matrix(
            parent_pose.get_inverse_matrix() @ sensor_pose.get_matrix()
        )
        metadata = dict(
            self._identity(self.sensor_type),
            parent_actor=getattr(self.parent, "name", "unknown"),
            carla_blueprint=dict(
                type=self.sensor_type, attributes=dict(self.carla_actor.attributes)
            ),
            transform=dict(relative_to_parent=mount.to_dict()),
            parent_transform=parent_pose.to_dict(),
            recording_info=dict(first_frame=None, total_frames=None),
            data_structure=dict(
                directory=save_dir,
                poses_file="poses.csv",
                metadata_file="sensor_metadata.json",
            ),
        )
        if additional_metadata:
            metadata.update(additional_metadata)
        self._write_metadata(save_dir, metadata)

    def _write_sensor_info(self, save_dir, kind, **fields):
        self._write_metadata(save_dir, self._identity(kind) | fields)

    def _identity(self, kind):
        return dict(
            sensor_type=kind, sensor_id=self.name, carla_actor_id=self.get_actor_id()
        )
