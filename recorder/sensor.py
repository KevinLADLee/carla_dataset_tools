#!/usr/bin/python3
import copy
import csv
import os
import weakref
import logging
import math
import queue
import time

import carla
from param import FRAME_TIMEOUT_SECONDS

from recorder.actor import Actor
from core.csv_utils import safe_append_to_csv
from core.geometry import Transform
from recorder.carla_transform import carla_transform_to_transform

# Get logger instance
logger = logging.getLogger(__name__)


class _MeasurementQueue(queue.Queue):
    """Measure depth at enqueue time, before a waiting writer can consume the item."""

    def __init__(self, maxsize=0):
        super().__init__(maxsize)
        self._peak = 0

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

    # Camera writers override this conversion to express poses in optical coordinates.
    convert_pose = staticmethod(carla_transform_to_transform)

    def get_transform(self):
        return self.convert_pose(self.carla_actor.get_transform())

    def __init__(self,
                 uid,
                 name: str,
                 base_save_dir: str,
                 parent,
                 carla_actor: carla.Sensor):
        super(Sensor, self).__init__(uid=uid, name=name, parent=parent, carla_actor=carla_actor)
        self.sensor_type = copy.deepcopy(self.get_type_id())
        self.save_dir = base_save_dir + '/{}'.format(name)
        self.queue = _MeasurementQueue()
        self._warmup = None
        self._schedule = None
        self._overflow_frame = None
        weak_self = weakref.ref(self)
        self.carla_actor.listen(lambda data: Sensor.data_callback(weak_self, data))

        self.csv_fieldnames = ['frame',
                               'timestamp',
                               'x', 'y', 'z',
                               'roll', 'pitch', 'yaw']
        self._first_frame = True

    def begin_warmup(self):
        """Only the native callback phase is needed while the vehicle settles."""
        self._warmup = queue.Queue(maxsize=1)

    def warmup_frame(self):
        try:
            return self._warmup.get(timeout=FRAME_TIMEOUT_SECONDS)
        except queue.Empty as exc:
            raise TimeoutError(f"{self.name}: no measurement during sensor warm-up") from exc

    def begin_sampling(self, first_frame, step):
        # Only the recorder drives ticks. Allow a short burst of same-tick events
        # without ever blocking a CARLA worker thread or retaining skipped images.
        self.queue = _MeasurementQueue(maxsize=8)
        self._schedule = first_frame, step
        self._warmup = None

    @staticmethod
    def data_callback(weak_self, sensor_data):
        sensor = weak_self()
        if sensor is None:
            return
        warmup = sensor._warmup
        if warmup is not None:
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
            raise RuntimeError(f"{self.name}: sensor queue overflow at frame {self._overflow_frame}")
        return self.queue.get(timeout=timeout)

    def save_to_disk(self, frame_id, timestamp, debug=False):
        """
        Save sensor data to disk with timeout protection

        Args:
            frame_id: Absolute CARLA frame ID (for synchronization and file naming)
            timestamp: Timestamp
            debug: Whether to print debug info

        Returns:
            dict: Save information including file path, pose, and sensor-specific data
                  Format: {
                      'type': 'sensor',
                      'name': str,
                      'sensor_type': str,
                      'pose': dict,
                      'timestamp': float,
                      'file': str,  # relative path
                      ... # sensor-specific fields
                  }

        Raises:
            TimeoutError: If waiting for sensor data times out
            IOError: If data save fails
        """
        sensor_frame_id = None
        deadline = time.monotonic() + self.measurement_timeout

        while True:
            try:
                # Get from queue with timeout to prevent permanent blocking
                sensor_data = self.next_measurement(max(0.0, deadline - time.monotonic()))
                sensor_frame_id = sensor_data.frame

                # Drop old frames
                if sensor_frame_id < frame_id:
                    logger.debug(
                        f"Sensor {self.name}: dropping old frame {sensor_frame_id}, "
                        f"waiting for frame {frame_id}"
                    )
                    continue
                if sensor_frame_id > frame_id:
                    raise RuntimeError(
                        f"Sensor {self.name}: expected frame {frame_id}, received {sensor_frame_id}"
                    )
                if not math.isclose(sensor_data.timestamp, timestamp, rel_tol=0, abs_tol=1e-6):
                    raise RuntimeError(
                        f"Sensor {self.name} frame {frame_id}: measurement timestamp "
                        f"{sensor_data.timestamp} differs from world timestamp {timestamp}"
                    )

                # Ensure target path exists
                os.makedirs(self.save_dir, exist_ok=True)

                # Save data and get additional info (pass sensor_data for frame naming)
                save_result = self.save_to_disk_impl(self.save_dir, sensor_data)

                if not isinstance(save_result, dict) or not save_result.get('success') or not save_result.get('file'):
                    detail = save_result.get('error', 'no saved observation') if isinstance(save_result, dict) else save_result
                    raise OSError(f"Sensor {self.name} failed to save frame {frame_id}: {detail}")

                # Save sensor pose
                pose = self.convert_pose(sensor_data.transform)
                self.save_pose(frame_id, sensor_data.timestamp, pose)
                self._first_frame = False

                # Prepare return info
                result = {
                    'type': 'sensor',
                    'name': self.name,
                    'sensor_type': self.sensor_type,
                    'pose': pose.to_dict(),
                    'timestamp': sensor_data.timestamp
                }

                # Add sensor-specific info from save_to_disk_impl
                result.update(save_result)

                if debug:
                    self.print_debug_info(sensor_data.frame, sensor_data)

                return result

            except queue.Empty:
                # Queue timeout - sensor data not received within expected time
                # This can happen if:
                # 1. CARLA simulation is running slower than expected
                # 2. Sensor has stopped responding (destroyed or error)
                # 3. System I/O bottleneck preventing sensor data delivery
                # 4. Synchronous mode timing issues
                error_msg = (
                    f"Sensor {self.name} timeout waiting for frame {frame_id} ({self.measurement_timeout}s). "
                    f"Last received frame: {sensor_frame_id}. "
                    f"Possible causes: CARLA running too slow, sensor stopped responding, or system I/O bottleneck."
                )
                logger.error(error_msg)
                raise TimeoutError(error_msg)

    def save_to_disk_impl(self, save_dir, sensor_data) -> dict:
        """
        Save sensor data implementation (to be overridden by subclasses)

        Args:
            save_dir: Directory to save data
            sensor_data: Sensor data from CARLA (contains sensor_data.frame for file naming)

        Returns:
            dict: Save result with success status and relative filename
        """
        raise NotImplementedError

    def print_debug_info(self, data_frame_id, sensor_data):
        logger.debug(
            f"Parent uid: {self.parent.uid}, Frame: {data_frame_id}, "
            f"uid={self.uid}, data: {sensor_data}"
        )

    def get_save_dir(self):
        return self.save_dir

    def is_first_frame(self):
        return self._first_frame

    def save_pose(self, frame_id, timestamp, pose=None):
        """
        Save sensor pose data to CSV file using unified CSV utility.

        Args:
            frame_id: CARLA frame identifier
            timestamp: Simulation timestamp
        """
        pose_dict = (pose if pose is not None else self.get_transform()).to_dict()
        pose_dict.update({'frame': frame_id,
                          'timestamp': timestamp})

        csv_path = '{}/poses.csv'.format(self.save_dir)

        # Use unified CSV utility with error handling
        result = safe_append_to_csv(
            csv_path=csv_path,
            fieldnames=self.csv_fieldnames,
            data=pose_dict,
            is_first_write=self.is_first_frame(),
            logger_name=f"{self.__class__.__name__}_{self.uid}"
        )

        if not result['success']:
            raise OSError(f"Failed to save pose for {self.name} frame {frame_id}: {result['error']}")

    def save_sensor_metadata(self, save_dir, additional_metadata=None):
        """
        Save generic sensor metadata file

        Args:
            save_dir: Directory to save metadata
            additional_metadata: Dictionary with additional sensor-specific metadata
        """
        import json

        sensor_pose = self.get_transform()
        parent_pose = carla_transform_to_transform(self.parent.get_carla_transform())
        sensor_to_parent = Transform.create_transform_from_matrix(
            parent_pose.get_inverse_matrix() @ sensor_pose.get_matrix()
        )

        # Get CARLA actor ID
        carla_actor_id = self.get_actor_id()
        
        # Base metadata structure
        metadata = {
            'sensor_type': self.sensor_type,
            'sensor_id': self.name,
            'carla_actor_id': carla_actor_id,
            'parent_actor': getattr(self.parent, 'name', 'unknown'),
            'carla_blueprint': {
                'type': self.sensor_type,
                'attributes': dict(self.carla_actor.attributes)
            },
            'transform': {
                'relative_to_parent': sensor_to_parent.to_dict()
            },
            'parent_transform': parent_pose.to_dict(),
            'recording_info': {
                'first_frame': None,  # To be filled by subclasses
                'total_frames': None   # To be filled by subclasses
            },
            'data_structure': {
                'directory': save_dir,
                'poses_file': 'poses.csv',
                'metadata_file': 'sensor_metadata.json'
            }
        }

        # Add sensor-specific metadata
        if additional_metadata:
            metadata.update(additional_metadata)

        # Save metadata file
        metadata_path = '{}/sensor_metadata.json'.format(save_dir)
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2)
