#!/usr/bin/python3
"""
Index Manager for CARLA Dataset Recording

This module manages index generation during data recording, creating unified
indices for efficient data querying and access.

Generated index files:
- dataset_info.json: Dataset metadata
- master_index.csv: Global frame-level index
- {actor_name}/sensor_index.csv: Per-actor sensor index
- others.world_X/objects_index.csv: World objects index
"""

import os
import io
import hashlib
from pathlib import Path
import csv
import logging
import math
from collections import Counter
from typing import Dict, Any
from datetime import datetime

from config.config_manager import with_actor_names
from config.sensor_catalog import RT_TYPES
from core.frame_sources import SOURCE_INDEX, frame_source
from core.index_checkpoint import interrupted_status, write_manifest

logger = logging.getLogger(__name__)


class IndexManager:
    """
    Manages index generation during dataset recording.

    Collects frame information during recording and generates multiple
    index files to facilitate data querying and access.
    """

    def __init__(self, base_save_dir: str, config: Dict[str, Any]):
        """
        Initialize IndexManager.

        Args:
            base_save_dir: Base directory for saving dataset
            config: Recording configuration dictionary
        """
        self.base_save_dir = base_save_dir
        self.config = with_actor_names(config)
        self.start_time = datetime.now()

        # Storage for index data
        self.expected_sensors = {f"{actor['name']}/{sensor['name']}"
                                 for actor in self.config.get('actors', [])
                                 for sensor in actor.get('sensors', [])}
        self.sensor_observations = Counter(dict.fromkeys(sorted(self.expected_sensors), 0))
        self.master_index_data = []  # Global frame index
        self.actor_index_data = {}   # Per-actor index data
        self.world_index_data = []   # World objects index
        self.source_rows = []

        self.segment_frames = config.get('recording', {}).get('index_segment_frames', 200)
        self._previous = None
        self._start_stamp = None
        self._flush_failed = False
        self._columns = {}
        self._hashes = {}
        self.queue_peaks = dict

        # Metadata
        self.dataset_metadata = {
            'dataset_name': os.path.basename(base_save_dir),
            'created_at': self.start_time.strftime('%Y-%m-%d %H:%M:%S'),
            'map': config.get('recording', {}).get('map', 'unknown'),
            'weather': config.get('recording', {}).get('weather', 'default'),
            'frame_rate': 1.0 / config.get('world_settings', {}).get('fixed_delta_seconds', 0.1),
            'frame_step': config.get('recording', {}).get('frame_step', 1),
            'complete_frame_groups': 0, 'total_frames': 0, 'last_complete_frame': None,
            'duration_seconds': 0.0, 'sensor_observations': dict(self.sensor_observations),
            'index_checkpoint': {'version': 1, 'segment_frames': self.segment_frames,
                                 'segments': 0, 'peak_buffered_frames': 0, 'files': {}},
            'actors': {},
            'sensors': {}
        }

        # Extract actor and sensor info from config
        self._extract_metadata_from_config()

        logger.info(f"IndexManager initialized for dataset: {self.dataset_metadata['dataset_name']}")

    def _extract_metadata_from_config(self):
        """Extract actor and sensor metadata from configuration."""
        actors_config = self.config.get('actors', [])
        name_counts = Counter(sensor.get('name', 'unknown') for actor in actors_config
                              for sensor in actor.get('sensors', []))

        for actor_cfg in actors_config:
            actor_name = actor_cfg['name']
            actor_type = actor_cfg.get('type', 'unknown')

            # Add actor info
            self.dataset_metadata['actors'][actor_name] = {
                'type': actor_type,
                'role': actor_cfg.get('role', 'unknown')
            }

            # Add sensors info
            sensors = actor_cfg.get('sensors', [])
            for sensor_cfg in sensors:
                sensor_name = sensor_cfg.get('name', 'unknown')
                sensor_type = sensor_cfg.get('type', 'unknown')

                key = f'{actor_name}/{sensor_name}' if name_counts[sensor_name] > 1 else sensor_name
                entry = {'parent': actor_name, 'type': sensor_type}
                self.dataset_metadata['sensors'][key] = entry

                if sensor_type.startswith('sensor.camera'):
                    entry['width'] = sensor_cfg.get('image_size_x', 800)
                    entry['height'] = sensor_cfg.get('image_size_y', 600)
                    if sensor_type in RT_TYPES:
                        entry['camera_model'] = sensor_cfg.get('camera_model', 'perspective')
                    # With explicit intrinsics, the ray-traced lens derives coverage from the lens model.
                    if sensor_type not in RT_TYPES or float(sensor_cfg.get('fx', 0)) <= 0:
                        entry['fov'] = sensor_cfg.get('fov', 90.0)
                elif sensor_type == 'sensor.lidar.hss_lidar':
                    for key in ('channels', 'range', 'horizontal_fov', 'horizontal_resolution',
                                'rotation_frequency', 'upper_fov', 'lower_fov'):
                        if key in sensor_cfg:
                            entry[key] = sensor_cfg[key]
                elif sensor_type.startswith('sensor.lidar'):
                    entry.update({
                        'channels': sensor_cfg.get('channels', 64),
                        'range': sensor_cfg.get('range', 100.0),
                        'points_per_second': sensor_cfg.get('points_per_second', 100000),
                    })

    def collect_frame_info(self, frame_id: int, timestamp: float, actors_info: Dict[str, Any]):
        """
        Collect information for a single frame.

        Args:
            frame_id: Absolute CARLA frame ID
            timestamp: Simulation timestamp
            actors_info: Dictionary containing save information from all actors
                Format: {
                    'actor_name': {
                        'type': 'vehicle|sensor|world',
                        'sensors': {
                            'sensor_name': {
                                'file': 'path/to/file',
                                'pose': {'x': ..., 'y': ..., ...},
                                'points_count': 12345,  # for lidar
                                ...
                            }
                        },
                        'vehicle_state': {...},  # for vehicles
                        'objects_count': 27,  # for world
                        ...
                    }
                }
        """
        if not math.isfinite(timestamp):
            raise ValueError(f"Frame {frame_id}: non-finite simulation timestamp {timestamp}")
        settings = self.config.get('world_settings', {})
        if self._flush_failed:
            raise RuntimeError('Index commit failed, refusing additional frames')
        previous = self._previous
        if previous is not None and settings.get('synchronous_mode'):
            step = self.config['recording']['frame_step']
            elapsed = timestamp - previous['timestamp']
            expected = step * settings['fixed_delta_seconds']
            if frame_id != previous['frame'] + step or not math.isclose(elapsed, expected, abs_tol=1e-5):
                raise ValueError(f"Frame {frame_id} at {timestamp}: expected {step} world steps "
                                 f"({expected} s) after frame {previous['frame']} at {previous['timestamp']}")
        master_entry = {
            'frame': frame_id,
            'timestamp': timestamp,
            'wall_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]
        }
        vehicle_rows = {}
        world_rows = []
        for actor_name, actor_info in actors_info.items():
            actor_type = actor_info.get('type')
            if actor_type == 'sensor':
                master_entry[f'has_{actor_name}'] = actor_info.get('file') is not None
            elif actor_type in ('vehicle', 'infrastructure'):
                master_entry[f'has_{actor_name}'] = True
            elif actor_type == 'world':
                master_entry[f'has_{actor_name}_objects'] = actor_info.get('objects_count', 0) > 0

            if actor_type in ('vehicle', 'infrastructure') or actor_name.startswith(('vehicle_', 'ego')):
                vehicle_rows[actor_name] = self._vehicle_row(frame_id, timestamp, actor_info)
            elif actor_type == 'world':
                world_rows.append(self._world_row(frame_id, timestamp, actor_info))

        observed = {f'{parent}/{sensor}' for parent, actor in actors_info.items()
                    for sensor, observation in actor.get('sensors', {}).items() if observation.get('file')}
        missing = self.expected_sensors - observed
        if missing:
            raise ValueError(f"Frame {frame_id}: missing indexed observations {sorted(missing)}")

        # Finalize can run after a failure. Only publish rows for complete frames.
        if 'capture_endpoint' in self.dataset_metadata:
            root = Path(self.base_save_dir)
            files = (root / parent / sensor / observation[field]
                     for parent, actor in actors_info.items()
                     for sensor, observation in actor.get('sensors', {}).items()
                     for field in ('file', 'raw_file') if observation.get(field))
            self.source_rows.append(frame_source(root, self.dataset_metadata, frame_id, timestamp, files))
        for actor_name, row in vehicle_rows.items():
            self.actor_index_data.setdefault(actor_name, []).append(row)
        self.world_index_data.extend(world_rows)
        self.sensor_observations.update(observed)
        self.master_index_data.append(master_entry)
        if self._previous is None:
            self._start_stamp = timestamp
        self._previous = master_entry
        if len(self.master_index_data) >= self.segment_frames:
            self._flush_segment()

    def _vehicle_row(self, frame_id: int, timestamp: float,
                     actor_info: Dict[str, Any]):
        """
        Collect index data for a vehicle and its sensors.

        Args:
            frame_id: Absolute CARLA frame ID
            timestamp: Timestamp
            actor_info: Actor information dictionary
        """
        index_entry = {
            'frame': frame_id,
            'timestamp': timestamp
        }

        # Add sensor data
        sensors_info = actor_info.get('sensors', {})
        for sensor_name, sensor_info in sensors_info.items():
            for field in ('file', 'raw_file', 'raw_sha256', 'points_count', 'event_count',
                          'detection_count', 'message_count'):
                if field in sensor_info:
                    column = f'{sensor_name}_{field}'
                    if column in index_entry:
                        raise ValueError(f'Frame {frame_id}: duplicate sensor_index.csv column {column}')
                    index_entry[column] = sensor_info[field]

        # Vehicle state is stored in vehicle_status.csv
        # No need to duplicate in sensor_index.csv

        return index_entry

    def _world_row(self, frame_id: int, timestamp: float, actor_info: Dict[str, Any]):
        """Collect index data for world objects."""
        return {
            'frame': frame_id,
            'timestamp': timestamp,
            'pkl_file': actor_info.get('file', ''),
            'object_count': actor_info.get('objects_count', 0),
            'vehicle_count': actor_info.get('vehicle_count', 0),
            'pedestrian_count': actor_info.get('pedestrian_count', 0),
            'static_count': actor_info.get('static_count', 0)
        }

    def _append_rows(self, relative, rows):
        """Append a single table. Only the manifest can make the new bytes visible."""
        path = Path(self.base_save_dir) / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        previous = self.dataset_metadata['index_checkpoint']['files'].get(relative)
        if previous is None:
            self._columns[relative] = sorted({k for row in rows for k in row})
            self._hashes[relative] = hashlib.sha256()
        buffer = io.StringIO(newline='')
        writer = csv.DictWriter(buffer, fieldnames=self._columns[relative])
        if previous is None:
            writer.writeheader()
        writer.writerows(rows)
        data = buffer.getvalue().encode('utf-8')
        with path.open('ab' if previous else 'xb') as stream:
            if previous and stream.tell() != previous['bytes']:
                raise ValueError(f'{path}: index size changed outside the recorder')
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
            length = stream.tell()
        self._hashes[relative].update(data)
        return {'bytes': length, 'sha256': self._hashes[relative].hexdigest()}

    def _flush_segment(self):
        if not self.master_index_data or self._flush_failed:
            return
        # A failed append may leave a partial CSV row. Never retry in-place in
        # finalize(), and never count this segment in an error publication.
        self._flush_failed = True
        rows = len(self.master_index_data)
        tables = {f'{name}/sensor_index.csv': data for name, data in self.actor_index_data.items()}
        if self.world_index_data:
            tables['others.world_0/objects_index.csv'] = self.world_index_data
        if self.source_rows:
            tables[SOURCE_INDEX] = self.source_rows
        tables['master_index.csv'] = self.master_index_data
        checkpoint = self.dataset_metadata['index_checkpoint']
        if checkpoint['segments'] and tables.keys() != checkpoint['files'].keys():
            raise ValueError('Indexed actors changed between segments')
        if any(len(data) != rows for data in tables.values()):
            raise ValueError('Inconsistent frame counts in index segment')
        files = {name: self._append_rows(name, data) for name, data in tables.items()}
        last = self.master_index_data[-1]
        total = self.dataset_metadata['complete_frame_groups'] + rows
        state = dict(checkpoint, segments=checkpoint['segments'] + 1, files=files,
                     peak_buffered_frames=max(checkpoint['peak_buffered_frames'], rows),
                     last_segment_first_frame=self.master_index_data[0]['frame'], last_segment_groups=rows)
        self.publish_run(index_checkpoint=state, complete_frame_groups=total, total_frames=total,
                         last_complete_frame=last['frame'], duration_seconds=last['timestamp'] - self._start_stamp,
                         sensor_observations=dict(self.sensor_observations), sensor_queue_peaks=self.queue_peaks())
        self.master_index_data.clear()
        self.actor_index_data.clear()
        self.world_index_data.clear()
        self.source_rows.clear()
        self._flush_failed = False
        logger.info("Committed index segment %d through frame %d (%d groups)",
                    state['segments'], last['frame'], total)

    def finalize(self):
        """Publish a short tail on normal completion or graceful interruption."""
        self._flush_segment()
        if not self.dataset_metadata['complete_frame_groups'] and not self._flush_failed:
            self.publish_run()

    def publish_run(self, **fields):
        """Publish only committed counts, even if a later segment failed midway."""
        if fields.get('status') == 'complete':
            recording = self.config['recording']
            expected = len(range(0, recording['frame_total'], recording['frame_step']))
            if self._flush_failed or self.dataset_metadata['complete_frame_groups'] != expected:
                raise ValueError(f'Cannot complete recording without all {expected} groups')
        if fields.get('status') in ('partial', 'failed'):
            # A failed session may have committed a readable prefix before the error.
            fields['status'] = interrupted_status(self.dataset_metadata)
        metadata = dict(self.dataset_metadata, **fields)
        write_manifest(self.base_save_dir, metadata)
        self.dataset_metadata = metadata
        return metadata
