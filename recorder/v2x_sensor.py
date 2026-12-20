"""Write CARLA 1.0 V2X reception events in their originating simulation frame."""

import base64
import json
import math
import queue
import time
from pathlib import Path

import carla

from config.sensor_catalog import SUMMARY_TABLES

from core.csv_utils import safe_append_to_csv
from recorder.sensor import Sensor


class V2XReceiver(Sensor):
    """An empty event and the absence of a callback are distinct observations."""

    # CARLA streams asynchronously after world.tick(). A silent radio never
    # sends an end-of-frame marker, so close its observation after a wall-clock grace period.
    callback_grace_seconds = 0.1

    def __init__(self, uid, name, base_save_dir, parent, carla_actor):
        super().__init__(uid, name, base_save_dir, parent, carla_actor)
        self.future_events = []
        self.summary_fieldnames = ['frame', 'timestamp', 'message_count', 'avg_power', 'min_power', 'max_power']

    def save_to_disk(self, frame_id, timestamp, debug=False):
        directory = Path(self.save_dir)
        directory.mkdir(parents=True, exist_ok=True)
        available = self.future_events
        self.future_events = []
        current = []
        deadline = time.monotonic() + self.callback_grace_seconds
        while True:
            for event in available:
                if event.frame == frame_id:
                    current.append(event)
                elif event.frame > frame_id:
                    self.future_events.append(event)
                elif (directory / f'{event.frame:010d}.json').exists():
                    raise RuntimeError(f"{self.name}: late V2X callback for published frame {event.frame}")
                # Earlier unsaved ticks include warm-up and intentionally skipped frames.
            try:
                timeout = 0 if current else max(0.0, deadline - time.monotonic())
                available = [self.next_measurement(timeout)]
            except queue.Empty:
                break

        result = self._save_events(directory, frame_id, timestamp, current)
        pose = self.convert_pose(current[0].transform) if current else self.get_transform()
        self.save_pose(frame_id, timestamp, pose)
        self._first_frame = False
        return {
            'type': 'sensor', 'name': self.name, 'sensor_type': self.sensor_type,
            'pose': pose.to_dict(), 'timestamp': timestamp, **result,
        }

    def save_to_disk_impl(self, save_dir, sensor_data):
        return self._save_events(Path(save_dir), sensor_data.frame, sensor_data.timestamp, [sensor_data])

    def _save_events(self, directory, frame, timestamp, events):
        messages = []
        for event in events:
            if event.frame != frame or not math.isclose(event.timestamp, timestamp, rel_tol=0, abs_tol=1e-6):
                raise ValueError(f"{self.name}: inconsistent V2X clock at frame {frame}")
            decoded = [self._decode_message(item) for item in event]
            if len(decoded) != event.get_message_count():
                raise ValueError(f"{self.name}: inconsistent V2X message count at frame {frame}")
            messages.extend(decoded)
        powers = [entry['power'] for entry in messages]
        filename = f'{frame:010d}.json'
        output = {
            'frame': frame, 'timestamp': events[0].timestamp if events else timestamp,
            'observation': 'callback' if events else 'no_callback_before_save',
            'messages': messages, 'message_count': len(messages),
        }
        with (directory / filename).open('w', encoding='utf-8') as stream:
            json.dump(output, stream, indent=2, allow_nan=False)
        summary = {
            'frame': frame, 'timestamp': output['timestamp'], 'message_count': len(messages),
            'avg_power': sum(powers) / len(powers) if powers else 0.0,
            'min_power': min(powers, default=0.0), 'max_power': max(powers, default=0.0),
        }
        result = safe_append_to_csv(
            str(directory / self.summary_file), self.summary_fieldnames, summary,
            is_first_write=self._first_frame, logger_name=f"{self.__class__.__name__}_{self.uid}",
        )
        if not result['success']:
            raise OSError(f"{self.name}: could not write V2X summary: {result['error']}")
        if self._first_frame:
            self._save_metadata(directory)
        return {'success': True, 'file': filename, 'message_count': len(messages)}


class V2XSensor(V2XReceiver):
    summary_file = SUMMARY_TABLES['sensor.other.v2x']

    @staticmethod
    def _decode_message(item):
        content = item.get()['Message']
        return {'power': item.power, 'header': content['Header'], 'message': content['Message']}

    def _save_metadata(self, directory):
        self.save_v2x_metadata(directory)

    def save_v2x_metadata(self, save_dir):
        """Save V2X CAM sensor metadata"""
        # Get CARLA actor ID
        carla_actor_id = self.get_actor_id()
        
        metadata = {
            'sensor_type': 'sensor.other.v2x',
            'sensor_id': self.name,
            'carla_actor_id': carla_actor_id,
            'description': 'V2X CAM (Cooperative Awareness Message) Sensor',
            'attributes': dict(self.carla_actor.attributes),
            'data_format': {
                'file_extension': 'json',
                'structure': 'CAM messages per frame',
                'summary_file': self.summary_file
            },
            'message_format': {
                'header': ['Protocol Version', 'Message ID', 'Station ID'],
                'message': ['Generation Delta Time', 'CAM Parameters'],
                'power': 'received signal power in dBm',
            },
            'channel_parameters': {
                'transmit_power': 'dBm - Transmission power',
                'receiver_sensitivity': 'dBm - Minimum receivable power',
                'frequency_ghz': 'GHz - Operating frequency',
                'filter_distance': 'meters - Maximum reception range',
                'path_loss_model': 'Path loss calculation model',
                'scenario': 'Environment type (urban/rural/highway)'
            },
            'coordinate_system': 'WGS84_for_position_CARLA_for_dynamics'
        }

        with open('{}/sensor_metadata.json'.format(save_dir), 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2)


class CustomV2XSensor(V2XReceiver):
    summary_file = SUMMARY_TABLES['sensor.other.v2x_custom']

    @staticmethod
    def _decode_message(item):
        content = item.get()['Message']
        raw = content['Message']['Bytes']
        try:
            message = {'message': raw.decode('utf-8')}
        except UnicodeDecodeError:
            message = {'message': base64.b64encode(raw).decode('ascii'), 'encoding': 'base64'}
        return {'power': item.power, 'header': content['Header'], **message}

    def _save_metadata(self, directory):
        self.save_custom_v2x_metadata(directory)

    def send_text(self, message):
        payload = carla.CustomV2XBytes()
        encoded = message.encode('utf-8')
        if len(encoded) > payload.max_data_size():
            raise ValueError(f"V2X payload is {len(encoded)} bytes; limit is {payload.max_data_size()}")
        payload.set_bytes(encoded)
        self.carla_actor.send(payload)

    def save_custom_v2x_metadata(self, save_dir):
        """Save Custom V2X sensor metadata"""
        # Get CARLA actor ID
        carla_actor_id = self.get_actor_id()
        
        metadata = {
            'sensor_type': 'sensor.other.v2x_custom',
            'sensor_id': self.name,
            'carla_actor_id': carla_actor_id,
            'description': 'V2X Custom Message Sensor',
            'attributes': dict(self.carla_actor.attributes),
            'data_format': {
                'file_extension': 'json',
                'structure': 'Custom V2X messages per frame',
                'summary_file': self.summary_file
            },
            'message_format': {
                'header': {
                    'Station ID': 'int - Sender station ID'
                },
                'message': 'UTF-8 string or base64 when encoding=base64'
            },
            'channel_parameters': {
                'transmit_power': 'dBm - Transmission power',
                'receiver_sensitivity': 'dBm - Minimum receivable power',
                'frequency_ghz': 'GHz - Operating frequency',
                'filter_distance': 'meters - Maximum reception range',
                'path_loss_model': 'Path loss calculation model',
                'scenario': 'Environment type (urban/rural/highway)'
            },
            'notes': 'Custom V2X requires explicit send() calls to transmit messages'
        }

        with open('{}/sensor_metadata.json'.format(save_dir), 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2)
