import base64
import json
import math
import queue
import time
from pathlib import Path

import carla

from config.sensor_catalog import SUMMARY_TABLES
from recorder.sensor import Sensor


class V2XReceiver(Sensor):
    """An empty event and the absence of a callback are distinct observations."""

    # Silent radios have no frame marker. Allow callbacks to arrive after world.tick().
    callback_grace_seconds = 0.1

    def __init__(self, uid, name, base_save_dir, parent, carla_actor):
        super().__init__(uid, name, base_save_dir, parent, carla_actor)
        self.future_events = []
        self.summary_fieldnames = [
            "frame",
            "timestamp",
            "message_count",
            "avg_power",
            "min_power",
            "max_power",
        ]

    def save_to_disk(self, frame_id, timestamp, debug=False):
        directory = Path(self.save_dir)
        directory.mkdir(parents=True, exist_ok=True)
        available, self.future_events, current = self.future_events, [], []
        deadline = time.monotonic() + self.callback_grace_seconds
        while True:
            for event in available:
                if event.frame == frame_id:
                    current.append(event)
                elif event.frame > frame_id:
                    self.future_events.append(event)
                elif (directory / f"{event.frame:010d}.json").exists():
                    raise RuntimeError(
                        f"{self.name}: late V2X callback for published frame {event.frame}"
                    )
                # Earlier unsaved ticks include warm-up and intentionally skipped frames.
            timeout = 0 if current else max(0.0, deadline - time.monotonic())
            try:
                available = [self.next_measurement(timeout)]
            except queue.Empty:
                break
        result = self._save_events(directory, frame_id, timestamp, current)
        pose = (
            self.convert_pose(current[0].transform) if current else self.get_transform()
        )
        return self._finish_frame(frame_id, timestamp, pose, result)

    def save_to_disk_impl(self, save_dir, sensor_data):
        return self._save_events(
            Path(save_dir), sensor_data.frame, sensor_data.timestamp, [sensor_data]
        )

    def _save_events(self, directory, frame, timestamp, events):
        messages = []
        for event in events:
            if event.frame != frame or not math.isclose(
                event.timestamp, timestamp, rel_tol=0, abs_tol=1e-6
            ):
                raise ValueError(
                    f"{self.name}: inconsistent V2X clock at frame {frame}"
                )
            decoded = [self._decode_message(item) for item in event]
            if len(decoded) != event.get_message_count():
                raise ValueError(
                    f"{self.name}: inconsistent V2X message count at frame {frame}"
                )
            messages.extend(decoded)
        powers = [entry["power"] for entry in messages]
        filename = f"{frame:010d}.json"
        stamp = events[0].timestamp if events else timestamp
        clock = dict(frame=frame, timestamp=stamp)
        observation = "callback" if events else "no_callback_before_save"
        output = dict(
            clock,
            observation=observation,
            messages=messages,
            message_count=len(messages),
        )
        with (directory / filename).open("w", encoding="utf-8") as stream:
            json.dump(output, stream, indent=2, allow_nan=False)
        summary = dict(
            clock,
            message_count=len(messages),
            avg_power=sum(powers) / len(powers) if powers else 0.0,
            min_power=min(powers, default=0.0),
            max_power=max(powers, default=0.0),
        )
        path = directory / self.summary_file
        failure = f"{self.name}: could not write V2X summary"
        self._append_csv(path, self.summary_fieldnames, summary, failure=failure)
        if self._first_frame:
            self._save_metadata(directory)
        return {"success": True, "file": filename, "message_count": len(messages)}

    def _radio_metadata(
        self, save_dir, kind, description, structure, message_format, **extra
    ):
        channel = dict(
            transmit_power="dBm - Transmission power",
            receiver_sensitivity="dBm - Minimum receivable power",
            frequency_ghz="GHz - Operating frequency",
            filter_distance="meters - Maximum reception range",
            path_loss_model="Path loss calculation model",
            scenario="Environment type (urban/rural/highway)",
        )
        fmt = dict(
            file_extension="json", structure=structure, summary_file=self.summary_file
        )
        self._write_sensor_info(
            save_dir,
            kind,
            description=description,
            attributes=dict(self.carla_actor.attributes),
            data_format=fmt,
            message_format=message_format,
            channel_parameters=channel,
            **extra,
        )

    @staticmethod
    def _decode_message(item):
        content = item.get()["Message"]
        return dict(
            power=item.power, header=content["Header"], message=content["Message"]
        )


class V2XSensor(V2XReceiver):
    summary_file = SUMMARY_TABLES["sensor.other.v2x"]

    def _save_metadata(self, directory):
        self.save_v2x_metadata(directory)

    def save_v2x_metadata(self, save_dir):
        fields = dict(
            header=["Protocol Version", "Message ID", "Station ID"],
            message=["Generation Delta Time", "CAM Parameters"],
            power="received signal power in dBm",
        )
        self._radio_metadata(
            save_dir,
            "sensor.other.v2x",
            "V2X CAM (Cooperative Awareness Message) Sensor",
            "CAM messages per frame",
            fields,
            coordinate_system="WGS84_for_position_CARLA_for_dynamics",
        )


class CustomV2XSensor(V2XReceiver):
    summary_file = SUMMARY_TABLES["sensor.other.v2x_custom"]

    @classmethod
    def _decode_message(cls, item):
        message = super()._decode_message(item)
        raw = message["message"]["Bytes"]
        try:
            message["message"] = raw.decode("utf-8")
        except UnicodeDecodeError:
            message["message"] = base64.b64encode(raw).decode("ascii")
            message["encoding"] = "base64"
        return message

    def _save_metadata(self, directory):
        self.save_custom_v2x_metadata(directory)

    def send_text(self, message):
        payload, encoded = carla.CustomV2XBytes(), message.encode("utf-8")
        limit = payload.max_data_size()
        if len(encoded) > limit:
            raise ValueError(f"V2X payload is {len(encoded)} bytes; limit is {limit}")
        payload.set_bytes(encoded)
        self.carla_actor.send(payload)

    def save_custom_v2x_metadata(self, save_dir):
        fields = dict(
            header={"Station ID": "int - Sender station ID"},
            message="UTF-8 string or base64 when encoding=base64",
        )
        self._radio_metadata(
            save_dir,
            "sensor.other.v2x_custom",
            "V2X Custom Message Sensor",
            "Custom V2X messages per frame",
            fields,
            notes="Custom V2X requires explicit send() calls to transmit messages",
        )
