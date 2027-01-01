import logging
import os
from datetime import datetime
from itertools import pairwise

import carla

from core.csv_utils import safe_append_to_csv
from core.geometry import POSE_FIELDS
from recorder.actor import Actor, RecordingRig

logger = logging.getLogger(__name__)
_CONTROL_FIELDS = ("throttle", "brake", "steer", "reverse", "gear")

_KINEMATICS = ("speed", "vx", "vy", "vz", "ax", "ay", "az")
_STATUS_FIELDS = ["frame", "timestamp", *POSE_FIELDS, *_KINEMATICS, *_CONTROL_FIELDS]

try:
    from recorder.agents.navigation.basic_agent import BasicAgent
except ImportError:
    # A wheel-only client can still use Traffic Manager or parked vehicles.
    def BasicAgent(*args, **kwargs):
        from recorder.agents.navigation.basic_agent import BasicAgent as Agent

        return Agent(*args, **kwargs)


class OtherVehicle(Actor):
    """Background traffic has no per-vehicle files or manual controls."""

    def __init__(self, uid, name: str, base_save_dir: str, carla_actor: carla.Vehicle):
        super().__init__(uid, name, None, carla_actor)
        self.vehicle_type = carla_actor.type_id
        self.save_dir = f"{base_save_dir}/{self.vehicle_type}_{self.get_uid()}"
        self.first_tick, self.auto_pilot, self.vehicle_agent = True, True, None

    def get_type_id(self):
        return "others.other_vehicle"

    def control_step(self):
        """Traffic Manager handles autopilot after batch activation."""


class Vehicle(RecordingRig, Actor):
    rig_type, v2x_type = "vehicle", "VEHICLE"

    def __init__(
        self,
        uid,
        name: str,
        base_save_dir: str,
        carla_actor: carla.Vehicle,
        route_config=None,
    ):
        super().__init__(uid, name, None, carla_actor)
        self.vehicle_type = carla_actor.type_id
        self._init_rig(base_save_dir, logger)
        self.first_tick, self.route_config = True, route_config
        self.use_auto_pilot = (
            route_config is None or route_config.get("mode") == "disabled"
        )
        self.vehicle_agent = self._loop_plan = None
        if not self.use_auto_pilot:
            self._setup_route()

    def _setup_route(self):
        route = self.route_config
        if (
            route.get("mode", "strict") != "strict"
            or len(route.get("waypoints", [])) < 2
        ):
            raise ValueError(
                f"Vehicle {self.name!r} requires a strict route with at least two waypoints"
            )
        self.vehicle_agent = BasicAgent(
            self.carla_actor, target_speed=route.get("speed_kmh", 20)
        )
        planner = self.vehicle_agent.get_global_planner()
        locations = [carla.Location(**point) for point in route["waypoints"]]
        if route.get("loop"):
            locations.append(locations[0])
        plan = []
        for index, (start, end) in enumerate(pairwise(locations), 1):
            segment = planner.trace_route(start, end)
            if not segment:
                raise ValueError(
                    f"Vehicle {self.name!r} has no route for segment {index}"
                )
            plan.extend(segment[1:] if plan else segment)
        if len(plan) < 2:
            raise ValueError(f"Vehicle {self.name!r} has no drivable route")
        self.vehicle_agent.set_global_plan(plan, clean_queue=True)
        self._loop_plan = plan if route.get("loop") else None
        logger.info(
            "Vehicle '%s' configured with route: %d waypoints expanded to %d road waypoints%s",
            self.name,
            len(route["waypoints"]),
            len(plan),
            " (LOOP)" if self._loop_plan else "",
        )

    def get_carla_bbox(self):
        return self.carla_actor.bounding_box

    def get_control(self):
        return self.carla_actor.get_control()

    @staticmethod
    def vehicle_control_to_dict(vehicle_control: carla.VehicleControl) -> dict:
        return {field: getattr(vehicle_control, field) for field in _CONTROL_FIELDS}

    def save_to_disk(self, frame_id, timestamp, debug=False):
        os.makedirs(self.save_dir, exist_ok=True)
        if self.first_tick:
            self.save_vehicle_info()
        csv_line = dict(
            frame=frame_id,
            timestamp=timestamp,
            speed=self.get_speed(),
            **self.get_acceleration().to_dict(prefix="a"),
            **self.get_velocity().to_dict(prefix="v"),
            **self.get_transform().to_dict(),
            **self.vehicle_control_to_dict(self.get_control()),
        )
        path = os.path.join(self.save_dir, "vehicle_status.csv")
        result = safe_append_to_csv(
            path, _STATUS_FIELDS, csv_line, self.first_tick, __name__
        )
        if not result["success"]:
            raise OSError(f"{self.name} frame {frame_id}: {result['error']}")
        self.first_tick = False
        if debug:
            logger.debug(f"Vehicle status recorded: uid={self.uid} name={self.name}")
        return dict(type="vehicle", name=self.name, vehicle_state=csv_line)

    def save_vehicle_info(self):
        """Write static blueprint identity and local right-handed bounds, including box offset."""
        actor_id = self.get_actor_id()
        corners = self.get_carla_bbox().get_local_vertices()
        bounds = dict(
            x_min=min(p.x for p in corners),
            x_max=max(p.x for p in corners),
            y_min=min(-p.y for p in corners),
            y_max=max(-p.y for p in corners),
        )
        metadata = dict(
            vehicle_type=self.vehicle_type,
            vehicle_name=self.name,
            carla_actor_id=actor_id,
            uid=self.uid,
            created_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            footprint_xy_m=bounds,
        )
        self._write_rig_metadata(metadata, f"CARLA ID: {actor_id}")

    def control_step(self):
        self._send_v2x_messages()
        if self.route_config is not None and not self.use_auto_pilot:
            if self._loop_plan and self.vehicle_agent.done():
                self.vehicle_agent.set_global_plan(self._loop_plan)
            self.carla_actor.apply_control(self.vehicle_agent.run_step())
