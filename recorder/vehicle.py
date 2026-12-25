#!/usr/bin/python3
import copy
import json
from itertools import pairwise
import os
import logging
import carla

from core.csv_utils import safe_append_to_csv
from recorder.actor import Actor
from recorder.agents.navigation.basic_agent import BasicAgent

# Get logger instance
logger = logging.getLogger(__name__)


class OtherVehicle(Actor):
    def __init__(self,
                 uid,
                 name: str,
                 base_save_dir: str,
                 carla_actor: carla.Vehicle):
        super().__init__(uid=uid, name=name, parent=None, carla_actor=carla_actor)
        self.vehicle_type = copy.deepcopy(carla_actor.type_id)
        self.save_dir = '{}/{}_{}'.format(base_save_dir, self.vehicle_type, self.get_uid())
        self.first_tick = True
        # For vehicle control
        self.auto_pilot = True
        self.vehicle_agent = None

    def get_type_id(self):
        return 'others.other_vehicle'

    def save_to_disk(self, frame_id, timestamp, debug=False):
        """
        Other vehicle not saving data

        Args:
            frame_id: Absolute CARLA frame ID
            timestamp: Timestamp
            debug: Debug flag
        """
        return

    def get_save_dir(self):
        return self.save_dir

    def control_step(self):
        """
        Control step for other vehicles.

        Autopilot is already enabled during batch spawn via SetAutopilot command.
        Traffic Manager automatically controls these vehicles, no manual
        intervention needed.
        """
        pass


class Vehicle(Actor):
    def __init__(self,
                 uid,
                 name: str,
                 base_save_dir: str,
                 carla_actor: carla.Vehicle,
                 route_config=None):
        super().__init__(uid=uid, name=name, parent=None, carla_actor=carla_actor)
        self.vehicle_type = copy.deepcopy(carla_actor.type_id)
        self.save_dir = '{}/{}'.format(base_save_dir, self.name)
        self.first_tick = True

        self.route_config = route_config
        self.use_auto_pilot = route_config is None or route_config.get('mode') == 'disabled'
        self.vehicle_agent = None
        self._loop_plan = None
        if not self.use_auto_pilot:
            self._setup_route()

        # V2X Custom sensors for message broadcasting (like Infrastructure)
        self.v2x_custom_sensors = []
        self._control_step_count = 0

    def _setup_route(self):
        """Build the strict route once with the agent's CARLA topology planner."""
        route = self.route_config
        if route.get('mode', 'strict') != 'strict' or len(route.get('waypoints', [])) < 2:
            raise ValueError(f"Vehicle {self.name!r} requires a strict route with at least two waypoints")

        self.vehicle_agent = BasicAgent(self.carla_actor, target_speed=route.get('speed_kmh', 20))
        planner = self.vehicle_agent.get_global_planner()
        locations = [carla.Location(**point) for point in route['waypoints']]
        if route.get('loop'):
            locations.append(locations[0])

        plan = []
        for index, (start, end) in enumerate(pairwise(locations)):
            segment = planner.trace_route(start, end)
            if not segment:
                raise ValueError(f"Vehicle {self.name!r} has no route for segment {index + 1}")
            plan.extend(segment[1:] if plan else segment)
        if len(plan) < 2:
            raise ValueError(f"Vehicle {self.name!r} has no drivable route")
        self.vehicle_agent.set_global_plan(plan, clean_queue=True)
        if route.get('loop'):
            self._loop_plan = plan
        logger.info("Vehicle '%s' configured with route: %d waypoints expanded to %d road waypoints%s",
                    self.name, len(route['waypoints']), len(plan), " (LOOP)" if self._loop_plan else "")

    def get_save_dir(self):
        return self.save_dir

    def get_carla_bbox(self):
        return self.carla_actor.bounding_box

    def get_carla_transform(self):
        return self.carla_actor.get_transform()

    def get_control(self):
        """
        Get vehicle control command.
        :return: vehicle control command.
        """
        return self.carla_actor.get_control()

    @staticmethod
    def vehicle_control_to_dict(vehicle_control: carla.VehicleControl) -> dict:
        return {'throttle': vehicle_control.throttle,
                'brake': vehicle_control.brake,
                'steer': vehicle_control.steer,
                'reverse': vehicle_control.reverse,
                'gear': vehicle_control.gear}

    def save_to_disk(self, frame_id, timestamp, debug=False):
        """
        Save vehicle state to disk

        Args:
            frame_id: Absolute CARLA frame ID (for file naming)
            timestamp: Timestamp
            debug: Debug flag

        Returns:
            dict: Vehicle state information
        """
        os.makedirs(self.save_dir, exist_ok=True)
        fieldnames = ['frame',
                      'timestamp',
                      'x', 'y', 'z',
                      'roll', 'pitch', 'yaw',
                      'speed',
                      'vx', 'vy', 'vz',
                      'ax', 'ay', 'az',
                      'throttle', 'brake',
                      'steer', 'reverse', 'gear']

        if self.first_tick:
            self.save_vehicle_info()

        # Save vehicle status to csv file
        try:
            csv_line = {'frame': frame_id,
                        'timestamp': timestamp,
                        'speed': self.get_speed()}
            csv_line.update(self.get_acceleration().to_dict(prefix='a'))
            csv_line.update(self.get_velocity().to_dict(prefix='v'))
            csv_line.update(self.get_transform().to_dict())
            csv_line.update(self.vehicle_control_to_dict(self.get_control()))

            result = safe_append_to_csv(os.path.join(self.save_dir, 'vehicle_status.csv'),
                                        fieldnames, csv_line, self.first_tick, __name__)
            if not result['success']:
                raise OSError(f"{self.name} frame {frame_id}: {result['error']}")
            self.first_tick = False

            if debug:
                logger.debug(f"Vehicle status recorded: uid={self.uid} name={self.name}")

            # Prepare return info
            return {
                'type': 'vehicle',
                'name': self.name,
                'vehicle_state': csv_line
            }

        except IOError as e:
            logger.error(f"Failed to write vehicle status to {self.save_dir}: {e}")
            raise
        except Exception as e:
            logger.exception(f"Unexpected error saving vehicle {self.uid} status: {e}")
            raise

    def save_vehicle_info(self):
        """
        Save vehicle metadata information to disk.

        Saves static vehicle properties to vehicle_metadata.json including:
        - Vehicle type (CARLA blueprint type)
        - Vehicle name
        - CARLA actor ID
        - UID (internal identifier)
        - Creation timestamp

        This metadata file is created once when the vehicle first saves data.
        """
        from datetime import datetime
        
        os.makedirs(self.save_dir, exist_ok=True)
        
        # Get CARLA actor ID
        carla_actor_id = self.get_actor_id()
        
        # Prepare metadata
        metadata = {
            'vehicle_type': self.vehicle_type,
            'vehicle_name': self.name,
            'carla_actor_id': carla_actor_id,
            'uid': self.uid,
            'created_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        # Local right-handed bounds in metres, including the blueprint's box offset.
        corners = self.get_carla_bbox().get_local_vertices()
        metadata['footprint_xy_m'] = {
            'x_min': min(p.x for p in corners), 'x_max': max(p.x for p in corners),
            'y_min': min(-p.y for p in corners), 'y_max': max(-p.y for p in corners),
        }
        
        # Save metadata file
        metadata_path = '{}/vehicle_metadata.json'.format(self.save_dir)
        try:
            with open(metadata_path, 'w', encoding='utf-8') as f:
                json.dump(metadata, f, indent=2, ensure_ascii=False)
            logger.debug(f"Saved vehicle metadata for {self.name} (CARLA ID: {carla_actor_id})")
        except IOError as e:
            logger.error(f"Failed to write vehicle metadata to {metadata_path}: {e}")
            raise
        except Exception as e:
            logger.exception(f"Unexpected error saving vehicle metadata for {self.uid}: {e}")
            raise

    def register_v2x_sensor(self, v2x_sensor):
        """
        Register a V2X Custom sensor for message broadcasting.

        Registered sensors will be used to send V2X messages during control_step().
        Vehicles can register V2X Custom sensors for V2V (Vehicle-to-Vehicle)
        communication. Messages are sent automatically each frame before world.tick().

        Args:
            v2x_sensor: CustomV2XSensor object with carla_actor attribute
        """
        self.v2x_custom_sensors.append(v2x_sensor)
        logger.info(f"✓ Registered V2X sensor '{v2x_sensor.name}' to vehicle '{self.name}'")

    def _send_v2x_messages(self):
        """
        Send V2X Custom messages through registered sensors.

        Generates a JSON message containing vehicle position and broadcasts it
        through all registered V2X Custom sensors. This enables V2V communication
        where vehicles can exchange position information with nearby vehicles.

        Message Format:
            JSON string containing:
            - type: "VEHICLE"
            - name: Vehicle name
            - location: {x, y, z} coordinates in CARLA world

        This method is called automatically during control_step() before world.tick()
        to ensure messages are sent at the correct timing.
        """
        if not self.v2x_custom_sensors:
            return

        self._control_step_count += 1

        # Log every 10 calls to avoid log spam
        if self._control_step_count % 10 == 1:
            logger.info(f"Vehicle '{self.name}' sending V2X messages (count: {self._control_step_count})")

        # Generate message with vehicle position
        transform = self.carla_actor.get_transform()
        location = transform.location
        message_data = {
            "type": "VEHICLE",
            "name": self.name,
            "location": {
                "x": round(location.x, 3),
                "y": round(location.y, 3),
                "z": round(location.z, 3)
            }
        }
        message = json.dumps(message_data, separators=(',', ':'), ensure_ascii=False)

        # Send through all registered V2X Custom sensors
        for sensor in self.v2x_custom_sensors:
            try:
                sensor.send_text(message)
                if self._control_step_count % 10 == 1:
                    logger.info(f"✓ Vehicle '{self.name}' sent V2X message: {message[:60]}...")
            except Exception as exc:
                raise RuntimeError(f"{self.name}/{sensor.name}: V2X send failed: {exc}") from exc

    def control_step(self):
        """
        Execute one control step for the vehicle.

        This method is called before world.tick() to:
        1. Send V2X messages through registered sensors (if any)
        2. Execute vehicle control (route following or autopilot)

        Control priority:
        - If route is configured and autopilot is disabled: use route-following agent
        - Otherwise: rely on autopilot (set via Traffic Manager)

        Args:
            None (uses internal state: route_config, use_auto_pilot, vehicle_agent)
        """
        # Send V2X messages first (before world.tick)
        self._send_v2x_messages()

        # Then execute normal control
        if self.route_config is not None and not self.use_auto_pilot:
            if self._loop_plan and self.vehicle_agent.done():
                self.vehicle_agent.set_global_plan(self._loop_plan)
            control = self.vehicle_agent.run_step()
            self.carla_actor.apply_control(control)
        else:
            # Autopilot is handled by Traffic Manager
            pass
