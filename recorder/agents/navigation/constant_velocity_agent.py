# Copyright (c) 2018-2020 CVC.
# SPDX-License-Identifier: MIT
"""Route following at a fixed velocity with optional restart after collision."""

from agents.navigation.constant_velocity_agent import (
    ConstantVelocityAgent as ConstantSpeed,
)

from .basic_agent import BasicAgent


class ConstantVelocityAgent(ConstantSpeed, BasicAgent):
    """Use m/s both at first activation and after restarting."""

    def __init__(
        self, vehicle, target_speed=20, opt_dict=None, map_inst=None, grp_inst=None
    ):
        """Set speed in km/h and optionally specify restart_time in simulation seconds."""
        # The release constructor activates its first speed in km/h.
        if opt_dict is None:
            opt_dict = {}
        BasicAgent.__init__(self, vehicle, target_speed, opt_dict, map_inst, grp_inst)
        self._use_basic_behavior = opt_dict.get("use_basic_behavior", False)
        self._restart_time = opt_dict.get("restart_time", float("inf"))
        self._target_speed = target_speed / 3.6  # m/s
        self._current_speed = vehicle.get_velocity().length()
        self._constant_velocity_stop_time = None
        self._collision_sensor, self.is_constant_velocity_active = None, True
        self._set_collision_sensor()
        self._set_constant_velocity(self._target_speed)
