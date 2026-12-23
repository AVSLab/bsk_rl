from contextlib import closing
from functools import partial
from typing import ClassVar

import gymnasium as gym
import numpy as np
import pytest
from pytest import approx

from bsk_rl import act, data, obs, sats
from bsk_rl.scene import UniformNadirScanning, UniformTargets
from bsk_rl.sim import dyn, fsw
from bsk_rl.utils.orbital import random_circular_orbit, random_orbit

#########################
# Composed Action Tests #
#########################


class TestImagingAndDownlink:
    class ImageSat(sats.ImagingSatellite):
        dyn_type = dyn.GroundStationDynModel
        fsw_type = fsw.ImagingFSWModel
        observation_spec: ClassVar[list[obs.Observation]] = [obs.Time()]
        action_spec: ClassVar[list[act.Action]] = [
            act.Downlink(),
            act.Image(n_ahead_image=10),
        ]

    env = gym.make(
        "SatelliteTasking-v1",
        satellite=ImageSat(
            "EO_1",
            sat_args=ImageSat.default_sat_args(
                oe=random_orbit,
                imageAttErrorRequirement=0.05,
                imageRateErrorRequirement=0.05,
                instrumentBaudRate=1.0,
                dataStorageCapacity=3.0,
                transmitterBaudRate=-1.0,
            ),
        ),
        scenario=UniformTargets(n_targets=1000),
        rewarder=data.UniqueImageReward(),
        sim_rate=1.0,
        time_limit=10000.0,
        max_step_duration=1e9,
        disable_env_checker=True,
    )

    def test_image(self):
        self.env.reset()
        storage_init = self.env.unwrapped.satellite.dynamics.storage_level
        for i in range(10):
            self.env.step(i + 1)
        assert self.env.unwrapped.satellite.dynamics.storage_level > storage_init
        assert self.env.unwrapped.satellite.dynamics.storage_level == approx(3.0)

    @pytest.mark.flaky(retries=5, delay=1)
    def test_downlink(self):
        self.env.reset()
        for i in range(10):
            self.env.step(i + 1)
        storage_init = self.env.unwrapped.satellite.dynamics.storage_level
        assert storage_init > 0.0  # Should be filled from random stepping
        self.env.step(0)  # Should encounter a downlink opportunity before timeout
        assert self.env.unwrapped.satellite.dynamics.storage_level < storage_init

    def test_image_by_name(self):
        self.env.reset()
        target = self.env.unwrapped.satellite.find_next_opportunities(
            n=10, types="target"
        )[9]["object"]
        self.env.step(target)
        target = self.env.unwrapped.satellite.find_next_opportunities(
            n=10, types="target"
        )[9]["object"]
        self.env.step(target.id)


class TestHybridImagingAndDownlink:
    class ImageSat(sats.ImagingSatellite):
        dyn_type = dyn.GroundStationDynModel
        fsw_type = fsw.ImagingFSWModel
        observation_spec: ClassVar[list[obs.Observation]] = [obs.Time()]
        action_spec: ClassVar[list[act.Action]] = [
            act.Downlink(hybrid=True),
            act.Image(n_ahead_image=10, hybrid=True),
        ]

    env = gym.make(
        "SatelliteTasking-v1",
        satellite=ImageSat(
            "EO_1",
            sat_args=ImageSat.default_sat_args(
                oe=random_orbit,
                imageAttErrorRequirement=0.05,
                imageRateErrorRequirement=0.05,
                instrumentBaudRate=1.0,
                dataStorageCapacity=3.0,
                transmitterBaudRate=-1.0,
            ),
        ),
        scenario=UniformTargets(n_targets=1000),
        rewarder=data.UniqueImageReward(),
        sim_rate=1.0,
        time_limit=10000.0,
        max_step_duration=1e9,
        disable_env_checker=True,
    )

    def test_image(self):
        self.env.reset()
        storage_init = self.env.unwrapped.satellite.dynamics.storage_level
        for i in range(10):
            self.env.step((i + 1, 1000.0))
        assert self.env.unwrapped.satellite.dynamics.storage_level > storage_init
        assert self.env.unwrapped.satellite.dynamics.storage_level == approx(3.0)

    @pytest.mark.flaky(retries=5, delay=1)
    def test_downlink(self):
        self.env.reset()
        for i in range(1, 10):
            self.env.step((0, 5.0 * i))
        assert self.env.unwrapped.simulator.sim_time == approx(
            np.sum([5 * i for i in range(1, 10)]), abs=1e-3
        )

    @pytest.mark.parametrize("duration", [0.0, 0.25])
    def test_downlink_minimum_duration(self, duration):
        self.env.reset(seed=0)
        for step in range(1, 3):
            self.env.step((0, duration))
            assert self.env.unwrapped.simulator.sim_time == approx(
                step * self.env.unwrapped.simulator.sim_rate
            )

    def test_image_by_name(self):
        self.env.reset()
        target = self.env.unwrapped.satellite.find_next_opportunities(
            n=10, types="target"
        )[9]["object"]
        self.env.step(target)
        target = self.env.unwrapped.satellite.find_next_opportunities(
            n=10, types="target"
        )[9]["object"]
        self.env.step(target.id)


class TestVariableDurationDownlink:
    class ImageSat(sats.ImagingSatellite):
        dyn_type = dyn.GroundStationDynModel
        fsw_type = fsw.ImagingFSWModel
        observation_spec: ClassVar[list[obs.Observation]] = [obs.Time()]
        action_spec: ClassVar[list[act.Action]] = [
            act.Downlink(variable_duration_downlink=True),
            act.Drift(duration=20.0),
        ]

    env = gym.make(
        "SatelliteTasking-v1",
        satellite=ImageSat(
            "EO_empty_buffer",
            sat_args=ImageSat.default_sat_args(
                oe=random_orbit,
                instrumentBaudRate=1.0,
                dataStorageCapacity=3.0,
                transmitterBaudRate=-1.0,
            ),
        ),
        scenario=UniformTargets(n_targets=0),
        rewarder=data.UniqueImageReward(),
        sim_rate=1.0,
        time_limit=100.0,
        max_step_duration=100.0,
        disable_env_checker=True,
    )

    def test_empty_buffer_action_waits_for_minimum_then_retasks(self):
        self.env.reset(seed=0)
        start_time = self.env.unwrapped.simulator.sim_time

        self.env.step(0)

        elapsed = self.env.unwrapped.simulator.sim_time - start_time
        assert elapsed >= 10.0
        assert elapsed < 100.0

    def test_downlink_event_is_removed_on_retask_and_reset(self):
        self.env.reset(seed=0)
        simulator = self.env.unwrapped.simulator
        event_name = "downlink_empty_EO_empty_buffer_action_0"

        self.env.step(0)
        assert event_name in simulator.eventMap
        self.env.step(1)
        assert event_name not in simulator.eventMap

        self.env.step(0)
        assert event_name in simulator.eventMap
        del simulator
        self.env.reset(seed=0)
        assert event_name not in self.env.unwrapped.simulator.eventMap
        self.env.step(0)
        assert self.env.unwrapped.simulator.sim_time == approx(10.0)


###########################
# Individual Action Tests #
###########################


class TestChargingAction:
    class ChargeSat(sats.Satellite):
        dyn_type = dyn.BasicDynamicsModel
        fsw_type = fsw.BasicFSWModel
        observation_spec: ClassVar[list[obs.Observation]] = [obs.Time()]
        action_spec: ClassVar[list[act.Action]] = [act.Charge()]

    env = gym.make(
        "SatelliteTasking-v1",
        satellite=ChargeSat(
            "Charger",
            sat_args=ChargeSat.default_sat_args(
                # High, inclined orbit makes eclipse unlikely
                oe=random_orbit(a=50000, i=90),
                batteryStorageCapacity=500_000,
                storedCharge_Init=250_000,
            ),
        ),
        scenario=UniformTargets(n_targets=0),
        rewarder=data.NoReward(),
        sim_rate=1.0,
        max_step_duration=300.0,
        time_limit=300.0,
        disable_env_checker=True,
    )

    @staticmethod
    def _solar_incidence_cosine(satellite):
        dynamics = satellite.dynamics
        sun_position_N = np.asarray(
            dynamics.world.gravFactory.spiceObject.planetStateOutMsgs[
                dynamics.world.sun_index
            ]
            .read()
            .PositionVector
        )
        sun_direction_N = sun_position_N - np.asarray(dynamics.r_BN_N)
        sun_direction_N /= np.linalg.norm(sun_direction_N)

        panel_normal_B = np.asarray(dynamics.solarPanel.nHat_B).reshape(3)
        panel_normal_N = dynamics.BN.T @ panel_normal_B
        return np.clip(np.dot(panel_normal_N, sun_direction_N), -1.0, 1.0)

    @pytest.mark.repeat(5)
    def test_charging_action(self):
        self.env.reset()
        init_charge = self.env.unwrapped.satellite.dynamics.battery_charge
        self.env.step(0)  # Charge
        assert self.env.unwrapped.satellite.dynamics.battery_charge > init_charge

    @pytest.mark.repeat(5)
    def test_charging_action_sun_alignment(self):
        self.env.reset()
        self.env.step(0)  # Charge
        incidence_cosine = self._solar_incidence_cosine(self.env.unwrapped.satellite)
        assert incidence_cosine == approx(1.0, abs=1e-3)


class TestDesatAction:
    class DesatSat(sats.Satellite):
        dyn_type = dyn.BasicDynamicsModel
        fsw_type = fsw.BasicFSWModel
        observation_spec: ClassVar[list[obs.Observation]] = [obs.Time()]
        action_spec: ClassVar[list[act.Action]] = [act.Desat()]

    def make_env(self):
        return gym.make(
            "SatelliteTasking-v1",
            satellite=self.DesatSat(
                "Ellite",
                sat_args=self.DesatSat.default_sat_args(
                    oe=partial(random_circular_orbit, i=45),
                    wheelSpeeds=[1000.0, -1000.0, 1000.0],
                    nHat_B=np.array([0, 1, 0]),
                ),
            ),
            scenario=UniformTargets(n_targets=0),
            rewarder=data.NoReward(),
            sim_rate=1.0,
            max_step_duration=300.0,
            time_limit=1200.0,
            disable_env_checker=True,
        )

    @pytest.mark.parametrize("seed", [0, 2])
    def test_desat_action(self, seed):
        with closing(self.make_env()) as env:
            env.reset(seed=seed)
            dynamics = env.unwrapped.satellite.dynamics
            initial_speed = np.linalg.norm(dynamics.wheel_speeds)
            env.step(0)
            # A late command can lose the full pulse on Basilisk 2.13 and
            # deliver only a fraction of it on 2.12.
            assert np.linalg.norm(dynamics.wheel_speeds) < 0.75 * initial_speed
            for _ in range(3):
                env.step(0)
            # Near zero the pointing controller can still move the wheels.
            assert np.linalg.norm(dynamics.wheel_speeds) < 0.1 * initial_speed

    def test_desat_action_power_draw(self):
        env = self.make_env()
        env.unwrapped.satellite.sat_args_generator["thrusterPowerDraw"] = 0.0
        env.reset()
        env.step(0)  # Desat
        assert env.unwrapped.satellite.dynamics.battery_valid()

        env.unwrapped.satellite.sat_args_generator["thrusterPowerDraw"] = -10000.0
        env.reset()
        env.step(0)  # Desat
        assert not env.unwrapped.satellite.dynamics.battery_valid()

    def test_desat_action_pointing(self):
        env = self.make_env()
        env.unwrapped.satellite.sat_args_generator["desatAttitude"] = "nadir"
        env.reset(seed=0)
        env.step(0)  # Desat
        battery_level_nadir = env.unwrapped.satellite.dynamics.battery_charge

        env.unwrapped.satellite.sat_args_generator["desatAttitude"] = "sun"
        env.reset(seed=0)
        env.step(0)  # Desat
        battery_level_sun = env.unwrapped.satellite.dynamics.battery_charge
        assert battery_level_sun > battery_level_nadir


class TestNadirImagingActions:
    class ImageSat(sats.Satellite):
        dyn_type = dyn.ContinuousImagingDynModel
        fsw_type = fsw.ContinuousImagingFSWModel
        observation_spec: ClassVar[list[obs.Observation]] = [obs.Time()]
        action_spec: ClassVar[list[act.Action]] = [act.Scan()]

    env = gym.make(
        "SatelliteTasking-v1",
        satellite=ImageSat(
            "EO_1",
            sat_args=ImageSat.default_sat_args(
                oe=random_orbit,
                imageAttErrorRequirement=0.05,
                imageRateErrorRequirement=0.05,
                instrumentBaudRate=1.0,
                dataStorageCapacity=3.0,
                transmitterBaudRate=-1.0,
            ),
        ),
        scenario=UniformNadirScanning(),
        rewarder=data.NoReward(),
        sim_rate=1.0,
        time_limit=10000.0,
        max_step_duration=1e9,
        disable_env_checker=True,
    )

    def test_image(self):
        self.env.reset()
        storage_init = self.env.unwrapped.satellite.dynamics.storage_level
        self.env.step(0)
        assert self.env.unwrapped.satellite.dynamics.storage_level > storage_init
