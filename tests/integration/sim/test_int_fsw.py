from typing import ClassVar

import gymnasium as gym
import numpy as np
import pytest
from Basilisk.utilities import orbitalMotion

from bsk_rl import act, data, obs, sats, scene
from bsk_rl.sim import dyn, fsw
from bsk_rl.utils.functional import aliveness_checker
from bsk_rl.utils.orbital import random_orbit


class TestContinuousAlivenessChecker:
    @pytest.mark.parametrize(
        "continuous,check_rate,expected_time",
        [
            (False, None, 100.0),
            (True, None, 5.0),
            (True, 0.5, 5.0),
            (True, 2.0, 6.0),
            (True, 2.5, 6.0),
            (True, 3.0, 6.0),
        ],
    )
    def test_step_vs_continuous(self, continuous, check_rate, expected_time, caplog):
        class BoomFSW(fsw.FSWModel):
            @aliveness_checker(continuous=continuous, check_rate=check_rate)
            def time_valid(self):
                return self.simulator.sim_time < 5.0

        class BoomSat(sats.Satellite):
            fsw_type = BoomFSW
            dyn_type = dyn.DynamicsModel
            observation_spec: ClassVar[list[obs.Observation]] = [obs.Time()]
            action_spec: ClassVar[list[act.Action]] = [act.Drift()]

        env = gym.make(
            "SatelliteTasking-v1",
            satellite=BoomSat("Boom", sat_args=dict(oe=random_orbit)),
            sim_rate=1.0,
            time_limit=100.0,
            max_step_duration=100.0,
            disable_env_checker=True,
        )

        env.reset(seed=0)
        _, _, terminated, _, _ = env.step(0)

        assert env.unwrapped.simulator.sim_time == pytest.approx(expected_time)
        assert not env.unwrapped.satellite.is_alive()
        assert env.unwrapped.satellite.time_of_death == pytest.approx(expected_time)
        assert terminated
        assert caplog.messages.count("failed time_valid check") == 1
        env.close()


class TestImagingControllerReset:
    def test_no_imaging_during_charge_after_timed_out_image(self):
        class TestSat(sats.ImagingSatellite):
            observation_spec: ClassVar[list[obs.Observation]] = [obs.Time()]
            action_spec: ClassVar[list[act.Action]] = [
                act.Image(n_ahead_image=1),
                act.Charge(duration=5.0),
            ]
            dyn_type = dyn.ImagingDynModel
            fsw_type = fsw.ImagingFSWModel

        sat = TestSat(
            "sat",
            sat_args=dict(
                imageAttErrorRequirement=10.0,
                imageTargetMinimumElevation=np.radians(45.0),
                dataStorageCapacity=20 * 8e6,
                instrumentBaudRate=8e6,
            ),
        )
        env = gym.make(
            "SatelliteTasking-v1",
            satellite=sat,
            scenario=scene.UniformTargets(1),
            rewarder=data.UniqueImageReward(),
            sim_rate=1.0,
            max_step_duration=1.0,
            time_limit=100.0,
            disable_env_checker=True,
        )
        env.reset(seed=0)
        unwrapped = env.unwrapped
        target = unwrapped.scenario.targets[0]
        r_bn_p = unwrapped.satellite.dynamics.r_BN_P
        target.r_LP_P = r_bn_p / np.linalg.norm(r_bn_p) * orbitalMotion.REQ_EARTH * 1e3
        unwrapped.satellite.locations_for_access_checking[0]["r_LP_P"] = target.r_LP_P
        unwrapped.satellite.opportunities = []
        unwrapped.satellite.window_calculation_time = 0
        unwrapped.satellite.calculate_additional_windows(100.0)

        # Imaging stops right after insControl sets deviceCmd=1 before dynamics logs data.
        _, reward_img, _, _, _ = env.step(0)
        assert unwrapped.satellite.dynamics.storage_level == 0.0
        assert unwrapped.satellite.fsw.insControl.deviceCmdOutMsg.read().deviceCmd == 1
        assert reward_img == 0.0

        # Switching to Charge must clear deviceCmd so the prior target is not imaged.
        _, reward_chg, _, _, _ = env.step(1)
        assert unwrapped.satellite.fsw.insControl.deviceCmdOutMsg.read().deviceCmd == 0
        assert unwrapped.satellite.dynamics.storage_level == 0.0
        assert unwrapped.satellite.data_store.data.imaged == set()
        assert reward_chg == 0.0
        env.close()

    def test_nadir_scan_restart_clears_stale_instrument_command(self):
        class ScanSat(sats.Satellite):
            observation_spec: ClassVar[list[obs.Observation]] = [obs.Time()]
            action_spec: ClassVar[list[act.Action]] = [
                act.Scan(duration=3.0),
                act.Charge(duration=3.0),
            ]
            dyn_type = dyn.ContinuousImagingDynModel
            fsw_type = fsw.ContinuousImagingFSWModel

        sat = ScanSat("scanner", sat_args=dict(imageAttErrorRequirement=10.0))
        with gym.make(
            "SatelliteTasking-v1",
            satellite=sat,
            scenario=scene.UniformNadirScanning(),
            rewarder=data.NoReward(),
            sim_rate=1.0,
            max_step_duration=3.0,
            time_limit=100.0,
            disable_env_checker=True,
        ) as env:
            env.reset(seed=0)
            satellite = env.unwrapped.satellite
            instrument_input = satellite.dynamics.instrument.nodeStatusInMsg

            env.step(0)
            storage_after_scan = satellite.dynamics.storage_level
            assert storage_after_scan > 0.0
            assert instrument_input().deviceCmd == 1

            env.step(1)
            assert instrument_input().deviceCmd == 0
            assert satellite.dynamics.storage_level == storage_after_scan

            # Inspect the command as soon as scanning reconnects the instrument.
            satellite.fsw.action_nadir_scan()
            assert instrument_input().deviceCmd == 0

            env.step(0)
            assert satellite.dynamics.storage_level > storage_after_scan
