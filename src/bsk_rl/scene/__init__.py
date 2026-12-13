"""``bsk_rl.scene`` provides scenarios, or the underlying environment in which the satellite can collect data.

Scenarios typically correspond to certain type(s) of :ref:`bsk_rl.data` systems. The
following scenarios have been implemented:

* :class:`UniformTargets`: Uniformly distributed targets to be imaged by an :class:`~bsk_rl.sats.ImagingSatellite`.
* :class:`CityTargets`: Targets distributed near population centers.
* :class:`UniformNadirScanning`: Uniformly desireable data over the surface of the Earth.
"""

from bsk_rl.scene.scenario import Scenario, UniformNadirScanning
from bsk_rl.scene.risk_field import SweepRiskField
from bsk_rl.scene.categorized_risk_field import CategorizedSweepRiskField
from bsk_rl.scene.cloud_risk_field import (
    CloudSweepRiskField,
    HistoricalCloudSweepRiskField,
)
from bsk_rl.scene.quota_risk_field import QuotaSweepRiskField
from bsk_rl.scene.targets import CityTargets, UniformTargets, UniformStripTargets, MixedStripTargets

__doc_title__ = "Scenario"
__all__ = [
    "Scenario",
    "UniformTargets",
    "UniformStripTargets",
    "MixedStripTargets",
    "ClusterStripTargets",
    "CityTargets",
    "UniformNadirScanning",
    "SweepRiskField",
    "CategorizedSweepRiskField",
    "CloudSweepRiskField",
    "HistoricalCloudSweepRiskField",
    "QuotaSweepRiskField",
]
