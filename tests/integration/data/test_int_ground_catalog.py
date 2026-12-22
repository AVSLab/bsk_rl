"""Native scheduling smoke for a catalog adapter, without sensor/link physics."""

from Basilisk.architecture import sysModel
from Basilisk.utilities import SimulationBaseClass, macros

from bsk_rl.data import CatalogEstimate, CatalogPacket, GroundCatalog


def test_catalog_ingestion_runs_on_native_clock_after_delivery_event():
    reference = "native simulation seconds"
    estimate = CatalogEstimate(
        "61",
        "telescope",
        "exposure-1",
        0.0,
        0.0,
        (7e6, 0, 0, 0, 7500, 0),
        ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
        reference,
    )
    packet = CatalogPacket("ground-processing", 0.0, (estimate,), reference)
    ground, onboard = (
        GroundCatalog(time_reference=reference),
        GroundCatalog(time_reference=reference),
    )
    trace = []

    class DeliveryAdapter(sysModel.SysModel):
        def __init__(self):
            super().__init__()
            self.ModelTag = "catalogDeliveryAdapter"

        def UpdateState(self, current_nanos):
            now = current_nanos * macros.NANO2SEC
            if current_nanos == macros.sec2nano(1):
                ground.ingest(packet, received_s=now)
            if current_nanos == macros.sec2nano(3):
                onboard.ingest(
                    ground.make_packet(sender_id="ground", created_s=now),
                    received_s=now,
                )
            trace.append((now, bool(ground.snapshot()), bool(onboard.snapshot())))

    sim = SimulationBaseClass.SimBaseClass()
    process = sim.CreateNewProcess("catalogProcess")
    process.addTask(sim.CreateNewTask("catalogTask", macros.sec2nano(1)))
    adapter = DeliveryAdapter()
    sim.AddModelToTask("catalogTask", adapter)
    sim.InitializeSimulation()
    sim.ConfigureStopTime(macros.sec2nano(3))
    sim.ExecuteSimulation()
    assert trace == [
        (0.0, False, False),
        (1.0, True, False),
        (2.0, True, False),
        (3.0, True, True),
    ]
    assert onboard.snapshot()["61"].estimate.source_id == "telescope"
    assert onboard.snapshot()["61"].received_s == 3


def test_two_station_example(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "examples"))
    import ground_catalog_demo as demo

    first, second, report, last = demo.run()
    assert not demo.in_contact("B", "West", first["end"])
    assert not first["catalogs"]["B"]
    assert not demo.in_contact("A", "West", second["end"])
    assert second["changed"] == ("1", "2")
    assert report["changed"] == last["changed"] == ("2",)
    assert report["catalogs"]["A"]["2"].estimate.source_id == "A"
    assert last["station"] == "East"
    onboard = last["catalogs"]["A"]
    assert onboard["1"] == first["catalogs"]["A"]["1"]
    assert onboard["2"].estimate == report["catalogs"]["Ground"]["2"].estimate
    assert onboard["2"].estimate.source_id == "B"
    assert onboard["2"].estimate.solution_time_s < onboard["2"].received_s

    interrupted = demo.Demo()
    interrupted.image("A", "1")
    assert interrupted.transfer("A", "West", direction="downlink", rate=1) is None
    assert not interrupted.catalogs["Ground"].snapshot()
