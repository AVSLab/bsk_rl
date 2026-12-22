"""Follow two spacecraft sharing orbit estimates via two ground stations.

Run python examples/ground_catalog_demo.py for the event log. The companion
notebook displays the same deliveries. These are explicit teaching inputs,
not measurements or a trained policy. All orbits are circular and equatorial.
"""

import json
from math import ceil

import numpy as np
from Basilisk.utilities import orbitalMotion as om

from bsk_rl.data import CatalogEstimate, CatalogPacket, GroundCatalog

EARTH_KM = om.REQ_EARTH
ORBIT_KM = EARTH_KM + 700
ROTATION = 2 * np.pi / 86164.1  # rad/s
SPACECRAFT = {"A": -50, "B": -92}  # initial longitude, degrees
STATIONS = {"West": 0, "East": 84}
TARGETS = {"1": (10000, -47), "2": (12500, -34)}  # radius (km), angle (deg)
MIN_ELEVATION = 15  # degrees above the local horizon
CAMERA_HALF_ANGLE = 6  # degrees from the outward radial direction
RATE = 512  # bit/s of catalog data, independent of elevation during contact
REFERENCE = "seconds from scenario start"


def phase(radius, angle, t):
    """Return the inertial angle at time t in seconds."""
    return np.radians(angle) + np.sqrt(om.MU_EARTH / radius**3) * t


def offset(agent, station, t):
    """Return spacecraft angle relative to a rotating ground station, in radians."""
    return (
        phase(ORBIT_KM, SPACECRAFT[agent], t)
        - ROTATION * t
        - np.radians(STATIONS[station])
    )


def in_contact(agent, station, t):
    """Check the radio elevation mask, including at both ends of a transfer."""
    angle = offset(agent, station, t)
    up = ORBIT_KM * np.cos(angle) - EARTH_KM
    horizontal = ORBIT_KM * np.abs(np.sin(angle))
    return np.arctan2(up, horizontal) >= np.radians(MIN_ELEVATION)


def first_time(times, valid):
    """Choose the first valid second within the example's time limit."""
    indices = np.flatnonzero(valid)
    if not len(indices):
        raise ValueError("No opportunity in the next hour.")
    return int(times[indices[0]])


class Demo:
    """Run one action at a time with a shared ground catalog and two local copies."""

    def __init__(self):
        self.time = 0
        self.catalogs = {
            name: GroundCatalog(time_reference=REFERENCE)
            for name in ("A", "Ground", "B")
        }

    def image(self, agent, target):
        """Wait for the target to enter the camera view, then record an estimate."""
        radius, initial = TARGETS[target]
        times = self.time + np.arange(1, 3601)
        delta = phase(radius, initial, times) - phase(
            ORBIT_KM, SPACECRAFT[agent], times
        )
        off_axis = np.arctan2(
            radius * np.abs(np.sin(delta)), radius * np.cos(delta) - ORBIT_KM
        )
        t = first_time(times, off_axis <= np.radians(CAMERA_HALF_ANGLE))
        elements = om.ClassicElements()
        elements.a = radius * 1000
        elements.e = elements.i = elements.Omega = elements.omega = 0.0
        elements.f = phase(radius, initial, t)
        position, velocity = om.elem2rv(om.MU_EARTH * 1e9, elements)
        # An ideal estimate from the orbit, with assumed 100 m uncertainty per axis.
        estimate = CatalogEstimate(
            target_id=target,
            source_id=agent,
            update_id=f"{agent}-{target}-{t}",
            solution_time_s=t,
            state_epoch_s=t,
            state=tuple(np.r_[position, velocity]),
            covariance_rtn=np.eye(3) * 100**2,
            time_reference=REFERENCE,
        )
        packet = CatalogPacket(agent, t, (estimate,), REFERENCE)
        self.catalogs[agent].ingest(packet, received_s=t)
        self.time = t
        print(f"{t} s   {agent} images object {target}")

    def transfer(self, agent, station, *, direction, rate=RATE):
        """Wait for access and send one packet. Drop it if contact ends too soon."""
        if direction not in ("downlink", "uplink") or rate <= 0:
            raise ValueError("Use downlink or uplink and a positive rate.")
        sender, receiver = (
            (agent, "Ground") if direction == "downlink" else ("Ground", agent)
        )
        times = self.time + np.arange(1, 3601)
        start = first_time(times, in_contact(agent, station, times))
        packet = self.catalogs[sender].make_packet(sender_id=sender, created_s=start)
        if not packet.estimates:
            raise ValueError("The sender has no estimates to share.")
        payload = json.dumps(packet.to_dict(), separators=(",", ":")).encode()
        end = start + ceil(8 * len(payload) / rate)
        # Stop at the first missed second. A partial message never updates a catalog.
        for t in range(start, end + 1):
            self.time = t
            if not in_contact(agent, station, t):
                print(f"{t} s   Contact lost. {receiver} received no complete packet.")
                return None
        delivered = CatalogPacket.from_dict(json.loads(payload))
        changed = self.catalogs[receiver].ingest(delivered, received_s=end)
        print(f"{start}–{end} s   {direction} via {station} ({len(payload)} bytes)")
        print(f"{receiver} updated objects: {', '.join(changed) or 'none'}")
        return dict(
            agent=agent,
            station=station,
            direction=direction,
            start=start,
            end=end,
            changed=changed,
            catalogs={k: v.snapshot() for k, v in self.catalogs.items()},
        )


def run():
    """Use a fixed policy and return the four completed transfers in time order."""
    demo = Demo()
    demo.image("A", "1")
    demo.image("A", "2")
    first = demo.transfer("A", "West", direction="downlink")
    second = demo.transfer("B", "West", direction="uplink")
    demo.image("B", "2")
    third = demo.transfer("B", "West", direction="downlink")
    last = demo.transfer("A", "East", direction="uplink")
    return first, second, third, last


if __name__ == "__main__":
    run()
