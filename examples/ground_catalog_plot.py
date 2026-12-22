"""Draw a station-centered view of an actual transfer from ground_catalog_demo."""

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import Polygon, Rectangle


def plot_transfer(event, model):
    """Show radio access and the last accepted estimate for each object."""
    agent, station = event["agent"], event["station"]
    start, end = event["start"], event["end"]
    down = event["direction"] == "downlink"
    accent = "#ffc063" if down else "#60f0cf"
    navy, muted = "#0c203a", "#abc9e2"
    fig = plt.figure(figsize=(10, 5.6), facecolor="white", layout="none")
    ax = fig.add_axes([0, 0.34, 1, 0.66], facecolor=navy)
    ax.set(xlim=(-72, 72), ylim=(0, 100), xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set_visible(False)

    # Longitude is to scale. Stretch height to make the link and elevation mask legible.
    elevation = np.radians(model.MIN_ELEVATION)
    limit = np.degrees(
        np.arccos(model.EARTH_KM / model.ORBIT_KM * np.cos(elevation)) - elevation
    )
    ax.fill_between([-72, 72], 0, 16, color="#153a57")
    ax.axhline(16, color="#7eb7da", lw=1)
    ax.add_patch(
        Polygon(
            [(0, 16), (-limit, 58), (limit, 58)],
            facecolor="#245571",
            edgecolor="#74b1ca",
            linestyle="--",
        )
    )
    ax.axhline(58, color=muted, alpha=0.45, lw=1, ls=":")
    title = (
        f"{agent} downlinks to {station}" if down else f"{station} uplinks to {agent}"
    )
    ax.text(-67, 88, title, color="white", size=18, weight="bold")
    ax.text(67, 88, f"{start}–{end} s", ha="right", color=accent, size=15)
    ax.text(67, 62, "700 km orbit", ha="right", color=muted, size=10)
    ax.text(67, 5, "Height exaggerated", ha="right", color=muted, size=9)
    ax.text(0, 5, f"{station} station", color="white", ha="center", weight="bold")
    ax.text(limit + 4, 34, "Radio coverage", color=muted, size=11)
    ax.plot([limit * 0.5, limit + 3], [37, 37], color=muted, lw=0.8)

    for name in model.SPACECRAFT:
        angle = np.degrees(model.offset(name, station, end))
        x = (angle + 180) % 360 - 180
        inside = model.in_contact(name, station, end)
        color = accent if name == agent else muted
        label = "in range" if inside else "out of range"
        ax.text(x, 69, f"{name}  ·  {label}", ha="center", color=color, weight="bold")
        for dx in (-5.8, 1.8):
            ax.add_patch(Rectangle((x + dx, 55), 4, 6, fc="#326597", ec=color))
            ax.plot([x + dx + 2] * 2, [55, 61], lw=0.6, color=color)
        ax.add_patch(Rectangle((x - 1.8, 53), 3.6, 10, color=color))
        if name == agent:
            a, b = (x, 52), (0, 19)
            ax.annotate(
                "",
                xy=b if down else a,
                xytext=a if down else b,
                arrowprops=dict(
                    arrowstyle="-|>", lw=2.8, color=accent, mutation_scale=20
                ),
            )
    ax.scatter([0], [16], s=78, color=accent, zorder=5)
    fig.text(
        0.035,
        0.266,
        "Latest observation after delivery",
        size=13,
        weight="bold",
        color=navy,
    )
    fig.text(0.965, 0.266, "Time in seconds  /  Source", ha="right", color="#455f78")
    recipient = "Ground" if down else agent
    for col, name in enumerate(("Object", "A", "Ground", "B")):
        x = 0.138 + col * 0.24
        fig.text(x, 0.195, name, ha="center", size=11, weight="bold", color=navy)
        for row, target in enumerate(model.TARGETS):
            y = 0.137 - row * 0.079
            fresh = name == recipient and target in event["changed"]
            if name == "Object":
                value = f"RSO {target}"
            else:
                entry = event["catalogs"][name].get(target)
                value = "—"
                if entry:
                    est = entry.estimate
                    value = f"{est.solution_time_s:g} s  /  {est.source_id}"
            if fresh:
                fig.add_artist(
                    Rectangle(
                        (x - 0.105, y - 0.033), 0.21, 0.067, color=accent, alpha=0.5
                    )
                )
            fig.text(
                x,
                y,
                value,
                ha="center",
                va="center",
                color=navy,
                size=12,
                weight="bold" if fresh else "normal",
            )
    return fig
