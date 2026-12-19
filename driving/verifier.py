"""The strict test every policy is scored by: arrive without a single infraction.

MetaDrive recomputes its infraction flags at every step, and some infractions do not end the episode, so they are
accumulated over the whole drive.
"""
from dataclasses import dataclass

# Vehicle attribute -> failure reason. If a drive has several, the first in this order is reported.
INFRACTIONS = {
    "crash_vehicle": "crash_vehicle",
    "crash_human": "crash_human",
    "crash_object": "crash_object",
    "crash_building": "crash_building",
    "crash_sidewalk": "crash_sidewalk",
    "off_lane": "off_lane",
    "on_yellow_continuous_line": "cross_yellow_line",
    "on_white_continuous_line": "cross_solid_white_line",
    "red_light": "red_light",
}


@dataclass
class Verdict:
    """The outcome of one episode."""
    seed: int
    reason: str  # "pass", or why it failed
    steps: int
    route_completion: float
    mean_speed_kmh: float

    @property
    def passed(self):
        return self.reason == "pass"


class Verifier:
    """Watches one episode: create it after env.reset(), call step() after every env.step(), then verdict()."""

    def __init__(self, seed, vehicle):
        self.seed = seed
        self.seen = set()
        self.speeds = [vehicle.speed_km_h]

    def step(self, vehicle):
        self.seen |= {a for a in INFRACTIONS if a != "off_lane" and getattr(vehicle, a)}
        if not vehicle.on_lane:
            self.seen.add("off_lane")
        self.speeds.append(vehicle.speed_km_h)

    def verdict(self, info):
        """`info` is the one returned by the last env.step()."""
        reasons = [reason for attribute, reason in INFRACTIONS.items() if attribute in self.seen]
        if not info["arrive_dest"]:
            reasons.append("timeout" if info["max_step"] else "not_arrived")
        return Verdict(
            seed=self.seed,
            reason=reasons[0] if reasons else "pass",
            steps=len(self.speeds) - 1,
            route_completion=float(info["route_completion"]),
            mean_speed_kmh=float(sum(self.speeds) / len(self.speeds)),
        )
