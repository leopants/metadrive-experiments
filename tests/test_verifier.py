"""The pass/fail rule, on a fake vehicle."""
from types import SimpleNamespace

import pytest

from driving.verifier import INFRACTIONS, Verifier

ARRIVED = dict(arrive_dest=True, max_step=False, route_completion=1.0)


def verdict(steps, **info):
    """Run the verifier over steps that each set some vehicle attributes."""
    clean = dict({flag: False for flag in INFRACTIONS if flag != "off_lane"}, on_lane=True, speed_km_h=30.0)
    verifier = Verifier(1, SimpleNamespace(**clean))
    for changes in steps:
        verifier.step(SimpleNamespace(**dict(clean, **changes)))
    return verifier.verdict(dict(ARRIVED, **info))


def test_clean_arrival_passes():
    v = verdict([{}] * 5)
    assert v.passed and v.steps == 5 and v.mean_speed_kmh == 30


@pytest.mark.parametrize("flag, reason", INFRACTIONS.items())
def test_one_infraction_fails_the_whole_drive(flag, reason):
    infraction = dict(on_lane=False) if flag == "off_lane" else {flag: True}
    v = verdict([{}, infraction, {}, {}])
    assert not v.passed and v.reason == reason


def test_not_arriving_fails():
    assert verdict([{}], arrive_dest=False).reason == "not_arrived"
    assert verdict([{}], arrive_dest=False, max_step=True).reason == "timeout"


def test_a_collision_is_reported_before_a_line_crossing():
    assert verdict([dict(on_white_continuous_line=True), dict(crash_vehicle=True)]).reason == "crash_vehicle"
