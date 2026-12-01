from clinical_gateway.thermal import ThermalGuard
import pytest
from clinical_gateway.thermal import ThermalError


def test_hot_cpu_cools_before_more_inference():
    readings = iter([78.0, 72.0, 64.0])
    pauses = []
    guard = ThermalGuard(reader=lambda: next(readings), sleeper=pauses.append, max_active_seconds=30)
    guard.before_step()
    assert pauses == [5, 5]
    assert guard.stats()["cooling_events"] == 1
    assert guard.stats()["max_observed_cpu_c"] == 78


def test_periodic_rest_limits_sustained_cpu_work():
    times = iter([0, 31, 46])
    pauses = []
    guard = ThermalGuard(reader=lambda: 60, sleeper=pauses.append, clock=lambda: next(times), max_active_seconds=30)
    guard.before_step()
    assert pauses == [15]


def test_excessive_temperature_stops_inference():
    guard = ThermalGuard(reader=lambda: 86, sleeper=lambda seconds: None)
    with pytest.raises(ThermalError, match="85"):
        guard.before_step()
