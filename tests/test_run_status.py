import json
from clinical_gateway.reporting import record_thermal_stop


def test_temperature_stop_preserves_partial_metrics_and_records_failure(tmp_path):
    output = tmp_path / "pilot.json"
    output.write_text('{"rows": [1]}')
    status = record_thermal_stop(output, "CPU reached 88.1 C")
    assert output.read_text() == '{"rows": [1]}'
    assert json.loads(status.read_text())["complete"] is False
    assert json.loads(status.read_text())["status"] == "stopped_cpu_temperature"
