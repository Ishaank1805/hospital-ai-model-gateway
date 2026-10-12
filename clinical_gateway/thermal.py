"""In-process CPU cooling and exclusive model runs; no monitoring daemon."""
from contextlib import contextmanager
import fcntl
from pathlib import Path
import time


class ThermalError(RuntimeError):
    pass


def cpu_temperature():
    temperatures = []
    for sensor in Path("/sys/class/hwmon").glob("hwmon*"):
        if (sensor / "name").read_text().strip() not in ("k10temp", "coretemp"):
            continue
        for value in sensor.glob("temp*_input"):
            temperatures.append(float(value.read_text()) / 1000)
    if not temperatures:
        raise ThermalError("No readable CPU temperature sensor; refusing unattended CPU inference")
    return max(temperatures)


class ThermalGuard:
    def __init__(self, reader=cpu_temperature, sleeper=time.sleep, clock=time.monotonic,
                 pause_c=75, resume_c=65, max_active_seconds=30):
        self.reader, self.sleeper, self.clock = reader, sleeper, clock
        self.pause_c, self.resume_c = pause_c, resume_c
        self.max_active_seconds = max_active_seconds
        self.active_since = clock()
        self.peak = 0
        self.cooling_events = 0
        self.cooling_seconds = 0

    def before_step(self):
        temperature = self.reader()
        self.peak = max(self.peak, temperature)
        if temperature >= 85:
            raise ThermalError(f"CPU reached {temperature:.1f} C (85 C hard stop); benchmark stopped")
        if temperature >= self.pause_c:
            self.cooling_events += 1
            waited = 0
            while temperature > self.resume_c:
                if waited >= 180:
                    raise ThermalError("CPU did not cool within 180 seconds; stop the benchmark")
                self.sleeper(5)
                waited += 5
                self.cooling_seconds += 5
                temperature = self.reader()
                self.peak = max(self.peak, temperature)
                if temperature >= 85:
                    raise ThermalError(f"CPU reached {temperature:.1f} C (85 C hard stop); benchmark stopped")
            self.active_since = self.clock()
            print(f"CPU cooled to {temperature:.1f} C; resuming", flush=True)
        elif self.clock() - self.active_since >= self.max_active_seconds:
            self.sleeper(15)
            self.cooling_seconds += 15
            self.cooling_events += 1
            self.active_since = self.clock()

    def stats(self):
        return {"max_observed_cpu_c": self.peak, "cooling_events": self.cooling_events,
                "cooling_seconds": self.cooling_seconds, "pause_c": self.pause_c,
                "resume_c": self.resume_c, "max_active_seconds": self.max_active_seconds}

    def generation_criteria(self):
        from transformers import StoppingCriteria, StoppingCriteriaList
        guard = self

        class CoolBetweenTokens(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                guard.before_step()
                return False

        return StoppingCriteriaList([CoolBetweenTokens()])


@contextmanager
def exclusive_model_run():
    Path(".cache").mkdir(exist_ok=True)
    with Path(".cache/model-run.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another model benchmark is running; run models sequentially") from error
        yield
        fcntl.flock(lock, fcntl.LOCK_UN)
