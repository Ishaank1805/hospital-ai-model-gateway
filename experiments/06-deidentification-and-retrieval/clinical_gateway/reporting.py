import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path
from datetime import datetime, timezone


def read_jsonl(path):
    # Unicode paragraph/line separators can occur inside valid JSON strings.
    # Iterate physical records rather than splitting on every Unicode separator.
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def manifest(dataset, settings):
    packages = {}
    for name in ("presidio-analyzer", "presidio-anonymizer", "spacy", "en-core-web-sm", "pyDeid", "laya", "torch", "transformers"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return {"created_utc": datetime.now(timezone.utc).isoformat(), "dataset": str(dataset),
            "dataset_sha256": hashlib.sha256(Path(dataset).read_bytes()).hexdigest(),
            "python": platform.python_version(), "platform": platform.platform(),
            "packages": packages, "settings": settings}


def write_report(output, payload):
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(target)


def file_hashes(directory):
    base = Path(directory)
    return {str(path.relative_to(base)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(base.rglob("*")) if path.is_file() and path.suffix in (".json", ".txt", ".jinja")}


def record_thermal_stop(output, error):
    """Record a stopped run separately, preserving any partial measurements."""
    target = Path(output)
    status = target.with_name(target.stem + "_status.json")
    write_report(status, {"complete": False, "status": "stopped_cpu_temperature",
                          "error": str(error)})
    return status
