import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path
from datetime import datetime, timezone


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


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
    target.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
