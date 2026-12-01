"""Export immutable reference assets without checking out or editing a branch."""
import hashlib
import json
from pathlib import Path
import subprocess

COMMIT = "ebcef30759c37311b1e5769d9f2b7db5ae749a19"
ROOT = Path(__file__).resolve().parents[1]


def main():
    assets = {
        "src/minimizer/entity_redactor.py": "baselines/entity_redactor.py",
        "src/selector/model.py": "baselines/pubmedbert.py",
        "src/minimizer/section_extractor.py": "baselines/section_extractor.py",
        **{f"data/{name}": f"data/{name}" for name in (
            "selector_train.jsonl", "selector_val.jsonl", "selector_test.jsonl",
            "selector_dataset_summary.json", "summarization_pilot_llm_injected.jsonl")},
        **{f"reports/{name}": f"baselines/reports/{name}" for name in (
            "selector_evaluation_results.csv", "selector_evaluation_summary.json",
            "downstream_qa_results.csv", "downstream_qa_summary.json")},
    }
    manifest = {"commit": COMMIT, "assets": []}
    for source, target in assets.items():
        content = subprocess.check_output(["git", "show", f"{COMMIT}:{source}"], cwd=ROOT)
        path = ROOT / target
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        manifest["assets"].append({"source": source, "path": target,
                                   "sha256": hashlib.sha256(content).hexdigest()})
    splits = [{r["patient_id"] for r in map(json.loads, (ROOT / f"data/selector_{split}.jsonl").read_text().splitlines())}
              for split in ("train", "val", "test")]
    if any(splits[i] & splits[j] for i in range(3) for j in range(i)):
        raise ValueError("Patient overlap in baseline splits")
    manifest["patient_counts"] = dict(zip(("train", "val", "test"), map(len, splits)))
    (ROOT / "baselines/manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"commit": COMMIT, "assets": len(assets), "patient_counts": manifest["patient_counts"]}))


if __name__ == "__main__":
    main()
