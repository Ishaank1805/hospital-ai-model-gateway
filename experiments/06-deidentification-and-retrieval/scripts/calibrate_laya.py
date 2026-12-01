"""Select a relevance threshold on validation scores, never test answers."""
import argparse
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from transformers import AutoTokenizer
from clinical_gateway.contracts import Span
from clinical_gateway.metrics import span_metrics
from clinical_gateway.reporting import read_jsonl, write_report
from clinical_gateway.selection import select_ranked


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", required=True)
    parser.add_argument("--output", default="reports/laya_calibration.json")
    args = parser.parse_args()
    run = json.loads(Path(args.scores).read_text())
    if not run.get("complete", False):
        parser.error("validation run is incomplete")
    if Path(run["manifest"]["dataset"]).name != "selector_val.jsonl":
        parser.error("calibration requires the validation split")
    records = {r["patient_id"]: r for r in read_jsonl(run["manifest"]["dataset"])}
    tokenizer = AutoTokenizer.from_pretrained(".cache/qa_tokenizer", local_files_only=True)
    counter = lambda text: len(tokenizer.encode(text, add_special_tokens=False))
    trials = []
    for threshold in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        metrics = []
        for row in run["rows"]:
            if row["method"] != "laya":
                continue
            record = records[row["patient_id"]]
            metadata = row["selection"]["metadata"]
            result = select_ranked(record["note"], [Span(*s) for s in metadata["all_spans"]], metadata["all_scores"],
                                   counter, run["manifest"]["settings"]["token_budget"], threshold)
            metrics.append(span_metrics(result.spans, [Span(*s) for s in record["gold_spans"]], len(record["note"])))
        if not metrics:
            parser.error("no valid Laya validation scores")
        trials.append({"threshold": threshold, "f1": statistics.mean(r["f1"] for r in metrics),
                       "recall": statistics.mean(r["recall"] for r in metrics), "patients": len(metrics)})
    eligible = [t for t in trials if t["recall"] >= 0.75] or trials
    chosen = max(eligible, key=lambda t: (t["f1"], t["threshold"]))
    write_report(args.output, {"validation_manifest": run["manifest"], "trials": trials, "chosen": chosen,
                               "rule": "Max validation F1 among thresholds with recall >= 0.75; otherwise max validation F1."})
    print(json.dumps(chosen))


if __name__ == "__main__":
    main()
