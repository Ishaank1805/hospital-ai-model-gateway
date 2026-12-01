"""Exploratory no-record control; never selects or changes the frozen method."""
import argparse
import json
from pathlib import Path

from kg_eval import C, PINS, SEED, append, identity, read, records, write_new
from kg_selector.runtime import Generator


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    a = p.parse_args()
    g = Generator(PINS["reader"]["model"], PINS["reader"]["revision"])
    identity(a.run, "exploratory-question-only", identity=g.identity, batch_size=8, max_new_tokens=100,
             disclosure="No record context; the original question is still supplied")
    for role in ("test", "shift"):
        source = records(role)
        primary = [r for path in a.run.glob(f"answers-{role}-*-of-*.jsonl") for r in read(path)]
        full = {r["patient_id"]: r for r in primary if r["method"] == "full_note"}
        assert set(full) == {r["patient_id"] for r in source}, "primary cohort incomplete"
        out = a.run / f"question-only-{role}.jsonl"
        existing = read(out)
        done = {r["patient_id"] for r in existing}
        assert len(done) == len(existing), "duplicate no-record predictions"
        todo = [r for r in source if r["patient_id"] not in done]
        for start in range(0, len(todo), 8):
            batch = todo[start:start+8]
            messages = [[{"role": "system", "content": C.SYSTEM_PROMPT},
                         {"role": "user", "content": C.build_prompt(C.EMPTY_PLACEHOLDER, r["question"])}] for r in batch]
            answers = g.generate(messages, max_new_tokens=100, batch_size=8)
            assert len(answers) == len(batch)
            append(out, [{"patient_id": r["patient_id"], "qtype": r["qtype"], "method": "question_only",
                          "answer": answer, "metrics": C.score_answer(answer, r["answer"])}
                         for r, answer in zip(batch, answers)])
            print(f"question-only {role} {start+len(batch)}/{len(todo)}", flush=True)
        rows = read(out)
        assert len(rows) == len(source) and {r["patient_id"] for r in rows} == set(full)

        def stats(group):
            delta = [r["metrics"]["squad_f1"] - full[r["patient_id"]]["metrics"]["squad_f1"] for r in group]
            return {"n": len(group), "f1": sum(r["metrics"]["squad_f1"] for r in group) / len(group),
                    "delta_vs_full": C.paired_bootstrap(delta, [r["qtype"] for r in group], 2000, SEED),
                    "metrics": {key: sum(r["metrics"][key] for r in group) / len(group)
                                for key in group[0]["metrics"] if all(r["metrics"][key] is not None for r in group)}}

        summary = {"scope": "Exploratory question-only control. Same prompts, empty-record placeholder, no retuning.",
                   "all": stats(rows), "by_type": {q: stats([r for r in rows if r["qtype"] == q])
                                                  for q in sorted({r["qtype"] for r in rows})}}
        path = a.run / f"question-only-summary-{role}.json"
        if not path.exists():
            write_new(path, summary)
    g.close()


if __name__ == "__main__":
    main()
