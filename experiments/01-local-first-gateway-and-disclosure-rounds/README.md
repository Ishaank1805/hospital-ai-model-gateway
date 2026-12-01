# Local-first gateway and disclosure rounds

The gateway (Qwen3.5-2B on site, Qwen3.5-9B external) and the twenty rounds that developed, confirmed and attacked it.

```
scripts/draft_retrieval.py      gateway and all generation stages (stage name as the first argument)
scripts/round<N>.py             round-specific generation
scripts/round<N>_eval.py        round evaluation from saved outputs (CPU)
scripts/linkage.py              string re-identification attacker
scripts/presidio_check.py       Presidio vs known-identifier redaction
reports/draft-retrieval/        saved generations and evaluation JSON for every round
reports/disclosure-gateway/     study write-up (STUDY.md), report, reviews, figures
docs/prereg_draft_retrieval.md  pre-registration and decision rules for every round
```

| Rounds | Question | Evidence |
|---|---|---|
| 2–4 | Context-preserving cut; weak local model cascade; Synthetic Hospital confirmation | `reports/draft-retrieval/round2-*`, `round3`, `round4` |
| 5–6 | Local confidence gate; fresh-patient confirmation | `round5-confidence.json`, `round6` |
| 7 | Date-shifted disclosure | `round7` |
| 8–11 | Bounded-contrast escalation; confirmations; LongHealth document orders | `round8`, `round10`, `round11` |
| 12–13 | Redacted disclosure; pre-registered new-question confirmation | `round12`, `round13` |
| 14–16 | Escalation payload frontier; diagnosis minimisation; LLM re-identification | `round14`, `round15`, `round16` |
| 17–20 | Residual linkage; attacker reading checks; LLM minimiser | `round17` … `round20` |

See `REPLICATION.md` at the repository root for commands.
