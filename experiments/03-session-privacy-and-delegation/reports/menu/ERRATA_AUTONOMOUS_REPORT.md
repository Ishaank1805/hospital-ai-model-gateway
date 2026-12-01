# Errata: AUTONOMOUS_REPORT.md

Written 2026-11-09. `AUTONOMOUS_REPORT.md` is kept unchanged; this file records where it is wrong. The
authoritative values are the committed recheck files, which recompute exactly from their stored rows.

## Section 3.1, recheck of `20261107T180225Z-5553d15-full`

The "Materially different" column is wrong in seven of eight rows. Exact match and mean similarity are
correct. Source: `reports/menu/20261107T180225Z-5553d15-full/rechecks/summary-20261108T112321Z.md`.

| Reader | Host | Report says | Correct |
|---|---|---:|---:|
| qwen2.5-0.5b (control) | gnode007 | 0.040 | 0.020 |
| qwen2.5-1.5b | gnode007 | 0.050 | 0.020 |
| qwen2.5-3b | gnode007 | 0.020 | 0.010 |
| qwen2.5-7b | slc-ltrc | 0.035 | 0.015 |
| qwen2.5-14b | slc-ltrc | 0.025 | 0.000 |
| qwen2.5-32b-awq (autoawq) | slc-ltrc | 0.005 | 0.005 |
| qwen2.5-3b | slc-ltrc | 0.045 | 0.020 |
| qwen2.5-0.5b | slc-ltrc | 0.050 | 0.045 |

Section 3.2 (the sanity recheck of the clean run) matches its summary file.

## Other corrections

- The deviation it recorded names commit `dff32bd` as the clean run's scoring commit; the run was scored at
  `e7453cc`.
- Its Phase 5B.2 row says the clean run was generated on "slc-ltrc & Ada": the Llama readers ran on the
  cluster, against the clean re-run's one-machine rule. See the 2026-11-09 corrections in
  `docs/prereg_menu.md`.
- No verdict in any report depends on the misreported column: the decision to re-run was made from the
  committed summary (qwen2.5-0.5b on slc-ltrc, exact match 0.625 against a threshold of 0.630).
