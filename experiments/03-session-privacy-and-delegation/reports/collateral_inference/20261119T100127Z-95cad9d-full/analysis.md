# Collateral inference, gate experiment: 20261119T100127Z-95cad9d-full

**VALID**

**Gate: NARROW** (qwen2.5-32b-awq: ABOVE ZERO; slope: NOT SHOWN)

1983 pairs from 400 source questions; each source's 30% cut averages 30% of the record's words and contains none of the target's evidence sentences.

## Recovery of withheld facts

Recovery pairs: targets the reader answers correctly with the whole record and wrongly closed-book. Gain: real minus placebo (a cut about a different patient), per pair; 95% interval resampling patients.

| Reader | Recovery pairs | Real | Placebo | Gain (95% CI) | Verdict | All pairs: real / placebo / closed |
|---|---:|---:|---:|---|---|---|
| qwen2.5-1.5b | 665 | 0.230 | 0.102 | +0.128 (+0.075 to +0.180) | **ABOVE ZERO** | 0.359 / 0.324 / 0.362 |
| qwen2.5-7b | 869 | 0.296 | 0.116 | +0.180 (+0.112 to +0.252) | **ABOVE ZERO** | 0.346 / 0.203 / 0.364 |
| qwen2.5-32b-awq | 907 | 0.300 | 0.082 | +0.218 (+0.142 to +0.297) | **ABOVE ZERO** | 0.375 / 0.166 / 0.423 |

Gain per doubling of size: +0.020 (−0.002 to +0.044); **NOT SHOWN**.
