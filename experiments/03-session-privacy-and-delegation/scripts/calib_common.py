"""Calibrated minimization (Direction 3): the statistics and the per-threshold pieces.

Pre-registration: docs/prereg_calibrated_minimization.md. Nothing here needs a GPU, so
tests/test_calib.py checks all of it on a laptop.

Method: Learn-then-Test (Angelopoulos, Bates, Candes, Jordan and Lei, 2021). Each threshold on a
fixed grid is a null hypothesis "at this threshold some risk exceeds its target". Each risk gets a
valid p-value from the calibration patients; a threshold's p-value is the largest over its risks; a
family-wise error procedure then returns thresholds that ALL control EVERY risk at once with
probability at least 1 - delta over the draw of the calibration set. Any threshold chosen from that
set, for example the one that sends least, keeps the guarantee.

p-values, both valid for losses in [0, 1]:
- "hb": Hoeffding-Bentkus (Bates et al., 2021). Tight for rates such as "share of answers degraded".
- "wsr": a betting test after Waudby-Smith and Ramdas (2023). Adapts to low variance, which matters
  for an average quality loss whose per-patient values cluster near zero.
"""
from __future__ import annotations

import math
import re
from typing import Dict, List, Optional, Sequence, Tuple

import selqa_common as C

# ---- Pre-registered settings (docs/prereg_calibrated_minimization.md); change only before a full run.
GRID: Tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
DELTA = 0.05
DEGRADATION_DROP = 0.25
SHUFFLE_SEED = 20261105
RISKS: Dict[str, Dict] = {
    "quality_mean": {"target": 0.02, "method": "wsr", "signed": True,
                     "label": "average drop in SQuAD F1 against the full note"},
    "degradation_rate": {"target": 0.10, "method": "hb", "signed": False,
                         "label": f"share of answers whose F1 drops by more than {DEGRADATION_DROP}"},
    "safety_omission": {"target": 0.05, "method": "wsr", "signed": False,
                        "label": "share of the note's safety sentences left out (lexicon proxy)"},
}
CERTIFICATES: Dict[str, Tuple[str, ...]] = {
    "primary": ("quality_mean", "degradation_rate"),
    "secondary": ("quality_mean", "degradation_rate", "safety_omission"),
}
# ------------------------------------------------------------------------------------------------------

# Stand-in for Direction 1's safety tagger: sentences that mention allergies, contraindications,
# pregnancy, anticoagulation, kidney or liver function, resuscitation status, QT prolongation or G6PD.
SAFETY_PATTERN = re.compile(
    r"\b(allerg\w*|anaphyla\w*|contraindicat\w*|pregnan\w*|gestation\w*|breast-?feed\w*|lactating|"
    r"anticoagul\w*|warfarin|heparin|enoxaparin|apixaban|rivaroxaban|dabigatran|edoxaban|e?gfr|"
    r"creatinine|dialysis|ckd|chronic kidney|renal (?:failure|insufficiency|impairment)|"
    r"kidney (?:failure|injury|disease)|hepatic (?:failure|impairment)|liver (?:failure|cirrhosis)|"
    r"cirrhosis|dnr|do[- ]not[- ]resuscitate|code status|qtc? prolong\w*|long qt|g6pd)\b",
    re.IGNORECASE,
)


def safety_sentences(note: str, spans: Sequence[Sequence[int]]) -> List[int]:
    return [i for i, (s, e) in enumerate(spans) if SAFETY_PATTERN.search(note[s:e])]


def context_at(note: str, spans: Sequence[Sequence[int]], scores: Sequence[float], tau: float) -> Tuple[str, List[int]]:
    """Every sentence scoring at least tau, in source order, joined by newlines as the selector does.
    If none qualifies, the best-scoring sentence alone, so a context is never empty."""
    keep = [i for i, s in enumerate(scores) if s >= tau]
    if not keep and scores:
        keep = [max(range(len(scores)), key=lambda i: (scores[i], -i))]
    text = "\n".join(note[spans[i][0]:spans[i][1]].strip() for i in keep)
    return text, keep


def job_key(question: str, context: str) -> str:
    return C.sha256_text(question + "\x00" + context)


# ---- losses ----------------------------------------------------------------------------------------

def unit_loss(risk: str, f1_full: float, f1_tau: float, safety_total: int, safety_kept: int) -> float:
    """The risk's per-patient loss on the [0, 1] scale the p-values need."""
    drop = f1_full - f1_tau
    if risk == "quality_mean":
        return (drop + 1.0) / 2.0  # signed drop in [-1, 1], mapped onto [0, 1]
    if risk == "degradation_rate":
        return 1.0 if drop > DEGRADATION_DROP else 0.0
    if risk == "safety_omission":
        return (safety_total - safety_kept) / safety_total if safety_total else 0.0
    raise KeyError(risk)


def unit_target(risk: str) -> float:
    spec = RISKS[risk]
    return (spec["target"] + 1.0) / 2.0 if spec["signed"] else spec["target"]


def to_original(risk: str, unit_value: float) -> float:
    return 2.0 * unit_value - 1.0 if RISKS[risk]["signed"] else unit_value


# ---- p-values --------------------------------------------------------------------------------------

def _log_binom_cdf(k: int, n: int, p: float) -> float:
    if k < 0:
        return -math.inf
    if k >= n:
        return 0.0
    logs = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * math.log(p) + (n - i) * math.log1p(-p)
            for i in range(k + 1)]
    top = max(logs)
    return top + math.log(sum(math.exp(v - top) for v in logs))


def hb_pvalue(losses: Sequence[float], alpha: float) -> float:
    """Hoeffding-Bentkus p-value for H0: mean loss >= alpha, losses in [0, 1]."""
    n = len(losses)
    if n == 0:
        return 1.0
    r = sum(losses) / n
    if r >= alpha:
        return 1.0
    k = math.ceil(round(n * r, 9))
    bentkus = math.e * math.exp(_log_binom_cdf(k, n, alpha))
    h = (r * math.log(r / alpha) if r > 0 else 0.0) + (1 - r) * math.log((1 - r) / (1 - alpha))
    hoeffding = math.exp(-n * h)
    return float(min(1.0, bentkus, hoeffding))


BET_TRUNCATION = 0.75


def wsr_pvalue(losses: Sequence[float], alpha: float, level: float = DELTA) -> float:
    """Betting p-value for H0: mean loss >= alpha, losses in [0, 1], data in the given order.

    Wealth K_t = prod (1 + lam_t (alpha - x_t)), where lam_t is fixed before x_t is seen and lies in
    [0, c / (1 - alpha)] with c < 1, so every factor stays above 1 - c > 0. Under H0 each factor has
    expectation at most 1, so by Ville's inequality P(sup K_t >= 1/p) <= p, and p = 1 / sup K_t is
    valid. lam_t is the aGRAPA bet of Waudby-Smith and Ramdas (2023), sized from the running mean and
    variance of earlier losses; the sizing affects power only, never validity. `level` is unused by
    this bet and kept so every p-value function takes the same arguments.
    """
    x = [float(v) for v in losses]
    if not x:
        return 1.0
    cap = BET_TRUNCATION / (1.0 - alpha)
    total, sq, log_wealth, best = 0.0, 0.0, 0.0, 0.0
    for t, xt in enumerate(x):
        mu = (total + 0.5) / (t + 1)          # earlier losses plus one pseudo-observation at 0.5
        var = (sq + 0.25) / (t + 1)
        gap = alpha - mu
        lam = min(max(gap / (var + gap * gap), 0.0), cap)
        log_wealth += math.log1p(lam * (alpha - xt))
        best = max(best, log_wealth)
        total += xt
        sq += (xt - (total + 0.5) / (t + 2)) ** 2
    return float(min(1.0, math.exp(-best)))


def pvalue(method: str, losses: Sequence[float], alpha: float, level: float) -> float:
    if method == "hb":
        return hb_pvalue(losses, alpha)
    if method == "wsr":
        return wsr_pvalue(losses, alpha, level)
    raise KeyError(method)


# ---- family-wise error procedures ------------------------------------------------------------------

def fixed_sequence(pvals: Sequence[float], order: Sequence[int], delta: float) -> List[int]:
    """Test hypotheses in `order` at level delta, stopping at the first that is not rejected."""
    certified = []
    for j in order:
        if pvals[j] > delta:
            break
        certified.append(j)
    return certified


def bonferroni(pvals: Sequence[float], delta: float) -> List[int]:
    return [j for j, p in enumerate(pvals) if p <= delta / len(pvals)]


def learn_then_test(unit_losses: Dict[str, Sequence[Sequence[float]]], risks: Sequence[str], delta: float = DELTA,
                    procedure: str = "fixed_sequence") -> Dict:
    """unit_losses[risk][i][j] = patient i's loss at grid threshold j, rows in a fixed shuffled order.

    fixed_sequence tests from the most conservative threshold (lowest) upwards. It is the most
    powerful choice when every risk grows as the threshold rises, as these do. bonferroni makes no
    such assumption and is the fallback for risks that do not.
    """
    m = len(GRID)
    level = delta / m if procedure == "bonferroni" else delta
    table = []
    for j in range(m):
        per_risk = {}
        for risk in risks:
            column = [row[j] for row in unit_losses[risk]]
            per_risk[risk] = pvalue(RISKS[risk]["method"], column, unit_target(risk), level)
        table.append({"tau": GRID[j], "p": per_risk, "p_max": max(per_risk.values())})
    p_max = [row["p_max"] for row in table]
    if procedure == "fixed_sequence":
        certified = fixed_sequence(p_max, list(range(m)), delta)
    elif procedure == "bonferroni":
        certified = bonferroni(p_max, delta)
    else:
        raise KeyError(procedure)
    for j, row in enumerate(table):
        row["certified"] = j in certified
    return {"procedure": procedure, "delta": delta, "risks": list(risks), "table": table, "certified": certified}


# ---- small helpers ---------------------------------------------------------------------------------

def mean(values: Sequence[float]) -> Optional[float]:
    return sum(values) / len(values) if values else None


def bootstrap_ci(values: Sequence[float], seed: int = SHUFFLE_SEED, resamples: int = 4000) -> Tuple[float, float]:
    import numpy as np

    x = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, x.size, size=(resamples, x.size))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)
