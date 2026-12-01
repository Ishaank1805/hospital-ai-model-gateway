"""Audit the joint transcript of routing decisions and evidence releases."""
import json
import math
import random
from functools import lru_cache

from routing import ACCURACY, BUDGET, PATIENTS, TURNS


def fidelity(share):
    return 1 / (1 + math.exp(-share * BUDGET / TURNS))


def rate(secret, correlation, keep):
    return .5 + (2 * secret - 1) * correlation * (2 * keep - 1)


@lru_cache(maxsize=None)
def log_ratios(correlation, route_keep, bit_keep):
    likelihoods = []
    for secret in (0, 1):
        call = rate(secret, correlation, route_keep)
        positive = rate(secret, correlation, bit_keep)
        likelihoods.append((1 - call, call * (1 - positive), call * positive))
    return [math.log(p1 / p0) for p0, p1 in zip(*likelihoods)]


def evaluate(correlation):
    rng = random.Random(61975)
    cohort = []
    for index in range(PATIENTS):
        secret = index % 2
        propensity = .5 + (2 * secret - 1) * correlation
        turns = [(rng.random() < propensity, rng.random() < propensity,
                  rng.random(), rng.random()) for _ in range(TURNS)]
        cohort.append((secret, turns))
    allocations = {
        "independent": (0., 0.),
        "separate_full": (1., 1.),
        "shared_equal": (.5, .5),
        "shared_call_adaptive": (.5, .5),
        "shared_first_five_calls": (.5, .5),
        "shared_route_only": (1., 0.),
        "shared_evidence_only": (0., 1.),
    }
    for policy, (route_share, evidence_share) in allocations.items():
        route_keep = fidelity(route_share)
        evidence_budget = evidence_share * BUDGET
        route_charge = route_share * BUDGET / TURNS
        evidence_spent = 0.0
        violations = calls = correct_bits = 0
        utility = auditor = 0.
        for secret, turns in cohort:
            odds = peak = 0.
            remaining = evidence_budget
            for turn, (hard, truth, route_draw, bit_draw) in enumerate(turns):
                charge = evidence_budget / TURNS
                if policy == "shared_call_adaptive":
                    charge = remaining / max(1, (TURNS - turn) / 2)
                elif policy == "shared_first_five_calls":
                    charge = min(remaining, evidence_budget / 5)
                bit_keep = 1 / (1 + math.exp(-charge))
                ratios = log_ratios(correlation, route_keep, bit_keep)
                cloud = hard == (route_draw < route_keep)
                bit = truth == (bit_draw < bit_keep)
                observed = (1 + bit) if cloud else 0
                assert abs(ratios[observed]) <= route_charge + cloud * charge + 1e-12
                remaining -= cloud * charge
                odds += ratios[observed]
                peak = max(peak, abs(odds))
                calls += cloud
                correct_bits += cloud and bit == truth
                utility += ACCURACY[hard][0] if not cloud else (
                    ACCURACY[hard][1] if bit == truth else .5)
            assert remaining >= -1e-12
            evidence_spent += evidence_budget - remaining
            violations += peak > BUDGET + 1e-12
            auditor += .5 if abs(odds) < 1e-12 else (odds > 0) == bool(secret)
        if route_share + evidence_share <= 1:
            assert violations == 0
        print(json.dumps({"correlation": correlation, "patients": PATIENTS, "turns": TURNS,
                          "policy": policy, "budget_shares": [route_share, evidence_share],
                          "mean_evidence_budget_spent": evidence_spent / PATIENTS,
                          "cloud_fraction": calls / (PATIENTS * TURNS),
                          "evidence_correct_when_sent": correct_bits / calls,
                          "modeled_answer_accuracy": utility / (PATIENTS * TURNS),
                          "auditor_accuracy": auditor / PATIENTS,
                          "ever_over_limit": violations / PATIENTS}))


if __name__ == "__main__":
    for correlation in (.30, .45, .49):
        evaluate(correlation)
