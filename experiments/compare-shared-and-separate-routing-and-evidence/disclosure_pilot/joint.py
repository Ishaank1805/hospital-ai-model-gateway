"""Audit the joint transcript of routing decisions and evidence releases."""
import json
import math
import random

from routing import ACCURACY, BUDGET, PATIENTS, TURNS


def fidelity(share):
    return 1 / (1 + math.exp(-share * BUDGET / TURNS))


def rate(secret, correlation, keep):
    return .5 + (2 * secret - 1) * correlation * (2 * keep - 1)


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
        "shared_route_only": (1., 0.),
        "shared_evidence_only": (0., 1.),
    }
    for policy, (route_share, evidence_share) in allocations.items():
        route_keep, bit_keep = fidelity(route_share), fidelity(evidence_share)
        ratios = log_ratios(correlation, route_keep, bit_keep)
        worst_case = BUDGET * (route_share + evidence_share)
        assert TURNS * max(map(abs, ratios)) <= worst_case + 1e-12
        violations = calls = correct_bits = 0
        utility = auditor = 0.
        for secret, turns in cohort:
            odds = peak = 0.
            for hard, truth, route_draw, bit_draw in turns:
                cloud = hard == (route_draw < route_keep)
                bit = truth == (bit_draw < bit_keep)
                observed = (1 + bit) if cloud else 0
                odds += ratios[observed]
                peak = max(peak, abs(odds))
                calls += cloud
                correct_bits += cloud and bit == truth
                utility += ACCURACY[hard][0] if not cloud else (
                    ACCURACY[hard][1] if bit == truth else .5)
            violations += peak > BUDGET + 1e-12
            auditor += .5 if abs(odds) < 1e-12 else (odds > 0) == bool(secret)
        if route_share + evidence_share <= 1:
            assert violations == 0
        print(json.dumps({"correlation": correlation, "patients": PATIENTS, "turns": TURNS,
                          "policy": policy, "budget_shares": [route_share, evidence_share],
                          "cloud_fraction": calls / (PATIENTS * TURNS),
                          "evidence_correct_when_sent": correct_bits / calls,
                          "modeled_answer_accuracy": utility / (PATIENTS * TURNS),
                          "auditor_accuracy": auditor / PATIENTS,
                          "ever_over_limit": violations / PATIENTS}))


if __name__ == "__main__":
    for correlation in (.30, .45, .49):
        evaluate(correlation)
