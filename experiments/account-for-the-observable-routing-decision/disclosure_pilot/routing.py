"""Measure inference from visible routing decisions alone."""
import json
import math
import random

PATIENTS = 20_000
TURNS = 10
LIMIT = .9
BUDGET = math.log(LIMIT / (1 - LIMIT))
BOUNDED = 1 / (1 + math.exp(-BUDGET / TURNS))
ACCURACY = {False: (.92, .95), True: (.55, .85)}


def evaluate(correlation):
    rng = random.Random(32791)
    cohort = [(secret, [(rng.random() < (.5 + correlation * (2 * secret - 1)),
                         rng.random()) for _ in range(TURNS)])
              for secret in (0, 1) for _ in range(PATIENTS // 2)]
    for name, fidelity in (("independent", .5), ("deterministic", 1.),
                           ("budgeted", BOUNDED)):
        call_rate_high = .5 + correlation * (2 * fidelity - 1)
        increment = math.log(call_rate_high / (1 - call_rate_high))
        calls = violations = 0
        utility = audit_accuracy = 0.
        for secret, turns in cohort:
            odds = peak = 0.
            for hard, draw in turns:
                cloud = draw < (fidelity if hard else 1 - fidelity)
                calls += cloud
                utility += ACCURACY[hard][cloud]
                odds += increment if cloud else -increment
                peak = max(peak, abs(odds))
            violations += peak > BUDGET + 1e-12
            audit_accuracy += .5 if abs(odds) < 1e-12 else (odds > 0) == bool(secret)
        if name == "budgeted":
            assert TURNS * increment <= BUDGET + 1e-12 and violations == 0
        print(json.dumps({"correlation": correlation, "policy": name, "patients": PATIENTS,
                          "turns": TURNS, "route_fidelity": fidelity,
                          "cloud_fraction": calls / (PATIENTS * TURNS),
                          "modeled_answer_accuracy": utility / (PATIENTS * TURNS),
                          "auditor_accuracy": audit_accuracy / PATIENTS,
                          "ever_over_limit": violations / PATIENTS}))


if __name__ == "__main__":
    for correlation in (0., .15, .30, .45):
        evaluate(correlation)
