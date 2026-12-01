"""Controlled repeated temporal QA with a known synthetic inference model."""
import json
import random
from collections import Counter

PATIENTS = 5000
TURNS = 10
GAPS = (2, 5, 11, 20)
DISTRIBUTIONS = {
    "development": ((.45, .30, .15, .10), (.10, .15, .30, .45)),
    "shifted": ((.60, .25, .10, .05), (.05, .10, .25, .60)),
}
PANEL = tuple(DISTRIBUTIONS.values())
DISTRIBUTIONS["heldout_stronger"] = ((.70, .20, .07, .03), (.03, .07, .20, .70))
LIMIT = .90


def disclose(action, gap, cutoff):
    if action == "masked":
        return None
    if action == "predicate":
        return gap <= cutoff
    return gap


def posterior(prior, action, observation, cutoff, distribution):
    likelihood = []
    for weights in distribution:
        likelihood.append(sum(w for g, w in zip(GAPS, weights)
                              if disclose(action, g, cutoff) == observation))
    left, right = (1 - prior) * likelihood[0], prior * likelihood[1]
    return right / (left + right)


def confidence(probability):
    return max(probability, 1 - probability)


def decide(policy, beliefs, cutoff):
    if not beliefs:
        return policy
    # The release decision depends on public history and checks every
    # possible current observation under each modeled distribution.
    if all(confidence(posterior(prior, "predicate", outcome, cutoff, distribution))
           <= LIMIT + 1e-12
           for distribution, prior in beliefs.items() for outcome in (False, True)):
        return "predicate"
    return "masked"


def run(family, distribution, seed):
    rng = random.Random(seed)
    policies = ("masked", "relative", "predicate", "ledger", "panel_ledger")
    totals = {policy: Counter() for policy in policies}
    for _ in range(PATIENTS):
        secret = rng.randrange(2)
        public_cutoffs = rng.choices((3, 7, 14), k=TURNS)
        gaps = rng.choices(GAPS, distribution[secret], k=TURNS)
        for policy in policies:
            models = {"ledger": PANEL[:1], "panel_ledger": PANEL}.get(policy, ())
            beliefs = dict.fromkeys(models, .5)
            audit = .5
            peak = .5
            for cutoff, gap in zip(public_cutoffs, gaps):
                action = decide(policy, beliefs, cutoff)
                value = disclose(action, gap, cutoff)
                beliefs = {model: posterior(prior, action, value, cutoff, model)
                           for model, prior in beliefs.items()}
                audit = posterior(audit, action, value, cutoff, distribution)
                peak = max(peak, confidence(audit))
                if action == "masked":
                    # Bayes-optimal cloud answer given earlier observed turns.
                    prevalence = sum(((1-audit)*a + audit*b) for g, a, b
                                     in zip(GAPS, *distribution) if g <= cutoff)
                    answer = prevalence >= .5
                else:
                    answer = value if action == "predicate" else value <= cutoff
                    totals[policy]["sufficient"] += 1
                totals[policy]["correct"] += answer == (gap <= cutoff)
            totals[policy]["audit_accuracy"] += ((audit >= .5) == bool(secret)
                                                  if audit != .5 else .5)
            totals[policy]["ever_over_limit"] += peak > LIMIT + 1e-12
    for policy, counts in totals.items():
        print(json.dumps({"cohort": family, "seed": seed, "patients": PATIENTS,
                          "turns": TURNS, "policy": policy, "posterior_limit": LIMIT,
                          "analytic_cloud_accuracy": counts["correct"] / (PATIENTS*TURNS),
                          "turn_fraction_without_current_evidence": 1 - counts["sufficient"]/(PATIENTS*TURNS),
                          "auditor_accuracy": counts["audit_accuracy"]/PATIENTS,
                          "ever_over_limit": counts["ever_over_limit"]/PATIENTS}))


if __name__ == "__main__":
    for index, (family, distribution) in enumerate(DISTRIBUTIONS.items()):
        run(family, distribution, 18431 + index)
