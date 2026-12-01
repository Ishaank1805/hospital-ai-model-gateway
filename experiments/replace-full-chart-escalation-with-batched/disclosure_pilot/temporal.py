"""Controlled repeated temporal QA with a known synthetic inference model."""
import json
import math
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
DISTRIBUTIONS["heldout_extreme"] = ((.86, .08, .04, .02), (.02, .04, .08, .86))
LIMIT = .90
FIDELITIES = (1.0, .95, .90, .85, .80, .75, .70, .65, .60, .55)


def disclose(action, gap, cutoff, draw):
    if action == "masked":
        return None
    if action == "predicate":
        return gap <= cutoff
    if isinstance(action, float):
        return (gap <= cutoff) == (draw < action)
    return gap


def observation_probability(action, observed, gap, cutoff):
    if isinstance(action, float):
        return action if observed == (gap <= cutoff) else 1 - action
    return float(observed == disclose(action, gap, cutoff, 0.0))


def posterior(prior, action, observation, cutoff, distribution):
    likelihood = [
        sum(w * observation_probability(action, observation, g, cutoff)
            for g, w in zip(GAPS, weights))
        for weights in distribution
    ]
    left, right = (1 - prior) * likelihood[0], prior * likelihood[1]
    return right / (left + right)


def confidence(probability):
    return max(probability, 1 - probability)


def decide(policy, beliefs, cutoff):
    if not beliefs:
        return policy
    # The release decision depends on public history and checks every
    # possible current observation under each modeled distribution.
    candidates = FIDELITIES if policy == "graded_ledger" else ("predicate",)
    for action in candidates:
        if all(confidence(posterior(prior, action, outcome, cutoff, distribution))
               <= LIMIT + 1e-12
               for distribution, prior in beliefs.items() for outcome in (False, True)):
            return action
    return "masked"



def budget_schedule(weights):
    assert len(weights) == TURNS and math.isclose(sum(weights), 1.0)
    budget = math.log(LIMIT / (1 - LIMIT))
    schedule = tuple(1 / (1 + math.exp(-budget * weight)) for weight in weights)
    assert math.isclose(sum(math.log(p / (1 - p)) for p in schedule), budget)
    return schedule


SCHEDULES = {
    "budget_uniform": budget_schedule((1 / TURNS,) * TURNS),
    "budget_front": budget_schedule((.5,) + (.5 / (TURNS - 1),) * (TURNS - 1)),
}


def run(family, distribution, seed):
    rng = random.Random(seed)
    noise = random.Random(seed + 10000)
    policies = ("masked", "relative", "predicate", "ledger", "panel_ledger", "graded_ledger", *SCHEDULES)
    totals = {policy: Counter() for policy in policies}
    for _ in range(PATIENTS):
        secret = rng.randrange(2)
        public_cutoffs = rng.choices((3, 7, 14), k=TURNS)
        gaps = rng.choices(GAPS, distribution[secret], k=TURNS)
        draws = [noise.random() for _ in gaps]
        for policy in policies:
            models = {"ledger": PANEL[:1], "panel_ledger": PANEL, "graded_ledger": PANEL}.get(policy, ())
            beliefs = dict.fromkeys(models, .5)
            audit = .5
            peak = .5
            schedule = SCHEDULES.get(policy)
            for turn, (cutoff, gap, draw) in enumerate(zip(public_cutoffs, gaps, draws)):
                action = schedule[turn] if schedule else decide(policy, beliefs, cutoff)
                value = disclose(action, gap, cutoff, draw)
                prior = audit
                beliefs = {model: posterior(prior, action, value, cutoff, model)
                           for model, prior in beliefs.items()}
                audit = posterior(audit, action, value, cutoff, distribution)
                peak = max(peak, confidence(audit))
                weighted = [(g, ((1-prior)*a + prior*b) *
                             observation_probability(action, value, g, cutoff))
                            for g, a, b in zip(GAPS, *distribution)]
                answer = sum(w for g, w in weighted if g <= cutoff) >= sum(
                    w for g, w in weighted if g > cutoff)
                totals[policy]["sufficient"] += action != "masked"
                totals[policy]["exact"] += action in ("predicate", "relative", 1.0)
                totals[policy]["correct"] += answer == (gap <= cutoff)
            totals[policy]["audit_accuracy"] += ((audit >= .5) == bool(secret)
                                                  if audit != .5 else .5)
            totals[policy]["ever_over_limit"] += peak > LIMIT + 1e-12
    for policy, counts in totals.items():
        if family in ("development", "shifted") and policy in ("panel_ledger", "graded_ledger"):
            assert counts["ever_over_limit"] == 0
        if policy in SCHEDULES:
            assert counts["ever_over_limit"] == 0
        print(json.dumps({"cohort": family, "seed": seed, "patients": PATIENTS,
                          "turns": TURNS, "policy": policy, "fidelity_schedule": SCHEDULES.get(policy), "posterior_limit": LIMIT,
                          "exact_release_fraction": counts["exact"] / (PATIENTS*TURNS),
                          "analytic_cloud_accuracy": counts["correct"] / (PATIENTS*TURNS),
                          "turn_fraction_without_current_evidence": 1 - counts["sufficient"]/(PATIENTS*TURNS),
                          "auditor_accuracy": counts["audit_accuracy"]/PATIENTS,
                          "ever_over_limit": counts["ever_over_limit"]/PATIENTS}))


if __name__ == "__main__":
    for index, (family, distribution) in enumerate(DISTRIBUTIONS.items()):
        run(family, distribution, 18431 + index)
