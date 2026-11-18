"""Evaluate routing policies on patient-held-out, paired action outcomes."""
import json
import sys
from collections import defaultdict

import numpy as np

from action_allocation import allocate
from longhealth_headroom import paired_gain

OVERRIDES = ("retrieve", "escalate")


def ridge_predictions(train, targets, test):
    mean = train.mean(axis=0)
    scale = train.std(axis=0)
    scale[scale == 0] = 1
    train = (train - mean) / scale
    test = (test - mean) / scale
    outcome_mean = targets.mean(axis=0)
    penalty = np.eye(train.shape[1]) * 10
    weights = np.linalg.solve(train.T @ train + penalty, train.T @ (targets - outcome_mean))
    return test @ weights + outcome_mean


def patient_folds(rows, count=5):
    patients = sorted({row["patient"] for row in rows})
    if len(patients) < count:
        raise ValueError(f"Need at least {count} distinct patients")
    for fold in range(count):
        held_out = set(patients[fold::count])
        yield ([row for row in rows if row["patient"] not in held_out],
               [row for row in rows if row["patient"] in held_out])


def learned_scores(train, test, fields):
    features = lambda rows: np.asarray([[row["features"][name] for name in fields] for row in rows])
    targets = np.asarray([[int(row["correct"][action]) - int(row["correct"]["accept"])
                           for action in OVERRIDES] for row in train])
    return ridge_predictions(features(train), targets, features(test)).T


def activation_scores(train, test):
    x = np.array([row["features"]["early"] for row in train])
    z = np.array([row["features"]["early"] for row in test])
    mean, scale = x.mean(0), np.maximum(x.std(0), .01)
    x, z = (x - mean) / scale, (z - mean) / scale
    targets = np.array([[int(row["correct"][a]) - int(row["correct"]["accept"])
                         for a in OVERRIDES] for row in train])
    prior = targets.mean(0)
    kernel = x @ x.T / x.shape[1]
    dual = np.linalg.solve(kernel + np.eye(len(x)), targets - prior)
    return (prior + (z @ x.T / x.shape[1]) @ dual).T


def evaluate(rows, quota=0.25):
    policies = defaultdict(list)
    root_fields = ("margin", "entropy", "retrieval_gap")
    rng = np.random.default_rng(20261118)
    for train, test in patient_folds(rows):
        count = int(len(test) * quota)
        margins = np.asarray([row["features"]["margin"] for row in test])
        gap = np.asarray([row["features"]["retrieval_gap"] for row in test])
        predicted = learned_scores(train, test, root_fields)
        provenance = learned_scores(train, test, root_fields + ("different_source",))
        # Give the cascade priority on its escalation ranking, then spend
        # its identical local reread quota among remaining questions.
        priority = 1 + float(np.ptp(gap))

        def rerank(escalation_scores):
            ranks = np.argsort(np.argsort(escalation_scores, kind="stable"), kind="stable")
            return priority * ranks

        labels = [[int(row["correct"][action]) - int(row["correct"]["accept"])
                   for row in test] for action in OVERRIDES]
        early = activation_scores(train, test)
        scores = {
            "random": rng.random((2, len(test))),
            "confidence_cascade": (-gap, rerank(-margins)),
            "signed_swap_cascade": (-gap, rerank(predicted[1])),
            "joint_routing": predicted,
            "joint_with_provenance": provenance,
            "early_action_probe": early,
            "early_and_structured": (early + provenance) / 2,
            "matched_oracle": labels,
        }
        for name, (repair, swap) in scores.items():
            actions = allocate(repair, swap, count, count)
            policies[name].extend((row, action) for row, action in zip(test, actions))

    baseline = {row["id"]: row["correct"][action] for row, action in policies["confidence_cascade"]}
    fixed = {row["id"]: row["correct"]["accept"] for row in rows}
    for name, choices in policies.items():
        patient_deltas = defaultdict(list)
        fixed_deltas = defaultdict(list)
        count_by_action = defaultdict(int)
        correct = 0
        external_words = 0
        for row, action in choices:
            is_correct = row["correct"][action]
            correct += is_correct
            count_by_action[action] += 1
            if action == "escalate":
                external_words += row["base_words"]
            patient_deltas[row["patient"]].append(int(is_correct) - int(baseline[row["id"]]))
            fixed_deltas[row["patient"]].append(int(is_correct) - int(fixed[row["id"]]))
        yield {"policy": name, "items": len(choices), "patients": len(patient_deltas),
               "accuracy": correct / len(choices), "action_counts": dict(count_by_action),
               "external_chart_words": external_words,
               "vs_accept": paired_gain(list(fixed_deltas.values())),
               "vs_confidence": paired_gain(list(patient_deltas.values()))}


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8") as source:
        rows = [json.loads(line) for line in source]
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Each action outcome row must have a unique item ID")
    for result in evaluate(rows):
        print(json.dumps(result), flush=True)
