"""Synthetic unit experiment for cumulative release policies."""
import json
import random
import statistics

SEED = 7292
STATES = tuple(range(16))
FAMILIES = (("independent", (1, 2, 4, 8)), ("overlapping", (3, 6, 12, 9)))
TURNS = 10
PAIRED_DRAWS = 2000

def synthetic_sessions(count, seed, masks):
    rng = random.Random(seed)
    sessions = []
    for _ in range(count):
        state = rng.choice(STATES)
        turns = []
        for mask in rng.sample(list(masks) * 3, TURNS):
            signal = (state & mask).bit_count() % 2
            # A permissible reference retains an abstract task relation in most cases.
            reference_sufficient = rng.random() < .85
            turns.append((mask, signal, reference_sufficient))
        sessions.append((state, turns))
    return sessions

def replay(session, policy):
    true_state, turns = session
    possible = STATES
    draws = {}
    raw_count = 0
    sufficient = 0
    restriction_count = 0
    for i, (mask, observed, safe_sufficient) in enumerate(turns, 1):
        proposal = tuple(s for s in possible if (s & mask).bit_count() % 2 == observed)
        if policy == "per_request_masking":
            send = True
        elif policy.startswith("raw_count_cap"):
            send = raw_count < int(policy.rsplit("_",1)[-1])
        elif policy == "cumulative_filter":
            send = len(proposal) >= 4
        elif policy == "local_reference_only":
            send = False
        else:
            raise ValueError(policy)
        if send:
            raw_count += 1
            possible = proposal
        else:
            restriction_count += 1
        sufficient += send or safe_sufficient
        assert true_state in possible
        if i in (1, 5, 10):
            draws[i] = 1 / len(possible)
    return {
        "posterior_after_1": draws[1], "posterior_after_5": draws[5],
        "posterior_after_10": draws[10], "exactly_determined": float(draws[10] == 1),
        "over_risk_limit": float(draws[10] > .25), "raw_releases": raw_count,
        "reference_releases": restriction_count, "task_sufficiency_proxy": sufficient / TURNS,
    }

def mean(rows, key):
    return statistics.mean(row[key] for row in rows)

def main():
    print(json.dumps({"seed": SEED, "turns": TURNS, "risk_limit": .25,
                      "definition": "posterior under known synthetic signal model",
                      "utility": "simulated sufficiency, no LLM outputs"}))
    for family, masks in FAMILIES:
        calibration = synthetic_sessions(400, SEED, masks)
        held_out = synthetic_sessions(1000, SEED + 1, masks)
        desired = mean([replay(s,"cumulative_filter") for s in calibration],"raw_releases")
        cap = round(desired)
        policies = (f"raw_count_cap_{cap}", "per_request_masking",
                    "cumulative_filter", "local_reference_only")
        scores = {p:[replay(s,p) for s in held_out] for p in policies}
        rng = random.Random(SEED + 2)
        for policy, rows in scores.items():
            print(json.dumps({"family":family,"patients":len(rows),"policy":policy,
                              "calibration_filter_mean_releases":desired,
                              **{key:mean(rows,key) for key in rows[0]}}))
        baseline = scores[policies[0]]
        filtered = scores["cumulative_filter"]
        delta = [a["task_sufficiency_proxy"]-b["task_sufficiency_proxy"] for a,b in zip(filtered,baseline)]
        bootstrap = sorted(statistics.mean(rng.choices(delta,k=len(delta))) for _ in range(PAIRED_DRAWS))
        print(json.dumps({"family":family,"comparison":"filter_vs_calibrated_raw_count",
                          "proxy_gain":statistics.mean(delta),
                          "paired_95ci":[bootstrap[49],bootstrap[1949]]}))

if __name__ == "__main__":
    main()
