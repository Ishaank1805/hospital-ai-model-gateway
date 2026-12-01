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

def risk(states, weights):
    return max(weights[s] for s in states) / sum(weights[s] for s in states)

def replay(session, priors, audit, bound=None, limit=.25):
    state, turns = session
    possible = STATES
    disclosed = 0
    utility = 0
    checkpoints = {}
    for turn, (mask, observed, reference_sufficient) in enumerate(turns, 1):
        proposal = tuple(s for s in possible if (s & mask).bit_count() % 2 == observed)
        # In a general filter the action itself is observable. Evaluate both
        # possible candidate values, so approval depends only on public state.
        partitions = [tuple(s for s in possible if (s & mask).bit_count()%2 == value)
                      for value in (0,1)]
        send = not priors or all(risk(part, prior) <= limit for prior in priors
                                 for part in partitions if part)
        if bound is not None:
            # Worst-case conditional mass when max prior weight / min <= bound.
            send = all(bound / (bound + len(part) - 1) <= limit
                       for part in partitions if part)
        if send:
            possible = proposal
            disclosed += 1
        assert state in possible
        utility += send or reference_sufficient
        if turn in (1,5,10):
            checkpoints[f"risk_{turn}"] = risk(possible,audit)
    return {**checkpoints,"over_limit":float(checkpoints["risk_10"]>limit),
            "raw_releases":disclosed,"sufficiency_proxy":utility/TURNS}

def main():
    uniform = (1,) * 16
    bit0_skew = tuple(3 if s & 1 else 1 for s in STATES)
    bit2_skew = tuple(3 if s & 4 else 1 for s in STATES)
    heldout_joint = tuple(5 if s & 5 == 5 else 1 for s in STATES)
    policies = {"uncapped":(),"uniform_filter":(uniform,),
                "panel_filter":(uniform,bit0_skew,bit2_skew)}
    expected = [("panel_filter", policies["panel_filter"], None, .25)]
    expected.extend((f"bounded_{ratio}", (), ratio, limit)
                    for ratio in (3,5) for limit in (.25,.35,.45))
    for name,weights in (("uniform",uniform),("known_skew",bit0_skew),("heldout_joint",heldout_joint)):
        rng = random.Random(SEED + 11)
        turns = synthetic_sessions(1500, SEED + 12, FAMILIES[0][1])
        sessions = []
        for _,original in turns:
            state = rng.choices(STATES,weights=weights,k=1)[0]
            sessions.append((state,[(mask,(state & mask).bit_count()%2,safe) for mask,_,safe in original]))
        for policy,priors,bound,limit in expected:
            results = [replay(session,priors,weights,bound,limit) for session in sessions]
            print(json.dumps({"audit":name,"policy":policy,"patients":len(sessions),
                              "prior_risk":risk(STATES,weights),"threshold":limit,
                              "audit_prior_ratio":max(weights)/min(weights),
                              **{key:statistics.mean(row[key] for row in results) for key in results[0]}}))

if __name__ == "__main__":
    main()
