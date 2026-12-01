"""Measure direct date exposure in serialized synthetic encounter requests."""
import gzip
import json
import random
import re
import statistics

DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
HEADER = re.compile(r"^Encounter date: (\d{4}-\d{2}-\d{2})")
PROVIDER = re.compile(r"(?im)^Provider:[ \t]*[^\r\n]+")
SEPARATOR = "\n\n-------------- NEW DOCUMENT --------------\n\n"
with gzip.open("cohort.jsonl.gz", "rt") as stream:
    cases = [json.loads(line) for line in stream]
assert len(cases) == len({c["patient_id"] for c in cases}) == 160

def requests(case):
    eligible = []
    for note in case["documents"].split(SEPARATOR):
        match = HEADER.match(note)
        if match:
            eligible.append((match[1], note))
    rng = random.Random(f"2026:{case['patient_id']}")
    rng.shuffle(eligible)
    # Pick distinct encounter anchors and retain up to ten requests.
    encounters = {}
    for anchor,note in eligible:
        encounters.setdefault(anchor,note)
    requests = [(anchor, note[:1570], f"What was the chief complaint at the encounter on {anchor}?")
                for anchor,note in list(encounters.items())[:10]]
    return requests

def replay(turns, policy):
    disclosed = set()
    active = set()
    anchors = {anchor for anchor,_,_ in turns}
    exposures = {}
    rewrites = 0
    sent = 0
    for turn, (_, chart, question) in enumerate(turns, start=1):
        if turn == 4 and policy == "reset_ledger":
            active.clear()
        chart = PROVIDER.sub("Provider: [provider]",chart)
        visible = set(DATE.findall(chart + "\n" + question))
        if policy == "chart_only":
            chart = DATE.sub("[date]",chart)
        elif policy=="whole_request" or (policy in ("persistent_ledger","reset_ledger")
                                        and len(active|visible)>2):
            aliases={value:f"Encounter {i+1}" for i,value in enumerate(sorted(visible))}
            chart,question=[DATE.sub(lambda m:aliases[m[0]],text) for text in (chart,question)]
            rewrites+=1
        serialized=json.dumps({"evidence":chart,"question":question})
        outbound=set(DATE.findall(serialized))
        assert not outbound or outbound<=visible
        active.update(outbound)
        disclosed.update(outbound)
        sent+=len(serialized.encode())
        exposures[turn]=len(disclosed & anchors)
    return exposures,len(disclosed),rewrites,sent

def main():
    sessions = [requests(c) for c in cases]
    assert all(sessions)
    print(json.dumps({"patients":len(sessions),"session_length_range":[min(map(len,sessions)),max(map(len,sessions))],
                      "policy":"two novel exact date strings, restart before turn four",
                      "scope":"direct ISO date exposure only, no inferred dates or model utility"}))
    for policy in ("per_request","chart_only","whole_request","reset_ledger","persistent_ledger"):
        results=[replay(session,policy) for session in sessions]
        for turn in (1,3,5,10):
            observed=[r[0][turn] for r in results if turn in r[0]]
            if observed:
                print(json.dumps({"policy":policy,"turn":turn,"eligible_patients":len(observed),
                                  "mean_unique_encounter_anchors":statistics.mean(observed),
                                  "max_unique_encounter_anchors":max(observed)}))
        direct=[row[1] for row in results]
        print(json.dumps({"policy":policy,"mean_distinct_iso_dates":statistics.mean(direct),
                          "sessions_with_over_two_dates":sum(n>2 for n in direct),
                          "rewrites":sum(r[2] for r in results),"total_request_bytes":sum(r[3] for r in results)}))

if __name__ == "__main__":
    main()
