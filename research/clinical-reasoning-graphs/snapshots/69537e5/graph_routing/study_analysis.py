"""Patient-clustered analysis of fixed graph study outputs."""
import json
import random
from collections import defaultdict
from pathlib import Path

SOURCE = "ec37ed73-569b-4df5-b83b-f2dea7796587"


def paired(rows, arm, reference):
    groups = defaultdict(list)
    for row in rows:
        groups[row["patient"]].append(int(row["arms"][arm].get("correct",False)) -
                                      int(row["arms"][reference].get("correct",False)))
    keys=sorted(groups)
    rng=random.Random(20261118)
    samples=[]
    for _ in range(2000):
        values=[v for key in rng.choices(keys,k=len(keys)) for v in groups[key]]
        samples.append(sum(values)/len(values))
    samples.sort()
    return {"difference":sum(sum(v) for v in groups.values())/len(rows),
            "patient_bootstrap_95ci":[samples[50],samples[1949]]}


def main():
    root=Path.home()/"tah/engine/runs"
    files=[p for p in root.rglob("graph-pilot.jsonl") if SOURCE in p.parts]
    if len(files)!=1:
        raise ValueError("Expected one completed graph outcome file")
    rows=[json.loads(line) for line in files[0].read_text().splitlines()]
    if len({(r["patient"],r["question_id"]) for r in rows})!=len(rows):
        raise ValueError("Duplicate study items")
    import copy
    original = copy.deepcopy(rows)
    for row in rows:
        for arm in list(row["arms"]):
            if not arm.startswith("direct") and not row["graph_valid"]:
                row["arms"][arm] = copy.deepcopy(row["arms"]["direct_strong"])
    valid=[r for r in rows if r["graph_valid"]]
    print(json.dumps({"policy": "structural validation fallback to cached direct strong",
                      "offline_replay": True}), flush=True)
    invalid=[r for r in original if not r["graph_valid"]]
    print(json.dumps({"invalid_graphs":len(invalid),
                      "planner_cap_hits":sum(r["planner_cost"]["output_tokens"] >= 280 for r in invalid),
                      "fallback_correct":sum(r["arms"]["direct_strong"]["correct"] for r in invalid)}),flush=True)
    print(json.dumps({"source":SOURCE,"items":len(rows),"patients":len({r["patient"] for r in rows}),
                      "valid_graphs":len(valid)}),flush=True)
    for arm in rows[0]["arms"]:
        successes=sum(r["arms"][arm].get("correct",False) for r in rows)
        cost=[]
        for r in rows:
            calls=list(r["arms"][arm].get("calls",[]))
            if not arm.startswith("direct"):
                calls.append(r["planner_cost"])
            cost.append({"tokens":sum(c["input_tokens"]+c["output_tokens"] for c in calls),
                         "wall":sum(c.get("wall_seconds",c["seconds"]) for c in calls),
                         "calls":len(calls)})
        print(json.dumps({"arm":arm,"accuracy":successes/len(rows),
                          "valid_only_accuracy":sum(r["arms"][arm].get("correct",False) for r in valid)/len(valid),
                          "mean_tokens":sum(c["tokens"] for c in cost)/len(cost),
                          "mean_call_wall_seconds":sum(c["wall"] for c in cost)/len(cost),
                          "mean_calls":sum(c["calls"] for c in cost)/len(cost),
                          "vs_direct_strong":paired(rows,arm,"direct_strong")}),flush=True)
    for a,b in (("graph_small_strong_synthesis","linear_small_strong_synthesis"),
                ("graph_routed","graph_small_strong_synthesis"),
                ("graph_routed","graph_strong")):
        print(json.dumps({"comparison":a+" minus "+b,"all":paired(rows,a,b),
                          "valid_only":paired(valid,a,b)}),flush=True)
    nodes=[json.loads(r["planner"][r["planner"].index("{"):r["planner"].rindex("}")+1])["nodes"] for r in valid]
    print(json.dumps({"graph_count":len(nodes),"mean_nodes":sum(map(len,nodes))/len(nodes),
                      "multiple_parent_graphs":sum(any(len(n["deps"])>1 for n in ns) for ns in nodes),
                      "parallel_root_graphs":sum(sum(not n["deps"] for n in ns)>1 for ns in nodes)}),flush=True)


if __name__=="__main__":
    main()
