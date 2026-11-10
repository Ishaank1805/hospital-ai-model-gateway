"""Actual two-environment CLI checks on synthetic fixtures, independent of QA labels."""
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from kg_selector.__main__ import project_emr


def main():
    run=Path(sys.argv[1]);cpu_python=Path(sys.argv[2]).absolute()
    frozen=run/"frozen.json"
    policy=json.loads(frozen.read_text())["method"] if frozen.exists() else "focus65"
    cases=[("structured-medicine","--emr","kg_structured.json","Show my medications",["Metformin 500 mg","Aspirin 81 mg","stopped after gastrointestinal bleeding"],["RBS","No fever"]),
           ("prose-medicine","--note","kg_note.txt","Show my medications",["Metformin 500 mg","Aspirin 81 mg","stopped after gastrointestinal bleeding"],["RBS","No fever"]),
           ("structured-labs","--emr","kg_structured.json","What were the RBS values and dates?",["90","120","mg/dL","2024-01-01","2024-02-01"],[]),
           ("prose-labs","--note","kg_note.txt","What were the RBS values and dates?",["90","120","mg/dL","2024-01-01","2024-02-01"],[]),
           ("prose-negative","--note","kg_note.txt","Was fever reported?",["No fever was reported over the last four days."],[])]
    timings=[]
    for label,flag,name,question,required,excluded in cases:
        source=ROOT/"tests/fixtures"/name;output=run/f"cli-{label}.json"
        start=time.perf_counter()
        subprocess.run([sys.executable,str(ROOT/"scripts/kg_mention_cli.py"),flag,str(source),"--question",question,
                        "--cpu-python",str(cpu_python),"--artifacts","artifacts","--policy",policy,"--output",str(output)],check=True)
        elapsed=time.perf_counter()-start;result=json.loads(output.read_text())
        text=project_emr(source) if flag=="--emr" else source.read_text()
        assert result["context"]=="\n".join(text[a:b] for a,b in result["spans"])
        assert all(t.lower() in result["context"].lower() for t in required),(label,"required evidence missing")
        assert all(t.lower() not in result["context"].lower() for t in excluded),(label,"unrequested category")
        timings.append({"case":label,"passed":True,"seconds":elapsed,"original_tokens":result["original_tokens"],"selected_tokens":result["tokens"]})
        print("CLI PASSED",label,flush=True)
    with (run/"mention-cli-checks.json").open("x") as f:
        json.dump({"policy":policy,"scope":"Synthetic source-fidelity/function checks, not general clinical accuracy; fresh-process wall time includes all model loads",
                   "cpu_python":str(cpu_python),"rows":timings},f,indent=2)


if __name__=="__main__":main()
