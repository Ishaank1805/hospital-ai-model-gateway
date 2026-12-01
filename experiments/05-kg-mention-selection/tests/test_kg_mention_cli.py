import json
import os
from pathlib import Path
import subprocess
import sys
import pytest

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT/"scripts/kg_mention_cli.py"


def test_real_cpu_worker_dispatch_and_original_offsets(tmp_path):
    import importlib.util
    spec=importlib.util.spec_from_file_location("mention_cli",CLI)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    text="No pneumonia. Aspirin was stopped."
    artifacts=Path(os.environ.get("KG_ARTIFACTS",ROOT/"artifacts"))
    if not artifacts.is_dir():pytest.skip("Set KG_ARTIFACTS to the trusted artifact directory")
    pair=module.prepare_pair(text,"Was pneumonia ruled out?",Path(sys.executable),artifacts)
    assert pair["note"]["text"]==text and pair["query"]["text"]=="Was pneumonia ruled out?"
    mentions=pair["note"]["mentions"]
    assert any(m["text"]=="pneumonia" and m["context_flags"]["is_negated"] for m in mentions)
    assert all(text[m["start"]:m["end"]]==m["text"] for m in mentions)


def test_existing_output_is_preserved_before_loading_resources(tmp_path):
    out=tmp_path/"selection.json";out.write_text("keep this")
    run=subprocess.run([sys.executable,str(CLI),"--note","not-needed","--question","q","--cpu-python",sys.executable,
                        "--artifacts","not-needed","--policy","mention65","--output",str(out)],capture_output=True,text=True)
    assert run.returncode!=0 and "FileExistsError" in run.stderr
    assert out.read_text()=="keep this"


def test_cli_requires_slurm_before_loading_gpu_resources(tmp_path):
    import os
    env=dict(os.environ);env.pop("SLURM_JOB_ID",None)
    run=subprocess.run([sys.executable,str(CLI),"--note","not-needed","--question","q","--cpu-python",sys.executable,
                        "--artifacts","not-needed","--policy","mention65","--output",str(tmp_path/"new.json")],
                       capture_output=True,text=True,env=env)
    assert run.returncode!=0 and "SLURM allocation" in run.stderr


def test_cli_annotations_exclude_unselected_records():
    import importlib.util
    spec=importlib.util.spec_from_file_location("mention_cli",CLI)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    pair={"note":{"text":"asthma; unrelated HIV record", "mentions":[
        {"text":"asthma","start":0,"end":6},{"text":"HIV","start":18,"end":21}]}}
    assert module.selected_annotations(pair,[[0,7]])==[{"text":"asthma","start":0,"end":6}]
