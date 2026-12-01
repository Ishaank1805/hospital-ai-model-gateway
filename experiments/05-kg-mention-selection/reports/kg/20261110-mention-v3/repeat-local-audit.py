import json
from pathlib import Path
import subprocess
import sys
import tempfile

run=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(Path.cwd()/"scripts"))
from kg_mention_audit import close_tree
role="confirmation"
names=["manifest.json","frozen.json","source","verdict.json","answer-inputs-development.json",
       "answer-inputs-confirmation.json","contexts-confirmation.jsonl","answers-confirmation.jsonl",
       "summary-confirmation.json"]
with tempfile.TemporaryDirectory(prefix="kg-independent-audit-") as folder:
    scratch=Path(folder)
    for name in names:
        source=run/name
        if not source.exists():raise FileNotFoundError(source)
        (scratch/name).symlink_to(source,target_is_directory=source.is_dir())
    subprocess.run([sys.executable,"scripts/kg_mention_audit.py","--run",str(scratch),"--role",role],check=True)
    local=json.loads((scratch/"independent-audit-confirmation.json").read_text())
    remote=json.loads((run/"independent-audit-confirmation.json").read_text())
    for name in ("patients","predictions","metric_values_recomputed","selector_source_span_checks",
                 "all_token_counts_recomputed","all_summary_fields_recomputed","data_sha256","input_hashes",
                 "independent_verdict_passed"):
        assert local[name]==remote[name],name
    close_tree(local["paired_comparisons"],remote["paired_comparisons"],[])
    local["matches_remote_audit"]=True
    with (run/"local-repeat-audit-confirmation.json").open("x") as f:json.dump(local,f,indent=2)
