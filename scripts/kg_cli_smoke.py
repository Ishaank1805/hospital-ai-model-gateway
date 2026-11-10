"""Exercise both real-model CLI input paths on synthetic fixtures, not QA data."""
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kg_selector.__main__ import project_emr

run = Path(sys.argv[1])
frozen = json.loads((run / "frozen.json").read_text())
selection_args = (["--policy", frozen["method"]] if "policy" in frozen else ["--fraction", str(frozen["fraction"])])
extractor = frozen.get("extractor", "qwen25")
timings = []
for flag, name, form in [("--emr", "kg_structured.json", "structured"), ("--note", "kg_note.txt", "prose")]:
    source = ROOT / "tests/fixtures" / name
    output = run / f"example-{form}.json"
    elapsed = None
    if not output.exists():
        start = time.perf_counter()
        subprocess.run([sys.executable, "-m", "kg_selector", flag, str(source),
                        "--question", "Show my medications", "--artifacts", "artifacts",
                        "--extractor", extractor, *selection_args,
                        "--output", str(output)], check=True)
        elapsed = time.perf_counter() - start
    result = json.loads(output.read_text())
    text = project_emr(source) if flag == "--emr" else source.read_text()
    assert result["context"] == "\n".join(text[s:e] for s, e in result["spans"])
    assert "Metformin 500 mg" in result["context"]
    assert "Aspirin 81 mg" in result["context"]
    assert "stopped after gastrointestinal bleeding" in result["context"]
    required = result["features"]["required"]
    assert required, "broad medication category was not detected"
    expected_spans = [result["features"]["spans"][i] for i in required]
    assert result["spans"] == expected_spans, "unrequested categories leaked into a pure broad selection"
    timings.append({"input_format": form, "seconds": elapsed, "reused_output": elapsed is None,
                    "original_tokens": result["original_tokens"], "selected_tokens": result["tokens"]})
    print(f"REAL CLI {form} PASSED", flush=True)
with (run / "cli-smoke-timings.json").open("x") as f:
    json.dump({"scope": "Fresh-process CLI wall time on two synthetic fixtures, including resource loading; cached model files; not an online-service latency benchmark.",
               "rows": timings}, f, indent=2)
    f.write("\n")
