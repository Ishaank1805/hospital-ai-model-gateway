"""Round 20 evaluation: round19_eval with the extractive minimiser's keys.

  python scripts/round20_eval.py <round-20 output dir> <synthetic hospital db>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round19_eval as E19  # noqa: E402
import round20 as R20  # noqa: E402

if __name__ == "__main__":
    E19.main(Path(sys.argv[1]), sys.argv[2], M=R20, ctag="ext", akey="X-sa-ext", src="X", out_name="round20-eval.json")
