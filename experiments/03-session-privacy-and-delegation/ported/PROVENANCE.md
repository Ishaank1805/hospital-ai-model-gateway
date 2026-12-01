# Files copied from earlier branches

Copied byte for byte with `git show` by `scripts/selqa_import.sh` for the selqa300 experiment
(`docs/prereg_selector_qa_300.md`). Do not edit these; change the experiment's own code instead.

- ishaan: `fb933ed79ef6607c817cf48ae8698aafbd4f78f8`. The selector code and the QA summary are unchanged since `ebcef30`,
  the commit that wrote the 100-patient result.
- anivarth-laya-minimization: `606083576b07ad13c59738414038aabcae662207`

| File | Source | SHA-256 |
|---|---|---|
| `ported/ishaan_fb933ed/selector_model.py` | `fb933ed:src/selector/model.py` | `8158cd4dd8305d207707035aedcaf3f1f2a69469a668c130a02f93b3f150e3f3` |
| `ported/ishaan_fb933ed/section_extractor.py` | `fb933ed:src/minimizer/section_extractor.py` | `01672b513af450b46a48a931b4af4de7768ddcbdd748204b6535670b3cc483be` |
| `ported/ishaan_fb933ed/task_selector_eval_metrics.json` | `fb933ed:checkpoints/task_selector/eval_metrics.json` | `2f176971514e11ab34e8dda245fde6017347e25e6f8f9a9e6e7e043874fb943c` |
| `ported/ishaan_fb933ed/task_selector_config.json` | `fb933ed:checkpoints/task_selector/config.json` | `f205f3de3df4d42ade673e4437e8c6d5de61f38476657a9b47bd40a2719f47e4` |
| `ported/ishaan_fb933ed/downstream_qa_summary_n100.json` | `fb933ed:reports/downstream_qa_summary.json` | `750b573aeceb6579526bd074bddd2c3e72c2eab1d1ad2cf540f9801455aab240` |
| `data/selector_test.jsonl` | `fb933ed:data/selector_test.jsonl` | `96840ce02c138146631a37065486b80c083be789b3b3914cd064aa914a0f63a4` |
| `ported/anivarth_6060835/laya_tuned_test_full.json` | `6060835:reports/laya_tuned_test_full.json` | `5e6216bfbc2f2be24ae07740bb5708485fb6dd201045fbcc5e0d0c18792fc5c1` |
| `ported/anivarth_6060835/laya_base_test_full.json` | `6060835:reports/laya_base_test_full.json` | `75d22c8a1c977f6d1b56ea6d1edd5072ab465bf1457e55440054909235e770b5` |


## Added by scripts/calib_import.sh (Direction 3)

| File | Source | SHA-256 |
|---|---|---|
| `data/selector_used_patient_ids.txt` | patient ids from every `data/*.jsonl` at `fb933ed` (8 files) | `206777dfe7cdd48fb07397553dc335b55570ddf2f06accf56dcb3761f2acfc1d` |
| `ported/ishaan_fb933ed/prepare_selector_dataset.py` | `fb933ed:experiments/prepare_selector_dataset.py` | `72f3fb016b5e9fd27a1828174b2ecdfbfd6c59d681911040f20a2f5e44e96b8f` |

## Added by scripts/retrain_import.sh (retraining)

| File | Source | SHA-256 |
|---|---|---|
| `ported/ishaan_fb933ed/train/experiments/train_selector.py` | `fb933ed:experiments/train_selector.py` | `60d7f58891192c55e5c57447dff9e7cffe00ada9f198cee61150ceb96deb6921` |
| `ported/ishaan_fb933ed/train/src/__init__.py` | `fb933ed:src/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `ported/ishaan_fb933ed/train/src/selector/__init__.py` | `fb933ed:src/selector/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `ported/ishaan_fb933ed/train/src/selector/dataset.py` | `fb933ed:src/selector/dataset.py` | `725fdd1154f283d844b06c9d881044d2cf77b552d719c12d517fd94b3c23880b` |
| `ported/ishaan_fb933ed/train/src/selector/model.py` | `fb933ed:src/selector/model.py` | `8158cd4dd8305d207707035aedcaf3f1f2a69469a668c130a02f93b3f150e3f3` |
| `data/selector_train.jsonl` | `fb933ed:data/selector_train.jsonl` | `52bf44bdedbde718ad760daa9a7b77131cad345ca764658184588a0b03c33b0b` |
| `data/selector_val.jsonl` | `fb933ed:data/selector_val.jsonl` | `706e514d0fa00bee8ec6b04f09c843a50624d2169c43529fdc77defd20ec0fd4` |
