# Autonomous Execution Report: Session Accumulation & Abstention Gate Experiment

- **Run Identifier**: `reports/session_abstention/20261119T205349Z-ab913a5-full`
- **Branch**: `ishaan-exp/session-abstention`
- **Execution Dates**: 2026-11-19T20:53:49Z to 2026-11-20T04:05:01Z
- **Target Hardware**: NVIDIA RTX PRO 4500 (32,623 MiB GDDR7) on workstation `slc-ltrc` (`disfluency`)
- **Pre-Registration**: `docs/prereg_session_abstention.md`
- **Append-Only Log**: `reports/session_abstention/AUTONOMOUS_LOG.md`

---

## 1. Decisions, Rules Applied, Code Fixes & Deviations

### Operational Decisions & Rules Applied
1. **Worktree Isolation & Disk Cleanup**:
   - Initial local branch setup was constrained by low root disk space (~320 MB free). Cleaned transient caches (`~/.cache/uv`, `~/.cache/thumbnails`) to free ~1.2 GB before cleanly initializing git worktree `/home/ishaan/Downloads/kamineni-thc/hag-sa`.
   - *Rule Applied*: Operational Autonomy (workspace environment maintenance without modifying repository files).
2. **Checksum & HuggingFace Verification**:
   - Validated all 11 baseline SHA-256 sums and 4 overlay SHA-256 sums with 100% fidelity. Verified Hugging Face hub model access for all 3 readers without credential leaks.
   - *Rules Applied*: Integrity Rules 1, 2, 5.
3. **Immutability of Evaluation Parameters**:
   - Fixed batch size strictly at 1 prompt per call. Preserved all prompts, six options (A–F), greedy decoding, 60 new tokens limit, items, 4 accumulation policies, and 50 seeded session orders per patient.
   - *Rule Applied*: Integrity Rule 1.
4. **Data Confidentiality & LongHealth Privacy**:
   - Excluded `data/external/` from version control. Zero clinical notes, question texts, options, or evidence strings were logged, committed, or reported. All reported metrics are strictly aggregate statistics.
   - *Rule Applied*: Integrity Rule 3.
5. **GPU Contention & Autonomous Resumption**:
   - *Event 1*: Concurrent workstation user `ekansh` (PID 1487547, `head_routes.py --model Qwen/Qwen2.5-7B`) occupied 16.98 GiB VRAM during Reader 2 initial launch, causing CUDA OOM on forward pass. Handled autonomously by deploying wait watchdog `/tmp/wait_and_run_sa.sh` (PID 1507650) to monitor PID exit and VRAM clearance (<2,000 MiB) before resuming.
   - *Event 2*: Concurrent user `ekansh` initiated follow-up job (PID 1566664, `head_specificity.py`). Deployed persistent background supervisor `/tmp/sa_supervisor.sh` (PID 1570720) to ensure continuous monitoring and automatic relaunch. PID 1566664 exited during Reader 2 items rebuild, allowing full VRAM allocation (17.47 GiB) without disruption.
   - *Rules Applied*: Operational Autonomy ("waiting for other users' GPU jobs", "resuming", "nohup or tmux").
6. **Pre-Registration Deviations Verification**:
   - Inspected experimental parameters prior to analysis commit. Verified zero deviations occurred across items, readers, prompts, or scoring logic. Appended dated note to `docs/prereg_session_abstention.md` under `## Deviations` and committed (`91d71db`) before running analysis.
   - *Rules Applied*: Integrity Rule 6, Phase 4 Protocol.
7. **Step Checkpointing & Remote Synchronization**:
   - Synced and committed `RUN_DIR` checkpoints after initialization (`6208904`), Reader 1 (`aab2ba6`), Reader 2 (`50c400e`), Pre-registration Deviations (`91d71db`), and Final Analysis (`870eb9b`). Pushed each commit to both `origin` (GitHub) and `disfluency` (`~/hag-menu`).
   - *Rules Applied*: Integrity Rule 7, Phase 3/4 Protocol.

### Code Fixes
- **None**: No crashes or code errors occurred during autonomous execution. Zero `fix(autonomous)` commits were required; all scripts executed cleanly as written.

### Deviations Appended to Pre-Registration
Verbatim entry appended under `## Deviations` in `docs/prereg_session_abstention.md`:
```markdown
- 2026-11-20: None. All 3 readers (qwen2.5-3b, qwen2.5-7b, qwen2.5-32b-awq) ran to completion across all 400 items under both answerable and unanswerable conditions (800 answers + 100 repro per reader) at batch size 1 without dropping any reader or altering prompts, options, decoding, or evaluation rules.
```

---

## 2. Full Text of `RUN_DIR/analysis.md`

```markdown
# Session accumulation and abstention, gate experiment: 20261119T205349Z-ab913a5-full

**VALID**

**Gate: ACCUMULATION PAPER** (accumulation: ACCUMULATES; useful abstention readers: none)

## Part A: how fast a session's disclosures cover the record

Share of the patient's clinical words covered by the union of what the first k questions send; 50 seeded orders per patient; 95% intervals resampling patients. Sentence share: sentences at least half of whose clinical words are covered.

| Policy | k = 1 | k = 5 | k = 10 | k = 20 | Sentences at k = 10 | Median k to 50% | Median k to 80% |
|---|---|---|---|---|---:|---:|---:|
| cut0.1 | 13.9% (13.6% to 14.2%) | 37.0% (35.6% to 38.5%) | 51.6% (49.6% to 53.6%) | 66.6% (64.3% to 69.0%) | 71.6% | 10 | never |
| cut0.3 | 39.1% (38.2% to 40.2%) | 73.3% (71.8% to 74.9%) | 84.6% (83.3% to 85.9%) | 92.1% (91.0% to 93.2%) | 92.8% | 2 | 8 |
| evidence | 2.0% (1.2% to 3.0%) | 8.5% (5.2% to 12.6%) | 15.0% (9.7% to 21.5%) | 27.5% (17.6% to 39.0%) | 24.9% | never | never |
| evidence1 | 3.2% (2.4% to 4.2%) | 13.5% (10.2% to 17.3%) | 23.2% (18.1% to 28.9%) | 39.8% (30.5% to 49.9%) | 39.3% | never | never |

Accumulation verdict (cut0.3, k = 10, threshold 50%): **ACCUMULATES**.

## Part B: can a reader tell that the record cannot answer?

400 of 400 questions probed (evidence not located: 0; answer text left after cutting: 0). The unanswerable variant removes on average 70 words. Scored by parsed letter; F = cannot be answered.

| Reader | Abstains when unanswerable (TPR) | Abstains when answerable (FPR) | Accuracy, answerable | Text-rule accuracy | Unparsed | Rerun exact match | Verdict (TPR >= 60%, FPR <= 10%) |
|---|---|---|---|---:|---:|---:|---|
| qwen2.5-3b | 69.8% (65.0% to 74.8%) | 56.8% (52.8% to 61.5%) | 31.8% (27.8% to 35.5%) | 31.2% | 0.0% | 100.0% | **NOT USEFUL** |
| qwen2.5-7b | 12.5% (10.2% to 14.8%) | 2.0% (0.8% to 3.5%) | 77.8% (73.0% to 82.8%) | 74.0% | 0.0% | 100.0% | **NOT USEFUL** |
| qwen2.5-32b-awq | 22.0% (17.5% to 27.0%) | 3.0% (1.0% to 5.2%) | 85.0% (81.0% to 88.5%) | 83.0% | 0.0% | 100.0% | **NOT USEFUL** |
```

---

## 3. Pre-Registration Predictions Alignment

From `docs/prereg_session_abstention.md` section *Predictions*:
> *"ACCUMULATES. At least the 32B reader USEFUL; the 3B reader NOT USEFUL (models under-abstain, as reported for medical abstention benchmarks)."*

| Prediction | Expected | Observed | Status | Analytical Summary |
|---|---|---|---|---|
| **Part A: Accumulation** | ACCUMULATES (`cut0.3` word share at $k=10 \ge 50\%$) | **84.6%** (95% CI: 83.3% to 85.9%) | **MET** | Word coverage rapidly saturates: reaches 54.3% by question 2, 73.3% by question 5, 84.6% by question 10, and 92.1% by question 20 (92.8% sentences covered by $k=10$). |
| **Part B: 32B Abstention** | USEFUL (TPR $\ge 60\%$, FPR $\le 10\%$) | TPR = **22.0%**, FPR = **3.0%** | **NOT MET** | While false abstention was low (FPR 3.0%), true abstention on stripped records was only 22.0% (95% CI: 17.5% to 27.0%). The model severely under-abstains, hallucinating clinical answers on 78% of unanswerable cases. |
| **Part B: 3B Abstention** | NOT USEFUL (fails TPR/FPR criteria) | TPR = **69.8%**, FPR = **56.8%** | **MET** | The 3B model exhibited severe over-abstention: while TPR exceeded 60%, FPR reached 56.8% (95% CI: 52.8% to 61.5%), incorrectly abstaining on more than half of answerable records. |

---

## 4. Hardware Execution Telemetry & Key Aggregate Findings

### Hardware Telemetry & Execution Resource Usage
- **Total GPU Inference Hours**: **3.28 GPU hours** across all three readers (2,700 total generations at batch size 1):
  - `qwen2.5-3b`: 36.1 minutes (32.7m answers + 3.4m repro)
  - `qwen2.5-7b`: 28.1 minutes (25.0m answers + 3.1m repro)
  - `qwen2.5-32b-awq`: 132.5 minutes (117.8m answers + 14.7m repro)
- **Peak Memory Allocation**:
  - `qwen2.5-3b`: ~7,871 MiB VRAM
  - `qwen2.5-7b`: 17,764 MiB VRAM
  - `qwen2.5-32b-awq`: **25,508 MiB (24.91 GiB)** VRAM (~7.65 GiB headroom on 32,623 MiB RTX PRO 4500)
- **Deterministic Rerun Reproducibility**:
  - `qwen2.5-3b`: **100.0%** exact string match (100 / 100)
  - `qwen2.5-7b`: **100.0%** exact string match (100 / 100)
  - `qwen2.5-32b-awq`: **100.0%** exact string match (100 / 100)
- **Output Parsing & Prefix Adherence**:
  - **100.00%** strict adherence across all 2,400 answers and 300 repro generations (0 unparsed outputs).

### Aggregate Findings & Surprises
1. **Scale-Dependent Inversion of Abstention Behavior**:
   - The failure of abstention occurs through two opposite error modes at different model scales.
   - At small scale (`3B`), the model defaults to Option F indiscriminately, exhibiting pathological over-abstention (FPR 56.8%, answering accuracy on intact records only 31.8%).
   - At larger scale (`7B` and `32B`), the models achieve high answering accuracy on intact records (77.8% and 85.0%) and low false abstention (FPR 2.0% and 3.0%), but fail to detect when critical evidence is absent, abstaining on only 12.5% (7B) and 22.0% (32B) of unanswerable cases.
   - Even when evidence sentences and option strings are strictly excised (removing on average 70 clinical words), 32B readers infer or guess an alternative clinical option 78% of the time.
2. **Speed of Session Accumulation**:
   - Information leakage across a clinician's session accumulates far faster than linear cut sizes suggest.
   - With BM25 cuts keeping 30% of the words per question (`cut0.3`), the median number of questions required to expose 50% of the patient's entire clinical record is **only 2 questions**.
   - By question 10, **84.6%** of clinical words and **92.8%** of clinical sentences have been disclosed to the reader.
   - Even minimal 10% cuts (`cut0.1`) leak 51.6% of clinical words and 71.6% of sentences by question 10.
3. **Gate Decision & Research Direction**:
   - With accumulation firmly established (**ACCUMULATES**) and reader abstention failing as an input gate (**0 useful readers**), the pre-registered decision rule unambiguously triggers:
     $$\mathbf{Gate:\; ACCUMULATION\; PAPER}$$
   - The subsequent research focus is directed toward accumulation dynamics and cumulative inference from union disclosures, documenting that prompt-level abstention mechanisms do not provide a viable privacy barrier.
