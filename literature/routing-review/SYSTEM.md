# System plan (working draft)

Built step by step. Each step records the decision, what the literature says about it, and what is still open.
Paper notes are in `docs/literature/`.

Terminology: "Jev" means any System One decision model (TypeSafe's Jev, the open Kev models, Laya), not only
TypeSafe's hosted product.

![Request flowchart](docs/pipeline.svg)

Flowchart source: `docs/pipeline.dot` (`dot -Tsvg docs/pipeline.dot -o docs/pipeline.svg`).

## 1. Input

The doctor gives a prompt. The prompt can contain medical imaging (X-rays, CT scans, etc.) or EHR content, plus a
question.

### Literature check

What already exists:
- Multimodal medical agents that take an image and a question and call tools: MMedAgent (6 tools, 5 modalities),
  MMedAgent-Plus (18 tools, 8 modalities), MedRAX (chest X-ray only), VILA-M3 (CT, brain MRI, chest X-ray experts).
- Routing across medical specialist models, text and image: MedRouter (6 specialists, 8 benchmarks).

What none of them do:
- Decide what each model or tool is allowed to see. They send the full image and dialogue to every tool and model.
- Combine imaging with EHR text in one request. All are image + question or text + question.
- Evaluate on real, mixed requests. MMedAgent-Plus builds requests from fixed templates; MedRAX's benchmark was
  written by the same model it evaluates.

So accepting images and EHRs is not new by itself. It becomes new together with per-hop disclosure decisions and
mixed image + EHR requests.

### Open decisions

- Modalities: text first, images second, summaries third (decided, section 5). Paired image + EHR + question data
  with answers is rare; MIMIC-CXR with MIMIC-IV (credentialed) is the main public source, and MIMIC access is
  realistic for the team. Public image QA sets (VQA-RAD, SLAKE, PathVQA) have no EHR.
- The doctor is not fixed to one role (decided), so results are reported per question type, not as one average
  over a mix we can't justify.

## 2. Question types (decided: A to G)

| | Type | Example | Needs | Patient data that must leave the site | Data with answers |
|---|---|---|---|---|---|
| A | Record lookup | "Is she on an anticoagulant? Last creatinine?" | Find a fact in the EHR | None | Asclepius QA (synthetic); EHRNoteQA (MIMIC) |
| B | Clinical calculation | "CHA2DS2-VASc? CURB-65? Creatinine clearance?" | Extract values, then compute | None | MedCalc-Bench |
| C | Image finding | "Pneumothorax? Segment the lesion" | Image model or tool | The image, or only the region a tool needs | VQA-RAD, SLAKE, PathVQA; CheXpert, MIMIC-CXR labels |
| D | General medical knowledge | "Dose of X at eGFR 25? First-line treatment for Y?" | Knowledge, no patient | None, once patient specifics are stripped | MedQA, MedMCQA, MMLU-Med; FDARxBench for knowledge models don't have (drug labels) |
| E | Diagnostic reasoning | "Likely diagnosis? Next test?" | Most of the record + strong reasoning | The most of any type: minimized and redacted | MedCaseReasoning (public case reports with diagnoses); MIMIC-IV-Ext-SDBench (credentialed) |
| F | Image plus record together | "Is this opacity new compared with the prior report? Does the X-ray fit the history?" | A medical vision-language model reading image and record together (e.g. MedGemma) | None if a local VLM answers; the image plus a record slice if a cloud VLM does | EHRXQA (MIMIC-IV + MIMIC-CXR); MIMIC-Diff-VQA and MS-CXR-T for comparison with priors (all credentialed) |
| G | Summary | "Summarise this admission / what changed since last visit" | The whole record | A lot | MIMIC discharge summaries as references (e.g. brief hospital course) |

Why this set: each type needs different resources (local model, cloud model, tool, how much of the record), so the
routing decision is not vacuous (`when-is-routing-meaningful.md`), and together they span the disclosure range from
"nothing leaves" (A, B, D) to "most of the record leaves" (E, G). F is the type no published routing system covers.

### Literature check

- D lets a strong cloud model answer with no patient data at all: the router separates "about this patient" from
  "about the disease". This is MedOrchestra's "send the task, not the data" idea applied per question
  (`medorchestra.md`).
- F: cloud VLMs may refuse medical images. In VILA-M3, GPT-4o refused more than half the images once expert text
  was in the prompt (`vila-m3.md`), so refusal rates are measured per model before routing F to the cloud.
- G is the hardest to score. MedHELM's LLM jury agreed with clinicians at ICC 0.474 (95% CI 0.100 to 0.690, 56
  items) (`medhelm.md`); a judge for G needs its own check against clinician ratings.

## 3. Router (direction decided, details open)

The router itself is a smart, local decision model: a "System One" model that returns calibrated choices and
probabilities instead of generating text (Laya-style, but bigger: e.g. Kev-4B or Kev-9B, open-weight Qwen3.5
adapters). It must run on-site, because it reads the full prompt before anything is disclosed; hosted Jev cannot
see patient data.

Candidate Jev models (open): Kev-4B or Kev-9B, Laya, or a medical model turned into a decision model, e.g.
MedGemma-4B scoring each typed question from its next-token probabilities, then fine-tuned on our labels and
calibrated. MedGemma-4B also reads images, which would let Jev see them directly in stage 2.

Routing is over several LLMs, not a single local/cloud switch: e.g. small and larger local models, medical
specialists such as MedGemma, and cheap and strong cloud models, plus tools (calculator, image tools, retrieval).
The model choice and the disclosure choice are made together: local models may see the full record, cloud models
only what the disclosure step allows.

### Literature check

- Learned routers that only pick a model per question rarely beat a fixed table keyed on task type
  (`most-of-routing-gap-is-task-type.md`, `llmrouterbench.md`, `routerbench.md`). The router's value has to come from
  decisions a table cannot make: what to disclose, and whether the question needs patient data at all.
- A fixed table by question type is the baseline the smart router must beat, by more than run-to-run noise. It is
  an evaluation baseline only; the system itself lets Jev choose (step 4.4).

## 4. Request flow

### 4.1 Arrival (decided)

Every request arrives inside the hospital. Nothing leaves the site until the router has made its disclosure
decision, so every step up to that point runs on-site.

### 4.2 Intake (decided)

Deterministic parsing, no learned model:
- Separate the doctor's question from the attachments.
- Images: read modality and body part from the DICOM header.
- EHR: split into sections and sentences, keeping the original offsets.
- Mark identifiers with a rule-based detector (e.g. Presidio with clinical patterns). Marked, not removed:
  removal happens only on the way to a cloud resource (4.4, disclosure), so local resources keep dates and the
  original text.

This gives the router clean, auditable pieces to make decisions on.

### 4.3 Retrieval and grounding (decided)

No blanket retrieval stage after intake. Retrieval is a resource the router chooses per question type:
- Retrieval over the patient's own record (A, E, G): core. This is the same step as deciding what each resource
  sees (Jev scoring sentences and fields), so it is already in the design.
- External knowledge retrieval: only where the answer is not in model weights, mainly D: local protocols,
  formulary, drug labels, recent guidelines. Not generic textbooks.
- Never for B (calculator) or C (image tools).
- Corpus and search run on-site, because the retrieval query is built from the doctor's prompt.
- Any retrieval path is tested for steering: passages naming a wrong answer must not pull the answer toward it.

Evidence: textbook RAG gave no gain for Qwen2.5-3B or Qwen3.5-4B on MIRAGE, and wrong-answer passages steered
Qwen3.5-4B (MedQA wrong-option picks 6.0% to 14.0%) (`reports/rag_reader_fix.md` on `vikesh/exp/rag-reader-fix`).
A 2026 biomedical RAG study found retrieval often hurts multiple-choice accuracy and helps mainly when the corpus
matches the question (PubMed for BioASQ). RAG helps most with knowledge the model never saw (local guidelines,
new facts).

### 4.4 Router decisions (partly decided)

Jev answers a sequence of typed questions, each returning a choice and its probability:

1. Question type (decided): one of A to G, from the question text plus intake metadata. Intake facts constrain
   it: C and F need an image, A, B, E, F and G need a record.
2. Resource (decided): Jev chooses which model or tool answers. There is no fixed per-type table in the system;
   the table exists only as an evaluation baseline Jev has to beat. Jev chooses within hard limits it cannot
   override: a resource must handle the input's modality (no images to a text-only model), and a cloud resource
   only receives what passes the disclosure step.
   Mechanism (decided): one yes/no question per resource, "Will resource X answer this correctly?", each returning
   a probability (the MedRouter and Hybrid LLM shape). Adding or swapping a resource adds one question instead of
   retraining one big choice, and the probabilities feed abstaining and escalation. Jev reads the question, the
   type from step 1, intake facts (record present and length, image present), and a card for resource X (what it
   is good at, local or cloud, context limit, cost).
3. Disclosure, per chosen resource (decided):
   - Local resources receive the original input, untouched.
   - Cloud resources receive the input with the identifiers marked at intake removed, and only the parts the
     question needs. The question text goes through the same step as the record.
   - Menu to start with. Text: whole record, relevant sentences, or question only. Images: whole image, a crop
     made by a local tool, or nothing. Extracted facts and local image descriptions come later.
   - How much is sent: Jev scores each sentence, field or region ("is this needed to answer the question?", as
     Laya did for minimization), and one fixed threshold, chosen on validation data to keep about 95% of the needed
     sentences, decides what passes. A per-request amount chosen by Jev comes later, if the fixed version works.
   - Why both steps: de-identification misses identifiers (Presidio recall 0.938 to 0.985 on our synthetic data),
     and unnamed clinical detail can still identify someone or be sensitive in itself. The privacy claim rests on
     showing, with planted identifiers, that minimization reduces leakage after de-identification at little cost
     to answer quality.
4. Abstain (decided): if Jev's probability for the question type or the resource is below a threshold, it asks
   the doctor to clarify, showing its top options (e.g. "record lookup or diagnostic reasoning?"). The threshold
   is set on validation data and reported together with the clarification rate it causes, since asking too often
   makes the gateway unusable.

Dropped: a separate Jev decision on which parts of the question are about the patient. Identifiers are marked at
intake (Presidio) and removed on the cloud path, and any clinical detail in the question passes through the
disclosure step like the record.
Presidio is not a guarantee: on our synthetic notes its recall was 0.985 (36 fixtures) and 0.938 (100 LLM-written
notes) (`PROJECT_MAP.md`), so residual leakage is measured independently with planted identifiers.

Open:
- Images: Jev sees intake metadata only, a local VLM's text description, or the image itself (only if a Kev
  variant accepts images; unchecked).
- One Jev answering every question, or a separate fine-tuned Jev per decision (Laya was fine-tuned per task).
- Zero-shot instructions, or fine-tuning on labels from running every allowed (resource, disclosure) option per
  request, repeated to separate real differences from run-to-run noise.

## 5. Build stages (decided)

Stage 1 starts with the zero-shot pilot evaluated on D with existing data (6.4); the full stage 1 evaluation on
A, B, D and E follows once our own labels exist (6.6).

The design stays whole; the build is staged so each stage is small enough to finish and evaluate properly.

1. Text only: question types A, B, D, E; three or four resources; the starting disclosure menu. This alone tests
   the main claim: Jev choosing resource and disclosure beats the fixed per-type table without losing answer
   quality. Datasets: A EHRNoteQA (MIMIC; Asclepius QA for development), B MedCalc-Bench, D MedQA, MedMCQA and
   MMLU-Med plus FDARxBench, E MedCaseReasoning. Includes on-site retrieval over external knowledge the models
   don't have (local protocols, drug labels, new guidelines), as a D subset with its own corpus and answer key:
   FDARxBench (decided).
   FDARxBench (arXiv 2603.19539; github.com/xiongbetty/FDARxBench, Apache-2.0): 700 FDA drug labels and 17,223
   QA pairs (9,888 factual, 3,400 multi-hop, 3,935 refusal), built with FDA regulatory assessors. Its Table 2 is
   the case for retrieval: closed-book factual accuracy is 0.002 for Llama-8B and 0.343 to 0.369 for GPT-5.1 and
   Claude Opus, while every model scores about 0.78 to 0.82 when given the right passages, and about 0.50 to 0.56
   when given the whole label (about 7,700 tokens). So passage selection matters, and a small local model with
   good retrieval should match frontier models. Its accuracy is scored by an LLM judge, which agreed with expert
   annotators on 0.684 of 19 factual items in the paper's human check, so judge noise is measured, not assumed
   away. Retrieved passages carry no patient data, so they may go to cloud resources with the question.
2. Add images: types C and F.
3. Add summaries: type G, once an answer judge has been checked against clinician ratings.

## 6. Design review decisions (2026-10-28)

### 6.1 Choosing between resources

- Objective: maximise Jev's probability that the answer is correct, minus a disclosure penalty. Disclosure is the
  share of the input's tokens sent off-site (0 for local resources). The penalty is swept and the full
  accuracy-versus-disclosure curve reported; one operating point is chosen on validation data.
- Dollar cost and local GPU time are logged and reported for every request, but not optimised.
- Leakage measured with planted identifiers is an evaluation measure only, never part of the objective, so Jev
  cannot learn to game it.

### 6.2 Resource pool

- Local: medical models of about 8B or smaller, ideally each trained on a different medical area. Candidate
  (open): the five MediPhi experts on one Phi-3.5-mini base (`MediPhi-PubMed`, `-Clinical`, `-MedWiki`,
  `-Guidelines`, `-MedCode`) plus one strong general medical model. True single-specialty models around 8B are
  scarce and mostly research-only or non-commercial.
- Cloud, for testing: the paid Gemini API, on public datasets only. No MIMIC data goes to a cloud model until it
  runs through Vertex AI with zero data retention and PhysioNet confirms this is acceptable. PhysioNet's 2025
  guidance prohibits sending MIMIC data through APIs, then lists conditions (zero retention, no training, no human
  review) and prefers local models. Never the free Gemini tier, whose requests may be used for training.

### 6.3 Jev, version 1

- Kev-9B, zero-shot: no training in version 1. For each "Will model X answer this correctly?" question, Kev gets
  model X's card: size, reasoning model or not, training data, input and output modalities, specialty, and scores
  on some datasets.
- Routing is implemented for every question type; version 1 evaluates it on D only (6.4).
- When Jev is trained later: one shared base model with a separate LoRA adapter per decision (question type,
  resource, needed sentences). Base model for training (Qwen3.5-4B via Kev's recipe, MedGemma-4B, or both) is
  decided then.

### 6.4 Version 1 evaluation (D questions, existing data)

- Data and pool: LLMRouterBench's MedQA results (1,273 questions, 20 models of about 7B to 9B). The existing
  per-question correctness is used offline, so only Kev needs a GPU.
- Decision rule, fixed before the first run: on held-out questions, Kev's routing is compared with always using
  the best single model (chosen on the validation split), with a paired bootstrap. It works if the lower end of
  the 95% interval of the difference is above zero.
- Limit: the existing data has one run per model, so run-to-run noise cannot be measured in this evaluation.
- Second pilot (decided, run alongside): the five MediPhi experts (`-PubMed`, `-Clinical`, `-MedWiki`,
  `-Guidelines`, `-MedCode`), the merged `MediPhi-Instruct`, and one strong generalist, run by us on all five
  MIRAGE sets (MedQA, MedMCQA, MMLU-Med, PubMedQA, BioASQ; already on the laptop), twice each. Kev-9B routes from
  the cards; it must beat both the best single model and the merged MediPhi (routing vs merging). Every model is
  run on every validation and test question, because evaluation, the baselines and the card scores all need each
  model's answer to each question.
- Card scores (decided): each model's MedQA accuracy is computed on the validation split only, the same split
  used to choose the best single model, so Kev and the baseline see the same information and the test questions
  stay unseen.

### 6.5 Request handling

- Prompts: benchmark items are rewritten into doctor-style prompts by a local model and mixed across types, for
  training and validation; a small hand-written held-out set is the final test; real doctor prompts are added if
  a partner provides them. Without this, Jev can learn which dataset an item came from instead of its type.
- Never-leave list: a short list of categories (e.g. psychiatric notes, HIV status, substance use, sexual health,
  minors) never goes to a cloud resource, enforced in code on top of disclosure.
- Single-turn in version 1. A clarification re-runs the request with the doctor's choice; nothing carries over.
  Conversations and cumulative disclosure are a later stage.
- Compound questions: Jev flags requests whose top two types are both likely; a local model splits them into
  sub-questions; each is routed separately; answers are shown one after another, each with its source. No model
  merges them.
- What the doctor sees: the answer, which resource answered, what was disclosed, and sources when retrieval was
  used.
- Checks before returning: format, empty and refusal checks only. A failed check moves to the next-best allowed
  resource. No second model judges correctness in version 1.

### 6.6 Deferred until evaluation goes beyond D

- Leakage measurement: MIMIC notes already replace every identifier with `___` and Asclepius uses placeholders,
  so realistic fake identifiers, in varied LLM-written wording, are planted before intake.
- Needed-sentence labels: each dataset's own evidence where it exists (FDARxBench passages, MedCalc-Bench
  relevant values, MedCaseReasoning quotes; EHRNoteQA has none), model labels with a hand-checked sample for the
  rest.
- Our own correctness labels for A, B and E: every pool model run twice, correct only if right both times.
- The deployed local pool (6.2 candidate).
