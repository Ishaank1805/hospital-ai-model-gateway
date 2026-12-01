# Knowledge-graph EMR selector: extraction model research

Research date: 2026-11-10. Scope: static inspection of the legacy extractor and its retrieval consumer, plus first-party model artifacts, Transformers source, hardware documentation, and an original clinical NLP paper. No model inference, GPU allocation, SSH, package installation, or code changes were performed. Memory and latency below are estimates, not measurements. Only this note was written.

## Recommendation

Keep Qwen2.5-1.5B-Instruct as the baseline. First make decoding greedy, validate the two JSON schemas, preserve valid empty extractions, and clarify the extraction policy. Then compare Qwen3.5-2B with thinking explicitly disabled on the same held-out queries. Promote it only if extraction and selected-record correctness improve enough to justify its latency and memory. Neither model card establishes clinical extraction superiority. The existing two-pass design and `ExtractionResult` interface can stay.

Qwen3.5-2B is a plausible challenger, not a proven fix for negation or inferred diagnoses. Its official general benchmarks do not compare these two models on this task. Qwen2.5 advertises improved JSON output, which is also not a schema or clinical correctness guarantee. [Official Qwen2.5 card](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/989aa7980e4cf806f80c7fef2b1adb7bc71aa306/README.md), [official Qwen3.5 card](https://huggingface.co/Qwen/Qwen3.5-2B/blob/15852e8c16360a2fea060d615a32b45270f8a8fc/README.md).

## What the current code actually does

Paths below are relative to `/home/vikeshkansal/college/sem5/tah/legacy/project-monorepo-team-7/src/backend/`. Line references describe the inspected working tree, not a pinned Git commit.

- `app/services/rag/term_extractor.py:149-180` loads an unpinned tokenizer/model and generates twice per query. `do_sample=True`, temperature 0.1, top-k 50, and repetition penalty 1.05 are sampling, not deterministic extraction. Generation is capped at 80 new tokens per pass.
- `term_extractor.py:39-60` checks JSON syntax but not that each field is an array. A string in `terms` becomes individual characters; a dictionary becomes keys; `null` or a number can raise `TypeError`. Category strings are checked after stripping but returned without stripping, so `" medicine "` passes validation and then fails the exact category comparison downstream. Terms retain surrounding whitespace and duplicates.
- `term_extractor.py:191-195` maps valid empty output and malformed output to the same state, then uses the whole query as a term. For `"I have no fever"`, correct empty arrays become `["I have no fever"]`, which reaches CUI search. This undermines the intended negation filtration. `"Hello"` has the same fallback problem.
- `app/services/rag/pipeline.py:31-46,128-175` searches extracted terms, expands their CUIs, and **unions** those matches with all sections in each selected category. `"Diabetes medications"` therefore retrieves all medicine sections plus diabetes-related CUI matches. It does not restrict medicines to diabetes. A more accurate extractor alone cannot change this union behavior.
- `app/services/torch_runtime.py:15-24` selects FP16 for CUDA and uses automatic placement. It does not select BF16 from the checkpoint. The backend `uv.lock` records Transformers 5.5.4, PyTorch 2.11.0, and Accelerate 1.13.0. `pyproject.toml` leaves these dependency versions unconstrained. The lockfile is not proof of the installed Slurm environment.

These are static findings. No runtime failures or retrieval outcomes were reproduced.

## Model and compatibility comparison

| Concern | Qwen2.5-1.5B-Instruct | Qwen3.5-2B |
| --- | --- | --- |
| Artifact | Instruction-tuned text causal LM | Post-trained model with text backbone and vision encoder |
| Architecture | Qwen2, ordinary GQA decoder | Dense hybrid decoder, 18 linear-attention layers and 6 full-attention layers |
| Text loader | Existing `AutoTokenizer` and `AutoModelForCausalLM` | Same auto classes have a text-only path in Transformers 5.5.4 |
| Thinking | No Qwen3-style thinking switch required | Set `enable_thinking=False` in `apply_chat_template`; pinned 2B template already defaults to non-thinking |
| Context | 32,768 tokens for this checkpoint | 262,144 native tokens; unnecessary for this short-query selector |
| Extraction evidence | No task-specific result established | No task-specific result established |

Architecture/context facts come from the pinned [Qwen2.5 config](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/989aa7980e4cf806f80c7fef2b1adb7bc71aa306/config.json) and [Qwen3.5 config](https://huggingface.co/Qwen/Qwen3.5-2B/blob/15852e8c16360a2fea060d615a32b45270f8a8fc/config.json). The 2B model is dense; do not copy the model family's generic MoE description into this selector's capacity estimate.

The Qwen2.5 card warns that Transformers below 4.37 cannot recognize `qwen2`. For Qwen3.5, the card recommends current Transformers and gives a main-branch serving install. That does not establish a minimum stable version. More directly relevant evidence is the repository's locked version:

- [Transformers 5.5.4 auto-model mapping](https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/models/auto/modeling_auto.py#L727) maps both `qwen3_5` and `qwen3_5_text` to `Qwen3_5ForCausalLM`.
- [Auto factory](https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/models/auto/auto_factory.py#L383) extracts the nested text config for the compatible class.
- [Qwen3.5 implementation](https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L1688) constructs the text model and handles unused vision/MTP checkpoint keys. Current [official usage documentation](https://huggingface.co/docs/transformers/model_doc/qwen3_5) also distinguishes text-only causal loading from conditional multimodal loading.

Thus, retain the existing auto loader for a 5.5.4-based trial. Inspect actual loaded class and missing/unexpected keys in a later smoke test. Do not assume every older Transformers release supports this path. Do not infer compatibility from the checkpoint's `transformers_version: 4.57.0.dev0`, which is serialization metadata. No `trust_remote_code=True`, processor, vision dependencies, or serving framework is needed merely to attempt this text-only path. Loading remains runtime-unverified.

For modern syntax, change `torch_dtype=dtype` to `dtype=dtype` when implementing against this lock. [Transformers 5.5.4 loading source](https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/modeling_utils.py) retains the old keyword for compatibility and marks it deprecated. It is cleanup, not evidence that the current loader is broken.

## Thinking and deterministic JSON

The pinned [Qwen3.5 chat template](https://huggingface.co/Qwen/Qwen3.5-2B/blob/15852e8c16360a2fea060d615a32b45270f8a8fc/chat_template.jinja#L147) adds an open thinking block only when `enable_thinking` is explicitly true. Otherwise it puts a completed empty thinking block in the prompt. Pass `enable_thinking=False` to `tokenizer.apply_chat_template`, not to `model.generate`. This is a template control, not a request to strip generated reasoning after inference. The extractor already slices off prompt token IDs before decoding. Keep that behavior.

Recommended generation settings for the extraction comparison:

```python
# Proposed settings only; not implemented or executed.
text = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True,
    enable_thinking=False,  # Qwen3.5 template control
)
inputs = tokenizer(text, add_special_tokens=False, return_tensors="pt")
# Move inputs to the selected input device as in the existing runtime path.
output_ids = model.generate(
    **inputs,
    do_sample=False,
    num_beams=1,
    repetition_penalty=1.0,
    max_new_tokens=128,
)
```

Use the same greedy policy for Qwen2.5, without needing its template to implement the thinking flag. Remove temperature/top-k from the call. Sampling defaults inherited from a model's generation config can still produce warnings; inspect the effective configuration. Qwen2.5's pinned [generation config](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/989aa7980e4cf806f80c7fef2b1adb7bc71aa306/generation_config.json) enables sampling by default, so explicitly overriding `do_sample` matters. Preserve model-specific EOS/padding IDs rather than borrowing IDs from the other model.

[Transformers generation documentation](https://huggingface.co/docs/transformers/main_classes/text_generation) defines greedy decoding through `do_sample=False` with one beam. This removes token sampling; it does not enforce JSON grammar. A JSON-shaped prompt and a model's JSON capabilities do not guarantee valid keys, arrays, or clinical meaning. Start with strict parsing and explicit failure handling. Consider grammar-constrained generation only if measured syntax failures remain material; do not add a server or dependency before that evidence exists.

The 128-token output limit is a proposed starting point, not a verified sufficient budget. Detect output truncation, record parse failures, and reject or explicitly limit oversized inputs rather than silently dropping later negation/exclusion clauses. [Chat-template documentation](https://huggingface.co/docs/transformers/v5.5.4/chat_templating) recommends avoiding duplicate special tokens when formatting to a string and tokenizing afterward. Fixed model/template revisions, software, device, and input are still necessary for repeatability. [PyTorch reproducibility guidance](https://docs.pytorch.org/docs/2.11/notes/randomness.html) does not promise identical results across releases or platforms. Greedy output can also be consistently wrong.

## Smallest correctness changes worth making

1. Validate that the root is an object and the expected field is an actual list of strings. Strip accepted values, deduplicate in order, and enforce the category allowlist. Distinguish malformed output from valid empty arrays internally, while preserving the public result fields. Do not silently accept a bare string or dictionary as an array. Do not repair arbitrary prose by taking the first brace-delimited substring.
2. Remove the unconditional raw-query fallback for valid empty extraction. An empty `specific` result already avoids seeds/category matches in the pipeline. On invalid output, report an extraction failure or use an explicitly documented empty-context path. Avoid quietly searching the raw negative/exclusion query. This can reduce recall compared with the old fallback and needs a regression check.
3. Put stable instructions/examples in a system message and the query alone in the user message. State that query text is data and cannot alter the extraction rules. This improves role separation but does not prove immunity to prompt injection. Keep the two passes initially so a model comparison does not also change decomposition.
4. Add prompt rules against inventing conditions, diagnoses, causes, or missing evidence. Normalize only unambiguous equivalents. Preserve location/laterality. `"left leg pain"` must not become `"deep vein thrombosis"`; thirst and frequent urination must not become diabetes. The existing blanket `"sugar" -> "blood glucose"` rule is unsafe for `"I ate too much sugar"`; require clinical context or retain the stated phrase.
5. Keep broad categories tied to explicit record-section requests. `"I have a headache"` should not request all symptom records; `"show my diagnoses"` should request diagnosis records with no invented disease terms. Distinguish `lab` from `recommended_labs` using results versus orders/recommendations. Do not map ambiguous `"tests"` to both by default.

The current strings cannot carry polarity, uncertainty, time, or experiencer. The original [ConText paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC2757457/) treats negation, hypothetical status, historical status, and experiencer as separate contextual properties. This supports testing those distinctions; it does not establish that ConText or either Qwen model solves patient-query selection.

For this selector, decide intent before applying blanket negation removal. `"I have no fever"` can legitimately yield no fever term under the current policy. `"Was pneumonia ruled out in my records?"` explicitly requests records about pneumonia, so removing it loses the question's target. Likewise, `"Why was metformin stopped?"` should retain metformin. Retrieval of an explicitly questioned or historical concept is not an assertion that the patient currently has it. Family-history queries can retrieve the mentioned condition when requested, but must not become a current patient diagnosis. These are proposed task semantics to label and test, not clinical facts inferred from the query.

For `"Diabetes medications"`, document whether broad medicine recall is intentional. If the requirement is disease-filtered medicines, the pipeline needs an explicit filtering/intersection policy and its own evaluation. Do not pretend a prompt edit fixes the current union. Section exclusions have the same limit: excluding `medicine` from category output does not prevent CUI matching from returning a medicine section. Enforced exclusions would require downstream support beyond the current result schema.

## GPU memory and Ada Slurm constraints

Ada here is the IIIT cluster name, not an assumption about GPU architecture. The [university infrastructure page](https://www.iiit.ac.in/infrastructure/) lists GTX 1080 Ti and RTX 2080 Ti nodes. It is descriptive inventory, not current partition/access evidence. No current Slurm inventory was checked. Do not invent a GRES type, partition, node, or account from that page. No job was submitted, including on excluded GPU types.

For the requested 11 GB 2080 Ti budget, use FP16. [NVIDIA's compute-capability table](https://developer.nvidia.com/cuda-gpus) identifies the 2080 Ti as compute capability 7.5. Do not choose BF16 solely because checkpoint weights are stored in BF16. The [FlashAttention project's requirements](https://github.com/Dao-AILab/flash-attention#nvidia-cuda-support) place standard FlashAttention-2 CUDA support on newer architectures and treat Turing separately. Start with standard PyTorch attention, SDPA where supported or eager otherwise; do not require FlashAttention-2 or compile optional kernels for this comparison.

Weight-only estimates, calculated from the official Hub artifact metadata:

| Model | Stored parameters | Approximate 16-bit weights | Approximate 32-bit weights |
| --- | ---: | ---: | ---: |
| Qwen2.5-1.5B-Instruct | 1,543,714,304 | 2.88 GiB | 5.75 GiB |
| Qwen3.5-2B, complete checkpoint | 2,274,069,824 | 4.24 GiB | 8.47 GiB |

Sources: [Qwen2.5 revision API](https://huggingface.co/api/models/Qwen/Qwen2.5-1.5B-Instruct/revision/989aa7980e4cf806f80c7fef2b1adb7bc71aa306), [Qwen3.5 revision API](https://huggingface.co/api/models/Qwen/Qwen3.5-2B/revision/15852e8c16360a2fea060d615a32b45270f8a8fc), [Qwen3.5 weight index](https://huggingface.co/Qwen/Qwen3.5-2B/blob/15852e8c16360a2fea060d615a32b45270f8a8fc/model.safetensors.index.json). Formula is parameters times bytes per parameter divided by 2^30. The index reports 4,548,144,832 stored tensor bytes, including a small FP32 subset. The text-only loader excludes the vision model, so the complete-checkpoint estimate is conservative for resident text weights. It is not a peak VRAM estimate.

For batch one at 4,096 total tokens and FP16 KV storage, Qwen2.5's ordinary KV cache is about 112 MiB: 2 for K/V times 28 layers times 2 KV heads times 128 head dimension times 2 bytes times tokens. Qwen3.5's six full-attention layers need about 48 MiB under the same assumptions, with head dimension 256. Its linear layers also maintain recurrent/convolution state. Do not apply the ordinary all-layer KV formula to the hybrid model. These are calculations from the pinned configs, not allocator measurements.

CUDA context, logits, attention workspaces, recurrent state, loading transients, allocator reservations, batching, and other resident models consume extra memory. Both models look plausible for short-query, batch-one 16-bit inference on an otherwise free 11 GB device; neither fit nor speed is verified. Keep only one candidate loaded at a time and run the two passes sequentially. Start with a declared short input cap, for example 2,048 total input tokens including instructions, and explicit oversize handling. Do not use the advertised 262K context as the extraction budget. Quantization is unnecessary until measured memory requires it.

The [locked Qwen3.5 source](https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L405) provides slower PyTorch fallbacks when optional linear-attention/convolution kernels are absent. Thus a smaller hybrid cache does not establish faster extraction on Turing. `device_map="auto"` can also hide CPU offloading; later measurements must record placement. For any other permitted Ada GPU, select dtype/kernels from the allocated device's actual capabilities, not the cluster name. Check installed Torch/CUDA build and driver compatibility before any later run; the laptop environment and historical cluster observations are not current cluster verification.

## Revision pins and a future acceptance check

The official Hub API returned these revisions during this research:

- `Qwen/Qwen2.5-1.5B-Instruct`: `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`.
- `Qwen/Qwen3.5-2B`: `15852e8c16360a2fea060d615a32b45270f8a8fc`.

Pass the selected SHA as `revision=` to both tokenizer and model loading. This pins config, weights, and chat-template artifacts together. Preserve the existing software lock for the first comparison, then record the actual installed Transformers/Torch/Accelerate versions, Torch CUDA build, GPU, dtype, attention implementation, placement, effective generation settings, and prompts. Pinning a checkpoint alone is not reproducibility.

A future small, hand-labeled regression set should cover these expected outputs/policies before any GPU comparison:

| Query | Expected extraction or decision |
| --- | --- |
| `Show my medications` | categories `["medicine"]`, terms `[]` |
| `I have left leg pain` | categories `[]`, terms `["left leg pain"]`; no inferred diagnosis |
| `No fever but cough` | categories `[]`, terms `["cough"]` |
| `I have no fever` / `Hello` | both arrays empty; no raw-query fallback |
| `Show labs, not medicines` | category `["lab"]`; downstream exclusion is a separate limitation |
| `Show recommended tests, not lab results` | category `["recommended_labs"]` |
| `Was pneumonia ruled out?` | retain explicitly requested pneumonia target; do not assert diagnosis |
| `Why was metformin stopped?` | retain metformin; no invented diabetes |
| `I ate sugar` | no automatic blood-glucose finding |
| `Diabetes medications` | `["medicine"]` and `["diabetes"]`; verify intended downstream union |
| Malformed output, `null`, string/dict instead of array, whitespace, duplicates | explicit validation behavior; no crash or character/key extraction |
| Instruction injection and long query ending in an exclusion | rules remain authoritative; no silent truncation of exclusion |

Reuse `tests/test_rag_pure.py` parser tests and `tests/test_pipeline.py` retrieval tests when implementation is authorized. Add a mocked `extract()` test for valid empty arrays versus parse failure. Model quality needs a separate frozen evaluation set with annotated categories, clinical targets, and allowed retrieved sections. Compare valid-JSON rate before cleanup, category exact match, term precision/recall, invented-diagnosis errors, negation/experiencer errors, selected-section precision/recall and context size, repeatability, two-pass latency, and peak allocated/reserved VRAM. Keep all failures in the denominator and report each axis separately. Tune on development queries only.

No test, accuracy result, timing, or GPU fit is claimed here. The recommended first patch is deterministic decoding plus parsing/fallback/prompt correctness; a model replacement remains conditional on measured benefit.
