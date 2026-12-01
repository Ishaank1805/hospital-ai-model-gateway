# Clarifications: problems found in the audit of all experiment branches

Audit date: 2026-11-18. Every branch on `origin` was read: Ishaan's chain (`ishaan` through
`ishaan-exp/longhealth-frontier`), Anivarth's `results/*` and older `anivarth*` branches, and Vikesh's
`vikesh/exp/*` and `vikesh/v2` branches. Numbers marked as recomputed come from result files committed on
those branches. Items marked "suspected" could not be confirmed because the raw outputs are not committed.
No model inference was run for the audit.

Each item below is self-contained. Paths are on the branch named in the item.

1. **The Asclepius QA score mostly rewards repeating the question.** Every Asclepius study scores answers by word overlap (SQuAD token F1) against LLM-written gold paragraphs, and those paragraphs restate the question. About 39% of gold-answer words already appear in the question. On the KG confirmation set (2,000 records), copying the question back as the answer scores 0.468. Qwen2.5-3B with the full note scores 0.514, and with random note fragments 0.473. So only about 5 points of the score depend on reading the note. On terminology questions, the copied question (0.528) beats the full-note reader (0.428). This affects selector QA, calibrated minimization, fresh sets, retrain-wide, the disclosure menu, delegation and the KG selector.

2. **On Asclepius, refusals score almost as well as real answers.** For Qwen2.5-32B, answers that say "not mentioned in the documentation" score 0.46 to 0.52 token F1, against 0.50 to 0.55 for real answers. For Qwen2.5-0.5B, refusals score higher than its real answers (0.46 vs 0.41). The Asclepius score therefore barely penalizes a model for failing to answer.

3. **The KG selector's pass depends on the scoring method.** Vikesh's mention-based KG selector passed its gate under SQuAD F1, losing 1.34 points with 95% CI [−1.83, −0.87] against a −2-point limit. When question words are removed from both the answer and the gold before scoring, the loss is −1.71, CI [−2.36, −1.10], and the lower bound fails the −2 gate. Without any reader, the selected context keeps 61% of the gold answer's non-question words, against 70% for the full note and 56% for random context. The question-word-removed score was chosen after seeing the results, so this shows the pass is fragile. It does not prove the method is worse.

4. **The KG selector's 30% reduction target was met through full-note fallbacks.** In Vikesh's KG confirmation run, 307 of 2,000 records (15%) kept the whole note, all of them terminology questions. That is how the mean reduction reached 30.26% and cleared the 30% target by 0.26 points. On the 1,693 notes that were actually cut, about 35.8% was removed and the QA loss was −1.58 points, not the headline −1.34.

5. **The KG selector drops section headers.** In Vikesh's KG selector, only 70.8% of section header lines survive in the cut notes. Headers are kept only if they score well on their own, and the sentence splitter discards chunks shorter than 8 characters, so a header like "HPI:" can never be kept. Without headers, the reader can't tell, for example, admission medications from discharge medications. The size of this effect has not been measured.

6. **Mention-based vs whole-sentence KG is not a fair comparison.** Vikesh's mention-based selector passed, while the earlier whole-sentence SapBERT selector failed (−2.12 points at 36.8% removal, −2.35 at 31.7%). The two runs differ in compression level, fallback rules and patient cohort, and per-percent-removed losses are similar (about 0.044 vs 0.058 points). A simpler CUI-free lexical control matches the full graph system on SQuAD F1, the question-word-removed score and evidence coverage. So "mention grounding fixed the whole-sentence failure" is not established.

7. **The LongHealth routing studies use a retriever that usually misses the evidence.** Anivarth's context-vs-better-model routing code (`router_inference.py:19,31`, reused in seven experiment snapshots) searches the chart with the question only, ignoring the five answer options. It also drops the last partial 100-word chunk of every document. On 398 LongHealth questions:
   - The two-chunk excerpt contains the benchmark's annotated evidence for only 42.5% of questions.
   - The "retrieve" action, which adds a third chunk, raises this to 49.2%.
   - Searching with question plus options raises it to 69.6%.
   - 5.4% of chart words are never searchable, and 13 questions have their only evidence in that dropped text.

   The team's own controlled test found the evidence passage worth +22 to +32 accuracy points, against +6 for swapping in a bigger reader. Fixing retrieval is estimated (not measured) to add 6 to 9 points to every routing arm, more than any router gain reported (0.5 to 2.5 points).

8. **The LongHealth graph pilot ranks passages by raw word overlap.** Anivarth's LongHealth clinical-reasoning-graph pilot (`6c2e9d9/graph_routing/run.py:99-107`) scores passages by shared words, including "the", "of" and "patient", with no IDF weighting and no answer options. Its top-4 chunks contain the evidence for 55% of the 100 items, against 88% with IDF weighting over question plus options. Every arm of that study (direct 63 to 65%, graph 48 to 69%) answered without evidence for nearly half the questions.

9. **Reasoning rationales in the graph studies were cut off.** Anivarth's clinical-reasoning-graph studies cap rationales at 240 tokens, graph nodes at 80 to 90 tokens and the planner at 160. The reported 970 tokens per question, minus the measured prompt lengths, implies a mean rationale of 240.4 tokens, so nearly every rationale hit the cap. The results "graph = flat review = initial reasoning" (52.5 / 52.5 / 53.75%) and "reasoning beats direct by 1 point" therefore compare truncated reasoning.

10. **The LongHealth-frontier "capability tax in three families" claim comes from scoring artifacts.** Ishaan's longhealth-frontier study counts an answer correct only if the correct option's full text appears in it (`lh_common.py:181-183`).
    - Llama-3.2-1B often answers with only a letter, scoring 0.250 by text and 0.417 by letter.
    - Gemma-3-1B copies the prompt's worked example "C: Acute bronchitis" in 134 of 400 whole-record answers.
    - Scored by parsed letter, the Llama slope is −0.009 per doubling (NOT SHOWN).
    - With the near-chance 1B readers excluded, all three families are NOT SHOWN under the pre-registered rule.
    - Within Qwen, the positive slope rests on Qwen2.5-32B-AWQ alone, which loses 2.9 points from cutting while the 0.5B, 1.5B, 7B and 14B readers gain.

    The report's line "replicates conclusively" is not supported.

11. **LongHealth substring scoring undercounts by 2 to 3 points.** Across Ishaan's LongHealth studies, letter-based accuracy beats text-based accuracy in every task-1 condition (for example, 32B reading whole documents: 0.868 vs 0.845). Causes:
    - A 60-token answer cap cuts off long options.
    - Small paraphrases of the option text are marked wrong.
    - Bare-letter answers are marked wrong.

    On task 3, answers that name a wrong letter and then mention "cannot be answered" get credit. The error is roughly even across policies in the longhealth study, so its main comparisons hold.

12. **The selector's "no loss" result holds only on patients it was tuned on.** On Ishaan's original `ishaan` branch, the PubMedBERT selector's inference rules were revised four times (commits 5437687 to ebcef30). Each revision was checked against QA on the first 100 of the 300 test patients. In the later selector-qa-300 study:
    - On those first 100, selector minus full note is +0.018.
    - On the other 200, it is −0.014, CI [−0.033, +0.006].
    - The wide selector loses 0.037, CI [−0.057, −0.017], on those 200.
    - Every held-out estimate (the other 200, the fresh set, both retrains) shows a loss of 1.5 to 3.5 points.

    The README's "what carries over" item 1 ("selector cuts 65 to 70% with little change") is overstated.

13. **The fresh-sets patient-ID explanation is not needed.** Ishaan's fresh-sets pre-registration attributes the selector's loss on new patients to their IDs being outside the training ID range. Reuse of the test set during development (item 12) explains the gap without it. The retrain-wide study, which trained on patients from across the whole ID range, found no difference from the narrow selector (−0.005). That also fits test-set reuse better than an ID-range effect.

14. **The disclosure menu README claims a certification that never happened.** Ishaan's README says "All question types certified with quality non-inferiority". The results file `menu_report.json` shows 0 certified candidates for all four question types. Every entry fell back to the Qwen2.5-32B whole-note reference, so its loss against that reference is zero by construction. The "validated on shifted cohort" line also compares the reference with itself.

15. **The menu certification tested the riskiest candidate first.** In Ishaan's menu study (`menu_run.py:540-549`), candidates are tested in order of lowest mean loss on a selection set, and testing stops at the first failure. Ranking by lowest mean loss favors high-variance candidates. For terminology, the first candidate (llama3.2-1b, whole note) passed the quality test (p=0.0004), failed the degradation test (p=1.0), and testing stopped there.

16. **Calibrated minimization could not certify anything as designed.** Ishaan's calibrated-minimization and menu studies build each note cut by joining kept sentences with newlines (`calib_common.py:61-68`). So the "keep everything" cut (τ=0) is the note with different whitespace, not the original.
    - Whitespace alone changes 348 of 500 answers and costs up to 1 point.
    - The fixed-sequence test starts at τ=0, fails there (p=0.062), and stops, so τ=0.2 (p=0.028) is never tested.
    - With the observed losses (1.5 to 2.0 points) and n=500, no 2-point target could be certified.

17. **Greedy decoding is not repeatable in Ishaan's studies.** Ishaan's menu and calibration code generates in batches of 16 with left padding (`menu_common.py:132-166`), in bf16 on the workstation and fp16 on the 1080 Ti cluster. Re-running identical inputs on the same machine reproduces only 62.5% (Qwen 0.5B) to 79.5% (Qwen 14B) of answers exactly. That noise enters every paired loss, certification test and leave-one-out "needed sentence" count. The Llama 1B/3B readers ran in fp16 on the cluster and the others in bf16, so cross-family comparisons also mix numeric precision.

18. **"Necessary disclosure grows with model size" is likely noise and floor effects.** In Ishaan's menu study, weak readers already score at the copied-question floor on full notes. Qwen-0.5B scores 0.470 on timeline questions against a copied-question score of 0.469, so cutting costs it nothing. A sentence counts as "needed" if removing it costs ≥0.10 F1. Whitespace changes alone cost ≥0.10 for about 10% of patients, and reruns change 21 to 37% of answers. Much of the reported 0.8 to 2.7 "needed sentences" per patient may be noise. This was not recomputed.

19. **The Asclepius delegation study had no headroom to measure.** In Ishaan's delegation study:
    - The local Llama-3.2-3B scores 0.541.
    - The "cloud" Qwen 7B scores 0.504 and the 14B 0.529, both below the local model.
    - The 32B scores 0.547, a tie.

    With no stronger model to delegate to, H1 to H3 say nothing about the delegation policies.

20. **The delegation escalation rule reacts to wording, not content.** Ishaan's delegation policy P5 escalates when two models' free-text answers overlap below 0.5 F1 (`deleg_common.py:36,122-124`). It escalates 41 to 45% of questions, mostly because the models phrase the same answer differently, which inflates P5's disclosure. Policy P4's local sub-answers say "not stated" 27 to 31% of the time, under a 60-token cap.

21. **The original disclosure curve is flat because of the threshold, not the budget.** On Ishaan's `ishaan` branch, the 256-token and 384-token budget rows are identical (105.2 tokens used). The selector stops at its 0.5 threshold and 8-sentence limit before the budget binds. The same file shows a significant loss for Qwen-7B (−0.0198, CI −0.0338 to −0.0062), but the README reports "no statistically significant loss" from the 3B run only.

22. **Selector training labels use the same word overlap the score rewards.** Ishaan's selector labels are the note sentences with the most word overlap with the gold answer. Only records with ≥80% answer-word coverage are kept (`prepare_selector_dataset.py:46-114,152`). Feeding the first 60 words of the selector's context in as the answer, with no reader, scores 0.533 F1. Random context scores 0.290. So the selector's +0.165 lead over random context is partly circular. The 80% filter also keeps only questions whose answers are copied from the note, which favors any extractive cut.

23. **QA answers are cut off at 100 tokens across the Asclepius work.** Every Asclepius QA run caps answers at 100 new tokens, while gold answers average about 69 tokens and 18.9% exceed 100. Answers reaching the cap:

    | Run | Share of answers capped |
    |---|---:|
    | Vikesh KG, full note | 13.6% |
    | Ishaan menu, Llama-3.1-8B | 23.8% |
    | Ishaan menu, Llama-3.2-3B | 20.0% |
    | Ishaan selector QA, full note / selector | 8.7% / 12.3% |
    | Anivarth Laya QA, full note | 11.0% |
    | Anivarth Laya QA, tuned Laya | 17.3% |

    The uneven rates penalize the more verbose models and conditions. The tuned Laya selector's downstream gain is probably understated.

24. **Reader instructions don't match the gold answer style.** The shared QA prompt tells the reader to be "concise" twice (system and user prompt). Gold answers average 69 tokens and reader answers 53. Precision is 0.60 and recall 0.41, so Asclepius F1 is limited by recall, and 23.8% of full-note answers use markdown lists. This adds noise more than bias, since conditions differ by only about 1.5 tokens in length.

25. **About 10% of Asclepius gold answers contain facts not in the note.** In Vikesh's KG confirmation cohort, 9.75% of gold answers have under 50% of their words present in the note. One example is abbreviation expansions such as "PBC: Primary Biliary Cirrhosis" that the gold-writing LLM added from world knowledge. Full-note F1 on these is 0.36. They add noise but don't bias the comparison against selection.

26. **PubMedQA scoring likely reads only lowercase answers (suspected).** Anivarth's latent-routing-and-calibration PubMedQA code scores only the tokens " yes", " no" and " maybe" (`d3880df/graph_routing/run.py:56,71,94`). " Yes", " No" and " Maybe" are separate tokens in the Qwen tokenizer and get no credit. The frozen 3B picked "maybe" 448 of 500 times and scored 17.8%, below the 33% guessing rate. The "3B worse than 1.5B" reversal, the "adapted 3B 58.0% vs frozen 17.8%" result and the PubMedQA routing results likely inherit this. Raw outputs aren't committed, so it's unconfirmed.

27. **Qwen2.5 was loaded in fp16 on GPUs without bf16 support (suspected).** Anivarth's results branches load Qwen2.5 with `torch_dtype=torch.float16` at 35 sites, on RTX 2080 Ti and GTX 1080 Ti cards. Qwen2.5 weights are bf16. The 3B scores below the 1.5B in three separate places:
    - MedQA in the graph study: 46 vs 49%.
    - PubMedQA in every scoring format.
    - LongHealth escalate vs accept: 44.7 vs 52.8%.

    That pattern fits numeric problems. Comparing fp16 against fp32 on 100 questions would settle it.

28. **The Synthetic Hospital task confounds answer position with retrieval rank (suspected).** In Anivarth's Synthetic Hospital evidence-selection task (`synthetic_hospital_routing.py:40-51`), candidate sections are sorted by word overlap and labelled A to E in that order, so section A is always the top-overlap one. A model biased toward "A" gets credit whenever that section is correct. Warning signs:
    - Longer previews lower accuracy (52.8 → 41.2%).
    - The 1.5B beats the 0.5B on one cohort and loses on the other.
    - Random allocation (48.9%) beats every learned policy on the public cohort.

29. **Anivarth's routing comparisons are too small to detect the gains they test.** His routing and probe studies use 80 to 240 questions (136 and 153 in the specialist and probe studies). At those sizes the smallest reliably detectable gain is about 5.5 to 7.5 points, while every reported router gain was 0.4 to 2.5 points. Several headline policies were also picked after seeing test results. The frozen nonlinear policy then failed to replicate (51.3 → 41.8%).

30. **Retrieved demonstrations may teach letter copying.** In Anivarth's retrieval-and-adaptation study (`dcdb071/graph_routing/run.py:89`), each example ends in "Correct answer: X" with no reasoning, in a different format from the query. A 1.5B model shown letter-only answers to similar questions may copy the example's letter. The −5.0 and −7.5 point results may reflect copying rather than bad retrieval.

31. **The LoRA adaptation run was too weak to test adaptation.** Anivarth's LoRA run (`967d265/graph_routing/run.py:69-133`) has a weak setup:
    - It trains through an fp16 model with no loss scaling.
    - It uses 64 examples × 2 epochs at batch size 1, or 128 steps.
    - It has no validation or early stopping.

    Its −10.4 point result shows this training schedule hurt, not that adaptation can't help.

32. **The Fugu soft-target routing head is underfit.** Anivarth's fugu-worker-routing head (`b230abe/graph_routing/run.py:33-42`) trains for 100 AdamW steps from zero initialization, with both weight decay and an extra L2 penalty, on more than 3,000-dimensional inputs. Its 41.8% (vs 45.8% fixed) says nothing about whether soft-target worker selection works.

33. **The Laya BioASQ reranker favors long articles and discards MedCPT's ranking.** Anivarth's Laya reranker (`retrieval_laya.py:20,62-67`) scores each article by its best 256-token window, which favors long articles. Within a query, Laya's score correlates with article length at Spearman 0.31, against 0.004 for MedCPT. It also replaces MedCPT's ranking instead of combining with it. Part of the reported drop (recall@10 0.442 → 0.355) is this length bias, so the result means "zero-shot Laya alone with max pooling loses", not "Laya has no useful signal".

34. **The tuned Laya selector reuses the base model's threshold.** In Anivarth's laya-minimization study, the fine-tuned Laya selector uses the 0.20 threshold chosen for the base model. The tuned model was temperature-calibrated, so its threshold should have been re-selected on validation data.

35. **The Laya PHI redactor misses 12% of PHI by construction.** In Anivarth's laya-privacy-redaction study, about 12% of PHI can never become a candidate because of the 4-token span limit. The headline negative (injected-note recall 0.60 → 0.30, output leak 28 → 48%) still holds.

36. **The multimodal replay truncates evidence and answers.** In Anivarth's multimodal-tool-routing replay (`9c1c8e2/graph_routing/run.py:71,118`), OCR and vision evidence is cut to 1,500 characters. Answers are capped at 48 tokens and scored by whether every whitelist phrase appears. Both caps lower the reported phrase coverage (26 to 28%). Live OCR never ran.

37. **The test-time rationale gain is a lower bound.** Anivarth's test-time-reasoning study caps rationales at 48 tokens (`77e9f54:106`), by design and disclosed. The confirmed +4.6 points (CI −0.8 to +10.0, n=240) for short reasoning on MedMCQA understates what longer reasoning might give.

38. **The paper.tex description doesn't match the code.** Anivarth's paper.tex limitations section says a "literal escaped newline" separates section previews in the Synthetic Hospital task. The snapshot code (`synthetic_hospital_routing.py:50`) uses a real newline. Either the snapshot doesn't match the run, or the paper is wrong.

39. **The Kev routing pilot is biased against routing.** Vikesh's Kev-9B specialist-routing pilot (`origin/vikesh/v2`, `scripts/pilot_common.py:35-42`) has two problems:
    - A model counts as correct only if both of its runs are right. Specialist models change 7 to 12% of answers between runs, against 4% for the merged model, and Kev chose specialists about 80% of the time.
    - Kev sees only the question and options, never which dataset it came from, so it can't use the per-dataset scores on the model cards.

    The reported −3.3 points is likely inflated, roughly 1 to 2 points by rough estimate. The within-question AUC of 0.506 still suggests routing doesn't work. The raw data has been deleted, so this can't be recomputed.

40. **Laya passage reranking was scored only with a prompt that causes refusals.** In Vikesh's laya-rag-utility study, Laya was evaluated only with the MedRAG prompt, which produced 414 to 585 "None of the above" answers per condition. Its labels came from a different format: letter-only forced choice with the passage after the options. The negative result still holds, since held-out AUC is 0.511 and the labels were noise.

41. **The textbook RAG results are limited by retrieval, not the reader.** In Vikesh's rag-reader-fix study, the correct option's text appears in the top 5 BM25 passages for only 15% of MedQA questions, and real and shuffled passages give the same accuracy. Only BM25 over textbooks and StatPearls was tried, with no PubMed corpus and no dense retriever. So "RAG doesn't help" holds for this corpus and retriever, not for RAG in general.

42. **Raw outputs for several reported results are missing.** Vikesh's Kev pilot data (`~/stage/pilot`) and rag-reader-fix outputs (`~/w-stage/results/`) are not in the repo or on the laptop. Anivarth's `results/*` branches hold code snapshots and summaries but no per-item predictions. Those reported numbers can't be recomputed, and items 26 to 28 can't be confirmed.

43. **The strongest positive result was never followed up.** In Ishaan's LongHealth-frontier study, a BM25 cut over the question plus its five options keeps 10% of each record and loses no accuracy for most readers:
    - Qwen2.5-7B: 0.735 vs 0.730 on the whole record.
    - Qwen2.5-14B-AWQ: 0.777 vs 0.782.
    - Llama-3.1-8B: 0.738 vs 0.733.
    - Gemma-3-12B: 0.770 vs 0.762.
    - Qwen2.5-32B-AWQ is the exception: 0.797 vs 0.845, a 4.8-point loss.

    In Ishaan's LongHealth delegation study, the same kind of cut at 39% of words carries 89% of the gold evidence and matches the expert reading everything (14B: 0.800 vs 0.782). A local "rewrite" policy sends 2% of the words and reaches 0.69 to 0.71, against 0.62 for the local model alone. LongHealth has exact five-option answers, so these numbers don't have the Asclepius scoring problem. The caveat is that real clinical questions don't come with answer options. These are also single-document-order, text-rule numbers.

44. **The audit found no bug that corrupts predictions.** Across all branches these checked out:
    - Chat templates and left padding for batched generation.
    - Input lengths: no note or prompt was ever truncated.
    - Train/test separation for routers, and patient-held-out folds.
    - MedMCQA label indexing, answer-option shuffling and probe-layer indexing.
    - LongHealth data hashes.
    - Paper numbers against run logs.
    - Exact reproduction of all 12,000 KG F1 values, 59 severe losses and 307 fallbacks.

    The problems are in how results were measured, not in the code that produced the predictions.
