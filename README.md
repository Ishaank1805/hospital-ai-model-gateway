# Hospital AI model gateway (v2)

A fresh start. Earlier work lives on the old branches (`ishaan`, `anivarth*`, `vikesh/exp/*`); none of it is
deleted. `PROJECT_MAP.md` (and `PROJECT_MAP.html`, the same audit as a web page) records what each branch did,
which results hold, and which claims the files don't support.

## What carries over

Only findings, not code. Code from the old branches is brought in when a new experiment needs it, with the
source commit noted. The findings that hold:

1. A learned evidence selector cuts about 65–70% of a note with little change in downstream QA (Qwen2.5-3B).
2. Presidio with clinical patterns has the highest redaction recall on our synthetic notes; pyDeid is the most
   precise.
3. Laya fine-tuned for redaction doesn't transfer to LLM-written notes.
4. Textbook RAG doesn't help small local readers; Laya reranking makes it worse.

## Ground rules for this branch

- Every number in a report or slide comes from a results file committed alongside it.
- No metric that can't fail: the leak check must not share the redactor's dictionary, and a gold set must not be
  scored against itself.
- Report paired confidence intervals; fix the decision rule before looking at results.
- Results files are never overwritten; a rerun writes a new file.
- No hard-coded personal paths; models and data are pinned by revision and hash.
