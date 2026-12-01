# PHI-GUARD: Compliance-Aware LLM Routing

- Citation: TechRxiv preprint, February 2026, DOI 10.36227/techrxiv.177220388.80392106. Non-peer-reviewed. Authors and abstract not retrieved. URL given in the brief: https://www.techrxiv.org/doi/pdf/10.36227/techrxiv.177220388.80392106.
- Full text read: no. The paper was not accessible, so this note records access status only and makes no claims about its content.

## Problem and main claim

Not verified. The title suggests compliance-aware routing of LLM requests, but I did not read the paper, so I cannot state its problem or claim.

## Setup

Not accessed.

## Method

Not accessed.

## Results

Not accessed. No numbers are reported here.

## Data and code availability

Unknown. No repository or dataset link was retrieved.

## Limitations

Access problems, all observed:
- The PDF URL returned a Cloudflare bot-challenge page ("Just a moment...") when fetched with curl. The response was 5,592 bytes of HTML and contained no PDF.
- The DOI landing page returned HTTP 403 to WebFetch.
- I did not try to get past either block.
- A web search for the title found no copy and no page under that name. The results were unrelated: arXiv 2604.15728 ("Privacy-Preserving LLMs Routing"), a NeurIPS 2026 listing ("A Policy-Driven Privacy Router for Clinical Text"), and a CAIS 2026 HIPAA architecture paper. None of these is PHI-GUARD, so I did not use them as substitutes.

This is a non-peer-reviewed preprint, so its claims need checking against the full text before use. Nothing in this note is a finding about the paper.

## Relevance to our project

The title matches our problem closely, which makes the paper worth reading. Nothing from it can be used yet.

To complete this note, someone with browser access can download the PDF and save it as `/tmp/lit_f/phiguard.pdf`. I can then run `pdftotext -layout` and fill in the sections. The questions the full text should answer:
- What is the threat model, and what counts as PHI?
- How is PHI detected (rules, NER, or a learned classifier), and how is the detector's error measured?
- What does the cloud model receive (raw, redacted, minimized, or paraphrased)?
- How is compliance defined, for example by a list of HIPAA identifiers? Is the compliance metric independent of the detector? This is the pitfall flagged in the brief.
- Which utility metrics are used, and does the routing rule learn or follow fixed rules?
- Which datasets are used, and is any of them clinical?
