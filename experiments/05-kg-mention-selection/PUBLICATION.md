# Publication package notes

This branch is a publication copy of the reviewed research package. Project-specific names, internal adapter paths and historical control labels were normalized after the experiments. Original unmodified records and unpublished development history are retained in a private local archive, outside the publication branch.

The normalization does not change clinical notes, questions, reference answers, generated answers, selected clinical text, model revisions, numeric scores or experimental decisions. Control labels and source paths have neutral names. Source snapshots in this package are normalized copies, not byte-for-byte execution originals.

`publication-integrity.json` records original and published file digests under the public filenames. Fingerprints within normalized manifests/audits refer to the published copies so their integrity can be checked. Original execution digests remain in the mapping and local archive. Historical local commit IDs are provenance references, not commits a fresh public clone can check out.

Reproduction should use the versioned cohorts, trusted artifacts, recorded model/environment versions and source snapshots in this package. New experiments require new output directories; published results must not be overwritten. Normalized provenance is not a claim that inference was rerun after renaming.

Dataset attribution and license conditions remain in `data/README.md`. The original source-commit provenance and required notices are retained; this publication cleanup does not claim that all included components were authored from scratch.

Only the publication branch is a push candidate. Local backup branches and intermediate logs are not part of the proposed push, which remains pending user approval.
