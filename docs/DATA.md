# Data Sourcing and Preparation

## Policy

This repository does not silently download a corpus. `make data` requires a checked-in recipe, writes a source manifest, and streams the selected dataset into JSONL. Before running it, verify current dataset licensing and terms. A dataset-level notice is not a substitute for reviewing the terms attached to individual source documents, records containing personal data, or opt-out/retention requirements.

Recommended controls:

- Keep the recipe, dataset revision, output manifest, filtering versions, and tokenizer hash with every training run.
- Store a source/URL identifier where the dataset permits it; deduplicate and preserve takedown support.
- Do not treat code, books, papers, or forum content as public-domain merely because it is online.
- Apply language identification, quality filtering, de-duplication, PII filtering, and contamination checks before a serious run.
- Use a separate, immutable evaluation corpus that is absent from training data.

## Starter Corpus Recipe

`configs/data-fineweb-edu.yaml` targets the `sample-10BT` subset of Hugging Face's FineWeb-Edu. The 10B-token subset is suitable for learning the pipeline, not for fully training the 4B target. The recipe records the dataset URL and the current stated ODC-BY license notice, but the repository requires you to verify it at download time.

```bash
make data MAX_DOCUMENTS=10000
make tokenize
```

For a larger run, adjust `MAX_DOCUMENTS` or create a new recipe. Downloading tens of billions of tokens is a storage and network project; start with 10K documents and inspect the result.

## Candidate Corpora

| Corpus | Typical use | Check carefully |
| --- | --- | --- |
| FineWeb / FineWeb-Edu | Broad English or educational web text | Dataset terms, source content, quality filters |
| Common Crawl-derived data | Very broad web corpus | WARC licensing, PII, junk, language, retention/opt-out |
| Dolma | Transparent multi-source pretraining mixture | Per-source licenses and redistribution rights |
| RedPajama / SlimPajama | Reproducible multi-source mixture | Component-specific licenses and benchmark contamination |
| The Pile derivatives | Research coverage and code | Some components are restricted or have disputed redistribution status |
| The Stack / code datasets | Code capability | Per-file licenses, opt-out status, and security filtering |
| Wikipedia snapshots | Factual and encyclopedic language | Attribution, share-alike terms, and version date |

Do not concatenate every available dataset. Start with an explicit mixture by intended capability, measure its token count and domain balance, and reserve evaluation data before deduplication.

## Preparation Flow

1. `homebrew-data` streams rows and writes `{\"text\": ...}` JSONL.
2. The companion manifest records the recipe and row counts.
3. `homebrew-tokenize` trains a byte-level BPE tokenizer with 32K tokens.
4. Documents are joined with an end-of-document token and packed into fixed `sequence_length + 1` blocks.
5. `train.tokens` is a little-endian `uint16` stream; metadata lives in `train.tokens.json`.
6. `homebrew-train --dry-run` confirms the packed example count without allocating the model.

The packing script discards the final incomplete block. It does not yet perform deduplication or train/validation splitting. Add deterministic preprocessing stages for real data, and preserve their versioned outputs and hashes.

## Suggested Real-Run Mixture

A small English-first research run can begin with about 60% filtered educational web, 20% books or long-form licensed text, 15% code under verified licenses, and 5% math/science content. Treat this only as an experiment hypothesis. Capability evaluations should drive later rebalancing.

A 4B model has a rough Chinchilla-scale target of 40B to 80B training tokens depending on whether planning uses active or total parameters and the desired quality/compute trade. A 360M model is commonly planned in a several-billion-token range, but quality depends heavily on corpus mixture and repeated-token policy. For either profile, never spend the full budget before a 100M-1B-token stability and evaluation run. Packed corpus requirements are model-independent, so tokenizer/data artifacts can be reused across profiles only when vocabulary and tokenizer settings match.
