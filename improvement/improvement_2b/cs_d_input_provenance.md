# CS-D v4 — Input Provenance Addendum

**Prepared:** 2026-12-10  
**Purpose:** Record verification of the split/qrels files supplied after the initial ZIP audit.

## 1. Manifest-registered input hashes

All four files below match the `raw_sha256` values recorded in `improvement/improvement_2b/results/cs_d/manifest.json`.

| Repository path | SHA-256 | Result |
|---|---|---|
| `data/scifact/splits/train_query_ids.txt` | `e31eb8ad41edaf534be7a0d9d83085e1bcdd9ca0aaf002a3eec166a8e27e3ad5` | MATCH |
| `data/scifact/splits/validation_query_ids.txt` | `30a3ac2b85bea79525de755d7c036c1532efc889594df6a450ec5f7030557126` | MATCH |
| `data/scifact/qrels/train_split.tsv` | `6e6c26aa9c320c5b4e922b83dc76e728e5dc3b71ce58906d6327d9eed683413e` | MATCH |
| `data/scifact/qrels/validation.tsv` | `24e37902c9fd900049a5014b85372e7de871e511950fc00ac93df7844384f230` | MATCH |

## 2. Structural validation

- TRAIN query IDs: 647 lines, 647 unique IDs.
- VALIDATION query IDs: 162 lines, 162 unique IDs.
- Intersection: 0 IDs.
- TRAIN qrels: 730 data rows, 647 unique query IDs; all are members of TRAIN.
- VALIDATION qrels: 189 data rows, 162 unique query IDs; all are members of VALIDATION.

The qrels files contain a header row (`query-id`, `corpus-id`, `score`); counts above exclude the header.

## 3. Supplementary metadata

The supplied `data/scifact/splits/split_metadata.json` states:

- dataset: `scifact`
- source split: `original_train`
- split level: `query`
- method: sorted unique original-train query IDs; `random.Random(42).shuffle`; 20% validation split
- counts: TRAIN=647, VALIDATION=162
- `overlap_count=0`
- `test_overlap_count=0`

This metadata file is supplementary and is not listed among the four SHA-256-registered inputs in the CS-D execution manifest. Its contents are recorded as supplied; they are not independently hash-anchored by that manifest.

## 4. TEST isolation

No TEST file is included in this patch. The supplied `test.tsv` was not opened or used for these checks. The CS-D manifest and report state that TEST was strictly locked and not accessed during execution.
