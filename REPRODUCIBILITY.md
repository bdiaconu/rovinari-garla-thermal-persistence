# Reproduction guide and validation record

## Choose a starting point

| Question | Entry point | Inputs | Output |
|---|---|---|---|
| Can I trace the reported values? | `python verify.py` | Included evidence and metadata | `results/numeric_claim_checks.csv` |
| Can I recalculate the longitudinal comparisons? | `python replay_benchmark.py` | Included derived tables and configuration | Ten tables in `results/benchmark/` |
| Can I refit the final models? | `python portable/run.py` | Separate 156-file input set | A new `results/portable_*/` directory with a validation report |
| Can I reconstruct earlier processing? | Original notebooks in numeric order | Historical Drive layout, upstream archives, caches and service access | See `audit/index.csv` for the tested scope at each stage |

Use the installation instructions in [README.md](README.md). Run Python with assertions enabled. Keep the original ZIP unchanged and work in a fresh extraction. Compare the ZIP digest with the depositor's record before running any code. Internal hashes check consistency within a snapshot. Preserve file bytes, including line endings, when moving the repository between systems.

## How to interpret the checks

**00AF and 00AG.** Experiment 13 has two source versions. The catalog contains 1,028 S2, 605 C1 and 449 HLS products. The shared cache contains 1,791 files required by experiment 13 plus 257 additional files from experiment 15. The 145 reused files are counted once. All 2,048 physical files passed the inventory check. Product identifiers and physical files have different counting units. The difference between the two totals cannot be interpreted as a count of missing scenes.

**00AM.** The v0.1.0 verification covered 459 numerical and support checks and a ten-table reconstruction of the longitudinal benchmark from derived inputs. The 207 evidence links include method and figure references. They are not 207 independent statistical tests.

**00AN.** On 29 December 2026 a Colab run exported 140 cached arrays and 16 upstream files and checked their hashes. It extracted a private companion archive into a fresh directory, checked 246 package files and repeated the 459 checks. Experiment 17 refitted the models and supplied fresh outputs for experiment 18. The two processes used the same Colab runtime. This tests relocation and replay from derived data. Independent acquisition of the full satellite record and cross-platform equivalence remain untested.

| Stage | Files compared | Byte-identical | Environment records included |
|---|---:|---:|---:|
| 17 | 21 | 21 | 1 |
| 18 | 26 | 26 | 2 |

The [comparison report](validation/00AN_comparisons.json) records each file. Three environment records are diagnostic. The other 44 files include configurations, tables, summaries and raster data. The equality result applies only to these listed files. It excludes rendered figures. The runner permits small floating-point differences as described in the README. This run did not need the tolerance fallback.

## Diagnose an unsuccessful run

- If a package hash fails, preserve the failed copy and extract a fresh copy. Do not regenerate the manifest to suppress the mismatch.
- If the portable input check fails, compare relative paths and digests against `portable/cache.json` and the source provenance in `portable/reference/17/configuration.json`. The code archive omits these inputs.
- For a model discrepancy, retain the first mismatching filename, the installed package versions, the full log and the new results directory. Diagnose experiment 17 before interpreting differences in experiment 18.
- For a revised manuscript, update the evidence matrix and repeat the claim checks against the revised values before citing this audit.
