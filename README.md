# Rovinari–Gârla | Thermal persistence and surface disturbance

[Software v0.4.2](https://doi.org/10.5281/zenodo.25783857) · [Dataset v0.1.2](https://doi.org/10.5281/zenodo.25783858)

[License scope](LICENSING.md) · [Source notices](THIRD_PARTY_NOTICES.md)

Research software • v0.4.2 • 30 December 2026

[Reproduction guide and validation record](REPRODUCIBILITY.md) · [Data access and release notes](RELEASE.md)

This snapshot connects the Rovinari–Gârla analysis to the reported values in manuscript v2.1 and supplementary materials v2.0. It covers the archived versions of these documents. Manuscript v2.2 and supplement v2.1 add citation and replay information and clarify the notebook count. The evidence matrix retains the original audit locators. Thermal persistence alone cannot establish combustion or an ignition date.

## Companion data

For the separate v0.1.2 dataset, copy its inputs/ folder to portable/inputs/ before the model replay. See THIRD_PARTY_NOTICES.md and LICENSING.md. The offline checks and benchmark run without this folder.

## Start here

Extract the entire archive. From the directory containing this file, run the following command using Python 3.12 or 3.13. It requires only the standard library and no network connection.

```bash
python verify.py
```

The verifier checks the package hashes, the ordered source cells of 19 notebooks, archived configurations, 20 audit summaries covering 18 experiments and 207 manuscript links. It then verifies 67 archived evidence files and recomputes 459 field checks. Read results/numeric_claim_checks.csv for the new report. The root copy is the archived reference. The checks cover selected values and support conditions. A link can document a method or a figure without testing its contents.

## Recompute the final benchmark

In a fresh Python 3.12 or 3.13 environment, run

```bash
python -m pip install -r requirements-replay.txt
python replay_benchmark.py
```

After installation the calculation works offline. It uses three derived tables and the archived configuration in benchmark/ to reconstruct ten tables under results/benchmark/. It repeats the date eligibility gates, common-date pairing, monthly aggregation, complete panels and model sensitivities. The comparison uses zero relative tolerance and absolute tolerance 1e-8. Missing estimates remain missing. This entry point starts after the model fits. It does not refit the models or download satellite scenes.

## Finding a result

1. Locate a manuscript section in manuscript_evidence_matrix.csv. The archive, member and SHA-256 identify the original artifact.
2. Check archive_evidence_manifest.csv for its local copy. The index covers 728 members, of which 67 are included under evidence/.
3. Consult audit/index.csv for the stage, scope and pass field. Each audit directory contains its original summary and run manifest. Those manifests reference larger files held separately.
4. Consult provenance/workflow_nodes.csv and archive_dependency_edges.csv for the 19 workflow nodes and their archive dependencies. The run order is numeric, with 13 v1.0 before 13 v1.1. Experiments 05 and 06 use v1.1. Experiment 16 uses the corrected executed source.

## Reproduction boundaries

The notebooks retain the audited code and original progress displays. Execution outputs and incidental notebook metadata were removed. The historical workflow uses FireCoal/Rovinari in Google Drive, exact upstream ZIP filenames and checksums, and external services. New runs produce new archives. Renaming a fresh archive cannot guarantee the original checksum. Use an isolated workspace for reconstruction. The original Drive snapshot, full satellite products, credentials and complete caches are excluded.

The first audit record documents reconstruction of the 96 selected Landsat derivatives. It does not establish independent rediscovery of the pilot geometry. Later checks vary by stage. Some start with archived catalogs, selections or intermediate arrays. For experiment 15 the two cache-status fields changed as expected. For 16 two rejected scenes retain archived search-area coverage with independently recomputed zero coverage over R2. PDF structure and rendered PNG equality are distinct checks.

## Release status

See [license scope](LICENSING.md) for reuse terms and exclusions. A fresh end-to-end reconstruction of all 18 experiments from this package alone remains outside the tested scope.

## Portable model replay · tested with v0.2.0

The small code package omits the private input directory. The companion package built by 00AN contains it. For the companion package run these commands from the extracted repository in a clean Python 3.13 environment.

```bash
python -m pip install -r portable/requirements.txt
python verify.py
python portable/run.py
```

The runner validates 140 archived arrays and 16 upstream files, refits the spatial and temporal models of experiment 17, then passes its fresh predictions to experiment 18. Solar geometry for 18 comes from the new scene design. A separate copy of the archived software record documents the reference environment. Software version tables are diagnostic. Model and benchmark CSV checks require matching schemas, exact discrete values and absolute tolerance 1e-8 for floats. JSON values and raster arrays must match. Figures are generated separately from the numerical acceptance checks. Each invocation writes a new directory under results/.

Custodian only — To prepare the inputs from the code package, run python portable/export.py PATH_TO_ROVINARI with the original project root. This is unnecessary for the companion package. The 00AM files document the prior v0.1.0 verification only. Review rights for satellite derivatives and third-party data before sharing either package.
