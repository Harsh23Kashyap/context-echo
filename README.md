# Context Echo

Can context agreement support an early exit in pretrained tabular outlier detection?

**In this registered diagnostic, it did not.** All 256 conditions hit the forced depth-five cap. The agreement rule therefore matched the fixed paired-depth-five control exactly, without logical compute savings. The interactive desk shows why the stability tests did not trigger and lets a reviewer compare seven controls, inspect ten collected depths, and export a source-bound review.

- [Review desk](https://harsh23kashyap.github.io/context-echo/)
- [Frozen protocol](PROTOCOL.md) and [first findings](FINDINGS.md)
- [Paper notes](PAPER_NOTES.md)
- [First outcome seal](FIRST_RESULTS_SEAL.json)

## What was executed

A pinned public OutFormer checkpoint, unchanged model layers, four UCI classification-based anomaly tasks, eight seeds, two context-contamination modes and four rates. Two 512-row context bags per condition produce ten depth outputs for 512 queries. All ten layers were collected; policy costs are logical layer-equivalents, not measured latency or speedups.

Primary: held-out 20% nominal context pollution; agreement minus paired depth-five AUROC, averaged across seeds within each of four datasets. Difference zero; registered dataset-bootstrap interval [0, 0]; sign-flip p = 1. Identical decisions here are not a population equivalence guarantee. Every secondary comparison is retained.

This is an authored extension diagnostic motivated by *From Zero to Hero* and *When Less Compute Is More*. It does not reproduce the trained ROUT router, the original pretraining run or the papers’ full benchmark. The public checkpoint records epoch 1799; exact correspondence to described paper pretraining is not established. Explicit context-fitted quantile preprocessing is a documented deviation.

## Inspect without inference

```sh
python3 -m venv .venv
.venv/bin/pip install numpy==1.26.4 scipy==1.13.1
.venv/bin/python study/check.py
.venv/bin/python study/check_projection.py
node study/check_site.mjs
python3 check_release.py
python3 -m http.server 4438 --directory website
```

`study/check.py` writes its validation report. To preserve the original working tree exactly, copy `study/`, `inputs/` and `results/` to a temporary directory before running it, as CI does. It independently reconstructs ranking metrics and stopping decisions; it does not independently train/refit the backbone or regenerate all preprocessing.

## Reproduce the model run

The saved first outputs are deliberately not overwritten by `study/run.py`. Use a separate checkout/output location, retain the protocol, and label any new run separately.

1. Install the pinned packages in `requirements.txt` using Python 3.11.
2. Run `study/acquire.py` to acquire the pinned upstream code and checkpoint externally.
3. Review `inputs/upstream-files.json` and the external licensing boundary below.
4. Review `study/prepare.py`, `study/preflight.py` and `PROTOCOL.md` before any inference. The cohort and transformed-input hashes are already frozen in `inputs/cohort-manifest.json`.
5. Execute `study/run.py` in a separate research checkout with no first-run output files. Do not substitute this rerun for the retained first results.

## Data and rights

The numeric inputs derive from UCI Optical Recognition of Handwritten Digits ([DOI](https://doi.org/10.24432/C50P49)), Pen-Based Recognition of Handwritten Digits ([DOI](https://doi.org/10.24432/C5MG6K)), Statlog Landsat Satellite ([DOI](https://doi.org/10.24432/C55887)), and Page Blocks Classification ([DOI](https://doi.org/10.24432/C5J590)), each listed by UCI under CC BY 4.0. Original authors and source files are recorded in `inputs/dataset-metadata.json`. The first three retain original train/test splits; page blocks uses an authored split. Query prevalence and context contamination are controlled constructions, not observed deployment rates.

Upstream source: https://github.com/psorus/Outformer at `9ae83ca780006b135e77ffed6806a09ed654707f`. No explicit source-code license was detected. It is **not bundled or relicensed here**. The acquisition script records an external dependency; users must determine applicable permission for their intended use. The Hugging Face checkpoint metadata lists MIT; its pinned revision and SHA256 are in `inputs/upstream-files.json`. No checkpoint weights are redistributed.

Vollkorn and Overpass are self-hosted under their SIL Open Font Licenses; notices are in `website/fonts/`. No blanket license is applied to external research, data or model artifacts.

## Interface and evidence

The interface runs entirely on saved evidence. Notes remain in browser storage; exported JSON includes the condition, policy, inspected layer, manual note and output hashes. Twelve query examples are selected by lowest row hash without using outcomes. The numeric view is an alternative to the plots.

See `QA.md` for actual checks and manual gaps. Publication uses an explicit runtime manifest; private acquisition files and the model checkpoint are excluded. No outreach is sent by this project.
