# Fifteen Features Suffice

Reproduction package for *Fifteen Features Suffice: An Equivalence-Tested Modality Ablation Protocol, Applied to the DataSense IIoT Benchmark* (FIT'26).

We test whether the sensor modality in a multi-modal IIoT security benchmark contributes anything to attack classification. On DataSense it does not, and that null is what justifies the positive result: a 15-feature network-only model matching the 64-feature model at half the training cost.

## Headline results

All at window length w = 10 s, attack-only (7 categories), 3x5-fold stratified CV, macro-F1.

| | NET (64) | SEN (7) | FUSED (71) | fusion gain | 95% CI |
|---|---|---|---|---|---|
| all devices (n = 16,350) | 0.9838 | 0.1864 | 0.9842 | +0.0004 | [-0.0002, +0.0010] |
| publishers only (n = 6,608) | 0.9935 | 0.6052 | 0.9951 | +0.0016 | [+0.0002, +0.0030] |

| model | macro-F1 | vs full | equivalence |
|---|---|---|---|
| full, 64 features | 0.9833 ± 0.0045 | — | — |
| nested top-15 | 0.9810 ± 0.0048 | -0.0017 [-0.0021, -0.0014] | TOST p = 7.7e-12 at ±0.005 |

Training time falls 2.07x (95% CI [1.88, 3.07], 20 runs per arm, distributions non-overlapping). Inference latency and serialised model size do **not** improve; see the paper's Section V-C.

MQTT silence by category, publishing devices only: recon 0.3%, benign 0.3%, malware 0.0%, MITM 14.2%, DoS 63.5%, DDoS 66.5%.

## Getting the data

The DataSense archive is **not redistributed here**. Download it from the Canadian Institute for Cybersecurity:

<https://www.unb.ca/cic/datasets/iiot-dataset-2025.html>

Extract the 10-second window files from `processed_files`, concatenate attack and benign, and save as Parquet. Then point the code at the directory:

```bash
export DATASENSE_DIR=/path/to/fit26_datasense
```

That directory must contain:

```
datasense_w10.parquet        # 30,030 rows
feature_partition_w10.json   # column -> role map (NET / SEN / DROP)
publisher_devices.json       # the 14 devices that publish MQTT
```

If `feature_partition_w10.json` is missing, `src/data.py` falls back to prefix rules and asserts the resulting 64/7 split.

## Running

```bash
pip install -r requirements.txt
python run_all.py
```

25–35 minutes on a free-tier Colab CPU. Individual stages run standalone:

```bash
python -m src.ablation      # modality ablation
python -m src.sweep         # nested SHAP selection
python -m src.diagnostics   # timing, silence, group split
python -m src.figures       # both paper figures
```

## Three things worth knowing before you use this dataset

**Benign and attack were captured months apart.** Attack spans 15 Jan – 12 Jun 2025; benign is one hour on 9 Sep 2025. A single feature (`network_packet-size_min`) separates them at AUC 0.9988. Any binary result on this release is a capture-session classifier. Every experiment here is attack-only for that reason.

**`label3` is not cleanly nested.** 23 of its 61 values appear under two different `label2` categories, because subtypes such as ICMP flood were run in both DoS and DDoS form. Grouping on `label3` silently merges them. Use `label4`.

**24 of 38 devices never publish MQTT.** Their sensor block is structurally all-zero in every row. Across the full testbed a model reads that pattern as device identity, and device identity correlates with attack category, so sensor-only results on all devices are inflated. Report publisher-restricted numbers alongside.

## Method notes

Feature selection is nested: TreeSHAP ranks are computed inside each training fold on a 2,000-row stratified subsample and never see that fold's test rows. Selecting once on the full set inflates the k = 15 score by +0.0003 here — small, but it is a measured quantity rather than a guarantee, so the nested estimate is the one reported.

Hyperparameters are fixed across every arm (`src/config.py`). No tuning budget was spent on any condition; the ablation is only interpretable if the model is constant while the input changes.

Equivalence is tested with TOST against a ±0.005 macro-F1 margin declared before the run. A non-significant difference does not establish sameness, which matters here because the finding is an absence.

## Layout

```
src/config.py       every fixed parameter
src/data.py         loading, feature partition, subsets
src/stats.py        paired CI, TOST, bootstrap ratio
src/ablation.py     NET / SEN / FUSED
src/sweep.py        nested SHAP selection, consensus set, rank stability
src/diagnostics.py  timing, silence, group-aware split
src/figures.py      both paper figures, read from results/
results/            derived CSV and JSON
figures/            generated PDF and PNG
```

## Citing

If you use the protocol or the derived results, please cite our paper (details on acceptance) and the dataset:

> A. Firouzi, S. Dadkhah, S. Abraham Maret, and A. A. Ghorbani, "DataSense: a real-time sensor-based benchmark dataset for attack analysis in IIoT with multi-objective feature selection," *Electronics*, vol. 14, no. 20, art. 4095, 2025. doi:10.3390/electronics14204095

## Licence

Code released under the MIT Licence (`LICENSE`). The DataSense dataset remains under the terms set by the Canadian Institute for Cybersecurity and is not covered by that licence.
