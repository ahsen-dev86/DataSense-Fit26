#!/usr/bin/env python3
"""Run every experiment in the paper, in order.

    export DATASENSE_DIR=/path/to/fit26_datasense
    python run_all.py

Roughly 25-35 minutes on a free-tier Colab CPU. The sweep dominates: 15 SHAP
computations plus 90 model fits.
"""
import json
import sys

from src import config as C
from src import ablation, sweep, diagnostics, figures


def main() -> int:
    print("=" * 62)
    print("1/5  modality ablation (NET vs SEN vs FUSED)")
    print("=" * 62)
    ablation.run()

    print("\n" + "=" * 62)
    print("2/5  nested SHAP sweep + consensus feature set")
    print("=" * 62)
    sweep.run()

    with open(C.RESULTS / "compact_model_w10.json") as f:
        consensus = json.load(f)["consensus_features"]

    print("\n" + "=" * 62)
    print("3/5  training cost")
    print("=" * 62)
    diagnostics.timing(consensus)

    print("\n" + "=" * 62)
    print("4/5  MQTT silence diagnostic")
    print("=" * 62)
    diagnostics.silence()

    print("\n" + "=" * 62)
    print("5/5  group-aware robustness split")
    print("=" * 62)
    diagnostics.group_split(consensus)

    figures.run()
    print(f"\nall results in {C.RESULTS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
