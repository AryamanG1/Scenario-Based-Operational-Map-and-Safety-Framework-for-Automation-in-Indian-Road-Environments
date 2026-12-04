"""Regenerate dashboard/odd_rules.js from a feature table produced elsewhere
(e.g. the large-scale GPU run), without re-running the pipeline.

Reproduces exactly what main.py does for Stage 7:
  1. fit the FeatureScaler on the feature CSV (load_and_clean_features(),
     the same function main.py calls),
  2. calibrate the assign_mode() cut-offs as percentiles of the scaled table
     (calibrate_mode_thresholds()),
then, if a thresholds JSON from that run is given, checks the recomputed
cut-offs match it before writing anything. No pickles are loaded.

Usage (from project/):
    python scripts/export_dashboard_rules.py \
        --features ../final_features_combined.csv \
        --thresholds ../odd_mode_thresholds.json
"""

import argparse
import json
import os
import shutil
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.common.paths import DASHBOARD_ODD_RULES_JS  # noqa: E402
from src.decision.feasibility_map import export_odd_rules_js  # noqa: E402
from src.odd.odd_classifier import (  # noqa: E402
    assign_mode,
    calibrate_mode_thresholds,
    load_and_clean_features,
    load_mode_thresholds,
)

THRESHOLD_KEYS = (
    "det_conf_normal", "det_conf_degraded", "visibility_normal", "visibility_degraded",
    "traffic_density_normal", "non_drivable_normal", "living_things_normal",
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", required=True, help="Raw feature CSV the run calibrated on (final_features_combined.csv)")
    ap.add_argument("--thresholds", help="odd_mode_thresholds.json from the same run, to verify against")
    ap.add_argument("--output", default=DASHBOARD_ODD_RULES_JS)
    ap.add_argument("--tolerance", type=float, default=1e-6)
    args = ap.parse_args()

    features_df = pd.read_csv(args.features)
    print(f"Features: {len(features_df):,} rows x {features_df.shape[1]} columns from {args.features}")

    _, _, _, scaler, _ = load_and_clean_features(args.features)
    recomputed = calibrate_mode_thresholds(scaler.transform(features_df))

    if args.thresholds:
        provided = load_mode_thresholds(args.thresholds)
        worst = 0.0
        print(f"\n{'cut off':24s} {'from the run':>14s} {'recomputed':>14s}")
        for k in THRESHOLD_KEYS:
            a, b = getattr(provided, k), getattr(recomputed, k)
            worst = max(worst, abs(a - b))
            print(f"{k:24s} {a:14.6f} {b:14.6f}")
        if worst > args.tolerance:
            print(f"\nMISMATCH: largest difference {worst:.3g} > {args.tolerance}. Nothing written.")
            return 1
        print(f"\nMatch (largest difference {worst:.2g}). Using the run's thresholds.")
        thresholds = provided
    else:
        thresholds = recomputed

    scaled = scaler.transform(features_df)
    modes = scaled.apply(lambda row: assign_mode(row, thresholds), axis=1).value_counts()
    print("\nassign_mode() on this corpus:", ", ".join(f"{m} {modes.get(m, 0):,} ({100 * modes.get(m, 0) / len(scaled):.1f}%)"
                                                     for m in ("Normal", "Degraded", "Takeover")))

    if os.path.isfile(args.output):
        backup = args.output.replace(".js", ".previous.js")
        shutil.copyfile(args.output, backup)
        print(f"\nPrevious rules kept at {backup}")
    export_odd_rules_js(features_df, scaler, thresholds, args.output)
    with open(args.output) as f:
        payload = json.loads(f.read().split("=", 1)[1].rstrip().rstrip(";"))
    print(f"Wrote {args.output}: {payload['num_rows']:,} rows, {len(payload['percentile_tables'])} percentile tables")
    return 0


if __name__ == "__main__":
    sys.exit(main())
