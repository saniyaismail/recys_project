from __future__ import annotations

import argparse
from pathlib import Path

from metric_common import add_output_arg, diversity, read_export, recommendation_items, write_result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calculate recommendation-list diversity from exported CSVs."
    )
    parser.add_argument("--proposed-csv", required=True, help="Proposed-system export CSV.")
    parser.add_argument("--baseline-csv", required=True, help="Baseline export CSV.")
    add_output_arg(parser)
    args = parser.parse_args()

    proposed_rows = read_export(args.proposed_csv)
    baseline_rows = read_export(args.baseline_csv)
    proposed_items = recommendation_items(proposed_rows, "main")
    baseline_items = recommendation_items(baseline_rows, "main")

    proposed_diversity = diversity(proposed_items)
    baseline_diversity = diversity(baseline_items)
    row = {
        "proposed_csv": str(Path(args.proposed_csv).expanduser()),
        "baseline_csv": str(Path(args.baseline_csv).expanduser()),
        "proposed_main_count": len(proposed_items),
        "baseline_main_count": len(baseline_items),
        "proposed_diversity": proposed_diversity,
        "baseline_diversity": baseline_diversity,
        "diversity_difference": proposed_diversity - baseline_diversity,
    }

    print(f"Proposed diversity : {proposed_diversity:.6f}")
    print(f"Baseline diversity : {baseline_diversity:.6f}")
    print(f"Difference         : {row['diversity_difference']:.6f}")
    write_result(args.output_csv, row)


if __name__ == "__main__":
    main()
