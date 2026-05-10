from __future__ import annotations

import argparse
from pathlib import Path

from metric_common import (
    add_output_arg,
    profile_attrs,
    read_export,
    recommendation_items,
    serendipity,
    write_result,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calculate serendipity for a proposed-system export CSV."
    )
    parser.add_argument("--proposed-csv", required=True, help="Proposed-system export CSV.")
    add_output_arg(parser)
    args = parser.parse_args()

    rows = read_export(args.proposed_csv)
    profile = profile_attrs(rows)
    main_items = recommendation_items(rows, "main")
    influence_items = recommendation_items(rows, "influence")
    score = serendipity(profile, main_items, influence_items)

    row = {
        "proposed_csv": str(Path(args.proposed_csv).expanduser()),
        "main_count": len(main_items),
        "influence_count": len(influence_items),
        "serendipity": score,
    }

    print(f"Serendipity : {score:.6f}")
    print(f"Main recs   : {len(main_items)}")
    print(f"Influences  : {len(influence_items)}")
    write_result(args.output_csv, row)


if __name__ == "__main__":
    main()
