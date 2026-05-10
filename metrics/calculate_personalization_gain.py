from __future__ import annotations

import argparse
from pathlib import Path

from metric_common import (
    add_output_arg,
    profile_attrs,
    read_export,
    recommendation_items,
    relevance,
    write_result,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calculate personalization gain between two proposed-system exports."
    )
    parser.add_argument("--before-csv", required=True, help="Earlier proposed-system export CSV.")
    parser.add_argument("--after-csv", required=True, help="Later proposed-system export CSV.")
    add_output_arg(parser)
    args = parser.parse_args()

    before_rows = read_export(args.before_csv)
    after_rows = read_export(args.after_csv)
    before_profile = profile_attrs(before_rows)
    after_profile = profile_attrs(after_rows)
    before_items = recommendation_items(before_rows, "main")
    after_items = recommendation_items(after_rows, "main")

    before_relevance = relevance(before_profile, before_items)
    after_relevance = relevance(after_profile, after_items)
    gain = after_relevance - before_relevance

    row = {
        "before_csv": str(Path(args.before_csv).expanduser()),
        "after_csv": str(Path(args.after_csv).expanduser()),
        "before_main_count": len(before_items),
        "after_main_count": len(after_items),
        "before_relevance": before_relevance,
        "after_relevance": after_relevance,
        "personalization_gain": gain,
    }

    print(f"Before relevance      : {before_relevance:.6f}")
    print(f"After relevance       : {after_relevance:.6f}")
    print(f"Personalization gain  : {gain:.6f}")
    write_result(args.output_csv, row)


if __name__ == "__main__":
    main()
