"""Convert public cases to Slime prompt rows."""

import argparse
import json
from pathlib import Path

from bluepen.cli import DATASETS, load_cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("cases", type=Path)
    args = parser.parse_args()
    for case in load_cases(args.dataset, args.cases):
        # Slime groups copies of this row. The generate hook constructs the
        # actual policy prompt using only the public fields of the case.
        print(
            json.dumps(
                {"prompt": str(case["id"]), "label": "", "metadata": {"case": case}}
            )
        )


if __name__ == "__main__":
    main()
