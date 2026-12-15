"""Validate and combine completed benchmark suite directories without simulation."""

import argparse
import json
from pathlib import Path

from franka_impedance.rl.protocol import summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suites", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = []
    sources = []
    for directory in args.suites:
        suite = json.loads((directory / "suite.json").read_text(encoding="utf-8"))
        for job in suite["jobs"]:
            path = directory / (job["id"] + ".json")
            result = json.loads(path.read_text(encoding="utf-8"))
            if result["job"] != job:
                raise ValueError("Result disagrees with planned job: " + str(path))
            results.append(result)
            sources.append(str(path))
    args.output.mkdir(parents=True, exist_ok=False)
    rows = summarize(results, args.output)
    (args.output / "sources.json").write_text(
        json.dumps(sources, indent=2) + "\n", encoding="utf-8"
    )
    for row in rows:
        print(
            f"{row['condition']} {row['controller']}: {row['contact_verified_successes']}/{row['episodes']}"
        )


if __name__ == "__main__":
    main()
