import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--unit-only",
        action="store_true"
    )

    args = parser.parse_args()

    checks = [
        (
            "Python compilation",
            ["-m", "compileall", "-q", "src", "tests", "scripts"]
        ),
        (
            "Unit tests",
            ["-m", "unittest", "discover", "-s", "tests", "-v"]
        ),
    ]

    if not args.unit_only:

        checks.extend([
            (
                "Electrical validation",
                ["-m", "src.electrical_analysis.electrical_validation"]
            ),
            (
                "Statistical validation",
                ["-m", "src.evaluation.statistical_validation"]
            ),
            (
                "Operational validation",
                ["-m", "src.grid_operations.operational_validation"]
            ),
        ])

    results = []

    for name, arguments in checks:

        print("\n--- " + name.upper() + " ---", flush=True)

        result = subprocess.run(
            [sys.executable, *arguments],
            cwd=ROOT
        )

        results.append((
            name,
            "PASS" if result.returncode == 0 else "FAIL"
        ))

    print("\n--- CONSOLIDATED VALIDATION ---")

    for name, status in results:
        print(f"[{status}] {name}")

    failed = sum(
        status == "FAIL"
        for _, status in results
    )

    print(f"Total stages: {len(results)}")
    print(f"Passed: {len(results) - failed}")
    print(f"Failed: {failed}")

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
