import calendar
import csv

from src.data_processing.data_loader import DataLoader, DATA_ROOT, ROOT


REPORTS_DIR = ROOT / "outputs" / "analysis_reports"
REPORTS_DIR.mkdir(exist_ok=True)

feeder_results = []
monthly_results = []

SPLITS = ["train", "val", "test"]

with DataLoader() as loader:

    for split in SPLITS:

        folder = DATA_ROOT / split / "feeder_load_survey"
        files = sorted(folder.glob("*.parquet"))

        if not files:
            raise FileNotFoundError(folder)

        print(f"\n--- {split.upper()} ---")

        for file in files:

            month = file.stem
            year, month_number = map(int, month.split("-"))

            # Special boundary file contains only
            # the final September 2025 interval
            if month == "2025-09" and split == "train":
                expected_per_feeder = 1
            else:
                days = calendar.monthrange(
                    year,
                    month_number
                )[1]

                expected_per_feeder = days * 96

            query = """
                SELECT
                    METER_CODE,

                    COUNT(*) AS total_rows,

                    COUNT(DISTINCT INTERVAL_END_TIME)
                        AS observed_intervals,

                    MIN(INTERVAL_END_TIME)
                        AS first_timestamp,

                    MAX(INTERVAL_END_TIME)
                        AS last_timestamp

                FROM read_parquet(?)

                WHERE METER_CODE IS NOT NULL
                  AND TRIM(METER_CODE) != ''
                  AND INTERVAL_END_TIME IS NOT NULL

                GROUP BY METER_CODE
            """

            rows = loader.conn.execute(
                query,
                [str(file)]
            ).fetchall()

            total_missing = 0
            total_observed = 0
            complete_feeders = 0

            for row in rows:

                (
                    meter_code,
                    total_rows,
                    observed,
                    first_timestamp,
                    last_timestamp
                ) = row

                missing = expected_per_feeder - observed

                coverage = (
                    observed / expected_per_feeder * 100
                )

                total_missing += missing
                total_observed += observed

                if missing == 0:
                    complete_feeders += 1

                feeder_results.append({
                    "split": split,
                    "month": month,
                    "meter_code": meter_code,
                    "expected_intervals": expected_per_feeder,
                    "observed_intervals": observed,
                    "missing_intervals": missing,
                    "duplicate_excess_rows": total_rows - observed,
                    "coverage_pct": round(coverage, 4),
                    "first_timestamp": first_timestamp,
                    "last_timestamp": last_timestamp
                })

            active_feeders = len(rows)

            total_expected = (
                active_feeders * expected_per_feeder
            )

            monthly_coverage = (
                total_observed / total_expected * 100
                if total_expected else 0
            )

            monthly_results.append({
                "split": split,
                "month": month,
                "active_feeders": active_feeders,
                "complete_feeders": complete_feeders,
                "incomplete_feeders": (
                    active_feeders - complete_feeders
                ),
                "expected_intervals": total_expected,
                "observed_intervals": total_observed,
                "missing_intervals": total_missing,
                "coverage_pct": round(monthly_coverage, 4)
            })

            print(f"\nMonth: {month}")
            print(f"  Active feeders: {active_feeders:,}")
            print(f"  Complete feeders: {complete_feeders:,}")
            print(f"  Expected intervals: {total_expected:,}")
            print(f"  Observed intervals: {total_observed:,}")
            print(f"  Missing intervals: {total_missing:,}")
            print(f"  Coverage: {monthly_coverage:.2f}%")


def save_report(filename, records):

    if not records:
        return

    output = REPORTS_DIR / filename

    with output.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=records[0].keys()
        )

        writer.writeheader()
        writer.writerows(records)

    print(f"Report saved: {output}")


save_report(
    "missing_intervals_by_feeder.csv",
    feeder_results
)

save_report(
    "monthly_coverage_summary.csv",
    monthly_results
)

print("\n--- MISSING INTERVAL ANALYSIS COMPLETE ---")