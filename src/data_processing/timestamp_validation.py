from pathlib import Path
from datetime import datetime
import csv

from src.data_processing.data_loader import DataLoader, DATA_ROOT, ROOT


REPORTS_DIR = ROOT / "outputs" / "analysis_reports"
REPORTS_DIR.mkdir(exist_ok=True)

results = []

splits = ["train", "val", "test"]


def get_month_boundaries(month):

    start = datetime.strptime(month, "%Y-%m")

    if start.month == 12:
        end = datetime(start.year + 1, 1, 1)
    else:
        end = datetime(
            start.year,
            start.month + 1,
            1
        )

    return start, end


with DataLoader() as loader:

    for split in splits:

        folder = (
            DATA_ROOT / split / "feeder_load_survey"
        )

        files = sorted(folder.glob("*.parquet"))

        if not files:
            raise FileNotFoundError(folder)

        print(f"\n--- {split.upper()} ---")

        for file in files:

            month = file.stem

            month_start, month_end = (
                get_month_boundaries(month)
            )

            query = """
                SELECT
                    COUNT(*) AS total_rows,

                    MIN(INTERVAL_END_TIME) AS min_time,

                    MAX(INTERVAL_END_TIME) AS max_time,

                    COUNT(*) FILTER (
                        WHERE INTERVAL_END_TIME IS NULL
                    ) AS null_timestamps,

                    COUNT(*) FILTER (
                        WHERE
                            EXTRACT(
                                MINUTE FROM INTERVAL_END_TIME
                            ) % 15 != 0
                            OR INTERVAL_END_TIME !=
                                DATE_TRUNC(
                                    'minute',
                                    INTERVAL_END_TIME
                                )
                    ) AS invalid_intervals,

                    COUNT(*) FILTER (
                        WHERE INTERVAL_END_TIME <= ?
                        OR INTERVAL_END_TIME > ?
                    ) AS outside_month

                FROM read_parquet(?)
            """

            row = loader.conn.execute(
                query,
                [
                    month_start,
                    month_end,
                    str(file)
                ]
            ).fetchall()[0]

            (
                total_rows,
                min_time,
                max_time,
                null_timestamps,
                invalid_intervals,
                outside_month
            ) = row

            # Special September 2025 boundary file
            boundary_ok = True

            if split == "train" and month == "2025-09":

                expected_boundary = datetime(2025, 10, 1)

                boundary_ok = (
                    min_time == expected_boundary
                    and max_time == expected_boundary
                )

            status = "PASS"

            if (
                total_rows == 0
                or null_timestamps > 0
                or invalid_intervals > 0
                or outside_month > 0
                or not boundary_ok
            ):
                status = "FAIL"

            results.append({
                "split": split,
                "file": file.name,
                "total_rows": total_rows,
                "min_timestamp": min_time,
                "max_timestamp": max_time,
                "null_timestamps": null_timestamps,
                "invalid_intervals": invalid_intervals,
                "outside_month": outside_month,
                "boundary_ok": boundary_ok,
                "status": status
            })

            print(f"\n[{status}] {file.name}")
            print(f"  Rows: {total_rows:,}")
            print(f"  Start: {min_time}")
            print(f"  End: {max_time}")
            print(f"  Null timestamps: {null_timestamps}")
            print(f"  Invalid intervals: {invalid_intervals}")
            print(f"  Outside month: {outside_month}")


output = REPORTS_DIR / "timestamp_validation.csv"

with output.open(
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)


passed = sum(r["status"] == "PASS" for r in results)
failed = sum(r["status"] == "FAIL" for r in results)

print("\n--- TIMESTAMP VALIDATION SUMMARY ---")
print(f"Total files: {len(results)}")
print(f"Passed: {passed}")
print(f"Failed: {failed}")
print(f"Report saved: {output}")

if failed:
    raise SystemExit(1)