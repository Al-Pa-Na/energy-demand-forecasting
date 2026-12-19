import csv

from src.data_processing.data_loader import DataLoader, DATA_ROOT, ROOT


REPORTS_DIR = ROOT / "outputs" / "analysis_reports"
REPORTS_DIR.mkdir(exist_ok=True)

results = []

SPLITS = ["train", "val", "test"]


with DataLoader() as loader:

    for split in SPLITS:

        folder = DATA_ROOT / split / "feeder_load_survey"
        files = sorted(folder.glob("*.parquet"))

        if not files:
            raise FileNotFoundError(folder)

        print(f"\n--- {split.upper()} ---")

        for file in files:

            path = str(file)

            # Check invalid composite keys
            total_rows, invalid_keys = loader.conn.execute(
                """
                SELECT
                    COUNT(*),
                    COUNT(*) FILTER (
                        WHERE METER_CODE IS NULL
                        OR TRIM(METER_CODE) = ''
                        OR INTERVAL_END_TIME IS NULL
                    )
                FROM read_parquet(?)
                """,
                [path]
            ).fetchall()[0]

            # Identify duplicate composite keys
            query = """
                WITH duplicate_keys AS (
                    SELECT
                        METER_CODE,
                        INTERVAL_END_TIME,
                        COUNT(*) AS n
                    FROM read_parquet(?)
                    WHERE METER_CODE IS NOT NULL
                      AND TRIM(METER_CODE) != ''
                      AND INTERVAL_END_TIME IS NOT NULL
                    GROUP BY
                        METER_CODE,
                        INTERVAL_END_TIME
                    HAVING COUNT(*) > 1
                )

                SELECT
                    COUNT(*) AS duplicate_groups,
                    COALESCE(SUM(n), 0)
                        AS duplicate_affected_rows,
                    COALESCE(SUM(n - 1), 0)
                        AS excess_rows

                FROM duplicate_keys
            """

            (
                duplicate_groups,
                affected_rows,
                excess_rows
            ) = loader.conn.execute(
                query,
                [path]
            ).fetchall()[0]

            conflicting_groups = 0
            exact_only_groups = 0
            exact_excess_rows = 0

            # Investigate all measured columns only
            # when duplicate keys actually exist.
            if duplicate_groups > 0:

                conflict_query = """
                    WITH source AS (
                        SELECT *
                        FROM read_parquet(?)
                        WHERE METER_CODE IS NOT NULL
                          AND TRIM(METER_CODE) != ''
                          AND INTERVAL_END_TIME IS NOT NULL
                    ),

                    duplicate_keys AS (
                        SELECT
                            METER_CODE,
                            INTERVAL_END_TIME,
                            COUNT(*) AS row_count
                        FROM source
                        GROUP BY
                            METER_CODE,
                            INTERVAL_END_TIME
                        HAVING COUNT(*) > 1
                    ),

                    distinct_records AS (
                        SELECT DISTINCT s.*
                        FROM source s
                        INNER JOIN duplicate_keys d
                        USING (
                            METER_CODE,
                            INTERVAL_END_TIME
                        )
                    ),

                    record_counts AS (
                        SELECT
                            METER_CODE,
                            INTERVAL_END_TIME,
                            COUNT(*) AS distinct_count
                        FROM distinct_records
                        GROUP BY
                            METER_CODE,
                            INTERVAL_END_TIME
                    )

                    SELECT
                        COUNT(*) FILTER (
                            WHERE r.distinct_count > 1
                        ),
                        COUNT(*) FILTER (
                            WHERE r.distinct_count = 1
                        ),
                        COALESCE(
                            SUM(
                                d.row_count - r.distinct_count
                            ),
                            0
                        )
                    FROM duplicate_keys d
                    INNER JOIN record_counts r
                    USING (
                        METER_CODE,
                        INTERVAL_END_TIME
                    )
                """

                (
                    conflicting_groups,
                    exact_only_groups,
                    exact_excess_rows
                ) = loader.conn.execute(
                    conflict_query,
                    [path]
                ).fetchall()[0]

            duplicate_pct = (
                excess_rows / total_rows * 100
                if total_rows else 0
            )

            status = (
                "PASS"
                if duplicate_groups == 0 and invalid_keys == 0
                else "REVIEW"
            )

            results.append({
                "split": split,
                "file": file.name,
                "total_rows": total_rows,
                "invalid_keys": invalid_keys,
                "duplicate_groups": duplicate_groups,
                "affected_rows": affected_rows,
                "excess_rows": excess_rows,
                "exact_only_groups": exact_only_groups,
                "exact_excess_rows": exact_excess_rows,
                "conflicting_groups": conflicting_groups,
                "duplicate_percentage": round(duplicate_pct, 6),
                "status": status
            })

            print(f"\n[{status}] {file.name}")
            print(f"  Total rows: {total_rows:,}")
            print(f"  Invalid keys: {invalid_keys:,}")
            print(f"  Duplicate groups: {duplicate_groups:,}")
            print(f"  Excess rows: {excess_rows:,}")
            print(f"  Exact-only groups: {exact_only_groups:,}")
            print(f"  Conflicting groups: {conflicting_groups:,}")
            print(f"  Duplicate percentage: {duplicate_pct:.6f}%")


output = REPORTS_DIR / "duplicate_validation.csv"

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


print("\n--- DUPLICATE VALIDATION SUMMARY ---")

print(f"Total files: {len(results)}")

for field in [
    "invalid_keys",
    "duplicate_groups",
    "affected_rows",
    "excess_rows",
    "exact_excess_rows",
    "conflicting_groups"
]:

    total = sum(row[field] for row in results)
    print(f"{field}: {total:,}")

passed = sum(r["status"] == "PASS" for r in results)
review = sum(r["status"] == "REVIEW" for r in results)

print(f"Passed: {passed}")
print(f"Needs review: {review}")
print(f"Report saved: {output}")