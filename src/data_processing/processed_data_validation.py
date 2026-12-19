import csv
import time
import pyarrow.parquet as pq

from src.data_processing.data_loader import DataLoader, DATA_ROOT, ROOT


PROCESSED_ROOT = ROOT / "data" / "processed" / "load_survey"

MASTER_PATH = (
    DATA_ROOT / "reference" / "feeder_master.parquet"
)

REPORTS_DIR = ROOT / "outputs" / "analysis_reports"

EXPECTED_FILES = {
    "train": 11,
    "val": 2,
    "test": 1
}

METADATA_COLUMNS = [
    "circle",
    "division",
    "substation",
    "feeder_mask_id",
    "multiplying_factor"
]

results = []

total_start = time.perf_counter()


def quote(column):

    return '"' + column.replace('"', '""') + '"'


with DataLoader() as loader:

    for split in ["train", "val", "test"]:

        raw_dir = (
            DATA_ROOT
            / split
            / "feeder_load_survey"
        )

        processed_dir = (
            PROCESSED_ROOT
            / split
            / "feeder_load_survey"
        )

        raw_files = sorted(raw_dir.glob("*.parquet"))

        processed_files = sorted(
            processed_dir.glob("*.parquet")
        )

        if len(raw_files) != EXPECTED_FILES[split]:

            raise ValueError(
                f"Unexpected raw file count for {split}"
            )

        if (
            {f.name for f in raw_files}
            != {f.name for f in processed_files}
        ):

            raise ValueError(
                f"Processed file mismatch in {split}"
            )

        print(f"\n--- VERIFYING {split.upper()} ---")

        for raw_file in raw_files:

            start = time.perf_counter()

            processed_file = (
                processed_dir / raw_file.name
            )

            raw_meta = pq.ParquetFile(raw_file)

            processed_meta = pq.ParquetFile(
                processed_file
            )

            raw_rows = raw_meta.metadata.num_rows

            processed_rows = (
                processed_meta.metadata.num_rows
            )

            raw_columns = raw_meta.schema_arrow.names

            processed_columns = (
                processed_meta.schema_arrow.names
            )

            expected_columns = set(raw_columns) | {
                "INTERVAL_START_TIME",
                *METADATA_COLUMNS
            }

            schema_ok = (
                set(processed_columns) == expected_columns
                and len(processed_columns)
                == len(expected_columns)
            )

            row_count_ok = raw_rows == processed_rows

            if not schema_ok:

                raise ValueError(
                    f"Invalid processed schema: "
                    f"{processed_file.name}"
                )

            # Verify processed composite-key uniqueness

            unique_keys, invalid_keys = (
                loader.conn.execute(
                    """
                    SELECT
                        COUNT(
                            DISTINCT (
                                METER_CODE,
                                INTERVAL_END_TIME
                            )
                        ),

                        COUNT(*) FILTER (
                            WHERE METER_CODE IS NULL
                            OR TRIM(METER_CODE) = ''
                            OR INTERVAL_END_TIME IS NULL
                        )

                    FROM read_parquet(?)
                    """,
                    [str(processed_file)]
                ).fetchall()[0]
            )

            # Compare every original measurement

            original_checks = " OR ".join(
                f"r.{quote(col)} IS DISTINCT FROM "
                f"p.{quote(col)}"
                for col in raw_columns
            )

            metadata_checks = " OR ".join(
                f"p.{quote(col)} IS DISTINCT FROM "
                f"m.{quote(col)}"
                for col in METADATA_COLUMNS
            )

            query = f"""
                SELECT

                    COUNT(*) FILTER (
                        WHERE r.METER_CODE IS NULL
                           OR p.METER_CODE IS NULL
                    ) AS unmatched_records,

                    COUNT(*) FILTER (
                        WHERE r.METER_CODE IS NOT NULL
                          AND p.METER_CODE IS NOT NULL
                          AND ({original_checks})
                    ) AS modified_records,

                    COUNT(*) FILTER (
                        WHERE p.METER_CODE IS NOT NULL
                          AND p.INTERVAL_START_TIME
                              IS DISTINCT FROM
                              (
                                p.INTERVAL_END_TIME
                                - INTERVAL '15 minutes'
                              )
                    ) AS incorrect_timestamps,

                    COUNT(*) FILTER (
                        WHERE p.METER_CODE IS NOT NULL
                          AND (
                              m.METER_CODE IS NULL
                              OR ({metadata_checks})
                          )
                    ) AS incorrect_metadata

                FROM read_parquet(?) r

                FULL OUTER JOIN read_parquet(?) p

                    ON r.METER_CODE = p.METER_CODE

                    AND r.INTERVAL_END_TIME =
                        p.INTERVAL_END_TIME

                LEFT JOIN read_parquet(?) m

                    ON p.METER_CODE = m.METER_CODE
            """

            (
                unmatched_records,
                modified_records,
                incorrect_timestamps,
                incorrect_metadata
            ) = loader.conn.execute(
                query,
                [
                    str(raw_file),
                    str(processed_file),
                    str(MASTER_PATH)
                ]
            ).fetchall()[0]

            test_schema_ok = True

            if split == "test":

                test_schema_ok = set(
                    processed_columns
                ) == {
                    "METER_CODE",
                    "INTERVAL_END_TIME",
                    "INTERVAL_START_TIME",
                    *METADATA_COLUMNS
                }

            status = "PASS" if all([
                row_count_ok,
                schema_ok,
                unique_keys == processed_rows,
                invalid_keys == 0,
                unmatched_records == 0,
                modified_records == 0,
                incorrect_timestamps == 0,
                incorrect_metadata == 0,
                test_schema_ok
            ]) else "FAIL"

            elapsed = time.perf_counter() - start

            results.append({
                "split": split,
                "file": raw_file.name,
                "raw_rows": raw_rows,
                "processed_rows": processed_rows,
                "schema_ok": schema_ok,
                "invalid_keys": invalid_keys,
                "duplicate_excess_rows":
                    processed_rows - unique_keys,
                "unmatched_records": unmatched_records,
                "modified_records": modified_records,
                "incorrect_timestamps": incorrect_timestamps,
                "incorrect_metadata": incorrect_metadata,
                "test_schema_ok": test_schema_ok,
                "execution_seconds": round(elapsed, 2),
                "status": status
            })

            print(
                f"[{status}] {raw_file.name} | "
                f"Modified: {modified_records:,} | "
                f"Incorrect timestamps: "
                f"{incorrect_timestamps:,} | "
                f"Incorrect metadata: "
                f"{incorrect_metadata:,}"
            )


REPORTS_DIR.mkdir(exist_ok=True)

output = REPORTS_DIR / "processed_data_validation.csv"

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


passed = sum(
    row["status"] == "PASS"
    for row in results
)

failed = sum(
    row["status"] == "FAIL"
    for row in results
)

print("\n--- PROCESSED DATA VALIDATION SUMMARY ---")

print(f"Total files: {len(results)}")
print(f"Passed: {passed}")
print(f"Failed: {failed}")

for metric in [
    "invalid_keys",
    "duplicate_excess_rows",
    "unmatched_records",
    "modified_records",
    "incorrect_timestamps",
    "incorrect_metadata"
]:

    print(
        f"{metric}: "
        f"{sum(row[metric] for row in results):,}"
    )

print(
    f"Execution time: "
    f"{time.perf_counter() - total_start:.2f} seconds"
)

print(f"Report saved: {output}")

if failed:
    raise SystemExit(1)