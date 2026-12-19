import csv
import shutil
import time
import uuid
from pathlib import Path

import pyarrow.parquet as pq

from src.data_processing.data_loader import DataLoader, DATA_ROOT, ROOT, CONFIG


PROCESSED_ROOT = ROOT / CONFIG["paths"]["processed"]
REPORTS_DIR = ROOT / "outputs" / "analysis_reports"

OUTPUT_ROOT = PROCESSED_ROOT / "load_survey"

MASTER_PATH = (
    DATA_ROOT / "reference" / "feeder_master.parquet"
)

EXPECTED_ROWS = {
    "train": 34993825,
    "val": 6256488,
    "test": 3771493
}

EXPECTED_FILES = {
    "train": 11,
    "val": 2,
    "test": 1
}

PROCESSED_ROOT.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(exist_ok=True)


def sql_path(path):

    return "'" + Path(path).as_posix().replace(
        "'", "''"
    ) + "'"


def validate_master(conn):

    query = f"""
        SELECT
            COUNT(*),
            COUNT(DISTINCT METER_CODE),
            COUNT(*) FILTER (
                WHERE METER_CODE IS NULL
                OR TRIM(METER_CODE) = ''
            )
        FROM read_parquet({sql_path(MASTER_PATH)})
    """

    total, unique, invalid = (
        conn.execute(query).fetchall()[0]
    )

    if total != unique or invalid > 0:

        raise ValueError(
            "Feeder master contains invalid or duplicate keys."
        )

    print(f"Feeder master validated: {total:,} rows")


def process_file(conn, input_file, output_file, split):

    start_time = time.perf_counter()

    input_parquet = pq.ParquetFile(input_file)

    input_rows = input_parquet.metadata.num_rows
    source_columns = input_parquet.schema_arrow.names

    source = sql_path(input_file)
    master = sql_path(MASTER_PATH)

    # Validate keys before writing anything

    query = f"""
        SELECT
            COUNT(
                DISTINCT (METER_CODE, INTERVAL_END_TIME)
            ),

            COUNT(*) FILTER (
                WHERE METER_CODE IS NULL
                OR TRIM(METER_CODE) = ''
                OR INTERVAL_END_TIME IS NULL
            )

        FROM read_parquet({source})
    """

    unique_keys, invalid_keys = (
        conn.execute(query).fetchall()[0]
    )

    if unique_keys != input_rows or invalid_keys > 0:

        raise ValueError(
            f"Invalid or duplicate keys in {input_file.name}"
        )

    # Test targets must remain withheld

    if split == "test":

        if set(source_columns) != {
            "METER_CODE",
            "INTERVAL_END_TIME"
        }:

            raise ValueError(
                "Unexpected columns found in test dataset."
            )

    elif "Int-kWh-I" not in source_columns:

        raise ValueError(
            "Missing target in training or validation data."
        )

    # Validate metadata coverage

    unmatched = conn.execute(
        f"""
        SELECT COUNT(*)
        FROM read_parquet({source}) s

        LEFT JOIN read_parquet({master}) m
            ON s.METER_CODE = m.METER_CODE

        WHERE m.METER_CODE IS NULL
        """
    ).fetchall()[0][0]

    if unmatched > 0:

        raise ValueError(
            f"Unmatched reference records: {unmatched}"
        )

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Write the joined dataset directly to Parquet.
    # No Pandas DataFrame is created.

    query = f"""
        COPY (

            SELECT

                s.*,

                s.INTERVAL_END_TIME
                    - INTERVAL '15 minutes'
                    AS INTERVAL_START_TIME,

                m.circle,

                m.division,

                m.substation,

                m.feeder_mask_id,

                m.multiplying_factor

            FROM read_parquet({source}) s

            LEFT JOIN read_parquet({master}) m

                ON s.METER_CODE = m.METER_CODE

        )

        TO {sql_path(output_file)}

        (
            FORMAT PARQUET,
            COMPRESSION ZSTD
        )
    """

    conn.execute(query)

    # Verify the actual written output

    output_parquet = pq.ParquetFile(output_file)

    output_rows = output_parquet.metadata.num_rows

    output_columns = output_parquet.schema_arrow.names

    expected_columns = set(source_columns) | {
        "INTERVAL_START_TIME",
        "circle",
        "division",
        "substation",
        "feeder_mask_id",
        "multiplying_factor"
    }

    if output_rows != input_rows:

        raise ValueError(
            f"Row count changed in {input_file.name}"
        )

    if (
        set(output_columns) != expected_columns
        or len(output_columns) != len(expected_columns)
    ):

        raise ValueError(
            f"Unexpected output schema: {input_file.name}"
        )

    execution_time = (
        time.perf_counter() - start_time
    )

    record = {
        "split": split,
        "file": input_file.name,
        "input_rows": input_rows,
        "output_rows": output_rows,
        "input_columns": len(source_columns),
        "output_columns": len(output_columns),
        "output_size_mb": round(
            output_file.stat().st_size / (1024 ** 2),
            2
        ),
        "execution_seconds": round(execution_time, 2),
        "status": "PASS"
    }

    print(
        f"[PASS] {split}/{input_file.name} | "
        f"Rows: {output_rows:,} | "
        f"Columns: {len(output_columns)} | "
        f"Time: {execution_time:.2f}s"
    )

    return record


def run_preprocessing():

    if OUTPUT_ROOT.exists():

        raise FileExistsError(
            "Processed output already exists. "
            "Review or archive it before rerunning."
        )

    staging = PROCESSED_ROOT / (
        f"member1_staging_{uuid.uuid4().hex}"
    )

    staging.mkdir()

    results = []

    total_start = time.perf_counter()

    try:

        with DataLoader() as loader:

            validate_master(loader.conn)

            for split in ["train", "val", "test"]:

                folder = (
                    DATA_ROOT
                    / split
                    / "feeder_load_survey"
                )

                files = sorted(folder.glob("*.parquet"))

                if len(files) != EXPECTED_FILES[split]:

                    raise ValueError(
                        f"Unexpected file count for {split}"
                    )

                print(f"\n--- PROCESSING {split.upper()} ---")

                split_rows = 0

                for file in files:

                    output_file = (
                        staging
                        / split
                        / "feeder_load_survey"
                        / file.name
                    )

                    record = process_file(
                        loader.conn,
                        file,
                        output_file,
                        split
                    )

                    results.append(record)

                    split_rows += record["output_rows"]

                if split_rows != EXPECTED_ROWS[split]:

                    raise ValueError(
                        f"Unexpected row count for {split}"
                    )

                print(
                    f"{split.upper()} verified: "
                    f"{split_rows:,} rows"
                )

        # Publish only after every file passes

        staging.rename(OUTPUT_ROOT)

    except Exception:

        if staging.exists():
            shutil.rmtree(staging)

        raise

    report_file = (
        REPORTS_DIR / "preprocessing_report.csv"
    )

    with report_file.open(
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

    elapsed = time.perf_counter() - total_start

    print("\n--- PREPROCESSING SUMMARY ---")

    print(f"Files processed: {len(results)}")

    print(
        "Total input rows:",
        f"{sum(r['input_rows'] for r in results):,}"
    )

    print(
        "Total output rows:",
        f"{sum(r['output_rows'] for r in results):,}"
    )

    print(
        "Total output size:",
        f"{sum(r['output_size_mb'] for r in results):.2f} MB"
    )

    print(f"Execution time: {elapsed:.2f} seconds")

    print(f"Output directory: {OUTPUT_ROOT}")
    print(f"Report saved: {report_file}")

    print("Preprocessing completed successfully.")


if __name__ == "__main__":

    run_preprocessing()