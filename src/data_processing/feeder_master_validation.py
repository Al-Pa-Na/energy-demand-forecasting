import csv

from src.data_processing.data_loader import DataLoader, DATA_ROOT, ROOT


REPORTS_DIR = ROOT / "outputs" / "analysis_reports"
REPORTS_DIR.mkdir(exist_ok=True)

MASTER_PATH = (
    DATA_ROOT / "reference" / "feeder_master.parquet"
)

results = []
split_meter_sets = {}


def valid_key(meter):

    return meter is not None and meter.strip() != ""


with DataLoader() as loader:

    # ---------------------------------
    # 1. Feeder master validation
    # ---------------------------------

    master_rows = loader.conn.execute(
        """
        SELECT
            METER_CODE,
            COUNT(*) AS row_count
        FROM read_parquet(?)
        GROUP BY METER_CODE
        """,
        [str(MASTER_PATH)]
    ).fetchall()

    master_counts = {
        meter: count
        for meter, count in master_rows
        if valid_key(meter)
    }

    master_meters = set(master_counts)

    master_total = sum(
        count for _, count in master_rows
    )

    invalid_master_keys = sum(
        count
        for meter, count in master_rows
        if not valid_key(meter)
    )

    duplicate_master_keys = sum(
        count > 1
        for count in master_counts.values()
    )

    print("\n--- FEEDER MASTER VALIDATION ---")

    print(f"Master rows: {master_total:,}")

    print(
        f"Unique valid meter codes: "
        f"{len(master_meters):,}"
    )

    print(
        f"Invalid master keys: "
        f"{invalid_master_keys:,}"
    )

    print(
        f"Duplicate master keys: "
        f"{duplicate_master_keys:,}"
    )

    # ---------------------------------
    # 2. Multiplying factor validation
    # ---------------------------------

    invalid_factors = loader.conn.execute(
        """
        SELECT COUNT(*)
        FROM read_parquet(?)
        WHERE multiplying_factor IS NULL
           OR multiplying_factor <= 0
        """,
        [str(MASTER_PATH)]
    ).fetchall()[0][0]

    print(
        f"Invalid multiplying factors: "
        f"{invalid_factors:,}"
    )

    # ---------------------------------
    # 3. Split-level join audit
    # ---------------------------------

    for split in ["train", "val", "test"]:

        folder = (
            DATA_ROOT / split / "feeder_load_survey"
        )

        files = [
            str(file)
            for file in sorted(folder.glob("*.parquet"))
        ]

        if not files:
            raise FileNotFoundError(folder)

        meter_rows = loader.conn.execute(
            """
            SELECT
                METER_CODE,
                COUNT(*) AS row_count
            FROM read_parquet(?)
            GROUP BY METER_CODE
            """,
            [files]
        ).fetchall()

        meters = {
            meter
            for meter, _ in meter_rows
            if valid_key(meter)
        }

        split_meter_sets[split] = meters

        matched = meters & master_meters
        unmatched = meters - master_meters

        absent_master_meters = master_meters - meters

        before_join = sum(
            count for _, count in meter_rows
        )

        invalid_load_keys = sum(
            count
            for meter, count in meter_rows
            if not valid_key(meter)
        )

        unmatched_rows = sum(
            count
            for meter, count in meter_rows
            if valid_key(meter)
            and meter not in master_meters
        )

        # Calculate expected LEFT JOIN cardinality
        # without materializing millions of joined rows.

        expected_after_join = sum(
            count * max(master_counts.get(meter, 0), 1)
            if valid_key(meter)
            else count
            for meter, count in meter_rows
        )

        extra_rows = expected_after_join - before_join

        status = (
            "PASS"
            if extra_rows == 0
            and invalid_load_keys == 0
            and invalid_master_keys == 0
            and duplicate_master_keys == 0
            and not unmatched
            else "REVIEW"
        )

        results.append({
            "split": split,
            "load_rows": before_join,
            "unique_load_meters": len(meters),
            "matched_feeders": len(matched),
            "unmatched_feeders": len(unmatched),
            "unmatched_rows": unmatched_rows,
            "invalid_load_keys": invalid_load_keys,
            "master_feeders_absent_from_split": len(
                absent_master_meters
            ),
            "expected_rows_after_join": expected_after_join,
            "extra_rows_after_join": extra_rows,
            "status": status
        })

        print(f"\n--- {split.upper()} JOIN AUDIT ---")

        print(f"Unique meters: {len(meters):,}")
        print(f"Matched feeders: {len(matched):,}")
        print(f"Unmatched feeders: {len(unmatched):,}")
        print(f"Unmatched rows: {unmatched_rows:,}")
        print(f"Invalid load keys: {invalid_load_keys:,}")

        print(
            f"Master feeders absent from split: "
            f"{len(absent_master_meters):,}"
        )

        print(f"Rows before join: {before_join:,}")

        print(
            f"Expected rows after join: "
            f"{expected_after_join:,}"
        )

        print(f"Extra rows: {extra_rows:,}")
        print(f"Status: {status}")


# ---------------------------------
# 4. Cold-start feeder analysis
# ---------------------------------

train_meters = split_meter_sets["train"]
val_meters = split_meter_sets["val"]
test_meters = split_meter_sets["test"]

new_val_meters = val_meters - train_meters

new_test_vs_train = test_meters - train_meters

new_test_vs_history = (
    test_meters - (train_meters | val_meters)
)

all_observed = (
    train_meters | val_meters | test_meters
)

never_observed = master_meters - all_observed

cold_start = {
    "unique_train_feeders": len(train_meters),
    "unique_val_feeders": len(val_meters),
    "unique_test_feeders": len(test_meters),
    "unique_feeders_all_splits": len(all_observed),
    "new_validation_feeders": len(new_val_meters),
    "new_test_feeders_vs_train": len(new_test_vs_train),
    "new_test_feeders_vs_train_val": len(new_test_vs_history),
    "master_feeders_never_observed": len(never_observed)
}

print("\n--- COLD-START FEEDER ANALYSIS ---")

for metric, value in cold_start.items():
    print(f"{metric}: {value:,}")


# ---------------------------------
# 5. Save aggregate reports
# ---------------------------------

output = REPORTS_DIR / "feeder_master_validation.csv"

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


cold_output = REPORTS_DIR / "cold_start_summary.csv"

with cold_output.open(
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=cold_start.keys()
    )

    writer.writeheader()
    writer.writerow(cold_start)

print(f"\nReport saved: {output}")
print(f"Report saved: {cold_output}")
