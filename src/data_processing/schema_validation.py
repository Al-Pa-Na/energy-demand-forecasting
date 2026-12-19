from pathlib import Path
import csv
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT = (
    ROOT / "data" / "raw" / "extracted"
    / "dataset" / "statement_1"
)

REPORTS_DIR = ROOT / "outputs" / "analysis_reports"
REPORTS_DIR.mkdir(exist_ok=True)

# Expected schemas from DATA_DICTIONARY.md

TRAIN_SCHEMA = {
    "METER_CODE": "string",
    "INTERVAL_END_TIME": "timestamp",
    "CSQ": "double",
    "IB": "double",
    "IR": "double",
    "IY": "double",
    "Int-kVAh-E": "double",
    "Int-kVAh-I": "double",
    "Int-kVArh-Q1": "double",
    "Int-kVArh-Q2": "double",
    "Int-kVArh-Q3": "double",
    "Int-kVArh-Q4": "double",
    "Int-kWh-E": "double",
    "Int-kWh-I": "double",
    "THD-IB": "double",
    "THD-IR": "double",
    "THD-IY": "double",
    "THD-VB": "double",
    "THD-VR": "double",
    "THD-VY": "double",
    "TermTemp": "double",
    "VB": "double",
    "VR": "double",
    "VY": "double"
}

TEST_SCHEMA = {
    "METER_CODE": "string",
    "INTERVAL_END_TIME": "timestamp"
}

MASTER_SCHEMA = {
    "circle": "string",
    "division": "string",
    "substation": "string",
    "feeder_mask_id": "string",
    "METER_CODE": "string",
    "multiplying_factor": "int64"
}

EXPECTED_SCHEMAS = {
    "train": TRAIN_SCHEMA,
    "val": TRAIN_SCHEMA,
    "test": TEST_SCHEMA,
    "reference": MASTER_SCHEMA
}


def check_type(actual_type, expected_type):

    if expected_type == "timestamp":
        return (
            pa.types.is_timestamp(actual_type)
            and actual_type.tz is None
        )

    if expected_type == "string":
        return (
            pa.types.is_string(actual_type)
            or pa.types.is_large_string(actual_type)
        )

    if expected_type == "double":
        return pa.types.is_float64(actual_type)

    if expected_type == "int64":
        return pa.types.is_int64(actual_type)

    return False


results = []
passed = 0
failed = 0

files = sorted(DATA_ROOT.rglob("*.parquet"))

if not files:
    raise FileNotFoundError("No Parquet files found.")

for file in files:

    relative_path = file.relative_to(DATA_ROOT)
    split = relative_path.parts[0]

    expected = EXPECTED_SCHEMAS[split]
    actual = pq.read_schema(file)

    actual_columns = set(actual.names)
    expected_columns = set(expected.keys())

    missing = expected_columns - actual_columns
    extra = actual_columns - expected_columns

    errors = []

    if missing:
        errors.append(f"Missing columns: {sorted(missing)}")

    if extra:
        errors.append(f"Extra columns: {sorted(extra)}")

    if len(actual.names) != len(actual_columns):
        errors.append("Duplicate column names")

    for column, expected_type in expected.items():

        if actual.names.count(column) != 1:
            continue

        actual_type = actual.field(column).type

        valid = check_type(actual_type, expected_type)

        if not valid:
            errors.append(
                f"{column}: expected {expected_type}, "
                f"found {actual_type}"
            )

        results.append({
            "file": relative_path.as_posix(),
            "split": split,
            "column": column,
            "expected_type": expected_type,
            "actual_type": str(actual_type),
            "status": "PASS" if valid else "FAIL"
        })

    if errors:
        failed += 1
        print(f"[FAIL] {relative_path}")

        for error in errors:
            print(f"   - {error}")

    else:
        passed += 1
        print(f"[PASS] {relative_path}")


output = REPORTS_DIR / "schema_validation.csv"

with output.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "file", "split", "column",
            "expected_type", "actual_type", "status"
        ]
    )

    writer.writeheader()
    writer.writerows(results)

print("\n--- SCHEMA VALIDATION SUMMARY ---")
print(f"Total files: {len(files)}")
print(f"Passed: {passed}")
print(f"Failed: {failed}")
print(f"Report saved: {output}")

if failed:
    raise SystemExit(1)