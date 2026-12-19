from pathlib import Path
import csv
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "raw" / "extracted"
REPORTS_DIR = ROOT / "outputs" / "analysis_reports"

REPORTS_DIR.mkdir(exist_ok=True)

files = sorted(DATA_DIR.rglob("*.parquet"))

if not files:
    raise FileNotFoundError("No Parquet files found.")

inventory = []

for file in files:
    parquet = pq.ParquetFile(file)
    metadata = parquet.metadata

    record = {
        "file": file.relative_to(DATA_DIR).as_posix(),
        "rows": metadata.num_rows,
        "columns": len(parquet.schema_arrow),
        "row_groups": metadata.num_row_groups,
        "size_mb": round(file.stat().st_size / (1024 ** 2), 2)
    }

    inventory.append(record)

    print(
        f"{record['file']} | "
        f"Rows: {record['rows']:,} | "
        f"Columns: {record['columns']} | "
        f"Size: {record['size_mb']} MB"
    )

output = REPORTS_DIR / "dataset_inventory.csv"

with output.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=inventory[0].keys())
    writer.writeheader()
    writer.writerows(inventory)

print("\n--- DATASET SUMMARY ---")
print(f"Total files: {len(files)}")
print(f"Total rows: {sum(x['rows'] for x in inventory):,}")
print(f"Report saved: {output}")