import csv

from src.data_processing.data_loader import DataLoader, DATA_ROOT, ROOT


REPORTS_DIR = ROOT / "outputs" / "analysis_reports"
REPORTS_DIR.mkdir(exist_ok=True)

results = []

SPLITS = ["train", "val", "test", "reference"]


def quote(column):
    return '"' + column.replace('"', '""') + '"'


with DataLoader() as loader:

    for split in SPLITS:

        if split == "reference":
            files = [
                DATA_ROOT / "reference" / "feeder_master.parquet"
            ]
        else:
            folder = DATA_ROOT / split / "feeder_load_survey"
            files = sorted(folder.glob("*.parquet"))

        if not files:
            raise FileNotFoundError(split)

        print(f"\n--- {split.upper()} ---")

        for file in files:

            path = str(file)

            relation = loader.conn.read_parquet(path)

            columns = relation.columns
            types = relation.types

            expressions = ["COUNT(*)"]
            metrics = []

            for column, dtype in zip(columns, types):

                col = quote(column)
                dtype = str(dtype)

                checks = {
                    "null_count":
                        f"COUNT(*) FILTER (WHERE {col} IS NULL)"
                }

                if dtype == "VARCHAR":

                    checks["blank_count"] = (
                        f"COUNT(*) FILTER "
                        f"(WHERE TRIM({col}) = '')"
                    )

                elif dtype in ("DOUBLE", "FLOAT"):

                    checks.update({
                        "nan_count":
                            f"COUNT(*) FILTER (WHERE isnan({col}))",

                        "inf_count":
                            f"COUNT(*) FILTER (WHERE isinf({col}))",

                        "negative_count":
                            f"COUNT(*) FILTER "
                            f"(WHERE isfinite({col}) AND {col} < 0)",

                        "zero_count":
                            f"COUNT(*) FILTER (WHERE {col} = 0)",

                        "minimum":
                            f"MIN({col}) FILTER "
                            f"(WHERE isfinite({col}))",

                        "maximum":
                            f"MAX({col}) FILTER "
                            f"(WHERE isfinite({col}))"
                    })

                elif dtype == "BIGINT":

                    checks.update({
                        "negative_count":
                            f"COUNT(*) FILTER (WHERE {col} < 0)",

                        "zero_count":
                            f"COUNT(*) FILTER (WHERE {col} = 0)",

                        "minimum": f"MIN({col})",

                        "maximum": f"MAX({col})"
                    })

                for metric, expression in checks.items():

                    expressions.append(expression)

                    metrics.append((column, dtype, metric))

            # Calculate all column statistics in a single scan
            query = (
                "SELECT "
                + ", ".join(expressions)
                + " FROM read_parquet(?)"
            )

            row = loader.conn.execute(
                query,
                [path]
            ).fetchall()[0]

            total_rows = row[0]

            file_results = {}

            for (column, dtype, metric), value in zip(
                metrics,
                row[1:]
            ):

                if column not in file_results:

                    file_results[column] = {
                        "split": split,
                        "file": file.name,
                        "column": column,
                        "data_type": dtype,
                        "total_rows": total_rows,
                        "null_count": 0,
                        "blank_count": 0,
                        "nan_count": 0,
                        "inf_count": 0,
                        "negative_count": "",
                        "zero_count": "",
                        "minimum": "",
                        "maximum": ""
                    }

                file_results[column][metric] = value

            file_issues = 0

            for record in file_results.values():

                invalid_count = (
                    record["null_count"]
                    + record["blank_count"]
                    + record["nan_count"]
                    + record["inf_count"]
                )

                record["invalid_count"] = invalid_count

                record["invalid_percentage"] = round(
                    invalid_count / total_rows * 100,
                    6
                ) if total_rows else 0

                file_issues += invalid_count

                results.append(record)

            status = (
                "PASS"
                if file_issues == 0
                else "REVIEW"
            )

            print(f"\n[{status}] {file.name}")
            print(f"  Rows: {total_rows:,}")
            print(f"  Columns: {len(columns)}")
            print(f"  Invalid cells: {file_issues:,}")


output = REPORTS_DIR / "data_quality_validation.csv"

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


print("\n--- DATA QUALITY SUMMARY ---")

for metric in [
    "null_count",
    "blank_count",
    "nan_count",
    "inf_count",
    "invalid_count"
]:

    total = sum(record[metric] for record in results)

    print(f"{metric}: {total:,}")

negative_total = sum(
    record["negative_count"]
    for record in results
    if record["negative_count"] != ""
)

zero_total = sum(
    record["zero_count"]
    for record in results
    if record["zero_count"] != ""
)

print(f"Negative numerical cells: {negative_total:,}")
print(f"Zero numerical cells: {zero_total:,}")
print(f"Report saved: {output}")