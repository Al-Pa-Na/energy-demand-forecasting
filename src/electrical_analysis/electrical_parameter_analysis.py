import argparse
from pathlib import Path

import duckdb
import pandas as pd


# ==========================================
# ELECTRICAL PARAMETER CONFIGURATION
# ==========================================

PARAMETERS = {
    "Int-kWh-I": ("Active Energy", "kWh"),
    "Int-kWh-E": ("Active Energy", "kWh"),

    "Int-kVAh-I": ("Apparent Energy", "kVAh"),
    "Int-kVAh-E": ("Apparent Energy", "kVAh"),

    "Int-kVArh-Q1": ("Reactive Energy", "kVArh"),
    "Int-kVArh-Q2": ("Reactive Energy", "kVArh"),
    "Int-kVArh-Q3": ("Reactive Energy", "kVArh"),
    "Int-kVArh-Q4": ("Reactive Energy", "kVArh"),

    "VR": ("Voltage", "V"),
    "VY": ("Voltage", "V"),
    "VB": ("Voltage", "V"),

    "IR": ("Current", "A"),
    "IY": ("Current", "A"),
    "IB": ("Current", "A"),

    "THD-VR": ("Voltage THD", "%"),
    "THD-VY": ("Voltage THD", "%"),
    "THD-VB": ("Voltage THD", "%"),

    "THD-IR": ("Current THD", "%"),
    "THD-IY": ("Current THD", "%"),
    "THD-IB": ("Current THD", "%"),

    "TermTemp": ("Meter Temperature", "°C"),
    "CSQ": ("Communication Quality", "Index"),
}

PERCENTILES = [
    0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99
]

PERCENTILE_NAMES = [
    "p01", "p05", "p25", "p50",
    "p75", "p95", "p99"
]


# ==========================================
# DATASET ANALYSIS
# ==========================================

def analyse_dataset(con, dataset_path, split, batch_size):

    print(f"\n{'=' * 60}")
    print(f"ANALYSING {split.upper()} DATASET")
    print(f"{'=' * 60}")

    schema = con.execute(
        "DESCRIBE SELECT * FROM read_parquet(?)",
        [dataset_path]
    ).df()

    available_columns = set(schema["column_name"])

    missing_columns = [
        col for col in PARAMETERS
        if col not in available_columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    total_rows = con.execute(
        "SELECT COUNT(*) FROM read_parquet(?)",
        [dataset_path]
    ).fetchone()[0]

    print(f"Total rows: {total_rows:,}")
    print("All 22 measurement columns are available.")

    results = []
    columns = list(PARAMETERS)

    for start in range(0, len(columns), batch_size):

        batch = columns[start:start + batch_size]

        print(f"\nProcessing: {', '.join(batch)}")

        select_columns = []
        expressions = []

        for i, column in enumerate(batch):

            alias = f"v{i}"

            select_columns.append(
                f'CAST("{column}" AS DOUBLE) AS {alias}'
            )

            valid = (
                f"CASE WHEN isfinite({alias}) "
                f"THEN {alias} ELSE NULL END"
            )

            expressions.extend([
                f"COUNT({valid}) AS valid_{i}",

                f"COUNT(*) FILTER "
                f"(WHERE {alias} IS NULL) AS null_{i}",

                f"COUNT(*) FILTER "
                f"(WHERE {alias} IS NOT NULL "
                f"AND NOT isfinite({alias})) AS nonfinite_{i}",

                f"COUNT(*) FILTER "
                f"(WHERE isfinite({alias}) "
                f"AND {alias} = 0) AS zero_{i}",

                f"COUNT(*) FILTER "
                f"(WHERE isfinite({alias}) "
                f"AND {alias} < 0) AS negative_{i}",

                f"AVG({valid}) AS mean_{i}",
                f"STDDEV_SAMP({valid}) AS std_{i}",
                f"MIN({valid}) AS min_{i}",
                f"MAX({valid}) AS max_{i}",

                f"APPROX_QUANTILE("
                f"{valid}, {PERCENTILES}) AS quantiles_{i}"
            ])

        query = f"""
            WITH selected AS (
                SELECT {", ".join(select_columns)}
                FROM read_parquet(?)
            )
            SELECT {", ".join(expressions)}
            FROM selected
        """

        cursor = con.execute(query, [dataset_path])

        names = [item[0] for item in cursor.description]
        values = cursor.fetchone()

        stats = dict(zip(names, values))

        for i, column in enumerate(batch):

            category, unit = PARAMETERS[column]

            valid_count = stats[f"valid_{i}"]
            zero_count = stats[f"zero_{i}"]
            negative_count = stats[f"negative_{i}"]

            result = {
                "dataset_split": split,
                "parameter": column,
                "category": category,
                "unit": unit,
                "total_rows": total_rows,
                "valid_readings": valid_count,
                "null_count": stats[f"null_{i}"],
                "non_finite_count": stats[f"nonfinite_{i}"],
                "zero_count": zero_count,
                "negative_count": negative_count,

                "zero_pct": (
                    100 * zero_count / valid_count
                    if valid_count else None
                ),

                "negative_pct": (
                    100 * negative_count / valid_count
                    if valid_count else None
                ),

                "mean": stats[f"mean_{i}"],
                "std_dev": stats[f"std_{i}"],
                "minimum": stats[f"min_{i}"],
                "maximum": stats[f"max_{i}"],
            }

            quantiles = stats[f"quantiles_{i}"]

            if quantiles is None:
                quantiles = [None] * len(PERCENTILES)

            for name, value in zip(
                PERCENTILE_NAMES, quantiles
            ):
                result[name] = value

            result["median"] = result["p50"]

            results.append(result)

            print(f"  Completed: {column}")

    return pd.DataFrame(results)


# ==========================================
# MAIN EXECUTION
# ==========================================

def main():

    parser = argparse.ArgumentParser(
        description="Member 3 - Electrical Parameter Analysis"
    )

    parser.add_argument("--train", required=True)
    parser.add_argument("--val", required=True)

    parser.add_argument(
        "--memory-limit",
        default="2GB"
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=2
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=4
    )

    parser.add_argument(
        "--output-dir",
        default="outputs/electrical_analysis/statistics"
    )

    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()

    con.execute(
        f"SET memory_limit = '{args.memory_limit}'"
    )

    con.execute(
        f"SET threads = {args.threads}"
    )

    con.execute(
        "SET preserve_insertion_order = false"
    )

    print("\n--- CONFIGURATION ---")
    print(f"Memory limit: {args.memory_limit}")
    print(f"Threads: {args.threads}")
    print(f"Column batch size: {args.batch_size}")

    try:

        train_stats = analyse_dataset(
            con,
            args.train,
            "train",
            args.batch_size
        )

        val_stats = analyse_dataset(
            con,
            args.val,
            "val",
            args.batch_size
        )

        combined = pd.concat(
            [train_stats, val_stats],
            ignore_index=True
        )

        # Save individual reports

        train_stats.to_csv(
            output_dir / "electrical_train_statistics.csv",
            index=False
        )

        val_stats.to_csv(
            output_dir / "electrical_val_statistics.csv",
            index=False
        )

        combined.to_csv(
            output_dir / "electrical_parameter_statistics.csv",
            index=False
        )

        # Train versus validation comparison

        comparison = train_stats.merge(
            val_stats,
            on=["parameter", "category", "unit"],
            suffixes=("_train", "_val")
        )

        comparison["mean_change"] = (
            comparison["mean_val"]
            - comparison["mean_train"]
        )

        comparison["median_change"] = (
            comparison["median_val"]
            - comparison["median_train"]
        )

        comparison["zero_pct_change"] = (
            comparison["zero_pct_val"]
            - comparison["zero_pct_train"]
        )

        comparison.to_csv(
            output_dir / "electrical_train_val_comparison.csv",
            index=False
        )

        # Display results

        display_columns = [
            "parameter",
            "minimum",
            "maximum",
            "mean",
            "median",
            "std_dev",
            "zero_pct",
            "negative_pct"
        ]

        print("\n--- TRAIN ELECTRICAL STATISTICS ---")

        print(
            train_stats[display_columns]
            .round(6)
            .to_string(index=False)
        )

        print("\n--- VALIDATION ELECTRICAL STATISTICS ---")

        print(
            val_stats[display_columns]
            .round(6)
            .to_string(index=False)
        )

        print("\n--- DATA QUALITY SUMMARY ---")

        print(
            combined.groupby("dataset_split")[
                ["null_count", "non_finite_count"]
            ].sum().to_string()
        )

        print("\n--- OUTPUT FILES ---")

        for file in sorted(output_dir.glob("*.csv")):
            print(file)

        print("\nTask 3.1 completed successfully.")

    finally:
        con.close()


if __name__ == "__main__":
    main()