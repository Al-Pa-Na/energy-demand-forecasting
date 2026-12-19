import argparse
from pathlib import Path

import duckdb
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# ==========================================
# CONFIGURATION
# ==========================================

EPSILON = 1e-9

# Exploratory screening thresholds
LOW_PF_THRESHOLD = 0.90
SMALL_APPARENT_ENERGY = 0.01


DIRECTIONS = {
    "import": ("Int-kWh-I", "Int-kVAh-I"),
    "export": ("Int-kWh-E", "Int-kVAh-E")
}


# ==========================================
# POWER FACTOR ANALYSIS
# ==========================================

def analyse_direction(con, path, split, direction):

    active_col, apparent_col = DIRECTIONS[direction]

    print(f"\nAnalysing {split} - {direction} power factor...")

    cte = f"""
    WITH base AS (

        SELECT

            METER_CODE,

            CAST("{active_col}" AS DOUBLE)
                AS active_energy,

            CAST("{apparent_col}" AS DOUBLE)
                AS apparent_energy

        FROM read_parquet(?)

    ),

    validity AS (

        SELECT *,

            COALESCE(
                isfinite(active_energy)
                AND active_energy >= 0
                AND isfinite(apparent_energy)
                AND apparent_energy >= 0,
                FALSE
            ) AS valid_energy_pair

        FROM base

    ),

    derived AS (

        SELECT *,

            CASE

                WHEN valid_energy_pair
                AND apparent_energy > 0

                THEN active_energy / apparent_energy

            END AS power_factor

        FROM validity

    ),

    classified AS (

        SELECT *,

            COALESCE(

                power_factor >= 0
                AND power_factor <= 1.0 + {EPSILON}
                AND isfinite(power_factor),

                FALSE

            ) AS valid_pf

        FROM derived

    )
    """

    # ======================================
    # AGGREGATION EXPRESSIONS
    # ======================================

    statistics = f"""

        COUNT(*) AS total_rows,

        COUNT(*) FILTER (
            WHERE valid_energy_pair
        ) AS valid_energy_pairs,

        COUNT(*) FILTER (
            WHERE NOT valid_energy_pair
        ) AS invalid_energy_pairs,

        COUNT(*) FILTER (
            WHERE valid_energy_pair
            AND apparent_energy = 0
        ) AS apparent_energy_zero,

        COUNT(*) FILTER (
            WHERE valid_energy_pair
            AND active_energy = 0
            AND apparent_energy = 0
        ) AS both_energy_zero,

        COUNT(*) FILTER (
            WHERE valid_energy_pair
            AND active_energy > 0
            AND apparent_energy = 0
        ) AS positive_active_zero_apparent,

        COUNT(power_factor)
            AS calculable_pf_rows,

        COUNT(*) FILTER (
            WHERE valid_pf
        ) AS valid_pf_rows,

        COUNT(*) FILTER (
            WHERE power_factor > 1.0 + {EPSILON}
        ) AS pf_above_one,

        COUNT(*) FILTER (
            WHERE power_factor IS NOT NULL
            AND NOT isfinite(power_factor)
        ) AS non_finite_pf,

        COUNT(*) FILTER (
            WHERE valid_pf
            AND apparent_energy <= {SMALL_APPARENT_ENERGY}
        ) AS small_energy_pf_rows,

        MIN(power_factor) FILTER (
            WHERE valid_pf
        ) AS minimum_pf,

        MAX(power_factor) FILTER (
            WHERE valid_pf
        ) AS maximum_pf,

        AVG(power_factor) FILTER (
            WHERE valid_pf
        ) AS mean_pf,

        STDDEV_SAMP(power_factor) FILTER (
            WHERE valid_pf
        ) AS std_pf,

        AVG(power_factor) FILTER (
            WHERE valid_pf
            AND apparent_energy > {SMALL_APPARENT_ENERGY}
        ) AS mean_pf_excluding_small_energy,

        SUM(active_energy) FILTER (
            WHERE valid_pf
        ) AS valid_active_energy_sum,

        SUM(apparent_energy) FILTER (
            WHERE valid_pf
        ) AS valid_apparent_energy_sum,

        COUNT(*) FILTER (
            WHERE valid_pf
            AND power_factor < {LOW_PF_THRESHOLD}
        ) AS low_pf_rows,

        COUNT(*) FILTER (
            WHERE valid_pf
            AND power_factor = 0
        ) AS zero_pf_rows,

        COUNT(*) FILTER (
            WHERE valid_pf
            AND ABS(power_factor - 1.0) <= {EPSILON}
        ) AS unity_pf_rows,

        -- Power factor distribution

        COUNT(*) FILTER (
            WHERE valid_pf
            AND power_factor < 0.50
        ) AS pf_below_050,

        COUNT(*) FILTER (
            WHERE valid_pf
            AND power_factor >= 0.50
            AND power_factor < 0.80
        ) AS pf_050_080,

        COUNT(*) FILTER (
            WHERE valid_pf
            AND power_factor >= 0.80
            AND power_factor < 0.90
        ) AS pf_080_090,

        COUNT(*) FILTER (
            WHERE valid_pf
            AND power_factor >= 0.90
            AND power_factor < 0.95
        ) AS pf_090_095,

        COUNT(*) FILTER (
            WHERE valid_pf
            AND power_factor >= 0.95
            AND power_factor < 0.98
        ) AS pf_095_098,

        COUNT(*) FILTER (
            WHERE valid_pf
            AND power_factor >= 0.98
        ) AS pf_098_100
    """

    # ======================================
    # OVERALL STATISTICS
    # ======================================

    overall_query = cte + f"""

        SELECT

            {statistics},

            APPROX_QUANTILE(
                CASE WHEN valid_pf THEN power_factor END,
                0.05
            ) AS p05_pf,

            APPROX_QUANTILE(
                CASE WHEN valid_pf THEN power_factor END,
                0.50
            ) AS median_pf,

            APPROX_QUANTILE(
                CASE WHEN valid_pf THEN power_factor END,
                0.95
            ) AS p95_pf

        FROM classified
    """

    overall = con.execute(
        overall_query,
        [path]
    ).df()

    print("Overall statistics completed.")

    # ======================================
    # FEEDER-LEVEL STATISTICS
    # ======================================

    feeder_query = cte + f"""

        SELECT

            METER_CODE,

            {statistics}

        FROM classified

        GROUP BY METER_CODE
    """

    feeders = con.execute(
        feeder_query,
        [path]
    ).df()

    print(f"Feeders analysed: {len(feeders):,}")

    # ======================================
    # DERIVED STATISTICS
    # ======================================

    for df in [overall, feeders]:

        df.insert(0, "dataset_split", split)
        df.insert(1, "direction", direction)

        df["valid_pf_pct"] = (

            100 * df["valid_pf_rows"] /

            df["total_rows"].replace(0, np.nan)
        )

        df["undefined_pf_pct"] = (

            100 * df["apparent_energy_zero"] /

            df["valid_energy_pairs"].replace(0, np.nan)
        )

        df["pf_above_one_pct"] = (

            100 * df["pf_above_one"] /

            df["calculable_pf_rows"].replace(0, np.nan)
        )

        df["low_pf_pct"] = (

            100 * df["low_pf_rows"] /

            df["valid_pf_rows"].replace(0, np.nan)
        )

        df["unity_pf_pct"] = (

            100 * df["unity_pf_rows"] /

            df["valid_pf_rows"].replace(0, np.nan)
        )

        df["energy_weighted_pf"] = (

            df["valid_active_energy_sum"] /

            df["valid_apparent_energy_sum"].replace(
                0, np.nan
            )
        )

        # Power factor distribution percentages

        distribution_columns = [

            "pf_below_050",
            "pf_050_080",
            "pf_080_090",
            "pf_090_095",
            "pf_095_098",
            "pf_098_100"
        ]

        for col in distribution_columns:

            df[f"{col}_pct"] = (

                100 * df[col] /

                df["valid_pf_rows"].replace(0, np.nan)
            )

    return overall, feeders


# ==========================================
# FIGURE GENERATION
# ==========================================

def generate_figures(summary, feeders, figures_dir):

    distribution_columns = [

        "pf_below_050_pct",
        "pf_050_080_pct",
        "pf_080_090_pct",
        "pf_090_095_pct",
        "pf_095_098_pct",
        "pf_098_100_pct"
    ]

    distribution_labels = [

        "0–0.50",
        "0.50–0.80",
        "0.80–0.90",
        "0.90–0.95",
        "0.95–0.98",
        "0.98–1.00"
    ]

    width = 0.35

    # Figures 11 and 12:
    # Import and export PF distribution

    for direction, figure_number in [

        ("import", "11"),
        ("export", "12")

    ]:

        train = summary[

            (summary["dataset_split"] == "train")
            & (summary["direction"] == direction)

        ].iloc[0]

        val = summary[

            (summary["dataset_split"] == "val")
            & (summary["direction"] == direction)

        ].iloc[0]

        x = np.arange(len(distribution_labels))

        fig, ax = plt.subplots(figsize=(12, 6))

        ax.bar(
            x - width / 2,
            [train[c] for c in distribution_columns],
            width,
            label="Train"
        )

        ax.bar(
            x + width / 2,
            [val[c] for c in distribution_columns],
            width,
            label="Validation"
        )

        ax.set_xticks(x, distribution_labels)

        ax.set_xlabel("Power factor range")

        ax.set_ylabel("Valid PF readings (%)")

        ax.set_title(
            f"{direction.capitalize()} Power Factor Distribution"
        )

        ax.legend()
        ax.grid(axis="y", alpha=0.25)

        fig.tight_layout()

        fig.savefig(

            figures_dir /
            f"{figure_number}_{direction}_pf_distribution.png",

            dpi=200
        )

        plt.close(fig)

    # Figure 13: Mean vs energy-weighted PF

    labels = [
        "Train Import",
        "Val Import",
        "Train Export",
        "Val Export"
    ]

    keys = [
        ("train", "import"),
        ("val", "import"),
        ("train", "export"),
        ("val", "export")
    ]

    means = []
    weighted = []

    for split, direction in keys:

        row = summary[

            (summary["dataset_split"] == split)
            & (summary["direction"] == direction)

        ].iloc[0]

        means.append(row["mean_pf"])

        weighted.append(
            row["energy_weighted_pf"]
        )

    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.bar(
        x - width / 2,
        means,
        width,
        label="Mean PF"
    )

    ax.bar(
        x + width / 2,
        weighted,
        width,
        label="Energy-weighted PF"
    )

    ax.set_xticks(x, labels)

    ax.set_ylabel("Power factor")

    ax.set_ylim(0, 1.05)

    ax.set_title(
        "Mean vs Energy-Weighted Power Factor"
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        figures_dir / "13_weighted_pf_comparison.png",
        dpi=200
    )

    plt.close(fig)

    # Figure 14: Feeder-level import power factor

    train_feeders = feeders[

        (feeders["dataset_split"] == "train")
        & (feeders["direction"] == "import")
        & (feeders["valid_pf_rows"] >= 100)

    ]

    val_feeders = feeders[

        (feeders["dataset_split"] == "val")
        & (feeders["direction"] == "import")
        & (feeders["valid_pf_rows"] >= 100)

    ]

    fig, ax = plt.subplots(figsize=(10, 6))

    bins = np.linspace(0, 1.000001, 31)

    ax.hist(

        train_feeders["energy_weighted_pf"].dropna(),

        bins=bins,
        alpha=0.55,
        label="Train"
    )

    ax.hist(

        val_feeders["energy_weighted_pf"].dropna(),

        bins=bins,
        alpha=0.55,
        label="Validation"
    )

    ax.set_xlabel("Feeder energy-weighted import PF")

    ax.set_ylabel("Number of feeders")

    ax.set_title(
        "Feeder-Level Import Power Factor Distribution"
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        figures_dir / "14_feeder_pf_distribution.png",
        dpi=200
    )

    plt.close(fig)

    print("\nAll four figures generated successfully.")


# ==========================================
# MAIN EXECUTION
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--train", required=True)
    parser.add_argument("--val", required=True)

    parser.add_argument(
        "--memory-limit",
        default="1GB"
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=1
    )

    parser.add_argument(
        "--output-dir",
        default="outputs/electrical_analysis"
    )

    args = parser.parse_args()

    output_dir = Path(args.output_dir)

    statistics_dir = output_dir / "statistics"
    figures_dir = output_dir / "figures"
    temp_dir = output_dir / "duckdb_temp"

    for directory in [

        statistics_dir,
        figures_dir,
        temp_dir

    ]:

        directory.mkdir(
            parents=True,
            exist_ok=True
        )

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

    temp_path = str(
        temp_dir.resolve()
    ).replace("\\", "/").replace("'", "''")

    con.execute(
        f"SET temp_directory = '{temp_path}'"
    )

    print("\n--- CONFIGURATION ---")

    print(f"Memory limit: {args.memory_limit}")
    print(f"Threads: {args.threads}")

    print(f"Low PF threshold: {LOW_PF_THRESHOLD}")

    print(
        f"Small apparent energy threshold: "
        f"{SMALL_APPARENT_ENERGY}"
    )

    summary_results = []
    feeder_results = []

    required = [

        "METER_CODE",
        "Int-kWh-I",
        "Int-kVAh-I",
        "Int-kWh-E",
        "Int-kVAh-E"
    ]

    try:

        for split, path in [

            ("train", args.train),
            ("val", args.val)

        ]:

            print(f"\n{'=' * 60}")

            print(f"ANALYSING {split.upper()} DATASET")

            print(f"{'=' * 60}")

            schema = con.execute(

                "DESCRIBE SELECT * FROM read_parquet(?)",

                [path]

            ).df()

            available = {
                c.lower()
                for c in schema["column_name"]
            }

            missing = [

                c for c in required

                if c.lower() not in available
            ]

            if missing:

                raise ValueError(
                    f"Missing columns: {missing}"
                )

            for direction in ["import", "export"]:

                overall, feeders = analyse_direction(

                    con,
                    path,
                    split,
                    direction
                )

                summary_results.append(overall)

                feeder_results.append(feeders)

        summary = pd.concat(

            summary_results,
            ignore_index=True
        )

        feeder_summary = pd.concat(

            feeder_results,
            ignore_index=True
        )

        # Save data before plotting

        summary.to_csv(

            statistics_dir / "power_factor_summary.csv",

            index=False
        )

        feeder_summary.to_csv(

            statistics_dir / "feeder_power_factor.csv",

            index=False
        )

        print("\n--- IMPORT POWER FACTOR SUMMARY ---")

        print(

            summary[
                summary["direction"] == "import"
            ]

            .drop(columns=["direction"])

            .set_index("dataset_split")

            .T.round(6).to_string()
        )

        print("\n--- EXPORT POWER FACTOR SUMMARY ---")

        print(

            summary[
                summary["direction"] == "export"
            ]

            .drop(columns=["direction"])

            .set_index("dataset_split")

            .T.round(6).to_string()
        )

        print("\n--- GENERATING FIGURES ---")

        generate_figures(

            summary,
            feeder_summary,
            figures_dir
        )

        print("\n--- OUTPUT FILES ---")

        print(
            statistics_dir / "power_factor_summary.csv"
        )

        print(
            statistics_dir / "feeder_power_factor.csv"
        )

        print(
            figures_dir / "11_import_pf_distribution.png"
        )

        print(
            figures_dir / "12_export_pf_distribution.png"
        )

        print(
            figures_dir / "13_weighted_pf_comparison.png"
        )

        print(
            figures_dir / "14_feeder_pf_distribution.png"
        )

        print("\nTask 3.5 completed successfully.")

    finally:

        con.close()


if __name__ == "__main__":
    main()