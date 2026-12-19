import argparse
from pathlib import Path

import duckdb
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


# Nominal phase-to-neutral voltage hypothesis
NOMINAL_VOLTAGE = 11000 / np.sqrt(3)


# ==========================================
# VOLTAGE AND CURRENT ANALYSIS
# ==========================================

def analyse_dataset(con, path, split):

    print(f"\n{'=' * 60}")
    print(f"ANALYSING {split.upper()} DATASET")
    print(f"{'=' * 60}")

    query = f"""
    WITH base AS (
        SELECT
            METER_CODE,

            CAST(VR AS DOUBLE) AS vr,
            CAST(VY AS DOUBLE) AS vy,
            CAST(VB AS DOUBLE) AS vb,

            CAST(IR AS DOUBLE) AS ir,
            CAST(IY AS DOUBLE) AS iy,
            CAST(IB AS DOUBLE) AS ib

        FROM read_parquet(?)
    ),

    validity AS (
        SELECT *,

            COALESCE(
                isfinite(vr) AND
                isfinite(vy) AND
                isfinite(vb) AND
                vr >= 0 AND vy >= 0 AND vb >= 0,
                FALSE
            ) AS valid_voltage,

            COALESCE(
                isfinite(ir) AND
                isfinite(iy) AND
                isfinite(ib) AND
                ir >= 0 AND iy >= 0 AND ib >= 0,
                FALSE
            ) AS valid_current

        FROM base
    ),

    derived AS (
        SELECT *,

            CASE WHEN valid_voltage
                THEN (vr + vy + vb) / 3.0
            END AS avg_voltage,

            CASE WHEN valid_current
                THEN (ir + iy + ib) / 3.0
            END AS avg_current,

            CASE WHEN valid_voltage THEN
                CAST(vr = 0 AS INTEGER) +
                CAST(vy = 0 AS INTEGER) +
                CAST(vb = 0 AS INTEGER)
            END AS zero_voltage_phases,

            CASE WHEN valid_current THEN
                CAST(ir = 0 AS INTEGER) +
                CAST(iy = 0 AS INTEGER) +
                CAST(ib = 0 AS INTEGER)
            END AS zero_current_phases

        FROM validity
    ),

    scored AS (
        SELECT *,

            CASE
                WHEN valid_voltage
                AND zero_voltage_phases = 0

                THEN 100.0 * GREATEST(
                    ABS(vr - avg_voltage),
                    ABS(vy - avg_voltage),
                    ABS(vb - avg_voltage)
                ) / NULLIF(avg_voltage, 0)

            END AS voltage_imbalance,

            CASE
                WHEN valid_current
                AND zero_current_phases = 0

                THEN 100.0 * GREATEST(
                    ABS(ir - avg_current),
                    ABS(iy - avg_current),
                    ABS(ib - avg_current)
                ) / NULLIF(avg_current, 0)

            END AS current_imbalance

        FROM derived
    )

    SELECT

        METER_CODE,
        GROUPING(METER_CODE) AS overall_flag,

        COUNT(*) AS total_rows,

        COUNT(*) FILTER (
            WHERE valid_voltage
        ) AS valid_voltage_rows,

        COUNT(*) FILTER (
            WHERE valid_current
        ) AS valid_current_rows,

        COUNT(*) FILTER (
            WHERE valid_voltage AND valid_current
        ) AS valid_joint_rows,

        AVG(vr) FILTER (
            WHERE valid_voltage
        ) AS mean_vr,

        AVG(vy) FILTER (
            WHERE valid_voltage
        ) AS mean_vy,

        AVG(vb) FILTER (
            WHERE valid_voltage
        ) AS mean_vb,

        AVG(ir) FILTER (
            WHERE valid_current
        ) AS mean_ir,

        AVG(iy) FILTER (
            WHERE valid_current
        ) AS mean_iy,

        AVG(ib) FILTER (
            WHERE valid_current
        ) AS mean_ib,

        AVG(avg_voltage) AS mean_voltage,

        AVG(avg_current) AS mean_current,

        AVG(avg_voltage) FILTER (
            WHERE zero_voltage_phases = 0
        ) AS mean_all_positive_voltage,

        AVG(avg_current) FILTER (
            WHERE zero_current_phases = 0
        ) AS mean_all_positive_current,

        COUNT(*) FILTER (
            WHERE zero_voltage_phases = 3
        ) AS all_voltage_zero,

        COUNT(*) FILTER (
            WHERE zero_voltage_phases IN (1, 2)
        ) AS partial_voltage_zero,

        COUNT(*) FILTER (
            WHERE zero_current_phases = 3
        ) AS all_current_zero,

        COUNT(*) FILTER (
            WHERE zero_current_phases IN (1, 2)
        ) AS partial_current_zero,

        COUNT(*) FILTER (
            WHERE zero_voltage_phases = 3
            AND zero_current_phases = 3
        ) AS both_voltage_current_zero,

        COUNT(*) FILTER (
            WHERE zero_voltage_phases = 3
            AND zero_current_phases < 3
        ) AS zero_voltage_nonzero_current,

        COUNT(*) FILTER (
            WHERE zero_current_phases = 3
            AND zero_voltage_phases < 3
        ) AS nonzero_voltage_zero_current,

        COUNT(*) FILTER (
            WHERE zero_voltage_phases = 0
            AND avg_voltage < {NOMINAL_VOLTAGE * 0.90}
        ) AS low_voltage_rows,

        COUNT(*) FILTER (
            WHERE zero_voltage_phases = 0
            AND avg_voltage > {NOMINAL_VOLTAGE * 1.10}
        ) AS high_voltage_rows,

        COUNT(voltage_imbalance)
            AS voltage_imbalance_eligible,

        COUNT(current_imbalance)
            AS current_imbalance_eligible,

        AVG(voltage_imbalance)
            AS mean_voltage_imbalance,

        APPROX_QUANTILE(voltage_imbalance, 0.50)
            AS median_voltage_imbalance,

        APPROX_QUANTILE(voltage_imbalance, 0.95)
            AS p95_voltage_imbalance,

        MAX(voltage_imbalance)
            AS max_voltage_imbalance,

        AVG(current_imbalance)
            AS mean_current_imbalance,

        APPROX_QUANTILE(current_imbalance, 0.50)
            AS median_current_imbalance,

        APPROX_QUANTILE(current_imbalance, 0.95)
            AS p95_current_imbalance,

        MAX(current_imbalance)
            AS max_current_imbalance,

        COUNT(*) FILTER (
            WHERE voltage_imbalance > 5
        ) AS voltage_imbalance_above_5,

        COUNT(*) FILTER (
            WHERE current_imbalance > 10
        ) AS current_imbalance_above_10

    FROM scored

    GROUP BY GROUPING SETS (
        (METER_CODE),
        ()
    )
    """

    print("Calculating voltage and current statistics...")

    results = con.execute(query, [path]).df()

    results.insert(0, "dataset_split", split)

    # ======================================
    # CALCULATE PERCENTAGES
    # ======================================

    percentage_columns = {

        "all_voltage_zero": "valid_voltage_rows",
        "partial_voltage_zero": "valid_voltage_rows",

        "all_current_zero": "valid_current_rows",
        "partial_current_zero": "valid_current_rows",

        "both_voltage_current_zero": "valid_joint_rows",
        "zero_voltage_nonzero_current": "valid_joint_rows",
        "nonzero_voltage_zero_current": "valid_joint_rows",

        "low_voltage_rows": "voltage_imbalance_eligible",
        "high_voltage_rows": "voltage_imbalance_eligible",

        "voltage_imbalance_above_5":
            "voltage_imbalance_eligible",

        "current_imbalance_above_10":
            "current_imbalance_eligible",
    }

    for column, denominator in percentage_columns.items():

        results[f"{column}_pct"] = (
            100 * results[column] /
            results[denominator].replace(0, np.nan)
        )

    overall = results[
        results["overall_flag"] == 1
    ].copy()

    feeders = results[
        results["overall_flag"] == 0
    ].copy()

    overall = overall.drop(
        columns=["METER_CODE", "overall_flag"]
    )

    feeders = feeders.drop(
        columns=["overall_flag"]
    )

    print(f"Total feeders analysed: {len(feeders):,}")

    return overall, feeders


# ==========================================
# GENERATE FIGURES
# ==========================================

def generate_figures(summary, figures_dir):

    train = summary[
        summary["dataset_split"] == "train"
    ].iloc[0]

    val = summary[
        summary["dataset_split"] == "val"
    ].iloc[0]

    phases = ["R Phase", "Y Phase", "B Phase"]
    x = np.arange(3)
    width = 0.35

    # Figure 1: Voltage comparison

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.bar(
        x - width / 2,
        [train["mean_vr"],
         train["mean_vy"],
         train["mean_vb"]],
        width,
        label="Train"
    )

    ax.bar(
        x + width / 2,
        [val["mean_vr"],
         val["mean_vy"],
         val["mean_vb"]],
        width,
        label="Validation"
    )

    ax.axhline(
        NOMINAL_VOLTAGE,
        color="red",
        linestyle="--",
        label="Hypothesized nominal phase voltage"
    )

    ax.set_xticks(x, phases)
    ax.set_ylabel("Voltage (V)")
    ax.set_title("Phase-wise Mean Voltage Comparison")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(
        figures_dir / "01_phase_voltage_comparison.png",
        dpi=200
    )

    plt.close(fig)

    # Figure 2: Current comparison

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.bar(
        x - width / 2,
        [train["mean_ir"],
         train["mean_iy"],
         train["mean_ib"]],
        width,
        label="Train"
    )

    ax.bar(
        x + width / 2,
        [val["mean_ir"],
         val["mean_iy"],
         val["mean_ib"]],
        width,
        label="Validation"
    )

    ax.set_xticks(x, phases)
    ax.set_ylabel("Recorded Current (A)")
    ax.set_title("Phase-wise Mean Current Comparison")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(
        figures_dir / "02_phase_current_comparison.png",
        dpi=200
    )

    plt.close(fig)

    # Figure 3: Zero-reading patterns

    zero_columns = [
        "all_voltage_zero_pct",
        "partial_voltage_zero_pct",
        "all_current_zero_pct",
        "partial_current_zero_pct"
    ]

    zero_labels = [
        "All Voltage\nZero",
        "Partial Voltage\nZero",
        "All Current\nZero",
        "Partial Current\nZero"
    ]

    x = np.arange(len(zero_columns))

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.bar(
        x - width / 2,
        [train[c] for c in zero_columns],
        width,
        label="Train"
    )

    ax.bar(
        x + width / 2,
        [val[c] for c in zero_columns],
        width,
        label="Validation"
    )

    ax.set_xticks(x, zero_labels)
    ax.set_ylabel("Eligible readings (%)")
    ax.set_title("Voltage and Current Zero-Reading Patterns")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(
        figures_dir / "03_zero_reading_patterns.png",
        dpi=200
    )

    plt.close(fig)

    # Figure 4: Imbalance comparison

    imbalance_columns = [
        "mean_voltage_imbalance",
        "mean_current_imbalance"
    ]

    x = np.arange(2)

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.bar(
        x - width / 2,
        [train[c] for c in imbalance_columns],
        width,
        label="Train"
    )

    ax.bar(
        x + width / 2,
        [val[c] for c in imbalance_columns],
        width,
        label="Validation"
    )

    ax.set_xticks(
        x,
        ["Voltage Imbalance", "Current Imbalance"]
    )

    ax.set_ylabel("Mean magnitude imbalance (%)")
    ax.set_title("Three-Phase Imbalance Comparison")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(
        figures_dir / "04_phase_imbalance_comparison.png",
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
        default="2GB"
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=2
    )

    parser.add_argument(
        "--output-dir",
        default="outputs/electrical_analysis"
    )

    args = parser.parse_args()

    output_dir = Path(args.output_dir)

    statistics_dir = output_dir / "statistics"
    figures_dir = output_dir / "figures"

    statistics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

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

    print(
        f"Nominal phase voltage hypothesis: "
        f"{NOMINAL_VOLTAGE:.2f} V"
    )

    try:

        train_overall, train_feeders = analyse_dataset(
            con, args.train, "train"
        )

        val_overall, val_feeders = analyse_dataset(
            con, args.val, "val"
        )

        summary = pd.concat(
            [train_overall, val_overall],
            ignore_index=True
        )

        feeder_profiles = pd.concat(
            [train_feeders, val_feeders],
            ignore_index=True
        )

        summary.to_csv(
            statistics_dir / "voltage_current_summary.csv",
            index=False
        )

        feeder_profiles.to_csv(
            statistics_dir / "feeder_voltage_current.csv",
            index=False
        )

        print("\n--- OVERALL VOLTAGE AND CURRENT SUMMARY ---")

        print(
            summary.set_index("dataset_split")
            .T.round(6).to_string()
        )

        print("\n--- GENERATING FIGURES ---")

        generate_figures(summary, figures_dir)

        print("\n--- OUTPUT FILES ---")

        print(statistics_dir / "voltage_current_summary.csv")
        print(statistics_dir / "feeder_voltage_current.csv")

        for file in sorted(figures_dir.glob("*.png")):
            print(file)

        print("\nTask 3.2 completed successfully.")

    finally:

        con.close()


if __name__ == "__main__":
    main()
    