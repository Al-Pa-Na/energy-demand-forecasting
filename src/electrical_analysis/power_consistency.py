import argparse
from pathlib import Path

import duckdb
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


# ==========================================
# CONFIGURATION
# ==========================================

INTERVAL_HOURS = 0.25

# Exploratory tolerance for energy comparison
ENERGY_TOLERANCE = 0.01


# ==========================================
# ENERGY AND POWER VALIDATION
# ==========================================

def analyse_dataset(con, path, split):

    print(f"\n{'=' * 60}")
    print(f"ANALYSING {split.upper()} DATASET")
    print(f"{'=' * 60}")

    schema = con.execute(
        "DESCRIBE SELECT * FROM read_parquet(?)",
        [path]
    ).df()

    available = {
        col.lower()
        for col in schema["column_name"]
    }

    required = [
        "METER_CODE",
        "Int-kWh-I",
        "Int-kWh-E",
        "Int-kVAh-I",
        "Int-kVAh-E",
        "VR", "VY", "VB",
        "IR", "IY", "IB"
    ]

    missing = [
        col for col in required
        if col.lower() not in available
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    print("All required columns are available.")

    query = f"""
    WITH base AS (

        SELECT

            METER_CODE,

            CAST("Int-kWh-I" AS DOUBLE)
                AS kwh_import,

            CAST("Int-kWh-E" AS DOUBLE)
                AS kwh_export,

            CAST("Int-kVAh-I" AS DOUBLE)
                AS kvah_import,

            CAST("Int-kVAh-E" AS DOUBLE)
                AS kvah_export,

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
                isfinite(kwh_import)
                AND kwh_import >= 0,
                FALSE
            ) AS valid_kwh_import,

            COALESCE(
                isfinite(kwh_export)
                AND kwh_export >= 0,
                FALSE
            ) AS valid_kwh_export,

            COALESCE(
                isfinite(kvah_import)
                AND kvah_import >= 0,
                FALSE
            ) AS valid_kvah_import,

            COALESCE(
                isfinite(kvah_export)
                AND kvah_export >= 0,
                FALSE
            ) AS valid_kvah_export,

            COALESCE(
                isfinite(vr) AND vr >= 0
                AND isfinite(vy) AND vy >= 0
                AND isfinite(vb) AND vb >= 0,
                FALSE
            ) AS valid_voltage,

            COALESCE(
                isfinite(ir) AND ir >= 0
                AND isfinite(iy) AND iy >= 0
                AND isfinite(ib) AND ib >= 0,
                FALSE
            ) AS valid_current

        FROM base

    ),

    derived AS (

        SELECT *,

            CASE WHEN valid_kwh_import

                THEN kwh_import / {INTERVAL_HOURS}

            END AS active_power_import,

            CASE WHEN valid_kwh_export

                THEN kwh_export / {INTERVAL_HOURS}

            END AS active_power_export,

            CASE WHEN valid_kvah_import

                THEN kvah_import / {INTERVAL_HOURS}

            END AS apparent_power_import,

            CASE WHEN valid_kvah_export

                THEN kvah_export / {INTERVAL_HOURS}

            END AS apparent_power_export,

            CASE

                WHEN valid_kwh_import
                AND valid_kwh_export

                THEN (kwh_import - kwh_export)
                     / {INTERVAL_HOURS}

            END AS net_active_power,

            CASE WHEN valid_voltage

                THEN vr = 0 AND vy = 0 AND vb = 0

            END AS all_voltage_zero,

            CASE WHEN valid_current

                THEN ir = 0 AND iy = 0 AND ib = 0

            END AS all_current_zero,

            CASE WHEN valid_current

                THEN ir > 0 OR iy > 0 OR ib > 0

            END AS any_current_positive

        FROM validity

    )

    SELECT

        METER_CODE,

        GROUPING(METER_CODE) AS overall_flag,

        COUNT(*) AS total_rows,

        -- Validity counts

        COUNT(*) FILTER (
            WHERE valid_kwh_import
        ) AS valid_import_energy_rows,

        COUNT(*) FILTER (
            WHERE valid_kwh_export
        ) AS valid_export_energy_rows,

        COUNT(*) FILTER (
            WHERE valid_kwh_import
            AND valid_kvah_import
        ) AS eligible_import_comparison,

        COUNT(*) FILTER (
            WHERE valid_kwh_export
            AND valid_kvah_export
        ) AS eligible_export_comparison,

        COUNT(*) FILTER (
            WHERE valid_kwh_import
            AND valid_kwh_export
        ) AS eligible_direction_comparison,

        COUNT(*) FILTER (
            WHERE valid_kwh_import
            AND valid_current
        ) AS eligible_energy_current_comparison,

        COUNT(*) FILTER (
            WHERE valid_kwh_import
            AND valid_voltage
        ) AS eligible_energy_voltage_comparison,

        -- Imported active power

        MIN(active_power_import)
            AS min_active_power_import,

        AVG(active_power_import)
            AS mean_active_power_import,

        MAX(active_power_import)
            AS max_active_power_import,

        STDDEV_SAMP(active_power_import)
            AS std_active_power_import,

        -- Exported active power

        AVG(active_power_export)
            AS mean_active_power_export,

        MAX(active_power_export)
            AS max_active_power_export,

        -- Imported apparent power

        AVG(apparent_power_import)
            AS mean_apparent_power_import,

        MAX(apparent_power_import)
            AS max_apparent_power_import,

        -- Exported apparent power

        AVG(apparent_power_export)
            AS mean_apparent_power_export,

        MAX(apparent_power_export)
            AS max_apparent_power_export,

        -- Net active power

        AVG(net_active_power)
            AS mean_net_active_power,

        MIN(net_active_power)
            AS min_net_active_power,

        MAX(net_active_power)
            AS max_net_active_power,

        -- Active vs apparent energy

        COUNT(*) FILTER (
            WHERE valid_kwh_import
            AND valid_kvah_import
            AND kwh_import > kvah_import + 1e-9
        ) AS import_active_above_apparent,

        COUNT(*) FILTER (
            WHERE valid_kwh_import
            AND valid_kvah_import
            AND kwh_import >
                kvah_import + {ENERGY_TOLERANCE} + 1e-9
        ) AS material_import_exceedance,

        COUNT(*) FILTER (
            WHERE valid_kwh_export
            AND valid_kvah_export
            AND kwh_export > kvah_export + 1e-9
        ) AS export_active_above_apparent,

        COUNT(*) FILTER (
            WHERE valid_kwh_export
            AND valid_kvah_export
            AND kwh_export >
                kvah_export + {ENERGY_TOLERANCE} + 1e-9
        ) AS material_export_exceedance,

        -- Energy direction

        COUNT(*) FILTER (
            WHERE valid_kwh_import
            AND valid_kwh_export
            AND kwh_import > 0
            AND kwh_export > 0
        ) AS simultaneous_import_export,

        COUNT(*) FILTER (
            WHERE valid_kwh_import
            AND valid_kwh_export
            AND kwh_export > kwh_import
        ) AS net_export_rows,

        -- Energy vs current consistency

        COUNT(*) FILTER (
            WHERE valid_kwh_import
            AND valid_current
            AND kwh_import > 0
            AND all_current_zero
        ) AS positive_energy_zero_current,

        COUNT(*) FILTER (
            WHERE valid_kwh_import
            AND valid_current
            AND kwh_import = 0
            AND any_current_positive
        ) AS zero_energy_positive_current,

        -- Energy vs voltage consistency

        COUNT(*) FILTER (
            WHERE valid_kwh_import
            AND valid_voltage
            AND kwh_import > 0
            AND all_voltage_zero
        ) AS positive_energy_zero_voltage,

        -- Suspected outage indicators

        COUNT(*) FILTER (
            WHERE valid_kwh_import
            AND valid_kwh_export
            AND valid_voltage
            AND valid_current
        ) AS eligible_all_zero_comparison,

        COUNT(*) FILTER (
            WHERE valid_kwh_import
            AND valid_kwh_export
            AND valid_voltage
            AND valid_current
            AND kwh_import = 0
            AND kwh_export = 0
            AND all_voltage_zero
            AND all_current_zero
        ) AS all_energy_voltage_current_zero

    FROM derived

    GROUP BY GROUPING SETS (

        (METER_CODE),
        ()

    )
    """

    print("Calculating energy and power statistics...")

    results = con.execute(
        query,
        [path]
    ).df()

    results.insert(0, "dataset_split", split)

    # ======================================
    # CALCULATE PERCENTAGES
    # ======================================

    denominators = {

        "import_active_above_apparent":
            "eligible_import_comparison",

        "material_import_exceedance":
            "eligible_import_comparison",

        "export_active_above_apparent":
            "eligible_export_comparison",

        "material_export_exceedance":
            "eligible_export_comparison",

        "simultaneous_import_export":
            "eligible_direction_comparison",

        "net_export_rows":
            "eligible_direction_comparison",

        "positive_energy_zero_current":
            "eligible_energy_current_comparison",

        "zero_energy_positive_current":
            "eligible_energy_current_comparison",

        "positive_energy_zero_voltage":
            "eligible_energy_voltage_comparison",

        "all_energy_voltage_current_zero":
            "eligible_all_zero_comparison"
    }

    for column, denominator in denominators.items():

        results[f"{column}_pct"] = (

            100 * results[column] /

            results[denominator].replace(
                0, np.nan
            )
        )

    # Separate overall and feeder-level statistics

    overall = results[
        results["overall_flag"] == 1
    ].copy()

    feeders = results[
        results["overall_flag"] == 0
    ].copy()

    overall = overall.drop(
        columns=[
            "METER_CODE",
            "overall_flag"
        ]
    )

    feeders = feeders.drop(
        columns=["overall_flag"]
    )

    print(f"Total feeders analysed: {len(feeders):,}")

    return overall, feeders


# ==========================================
# FIGURE GENERATION
# ==========================================

def generate_figures(summary, figures_dir):

    train = summary[
        summary["dataset_split"] == "train"
    ].iloc[0]

    val = summary[
        summary["dataset_split"] == "val"
    ].iloc[0]

    width = 0.35

    # Figure 8: Recorded power comparison

    power_columns = [

        "mean_active_power_import",
        "mean_apparent_power_import",

        "max_active_power_import",
        "max_apparent_power_import"
    ]

    labels = [

        "Mean Active\n(kW)",

        "Mean Apparent\n(kVA)",

        "Peak Active\n(kW)",

        "Peak Apparent\n(kVA)"
    ]

    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.bar(
        x - width / 2,
        [train[c] for c in power_columns],
        width,
        label="Train"
    )

    ax.bar(
        x + width / 2,
        [val[c] for c in power_columns],
        width,
        label="Validation"
    )

    ax.set_title(
        "Recorded-Scale Active and Apparent Power"
    )

    ax.set_xticks(x, labels)

    ax.set_ylabel("Power magnitude")

    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        figures_dir / "08_recorded_power_comparison.png",
        dpi=200
    )

    plt.close(fig)

    # Figure 9: Energy consistency

    consistency_columns = [

        "material_import_exceedance_pct",

        "material_export_exceedance_pct",

        "positive_energy_zero_current_pct",

        "positive_energy_zero_voltage_pct",

        "zero_energy_positive_current_pct"
    ]

    labels = [

        "Import Energy\nExceedance",

        "Export Energy\nExceedance",

        "Positive Energy\nZero Current",

        "Positive Energy\nZero Voltage",

        "Zero Energy\nPositive Current"
    ]

    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(13, 6))

    ax.bar(
        x - width / 2,
        [train[c] for c in consistency_columns],
        width,
        label="Train"
    )

    ax.bar(
        x + width / 2,
        [val[c] for c in consistency_columns],
        width,
        label="Validation"
    )

    ax.set_xticks(x, labels)

    ax.set_ylabel("Eligible readings (%)")

    ax.set_title(
        "Electrical Energy Consistency Screening"
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        figures_dir / "09_energy_consistency_patterns.png",
        dpi=200
    )

    plt.close(fig)

    # Figure 10: Directional energy behaviour

    direction_columns = [

        "simultaneous_import_export_pct",

        "net_export_rows_pct",

        "all_energy_voltage_current_zero_pct"
    ]

    labels = [

        "Import and\nExport",

        "Net Export",

        "Energy, Voltage\nand Current Zero"
    ]

    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.bar(
        x - width / 2,
        [train[c] for c in direction_columns],
        width,
        label="Train"
    )

    ax.bar(
        x + width / 2,
        [val[c] for c in direction_columns],
        width,
        label="Validation"
    )

    ax.set_xticks(x, labels)

    ax.set_ylabel("Eligible readings (%)")

    ax.set_title(
        "Energy Direction and Zero-Reading Behaviour"
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        figures_dir / "10_energy_direction_patterns.png",
        dpi=200
    )

    plt.close(fig)

    print("\nAll three figures generated successfully.")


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

    stats_dir = output_dir / "statistics"

    figures_dir = output_dir / "figures"

    temp_dir = output_dir / "duckdb_temp"

    stats_dir.mkdir(parents=True, exist_ok=True)

    figures_dir.mkdir(parents=True, exist_ok=True)

    temp_dir.mkdir(parents=True, exist_ok=True)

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

    print(f"Interval duration: {INTERVAL_HOURS} hours")

    print(f"Energy tolerance: {ENERGY_TOLERANCE}")

    try:

        train_overall, train_feeders = analyse_dataset(
            con,
            args.train,
            "train"
        )

        val_overall, val_feeders = analyse_dataset(
            con,
            args.val,
            "val"
        )

        summary = pd.concat(
            [train_overall, val_overall],
            ignore_index=True
        )

        feeder_summary = pd.concat(
            [train_feeders, val_feeders],
            ignore_index=True
        )

        # Save results before figure generation

        summary.to_csv(
            stats_dir / "power_consistency_summary.csv",
            index=False
        )

        feeder_summary.to_csv(
            stats_dir / "feeder_power_consistency.csv",
            index=False
        )

        print("\n--- OVERALL POWER CONSISTENCY SUMMARY ---")

        print(
            summary.set_index("dataset_split")
            .T.round(6).to_string()
        )

        print("\n--- GENERATING FIGURES ---")

        generate_figures(
            summary,
            figures_dir
        )

        print("\n--- OUTPUT FILES ---")

        print(stats_dir / "power_consistency_summary.csv")

        print(stats_dir / "feeder_power_consistency.csv")

        print(figures_dir / "08_recorded_power_comparison.png")

        print(figures_dir / "09_energy_consistency_patterns.png")

        print(figures_dir / "10_energy_direction_patterns.png")

        print("\nTask 3.4 completed successfully.")

    finally:

        con.close()


if __name__ == "__main__":
    main()