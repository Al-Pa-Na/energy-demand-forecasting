import argparse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ==========================================
# CONFIGURATION
# ==========================================

INTERVAL_MINUTES = 15

REQUIRED_COLUMNS = [

    "METER_CODE",
    "INTERVAL_START_TIME",

    "Int-kWh-I",
    "Int-kWh-E",

    "VR", "VY", "VB",
    "IR", "IY", "IB",

    "TermTemp",
    "CSQ"
]


# ==========================================
# ANALYSE DATASET
# ==========================================

def analyse_dataset(con, path, split, batches):

    print(f"\n{'=' * 60}")
    print(f"ANALYSING {split.upper()} DATASET")
    print(f"{'=' * 60}")

    # ======================================
    # VALIDATE SCHEMA
    # ======================================

    schema = con.execute(

        "DESCRIBE SELECT * FROM read_parquet(?)",

        [path]

    ).df()

    available = set(
        schema["column_name"].str.lower()
    )

    missing = [

        col for col in REQUIRED_COLUMNS

        if col.lower() not in available
    ]

    if missing:

        raise ValueError(
            f"Missing required columns: {missing}"
        )

    print("All required columns are available.")

    # Check timestamp alignment and missing keys

    invalid_keys = con.execute("""

        SELECT COUNT(*)

        FROM read_parquet(?)

        WHERE METER_CODE IS NULL

           OR INTERVAL_START_TIME IS NULL

           OR date_trunc(
               'minute',
               INTERVAL_START_TIME
           ) <> INTERVAL_START_TIME

           OR minute(INTERVAL_START_TIME) % 15 <> 0

    """, [path]).fetchone()[0]

    if invalid_keys:

        raise ValueError(

            f"Found {invalid_keys:,} invalid or "
            "misaligned meter-timestamp keys."
        )

    # ======================================
    # GET FEEDER CODES
    # ======================================

    meter_codes = con.execute("""

        SELECT DISTINCT METER_CODE

        FROM read_parquet(?)

        ORDER BY METER_CODE

    """, [path]).df()["METER_CODE"].tolist()

    print(f"Total feeders: {len(meter_codes):,}")

    if not meter_codes:

        raise ValueError("Dataset contains no feeders.")

    feeder_batches = np.array_split(

        np.asarray(meter_codes, dtype=object),

        min(batches, len(meter_codes))
    )

    feeder_results = []

    event_results = []

    # ======================================
    # PROCESS FEEDER BATCHES
    # ======================================

    for batch_no, batch in enumerate(
        feeder_batches,
        start=1
    ):

        print(

            f"\nProcessing batch "
            f"{batch_no}/{len(feeder_batches)} "

            f"({len(batch)} feeders)"
        )

        con.execute(

            "DROP TABLE IF EXISTS batch_states"
        )

        # ----------------------------------
        # Create compact interval-level states
        # ----------------------------------

        con.execute("""

        CREATE TEMP TABLE batch_states AS

        WITH base AS (

            SELECT

                METER_CODE,

                CAST(
                    INTERVAL_START_TIME AS TIMESTAMP
                ) AS ts,

                CAST("Int-kWh-I" AS DOUBLE)
                    AS kwh_import,

                CAST("Int-kWh-E" AS DOUBLE)
                    AS kwh_export,

                CAST(VR AS DOUBLE) AS vr,
                CAST(VY AS DOUBLE) AS vy,
                CAST(VB AS DOUBLE) AS vb,

                CAST(IR AS DOUBLE) AS ir,
                CAST(IY AS DOUBLE) AS iy,
                CAST(IB AS DOUBLE) AS ib,

                CAST(TermTemp AS DOUBLE)
                    AS temperature,

                CAST(CSQ AS DOUBLE) AS csq

            FROM read_parquet(?)

            WHERE METER_CODE IN (

                SELECT UNNEST(?)

            )

        ),

        validity AS (

            SELECT *,

                COALESCE(

                    isfinite(kwh_import)
                    AND kwh_import >= 0

                    AND isfinite(kwh_export)
                    AND kwh_export >= 0,

                    FALSE

                ) AS valid_energy,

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

        flags AS (

            SELECT *,

                valid_energy
                AND valid_voltage
                AND valid_current

                    AS valid_electrical,

                COALESCE(

                    valid_energy

                    AND kwh_import = 0
                    AND kwh_export = 0,

                    FALSE

                ) AS both_energy_zero,

                COALESCE(

                    valid_voltage

                    AND vr = 0
                    AND vy = 0
                    AND vb = 0,

                    FALSE

                ) AS all_voltage_zero,

                COALESCE(

                    valid_voltage

                    AND vr > 0
                    AND vy > 0
                    AND vb > 0,

                    FALSE

                ) AS all_voltage_positive,

                COALESCE(

                    valid_current

                    AND ir = 0
                    AND iy = 0
                    AND ib = 0,

                    FALSE

                ) AS all_current_zero,

                COALESCE(

                    valid_energy

                    AND kwh_import = 0,

                    FALSE

                ) AS zero_import,

                COALESCE(

                    valid_energy

                    AND kwh_import > 0,

                    FALSE

                ) AS positive_import,

                COALESCE(

                    valid_energy

                    AND kwh_export > kwh_import,

                    FALSE

                ) AS net_export,

                COALESCE(

                    isfinite(temperature)
                    AND temperature = 0,

                    FALSE

                ) AS zero_temperature,

                COALESCE(

                    isfinite(temperature),

                    FALSE

                ) AS valid_temperature,

                COALESCE(

                    isfinite(csq)
                    AND csq = 0,

                    FALSE

                ) AS zero_csq

            FROM validity

        ),

        classified AS (

            SELECT

                METER_CODE,

                ts,

                valid_electrical,

                zero_import,

                positive_import,

                net_export,

                all_voltage_zero,

                all_voltage_positive,

                all_current_zero,

                zero_temperature,

                valid_temperature,

                zero_csq,

                CASE

                    WHEN NOT valid_electrical

                        THEN 'invalid_electrical'

                    WHEN both_energy_zero

                        AND all_voltage_zero
                        AND all_current_zero

                        THEN 'suspected_outage'

                    WHEN positive_import

                        AND all_voltage_zero

                        THEN 'positive_energy_zero_voltage'

                    WHEN positive_import

                        AND all_current_zero

                        THEN 'positive_energy_zero_current'

                    WHEN net_export

                        THEN 'net_export'

                    WHEN both_energy_zero

                        AND all_voltage_positive

                        THEN 'energized_zero_energy'

                    WHEN zero_import

                        THEN 'other_zero_import'

                    WHEN positive_import

                        THEN 'positive_import'

                    ELSE 'other'

                END AS electrical_state

            FROM flags

        )

        SELECT *,

            LAG(ts) OVER (

                PARTITION BY METER_CODE

                ORDER BY ts

            ) AS previous_ts,

            LEAD(ts) OVER (

                PARTITION BY METER_CODE

                ORDER BY ts

            ) AS next_ts

        FROM classified

        """, [path, batch.tolist()])

        # ==================================
        # DUPLICATE TIMESTAMP VALIDATION
        # ==================================

        duplicates = con.execute("""

            SELECT COUNT(*)

            FROM batch_states

            WHERE previous_ts = ts

        """).fetchone()[0]

        if duplicates:

            raise ValueError(

                f"Found {duplicates:,} duplicate "
                f"feeder timestamps in {split} "
                f"batch {batch_no}."
            )

        # ==================================
        # FEEDER-LEVEL STATISTICS
        # ==================================

        feeder_query = """

        SELECT

            METER_CODE,

            COUNT(*) AS total_rows,

            MIN(ts) AS first_observation,

            MAX(ts) AS last_observation,

            COUNT(*) FILTER (

                WHERE NOT valid_electrical

            ) AS invalid_electrical_rows,

            COUNT(*) FILTER (

                WHERE zero_import

            ) AS zero_import_rows,

            COUNT(*) FILTER (

                WHERE positive_import

            ) AS positive_import_rows,

            COUNT(*) FILTER (

                WHERE net_export

            ) AS net_export_rows,

            COUNT(*) FILTER (

                WHERE electrical_state =
                    'suspected_outage'

            ) AS suspected_outage_rows,

            COUNT(*) FILTER (

                WHERE electrical_state =
                    'energized_zero_energy'

            ) AS energized_zero_energy_rows,

            COUNT(*) FILTER (

                WHERE electrical_state =
                    'other_zero_import'

            ) AS other_zero_import_rows,

            -- Independent consistency flags

            COUNT(*) FILTER (

                WHERE positive_import
                AND all_voltage_zero

            ) AS positive_energy_zero_voltage_rows,

            COUNT(*) FILTER (

                WHERE positive_import
                AND all_current_zero

            ) AS positive_energy_zero_current_rows,

            COUNT(*) FILTER (

                WHERE zero_temperature

            ) AS zero_temperature_rows,

            COUNT(*) FILTER (

                WHERE electrical_state =
                    'suspected_outage'

                AND valid_temperature

            ) AS outage_valid_temperature_rows,

            COUNT(*) FILTER (

                WHERE electrical_state =
                    'suspected_outage'

                AND zero_temperature

            ) AS outage_zero_temperature_rows,

            COUNT(*) FILTER (

                WHERE zero_temperature

                AND electrical_state <>
                    'suspected_outage'

            ) AS zero_temperature_other_rows,

            COUNT(*) FILTER (

                WHERE electrical_state =
                    'suspected_outage'

                AND zero_csq

            ) AS outage_zero_csq_rows,

            -- Missing timestamps strictly
            -- between available observations

            COUNT(*) FILTER (

                WHERE previous_ts IS NOT NULL

                AND ts >
                    previous_ts + INTERVAL '15 minutes'

            ) AS missing_gap_events,

            COALESCE(

                SUM(

                    CASE

                        WHEN previous_ts IS NOT NULL

                        AND ts >

                            previous_ts
                            + INTERVAL '15 minutes'

                        THEN

                            date_diff(

                                'minute',

                                previous_ts,

                                ts

                            ) // 15 - 1

                        ELSE 0

                    END

                ),

                0

            ) AS missing_intervals,

            COALESCE(

                MAX(

                    CASE

                        WHEN previous_ts IS NOT NULL

                        AND ts >

                            previous_ts
                            + INTERVAL '15 minutes'

                        THEN

                            date_diff(

                                'minute',

                                previous_ts,

                                ts

                            ) // 15 - 1

                        ELSE 0

                    END

                ),

                0

            ) AS longest_missing_gap_intervals

        FROM batch_states

        GROUP BY METER_CODE
        """

        feeder_stats = con.execute(
            feeder_query
        ).df()

        feeder_stats.insert(

            0, "dataset_split", split
        )

        feeder_results.append(feeder_stats)

        # ==================================
        # CONSECUTIVE SUSPECTED OUTAGE EVENTS
        # ==================================

        event_query = """

        WITH outage_rows AS (

            SELECT

                METER_CODE,

                ts,

                previous_ts,

                next_ts,

                zero_temperature,

                zero_csq,

                ROW_NUMBER() OVER (

                    PARTITION BY METER_CODE

                    ORDER BY ts

                ) AS row_number

            FROM batch_states

            WHERE electrical_state =
                'suspected_outage'

        ),

        grouped AS (

            SELECT *,

                ts -

                    INTERVAL '15 minutes'
                    * row_number

                AS event_group

            FROM outage_rows
        )

        SELECT

            METER_CODE,

            MIN(ts) AS event_start,

            MAX(ts) + INTERVAL '15 minutes'
                AS event_end,

            COUNT(*) AS event_intervals,

            COUNT(*) * 15
                AS duration_minutes,

            COUNT(*) FILTER (

                WHERE zero_temperature

            ) AS zero_temperature_intervals,

            COUNT(*) FILTER (

                WHERE zero_csq

            ) AS zero_csq_intervals,

            BOOL_OR(

                previous_ts IS NULL

                OR previous_ts <>
                    ts - INTERVAL '15 minutes'

            ) AS left_boundary_uncertain,

            BOOL_OR(

                next_ts IS NULL

                OR next_ts <>
                    ts + INTERVAL '15 minutes'

            ) AS right_boundary_uncertain

        FROM grouped

        GROUP BY

            METER_CODE,

            event_group

        ORDER BY

            METER_CODE,

            event_start
        """

        events = con.execute(
            event_query
        ).df()

        events.insert(

            0, "dataset_split", split
        )

        event_results.append(events)

        print(

            f"  Suspected outage events: "
            f"{len(events):,}"
        )

        con.execute(

            "DROP TABLE IF EXISTS batch_states"
        )

    # ======================================
    # COMBINE BATCH RESULTS
    # ======================================

    feeders = pd.concat(

        feeder_results,

        ignore_index=True
    )

    events = pd.concat(

        event_results,

        ignore_index=True
    )

    # ======================================
    # FEEDER EVENT STATISTICS
    # ======================================

    event_stats = events.groupby(

        "METER_CODE",

        as_index=False

    ).agg(

        suspected_outage_events=(

            "duration_minutes", "size"
        ),

        mean_event_minutes=(

            "duration_minutes", "mean"
        ),

        maximum_event_minutes=(

            "duration_minutes", "max"
        ),

        total_outage_minutes=(

            "duration_minutes", "sum"
        )
    )

    feeders = feeders.merge(

        event_stats,

        on="METER_CODE",

        how="left"
    )

    for col in [

        "suspected_outage_events",

        "total_outage_minutes"

    ]:

        feeders[col] = (

            feeders[col]

            .fillna(0)

            .astype("int64")
        )

    feeders["suspected_outage_pct"] = (

        100 * feeders["suspected_outage_rows"]

        / feeders["total_rows"]
    )

    feeders["energized_zero_energy_pct"] = (

        100 * feeders["energized_zero_energy_rows"]

        / feeders["total_rows"]
    )

    feeders["internal_expected_intervals"] = (

        feeders["total_rows"]

        + feeders["missing_intervals"]
    )

    feeders["internal_missing_pct"] = (

        100 * feeders["missing_intervals"]

        / feeders["internal_expected_intervals"]
    )

    # ======================================
    # OUTAGE EVENT DURATION CATEGORIES
    # ======================================

    events["duration_category"] = pd.cut(

        events["duration_minutes"],

        bins=[

            0, 15, 60, 180,

            360, 720, 1440, np.inf
        ],

        labels=[

            "15 min",

            "15–60 min",

            "1–3 hours",

            "3–6 hours",

            "6–12 hours",

            "12–24 hours",

            "Above 24 hours"
        ],

        right=True
    )

    # ======================================
    # OVERALL SUMMARY
    # ======================================

    total_rows = int(
        feeders["total_rows"].sum()
    )

    outage_rows = int(
        feeders["suspected_outage_rows"].sum()
    )

    missing_intervals = int(
        feeders["missing_intervals"].sum()
    )

    zero_temp_rows = int(
        feeders["zero_temperature_rows"].sum()
    )

    outage_zero_temp = int(
        feeders["outage_zero_temperature_rows"].sum()
    )

    outage_valid_temp = int(

        feeders["outage_valid_temperature_rows"].sum()
    )

    # Verify event construction

    event_intervals = int(
        events["event_intervals"].sum()
    )

    if event_intervals != outage_rows:

        raise RuntimeError(

            "Outage intervals do not match "
            "the event-duration totals."
        )

    summary = {

        "dataset_split": split,

        "total_rows": total_rows,

        "total_feeders": len(feeders),

        "invalid_electrical_rows":
            feeders["invalid_electrical_rows"].sum(),

        "zero_import_rows":
            feeders["zero_import_rows"].sum(),

        "positive_import_rows":
            feeders["positive_import_rows"].sum(),

        "net_export_rows":
            feeders["net_export_rows"].sum(),

        "suspected_outage_rows": outage_rows,

        "suspected_outage_pct":

            100 * outage_rows / total_rows,

        "energized_zero_energy_rows":

            feeders["energized_zero_energy_rows"].sum(),

        "other_zero_import_rows":

            feeders["other_zero_import_rows"].sum(),

        "positive_energy_zero_voltage_rows":

            feeders[
                "positive_energy_zero_voltage_rows"
            ].sum(),

        "positive_energy_zero_current_rows":

            feeders[
                "positive_energy_zero_current_rows"
            ].sum(),

        "zero_temperature_rows": zero_temp_rows,

        "outage_zero_temperature_rows": outage_zero_temp,

        "outage_valid_temperature_rows":
            outage_valid_temp,

        "zero_temperature_other_rows":

            feeders["zero_temperature_other_rows"].sum(),

        "outage_with_zero_temp_pct":

            100 * outage_zero_temp / outage_valid_temp

            if outage_valid_temp

            else np.nan,

        "zero_temp_matching_outage_pct":

            100 * outage_zero_temp / zero_temp_rows

            if zero_temp_rows

            else np.nan,

        "outage_zero_csq_rows":

            feeders["outage_zero_csq_rows"].sum(),

        "suspected_outage_events": len(events),

        "feeders_with_suspected_outages":

            (feeders["suspected_outage_events"] > 0)
            .sum(),

        "single_interval_events":

            (events["event_intervals"] == 1).sum(),

        "multi_interval_events":

            (events["event_intervals"] > 1).sum(),

        "mean_event_minutes":

            events["duration_minutes"].mean(),

        "median_event_minutes":

            events["duration_minutes"].median(),

        "p95_event_minutes":

            events["duration_minutes"].quantile(0.95),

        "maximum_event_minutes":

            events["duration_minutes"].max(),

        "boundary_uncertain_events":

            (

                events["left_boundary_uncertain"]

                | events["right_boundary_uncertain"]

            ).sum(),

        # Sum across feeders, not system clock time

        "total_suspected_outage_feeder_hours":

            outage_rows * 15 / 60,

        "missing_gap_events":

            feeders["missing_gap_events"].sum(),

        "missing_intervals": missing_intervals,

        "internal_expected_intervals":

            total_rows + missing_intervals,

        "internal_missing_pct":

            100 * missing_intervals

            / (total_rows + missing_intervals),

        "longest_missing_gap_hours":

            feeders[
                "longest_missing_gap_intervals"
            ].max() * 15 / 60
    }

    print(

        f"\nTotal suspected outage intervals: "

        f"{outage_rows:,}"
    )

    print(

        f"Total suspected outage events: "

        f"{len(events):,}"
    )

    print(

        f"Missing internal intervals: "

        f"{missing_intervals:,}"
    )

    return (

        pd.DataFrame([summary]),

        feeders,

        events
    )


# ==========================================
# FIGURE GENERATION
# ==========================================

def generate_figures(summary, events, figures_dir):

    train = summary[

        summary["dataset_split"] == "train"

    ].iloc[0]

    val = summary[

        summary["dataset_split"] == "val"

    ].iloc[0]

    width = 0.35

    # ======================================
    # FIGURE 20: ZERO READING PATTERNS
    # ======================================

    columns = [

        "zero_import_rows",

        "suspected_outage_rows",

        "energized_zero_energy_rows",

        "positive_energy_zero_current_rows",

        "positive_energy_zero_voltage_rows"
    ]

    labels = [

        "Zero\nImport",

        "Suspected\nOutage",

        "Energized\nZero Energy",

        "Positive Energy\nZero Current",

        "Positive Energy\nZero Voltage"
    ]

    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(13, 6))

    ax.bar(

        x - width / 2,

        [

            100 * train[c] / train["total_rows"]

            for c in columns
        ],

        width,

        label="Train"
    )

    ax.bar(

        x + width / 2,

        [

            100 * val[c] / val["total_rows"]

            for c in columns
        ],

        width,

        label="Validation"
    )

    ax.set_xticks(x, labels)

    ax.set_ylabel("Observed readings (%)")

    ax.set_title(
        "Zero-Energy and Suspected Outage Indicators"
    )

    ax.legend()

    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()

    fig.savefig(

        figures_dir / "20_zero_outage_patterns.png",

        dpi=200
    )

    plt.close(fig)

    # ======================================
    # FIGURE 21: OUTAGE EVENT DURATIONS
    # ======================================

    categories = [

        "15 min",

        "15–60 min",

        "1–3 hours",

        "3–6 hours",

        "6–12 hours",

        "12–24 hours",

        "Above 24 hours"
    ]

    x = np.arange(len(categories))

    fig, ax = plt.subplots(figsize=(13, 6))

    for split, offset, label in [

        ("train", -width / 2, "Train"),

        ("val", width / 2, "Validation")

    ]:

        subset = events[

            events["dataset_split"] == split
        ]

        counts = (

            subset["duration_category"]

            .value_counts()

            .reindex(categories, fill_value=0)
        )

        values = (

            100 * counts / len(subset)

            if len(subset)

            else counts
        )

        ax.bar(

            x + offset,

            values,

            width,

            label=label
        )

    ax.set_xticks(x, categories)

    ax.tick_params(axis="x", rotation=20)

    ax.set_ylabel("Suspected outage events (%)")

    ax.set_title(
        "Observed Suspected Outage Duration Distribution"
    )

    ax.legend()

    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()

    fig.savefig(

        figures_dir /
        "21_outage_duration_distribution.png",

        dpi=200
    )

    plt.close(fig)

    # ======================================
    # FIGURE 22: TEMPERATURE ASSOCIATION
    # ======================================

    labels = [

        "Outage with\nZero Temperature",

        "Zero Temperature\nMatching Outage"
    ]

    columns = [

        "outage_with_zero_temp_pct",

        "zero_temp_matching_outage_pct"
    ]

    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.bar(

        x - width / 2,

        [train[c] for c in columns],

        width,

        label="Train"
    )

    ax.bar(

        x + width / 2,

        [val[c] for c in columns],

        width,

        label="Validation"
    )

    ax.set_xticks(x, labels)

    ax.set_ylabel("Matching readings (%)")

    ax.set_ylim(0, 105)

    ax.set_title(
        "Association Between Zero Temperature and Outages"
    )

    ax.legend()

    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()

    fig.savefig(

        figures_dir /
        "22_outage_temperature_association.png",

        dpi=200
    )

    plt.close(fig)

    # ======================================
    # FIGURE 23: MISSING OBSERVATIONS
    # ======================================

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.bar(

        ["Train", "Validation"],

        [

            train["internal_missing_pct"],

            val["internal_missing_pct"]
        ],

        color=["steelblue", "darkorange"]
    )

    ax.set_ylabel("Missing internal intervals (%)")

    ax.set_title(
        "Missing Observations Within Feeder Coverage"
    )

    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()

    fig.savefig(

        figures_dir /
        "23_missing_interval_comparison.png",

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

        "--batches",

        type=int,

        default=16
    )

    parser.add_argument(

        "--output-dir",

        default="outputs/electrical_analysis"
    )

    args = parser.parse_args()

    if args.batches < 1:

        parser.error("--batches must be at least 1")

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

    print(f"Feeder batches: {args.batches}")

    print(f"Interval duration: {INTERVAL_MINUTES} minutes")

    try:

        train_summary, train_feeders, train_events = (

            analyse_dataset(

                con,

                args.train,

                "train",

                args.batches
            )
        )

        val_summary, val_feeders, val_events = (

            analyse_dataset(

                con,

                args.val,

                "val",

                args.batches
            )
        )

        summary = pd.concat(

            [train_summary, val_summary],

            ignore_index=True
        )

        feeder_summary = pd.concat(

            [train_feeders, val_feeders],

            ignore_index=True
        )

        events = pd.concat(

            [train_events, val_events],

            ignore_index=True
        )

        duration_summary = (

            events.groupby(

                [

                    "dataset_split",

                    "duration_category"
                ],

                observed=False

            ).size()

            .reset_index(name="event_count")
        )

        # ==================================
        # SAVE OUTPUTS
        # ==================================

        summary.to_csv(

            statistics_dir / "outage_summary.csv",

            index=False
        )

        feeder_summary.to_csv(

            statistics_dir / "feeder_outage_statistics.csv",

            index=False
        )

        events.to_csv(

            statistics_dir / "suspected_outage_events.csv",

            index=False
        )

        duration_summary.to_csv(

            statistics_dir / "outage_duration_summary.csv",

            index=False
        )

        print("\n--- OVERALL OUTAGE SUMMARY ---")

        print(

            summary.set_index("dataset_split")

            .T.round(6)

            .to_string()
        )

        print("\n--- OUTAGE DURATION DISTRIBUTION ---")

        print(

            duration_summary.to_string(index=False)
        )

        print("\n--- GENERATING FIGURES ---")

        generate_figures(

            summary,

            events,

            figures_dir
        )

        print("\n--- OUTPUT FILES ---")

        for filename in [

            "outage_summary.csv",

            "feeder_outage_statistics.csv",

            "suspected_outage_events.csv",

            "outage_duration_summary.csv"
        ]:

            print(statistics_dir / filename)

        for number in range(20, 24):

            for file in sorted(

                figures_dir.glob(f"{number}_*.png")
            ):

                print(file)

        print("\nTask 3.7 completed successfully.")

    finally:

        con.close()


if __name__ == "__main__":
    main()