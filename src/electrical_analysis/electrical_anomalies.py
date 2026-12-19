import argparse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ==========================================
# CONFIGURATION
# ==========================================

NOMINAL_VOLTAGE = 11000 / np.sqrt(3)
EPSILON = 1e-9
MIN_PEAK_HISTORY = 100


# Original column names and SQL aliases

COLUMNS = {
    "Int-kWh-I": "kwh_i",
    "Int-kWh-E": "kwh_e",

    "Int-kVAh-I": "kvah_i",
    "Int-kVAh-E": "kvah_e",

    "Int-kVArh-Q1": "q1",
    "Int-kVArh-Q2": "q2",
    "Int-kVArh-Q3": "q3",
    "Int-kVArh-Q4": "q4",

    "VR": "vr",
    "VY": "vy",
    "VB": "vb",

    "IR": "ir",
    "IY": "iy",
    "IB": "ib",

    "THD-VR": "thd_vr",
    "THD-VY": "thd_vy",
    "THD-VB": "thd_vb",

    "THD-IR": "thd_ir",
    "THD-IY": "thd_iy",
    "THD-IB": "thd_ib",

    "TermTemp": "temperature",
    "CSQ": "csq"
}


# ==========================================
# FLAG CATEGORIES
# ==========================================

DATA_QUALITY_FLAGS = [

    "invalid_measurement",
    "invalid_target",
    "import_energy_inconsistency",
    "export_energy_inconsistency"
]

CONSISTENCY_FLAGS = [

    "positive_energy_zero_current",
    "positive_energy_zero_voltage",
    "zero_voltage_positive_current"
]

OPERATING_FLAGS = [

    "low_voltage",
    "high_voltage",
    "voltage_imbalance",
    "current_imbalance",
    "elevated_voltage_thd",
    "elevated_current_thd",
    "high_temperature",
    "low_import_pf"
]

REPORTING_FLAGS = [

    "unusual_thd_value",
    "unusual_csq_value",
    "zero_temperature_outside_outage"
]

CONTEXT_FLAGS = [

    "suspected_outage",
    "net_export",
    "energized_zero_energy",
    "high_demand_peak"
]

REVIEW_FLAGS = (

    DATA_QUALITY_FLAGS

    + CONSISTENCY_FLAGS

    + OPERATING_FLAGS

    + REPORTING_FLAGS
)

ALL_FLAGS = REVIEW_FLAGS + CONTEXT_FLAGS


# ==========================================
# SQL HELPERS
# ==========================================

def sql_string(value):

    return "'" + str(value).replace("'", "''") + "'"


def valid(column, nonnegative=True):

    condition = f"isfinite({column})"

    if nonnegative:

        condition += f" AND {column} >= 0"

    return f"COALESCE(({condition}), FALSE)"


def flag_count(columns):

    return " + ".join(

        f"CAST({column} AS INTEGER)"

        for column in columns
    )


# ==========================================
# SCHEMA VALIDATION
# ==========================================

def validate_schema(con, path):

    schema = con.execute(

        "DESCRIBE SELECT * FROM read_parquet(?)",

        [path]

    ).df()

    available = set(
        schema["column_name"].str.lower()
    )

    required = [

        "METER_CODE",
        "INTERVAL_START_TIME"

    ] + list(COLUMNS)

    missing = [

        col for col in required

        if col.lower() not in available
    ]

    if missing:

        raise ValueError(
            f"Missing required columns: {missing}"
        )


# ==========================================
# TRAINING PEAK REFERENCE
# ==========================================

def create_peak_reference(con, train_path):

    print("\nCreating training-only feeder peak reference...")

    con.execute(

        "DROP TABLE IF EXISTS peak_reference"
    )

    con.execute(f"""

        CREATE TEMP TABLE peak_reference AS

        SELECT

            METER_CODE,

            COUNT(*) AS reference_rows,

            APPROX_QUANTILE(
                "Int-kWh-I",
                0.99
            ) AS train_p99_energy

        FROM read_parquet(?)

        WHERE

            isfinite("Int-kWh-I")

            AND "Int-kWh-I" >= 0

        GROUP BY METER_CODE

        HAVING COUNT(*) >= {MIN_PEAK_HISTORY}

    """, [train_path])

    count = con.execute(

        "SELECT COUNT(*) FROM peak_reference"

    ).fetchone()[0]

    print(f"Feeders with peak reference: {count:,}")


# ==========================================
# BUILD ANOMALY QUERY
# ==========================================

def build_query(path):

    selections = ",\n".join(

        f'CAST("{original}" AS DOUBLE) AS {alias}'

        for original, alias in COLUMNS.items()
    )

    # All 22 parameters are checked.
    # Negative temperatures are not automatically invalid.

    all_valid = " AND ".join(

        valid(
            alias,
            nonnegative=(alias != "temperature")
        )

        for alias in COLUMNS.values()
    )

    valid_voltage = " AND ".join(

        valid(col)

        for col in ["vr", "vy", "vb"]
    )

    valid_current = " AND ".join(

        valid(col)

        for col in ["ir", "iy", "ib"]
    )

    voltage_thd_conditions = " OR ".join(

        f"({valid(thd)} AND {valid(phase)} "
        f"AND {phase} > 0 AND {thd} > 5)"

        for thd, phase in [

            ("thd_vr", "vr"),

            ("thd_vy", "vy"),

            ("thd_vb", "vb")
        ]
    )

    current_thd_conditions = " OR ".join(

        f"({valid(thd)} AND {valid(phase)} "
        f"AND {phase} > 0 AND {thd} > 10)"

        for thd, phase in [

            ("thd_ir", "ir"),

            ("thd_iy", "iy"),

            ("thd_ib", "ib")
        ]
    )

    unusual_thd_condition = " OR ".join(

        f"COALESCE({col} IN (254, 255), FALSE)"

        for col in [

            "thd_vr", "thd_vy", "thd_vb",

            "thd_ir", "thd_iy", "thd_ib"
        ]
    )

    query = f"""

    WITH base AS (

        SELECT

            METER_CODE,

            INTERVAL_START_TIME,

            {selections}

        FROM read_parquet({sql_string(path)})

    ),

    validity AS (

        SELECT

            b.*,

            r.reference_rows,

            r.train_p99_energy,

            ({all_valid})
                AS all_measurements_valid,

            ({valid_voltage})
                AS valid_voltage,

            ({valid_current})
                AS valid_current,

            {valid("kwh_i")}
                AS valid_target,

            {valid("kwh_e")}
                AS valid_export,

            {valid("kvah_i")}
                AS valid_apparent_import,

            {valid("kvah_e")}
                AS valid_apparent_export

        FROM base b

        LEFT JOIN peak_reference r

        ON b.METER_CODE = r.METER_CODE

    ),

    derived AS (

        SELECT *,

            CASE WHEN valid_voltage

                THEN (vr + vy + vb) / 3.0

            END AS avg_voltage,

            CASE WHEN valid_current

                THEN (ir + iy + ib) / 3.0

            END AS avg_current,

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

                valid_current

                AND ir > 0

                AND iy > 0

                AND ib > 0,

                FALSE

            ) AS all_current_positive,

            COALESCE(

                valid_current

                AND (ir > 0 OR iy > 0 OR ib > 0),

                FALSE

            ) AS any_current_positive,

            CASE

                WHEN valid_target

                AND valid_apparent_import

                AND kvah_i > 0

                THEN kwh_i / kvah_i

            END AS import_pf

        FROM validity

    ),

    indicators AS (

        SELECT *,

            COALESCE(

                valid_target

                AND valid_export

                AND kwh_i = 0

                AND kwh_e = 0

                AND all_voltage_zero

                AND all_current_zero,

                FALSE

            ) AS suspected_outage,

            CASE

                WHEN all_voltage_positive

                THEN 100.0 * GREATEST(

                    ABS(vr - avg_voltage),

                    ABS(vy - avg_voltage),

                    ABS(vb - avg_voltage)

                ) / NULLIF(avg_voltage, 0)

            END AS voltage_imbalance_pct,

            CASE

                WHEN all_current_positive

                THEN 100.0 * GREATEST(

                    ABS(ir - avg_current),

                    ABS(iy - avg_current),

                    ABS(ib - avg_current)

                ) / NULLIF(avg_current, 0)

            END AS current_imbalance_pct

        FROM derived

    ),

    flagged AS (

        SELECT

            METER_CODE,

            INTERVAL_START_TIME,

            train_p99_energy IS NOT NULL
                AS peak_reference_available,

            -- DATA QUALITY FLAGS

            NOT all_measurements_valid
                AS invalid_measurement,

            NOT valid_target
                AS invalid_target,

            COALESCE(

                valid_target

                AND valid_apparent_import

                AND kwh_i > kvah_i + {EPSILON},

                FALSE

            ) AS import_energy_inconsistency,

            COALESCE(

                valid_export

                AND valid_apparent_export

                AND kwh_e > kvah_e + {EPSILON},

                FALSE

            ) AS export_energy_inconsistency,

            -- PHYSICAL CONSISTENCY FLAGS

            COALESCE(

                valid_target

                AND kwh_i > 0

                AND all_current_zero,

                FALSE

            ) AS positive_energy_zero_current,

            COALESCE(

                valid_target

                AND kwh_i > 0

                AND all_voltage_zero,

                FALSE

            ) AS positive_energy_zero_voltage,

            all_voltage_zero

            AND any_current_positive

                AS zero_voltage_positive_current,

            -- ELECTRICAL OPERATING FLAGS

            COALESCE(

                all_voltage_positive

                AND avg_voltage <
                    {NOMINAL_VOLTAGE * 0.90},

                FALSE

            ) AS low_voltage,

            COALESCE(

                all_voltage_positive

                AND avg_voltage >
                    {NOMINAL_VOLTAGE * 1.10},

                FALSE

            ) AS high_voltage,

            COALESCE(

                voltage_imbalance_pct > 5,

                FALSE

            ) AS voltage_imbalance,

            COALESCE(

                current_imbalance_pct > 10,

                FALSE

            ) AS current_imbalance,

            COALESCE(

                {voltage_thd_conditions},

                FALSE

            ) AS elevated_voltage_thd,

            COALESCE(

                {current_thd_conditions},

                FALSE

            ) AS elevated_current_thd,

            COALESCE(

                isfinite(temperature)

                AND temperature > 60,

                FALSE

            ) AS high_temperature,

            COALESCE(

                kvah_i > 0.01

                AND import_pf >= 0

                AND import_pf < 0.90,

                FALSE

            ) AS low_import_pf,

            -- METER REPORTING FLAGS

            ({unusual_thd_condition})
                AS unusual_thd_value,

            COALESCE(

                isfinite(csq)

                AND csq = 99,

                FALSE

            ) AS unusual_csq_value,

            COALESCE(

                isfinite(temperature)

                AND temperature = 0

                AND NOT suspected_outage

                AND valid_target

                AND valid_export

                AND valid_voltage

                AND valid_current,

                FALSE

            ) AS zero_temperature_outside_outage,

            -- CONTEXTUAL FLAGS

            suspected_outage,

            COALESCE(

                valid_target

                AND valid_export

                AND kwh_e > kwh_i,

                FALSE

            ) AS net_export,

            COALESCE(

                valid_target

                AND valid_export

                AND kwh_i = 0

                AND kwh_e = 0

                AND all_voltage_positive,

                FALSE

            ) AS energized_zero_energy,

            COALESCE(

                valid_target

                AND train_p99_energy IS NOT NULL

                AND kwh_i > train_p99_energy,

                FALSE

            ) AS high_demand_peak

        FROM indicators

    ),

    scored AS (

        SELECT *,

            ({flag_count(DATA_QUALITY_FLAGS)})
                AS data_quality_count,

            ({flag_count(CONSISTENCY_FLAGS)})
                AS consistency_count,

            ({flag_count(OPERATING_FLAGS)})
                AS operating_count,

            ({flag_count(REPORTING_FLAGS)})
                AS reporting_count,

            ({flag_count(REVIEW_FLAGS)})
                AS review_flag_count,

            ({flag_count(CONTEXT_FLAGS)})
                AS context_flag_count

        FROM flagged
    )

    SELECT *,

        CASE

            WHEN data_quality_count > 0

                THEN 'DATA_QUALITY'

            WHEN consistency_count > 0

                THEN 'CONSISTENCY_REVIEW'

            WHEN reporting_count > 0

                THEN 'REPORTING_REVIEW'

            WHEN operating_count > 0

                THEN 'OPERATING_REVIEW'

            ELSE 'NO_REVIEW_FLAGS'

        END AS review_priority

    FROM scored
    """

    return query


# ==========================================
# ANALYSE DATASET
# ==========================================

def analyse_dataset(
    con,
    path,
    split,
    flags_dir,
    write_flags
):

    print(f"\n{'=' * 60}")

    print(f"ANALYSING {split.upper()} DATASET")

    print(f"{'=' * 60}")

    validate_schema(con, path)

    print("All required columns are available.")

    query = build_query(path)

    flag_aggregations = ",\n".join(

        f"COUNT(*) FILTER (WHERE {flag}) AS {flag}"

        for flag in ALL_FLAGS
    )

    aggregation_query = f"""

    SELECT

        METER_CODE,

        COUNT(*) AS total_rows,

        {flag_aggregations},

        COUNT(*) FILTER (

            WHERE data_quality_count > 0

        ) AS rows_with_data_quality_flags,

        COUNT(*) FILTER (

            WHERE consistency_count > 0

        ) AS rows_with_consistency_flags,

        COUNT(*) FILTER (

            WHERE operating_count > 0

        ) AS rows_with_operating_flags,

        COUNT(*) FILTER (

            WHERE reporting_count > 0

        ) AS rows_with_reporting_flags,

        COUNT(*) FILTER (

            WHERE review_flag_count > 0

        ) AS rows_with_any_review_flag,

        COUNT(*) FILTER (

            WHERE review_flag_count > 1

        ) AS rows_with_multiple_review_flags,

        COUNT(*) FILTER (

            WHERE review_flag_count = 0

        ) AS rows_without_review_flags,

        COUNT(*) FILTER (

            WHERE peak_reference_available

        ) AS peak_reference_rows,

        COUNT(*) FILTER (

            WHERE high_demand_peak

            AND data_quality_count > 0

        ) AS peaks_with_data_quality_flags,

        COUNT(*) FILTER (

            WHERE high_demand_peak

            AND review_flag_count > 0

        ) AS peaks_with_review_flags,

        COUNT(*) FILTER (

            WHERE high_demand_peak

            AND review_flag_count = 0

        ) AS peaks_without_review_flags,

        COUNT(*) FILTER (

            WHERE review_priority = 'DATA_QUALITY'

        ) AS priority_data_quality,

        COUNT(*) FILTER (

            WHERE review_priority =
                'CONSISTENCY_REVIEW'

        ) AS priority_consistency,

        COUNT(*) FILTER (

            WHERE review_priority =
                'REPORTING_REVIEW'

        ) AS priority_reporting,

        COUNT(*) FILTER (

            WHERE review_priority =
                'OPERATING_REVIEW'

        ) AS priority_operating

    FROM (

        {query}

    ) AS flags

    GROUP BY METER_CODE
    """

    print("Calculating anomaly flags and feeder statistics...")

    feeders = con.execute(
        aggregation_query
    ).df()

    feeders.insert(
        0, "dataset_split", split
    )

    total_rows = int(
        feeders["total_rows"].sum()
    )

    counts = feeders.drop(

        columns=["dataset_split", "METER_CODE"]

    ).sum()

    # Validate mutually exclusive priority groups

    priority_total = (

        counts["priority_data_quality"]

        + counts["priority_consistency"]

        + counts["priority_reporting"]

        + counts["priority_operating"]

        + counts["rows_without_review_flags"]
    )

    if priority_total != total_rows:

        raise RuntimeError(
            "Review-priority counts do not match total rows."
        )

    if (

        counts["peaks_with_review_flags"]

        + counts["peaks_without_review_flags"]

        != counts["high_demand_peak"]

    ):

        raise RuntimeError(
            "High-demand flag counts do not reconcile."
        )

    # ======================================
    # OVERALL ANOMALY SUMMARY
    # ======================================

    summary = counts.to_frame().T

    summary.insert(
        0, "dataset_split", split
    )

    summary["total_feeders"] = len(feeders)

    summary["review_flagged_pct"] = (

        100 * counts["rows_with_any_review_flag"]

        / total_rows
    )

    summary["multiple_review_flags_pct"] = (

        100 * counts["rows_with_multiple_review_flags"]

        / total_rows
    )

    summary["peak_reference_coverage_pct"] = (

        100 * counts["peak_reference_rows"]

        / total_rows
    )

    # ======================================
    # INDIVIDUAL RULE SUMMARY
    # ======================================

    category_mapping = {}

    for name, items in [

        ("Data Quality", DATA_QUALITY_FLAGS),

        ("Physical Consistency", CONSISTENCY_FLAGS),

        ("Operating Conditions", OPERATING_FLAGS),

        ("Meter Reporting", REPORTING_FLAGS),

        ("Contextual Event", CONTEXT_FLAGS)

    ]:

        for item in items:

            category_mapping[item] = name

    rule_summary = pd.DataFrame([

        {

            "dataset_split": split,

            "flag": flag,

            "category": category_mapping[flag],

            "flagged_rows": int(counts[flag]),

            "total_rows": total_rows,

            "percentage_of_all_rows":

                100 * counts[flag] / total_rows
        }

        for flag in ALL_FLAGS
    ])

    feeders["review_flagged_pct"] = (

        100 * feeders["rows_with_any_review_flag"]

        / feeders["total_rows"]
    )

    feeders["multiple_review_flags_pct"] = (

        100 * feeders["rows_with_multiple_review_flags"]

        / feeders["total_rows"]
    )

    print(f"Feeders analysed: {len(feeders):,}")

    print(f"Total readings: {total_rows:,}")

    print(

        "Readings with at least one review flag: "

        f"{int(counts['rows_with_any_review_flag']):,}"
    )

    # ======================================
    # OPTIONAL ROW-LEVEL FLAG EXPORT
    # ======================================

    if write_flags:

        flags_dir.mkdir(

            parents=True,

            exist_ok=True
        )

        output_file = (

            flags_dir /

            f"{split}_electrical_flags.parquet"
        )

        temporary_file = (

            flags_dir /

            f"{split}_electrical_flags.tmp.parquet"
        )

        if temporary_file.exists():

            temporary_file.unlink()

        print("Exporting row-level flagged records...")

        con.execute(f"""

            COPY (

                SELECT *

                FROM (

                    {query}

                ) AS flags

                WHERE

                    review_flag_count > 0

                    OR context_flag_count > 0

            )

            TO {

                sql_string(

                    temporary_file.resolve()
                    .as_posix()

                )

            }

            (

                FORMAT PARQUET,

                COMPRESSION ZSTD
            )

        """)

        temporary_file.replace(output_file)

        print(f"Saved: {output_file}")

    return summary, rule_summary, feeders


# ==========================================
# FIGURE GENERATION
# ==========================================

def generate_figures(summary, rules, figures_dir):

    # Figure 24: Individual anomaly flags

    comparison = rules.pivot(

        index="flag",

        columns="dataset_split",

        values="percentage_of_all_rows"
    )

    comparison = comparison.loc[REVIEW_FLAGS]

    comparison = comparison.sort_values(

        "train",

        ascending=True
    )

    fig, ax = plt.subplots(figsize=(12, 10))

    comparison.plot(

        kind="barh",

        ax=ax,

        color=["steelblue", "darkorange"]
    )

    ax.set_xlabel("Percentage of observed readings")

    ax.set_ylabel("Review flag")

    ax.set_title(
        "Individual Electrical Anomaly Screening Rates"
    )

    ax.grid(axis="x", alpha=0.25)

    fig.tight_layout()

    fig.savefig(

        figures_dir /

        "24_electrical_anomaly_rates.png",

        dpi=200
    )

    plt.close(fig)

    # Figure 25: Review priority distribution

    priorities = [

        "priority_data_quality",

        "priority_consistency",

        "priority_reporting",

        "priority_operating",

        "rows_without_review_flags"
    ]

    labels = [

        "Data quality",

        "Consistency",

        "Reporting",

        "Operating",

        "No review flags"
    ]

    colors = [

        "#b91c1c",

        "#f97316",

        "#eab308",

        "#3b82f6",

        "#16a34a"
    ]

    fig, ax = plt.subplots(figsize=(11, 6))

    left = np.zeros(len(summary))

    for col, label, color in zip(

        priorities,

        labels,

        colors
    ):

        values = (

            100 * summary[col]

            / summary["total_rows"]
        ).to_numpy()

        ax.barh(

            summary["dataset_split"],

            values,

            left=left,

            label=label,

            color=color
        )

        left += values

    ax.set_xlabel("Percentage of observed readings")

    ax.set_title(
        "Electrical Review Priority Distribution"
    )

    ax.legend(

        loc="upper center",

        bbox_to_anchor=(0.5, -0.15),

        ncol=3
    )

    fig.tight_layout()

    fig.savefig(

        figures_dir /

        "25_anomaly_priority_distribution.png",

        dpi=200,

        bbox_inches="tight"
    )

    plt.close(fig)

    # Figure 26: High demand peak preservation

    peaks = summary.set_index("dataset_split")[

        [

            "peaks_without_review_flags",

            "peaks_with_review_flags"
        ]
    ].copy()

    peaks.columns = [

        "Without review flags",

        "With review flags"
    ]

    fig, ax = plt.subplots(figsize=(10, 6))

    peaks.plot(

        kind="bar",

        ax=ax,

        color=["#16a34a", "#f59e0b"]
    )

    ax.set_ylabel("High-demand intervals")

    ax.set_xlabel("Dataset split")

    ax.set_title(
        "High-Demand Peaks and Electrical Review Flags"
    )

    ax.tick_params(axis="x", rotation=0)

    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()

    fig.savefig(

        figures_dir /

        "26_high_demand_peak_flags.png",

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

    parser.add_argument(

        "--write-flags",

        action="store_true",

        help="Export row-level flagged records to Parquet"
    )

    args = parser.parse_args()

    output_dir = Path(args.output_dir)

    statistics_dir = output_dir / "statistics"

    figures_dir = output_dir / "figures"

    flags_dir = output_dir / "anomaly_flags"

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

        f"SET memory_limit = "

        f"{sql_string(args.memory_limit)}"
    )

    con.execute(

        f"SET threads = {args.threads}"
    )

    con.execute(

        "SET preserve_insertion_order = false"
    )

    con.execute(

        "SET temp_directory = "

        + sql_string(temp_dir.resolve().as_posix())
    )

    print("\n--- CONFIGURATION ---")

    print(f"Memory limit: {args.memory_limit}")

    print(f"Threads: {args.threads}")

    print(f"Review flags: {len(REVIEW_FLAGS)}")

    print(f"Contextual flags: {len(CONTEXT_FLAGS)}")

    print(f"Export row-level flags: {args.write_flags}")

    try:

        validate_schema(con, args.train)

        create_peak_reference(con, args.train)

        train_summary, train_rules, train_feeders = (

            analyse_dataset(

                con,

                args.train,

                "train",

                flags_dir,

                args.write_flags
            )
        )

        val_summary, val_rules, val_feeders = (

            analyse_dataset(

                con,

                args.val,

                "val",

                flags_dir,

                args.write_flags
            )
        )

        summary = pd.concat(

            [train_summary, val_summary],

            ignore_index=True
        )

        rules = pd.concat(

            [train_rules, val_rules],

            ignore_index=True
        )

        feeders = pd.concat(

            [train_feeders, val_feeders],

            ignore_index=True
        )

        summary.to_csv(

            statistics_dir /

            "electrical_anomaly_summary.csv",

            index=False
        )

        rules.to_csv(

            statistics_dir /

            "electrical_anomaly_rule_statistics.csv",

            index=False
        )

        feeders.to_csv(

            statistics_dir /

            "feeder_anomaly_statistics.csv",

            index=False
        )

        print("\n--- OVERALL ANOMALY SUMMARY ---")

        print(

            summary.set_index("dataset_split")

            .T.round(6)

            .to_string()
        )

        print("\n--- INDIVIDUAL ANOMALY RULES ---")

        rule_comparison = rules.pivot(

            index="flag",

            columns="dataset_split",

            values="percentage_of_all_rows"
        )

        print(

            rule_comparison.round(6)

            .to_string()
        )

        print("\n--- GENERATING FIGURES ---")

        generate_figures(

            summary,

            rules,

            figures_dir
        )

        print("\n--- OUTPUT FILES ---")

        for filename in [

            "electrical_anomaly_summary.csv",

            "electrical_anomaly_rule_statistics.csv",

            "feeder_anomaly_statistics.csv"
        ]:

            print(statistics_dir / filename)

        for number in range(24, 27):

            for file in sorted(

                figures_dir.glob(f"{number}_*.png")

            ):

                print(file)

        print("\nTask 3.8 completed successfully.")

    finally:

        con.close()


if __name__ == "__main__":
    main()