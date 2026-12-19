from pathlib import Path

import duckdb
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns


# ==========================================
# 1. CONFIGURATION
# ==========================================

TRAIN_PATH = (
    "data/processed/load_survey/train/"
    "feeder_load_survey/*.parquet"
)

VAL_PATH = (
    "data/processed/load_survey/val/"
    "feeder_load_survey/*.parquet"
)

STATS_DIR = Path("outputs/operational_analysis/statistics")
FIG_DIR = Path("outputs/operational_analysis/figures")

INTERVAL_DIR = Path(
    "data/processed/operational_features/hierarchy_intervals"
)

STATS_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)
INTERVAL_DIR.mkdir(parents=True, exist_ok=True)

HIERARCHY_REPORT = (
    STATS_DIR / "hierarchy_load_analysis.csv"
)

TARGET = "Int-kWh-I"

INTERVAL_HOURS = 0.25

MIN_COVERAGE = 90.0

LEVELS = [
    "system",
    "circle",
    "division",
    "substation"
]

KEY_COLUMNS = [
    "hierarchy_level",
    "circle",
    "division",
    "substation"
]

con = duckdb.connect()

con.execute("SET memory_limit = '2GB'")
con.execute("SET threads = 1")
con.execute("SET preserve_insertion_order = false")

sns.set_theme(style="whitegrid")

print("\n--- CONFIGURATION ---")
print("Target:", TARGET)
print("Interval duration:", INTERVAL_HOURS, "hours")
print("Minimum peak coverage:", MIN_COVERAGE, "%")
print("Memory limit: 2GB")
print("Threads: 1")
print("Multiplying factor not reapplied")


# ==========================================
# 2. HELPER FUNCTIONS
# ==========================================

def save_figure(filename):

    plt.tight_layout()

    plt.savefig(
        FIG_DIR / filename,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()


# ==========================================
# 3. LOAD PREVIOUS HIERARCHY REPORT
# ==========================================

print("\n--- LOADING HIERARCHY REPORT ---")

if not HIERARCHY_REPORT.exists():

    raise FileNotFoundError(
        "Run hierarchy_analysis.py first."
    )

hierarchy_df = pd.read_csv(HIERARCHY_REPORT)

hierarchy_df["month"] = pd.to_datetime(
    hierarchy_df["month"]
)

hierarchy_df = hierarchy_df[
    hierarchy_df["hierarchy_level"].isin(LEVELS)
].copy()

months = sorted(
    hierarchy_df["month"].unique()
)

print("Historical months:", len(months))

print(
    "Hierarchy summary records:",
    f"{len(hierarchy_df):,}"
)

print("Hierarchy levels:", LEVELS)


# ==========================================
# 4. MONTHLY AGGREGATION FUNCTION
# ==========================================

def aggregate_month(month):

    month_start = pd.Timestamp(month)

    month_end = (
        month_start
        + pd.offsets.MonthBegin(1)
    )

    month_label = month_start.strftime("%Y-%m")

    start_date = month_start.strftime("%Y-%m-%d")

    end_date = month_end.strftime("%Y-%m-%d")

    monthly_meta = hierarchy_df[
        hierarchy_df["month"] == month_start
    ].copy()

    split = monthly_meta["split"].iloc[0]

    path = (
        TRAIN_PATH
        if split == "train"
        else VAL_PATH
    )

    print(
        f"\n--- PROCESSING {month_label} "
        f"({split.upper()}) ---"
    )

    metadata = monthly_meta[
        KEY_COLUMNS + ["observed_feeders"]
    ].rename(columns={
        "observed_feeders": "monthly_observed_feeders"
    })

    con.register(
        "monthly_metadata",
        metadata
    )

    output_path = (
        INTERVAL_DIR
        / f"{month_label}.parquet"
    )

    output_sql_path = output_path.as_posix()

    # Aggregate all feeders at matching timestamps

    con.execute(f"""
        CREATE OR REPLACE TEMP VIEW
            interval_aggregates AS

        WITH load_data AS (

            SELECT
                INTERVAL_START_TIME AS interval_time,
                circle,
                division,
                substation,
                "{TARGET}" AS energy

            FROM read_parquet('{path}')

            WHERE
                INTERVAL_START_TIME >=
                    TIMESTAMP '{start_date}'

                AND INTERVAL_START_TIME <
                    TIMESTAMP '{end_date}'

                AND "{TARGET}" IS NOT NULL

                AND isfinite("{TARGET}")

        ),

        aggregated AS (

            SELECT
                interval_time,

                CASE GROUPING_ID(
                    circle,
                    division,
                    substation
                )

                    WHEN 7 THEN 'system'
                    WHEN 3 THEN 'circle'
                    WHEN 1 THEN 'division'
                    WHEN 0 THEN 'substation'

                END AS hierarchy_level,

                circle,
                division,
                substation,

                COUNT(*) AS reporting_feeders,

                SUM(energy)
                    AS total_recorded_energy_kwh

            FROM load_data

            GROUP BY

                interval_time,

                ROLLUP(
                    circle,
                    division,
                    substation
                )

        )

        SELECT

            a.interval_time,
            a.hierarchy_level,
            a.circle,
            a.division,
            a.substation,

            a.reporting_feeders,

            m.monthly_observed_feeders,

            100.0 * a.reporting_feeders
                / NULLIF(
                    m.monthly_observed_feeders,
                    0
                )
                AS coverage_percentage,

            a.total_recorded_energy_kwh,

            a.total_recorded_energy_kwh
                / {INTERVAL_HOURS}
                AS recorded_demand_kw_equivalent

        FROM aggregated a

        LEFT JOIN monthly_metadata m

            ON a.hierarchy_level = m.hierarchy_level

            AND a.circle
                IS NOT DISTINCT FROM m.circle

            AND a.division
                IS NOT DISTINCT FROM m.division

            AND a.substation
                IS NOT DISTINCT FROM m.substation
    """)

    con.execute(f"""
        COPY (

            SELECT *
            FROM interval_aggregates

        )

        TO '{output_sql_path}'

        (
            FORMAT PARQUET,
            COMPRESSION ZSTD
        )
    """)

    con.execute(
        "DROP VIEW interval_aggregates"
    )

    con.unregister("monthly_metadata")

    print(
        "Interval data saved:",
        output_path.name
    )

    return output_path, monthly_meta


# ==========================================
# 5. VALIDATE INTERVAL AGGREGATES
# ==========================================

def validate_month(
    month_label,
    output_path,
    monthly_meta
):

    print("Validating interval aggregation...")

    path = output_path.as_posix()

    quality = con.execute(f"""

        SELECT

            COUNT(*) AS aggregate_rows,

            COUNT(*) FILTER (
                WHERE monthly_observed_feeders
                    IS NULL
            ) AS missing_metadata,

            COUNT(*) FILTER (
                WHERE coverage_percentage > 100.000001
            ) AS invalid_coverage

        FROM read_parquet('{path}')

    """).df().iloc[0]

    if quality["missing_metadata"] > 0:

        raise ValueError(
            "Missing hierarchy metadata detected."
        )

    if quality["invalid_coverage"] > 0:

        raise ValueError(
            "Interval coverage exceeds 100%."
        )

    interval_totals = con.execute(f"""

        SELECT

            hierarchy_level,
            circle,
            division,
            substation,

            SUM(reporting_feeders)
                AS interval_records,

            SUM(total_recorded_energy_kwh)
                AS interval_energy

        FROM read_parquet('{path}')

        GROUP BY ALL

    """).df()

    reference = monthly_meta[
        KEY_COLUMNS + [
            "observed_records",
            "total_recorded_energy_kwh"
        ]
    ]

    comparison = interval_totals.merge(

        reference,

        on=KEY_COLUMNS,

        how="outer",

        indicator=True,

        validate="one_to_one"

    )

    comparison["records_match"] = (

        comparison["interval_records"]

        ==

        comparison["observed_records"]

    )

    comparison["energy_match"] = np.isclose(

        comparison["interval_energy"],

        comparison["total_recorded_energy_kwh"],

        rtol=1e-8,

        atol=1e-6

    )

    comparison["status"] = np.where(

        (
            comparison["_merge"] == "both"
        )

        & comparison["records_match"]

        & comparison["energy_match"],

        "PASS",

        "FAIL"

    )

    comparison.insert(
        0,
        "month",
        month_label
    )

    print(
        "Aggregate interval rows:",
        f"{int(quality['aggregate_rows']):,}"
    )

    print(
        "Missing metadata:",
        int(quality["missing_metadata"])
    )

    print(
        "Invalid coverage:",
        int(quality["invalid_coverage"])
    )

    print(
        "Hierarchy checks passed:",
        int(
            (comparison["status"] == "PASS").sum()
        )
    )

    if (comparison["status"] == "FAIL").any():

        comparison.to_csv(

            STATS_DIR
            / f"failed_interval_audit_{month_label}.csv",

            index=False

        )

        raise ValueError(
            f"Aggregation validation failed: "
            f"{month_label}"
        )

    print("Interval validation: PASS")

    return comparison


# ==========================================
# 6. COINCIDENT DEMAND STATISTICS
# ==========================================

def calculate_demand_statistics(
    month_label,
    output_path
):

    print(
        "Calculating coincident demand statistics..."
    )

    path = output_path.as_posix()

    df = con.execute(f"""

        SELECT

            hierarchy_level,
            circle,
            division,
            substation,

            MAX(monthly_observed_feeders)
                AS monthly_observed_feeders,

            COUNT(*) AS available_intervals,

            AVG(reporting_feeders)
                AS mean_reporting_feeders,

            AVG(coverage_percentage)
                AS mean_interval_coverage,

            MIN(coverage_percentage)
                AS minimum_interval_coverage,

            AVG(recorded_demand_kw_equivalent)
                AS mean_demand,

            MAX(recorded_demand_kw_equivalent)
                AS coincident_peak_demand,

            ARG_MAX(

                interval_time,

                recorded_demand_kw_equivalent

                ORDER BY interval_time

            ) AS coincident_peak_time,

            ARG_MAX(

                coverage_percentage,

                recorded_demand_kw_equivalent

                ORDER BY interval_time

            ) AS coverage_at_peak,

            STDDEV_POP(
                recorded_demand_kw_equivalent
            ) AS demand_std,

            COUNT(*) FILTER (

                WHERE coverage_percentage
                    >= {MIN_COVERAGE}

            ) AS qualified_intervals,

            AVG(
                recorded_demand_kw_equivalent
            ) FILTER (

                WHERE coverage_percentage
                    >= {MIN_COVERAGE}

            ) AS qualified_mean_demand,

            MAX(
                recorded_demand_kw_equivalent
            ) FILTER (

                WHERE coverage_percentage
                    >= {MIN_COVERAGE}

            ) AS coverage_qualified_peak,

            ARG_MAX(

                interval_time,

                recorded_demand_kw_equivalent

                ORDER BY interval_time

            ) FILTER (

                WHERE coverage_percentage
                    >= {MIN_COVERAGE}

            ) AS qualified_peak_time

        FROM read_parquet('{path}')

        GROUP BY ALL

    """).df()

    df.insert(
        0,
        "month",
        month_label
    )

    month_date = pd.Timestamp(
        month_label + "-01"
    )

    df["expected_intervals"] = (
        month_date.days_in_month * 96
    )

    df["missing_group_intervals"] = (
        df["expected_intervals"]
        - df["available_intervals"]
    )

    df["qualified_interval_percentage"] = (

        df["qualified_intervals"]

        / df["expected_intervals"]

    ) * 100

    # Peak-to-average ratio

    df["peak_to_average_ratio"] = (

        df["coincident_peak_demand"]

        .div(
            df["mean_demand"].where(
                df["mean_demand"] > 0
            )
        )

    )

    # Observed load factor

    df["observed_load_factor"] = (

        df["mean_demand"]

        .div(
            df["coincident_peak_demand"].where(
                df["coincident_peak_demand"] > 0
            )
        )

    )

    # Coverage-qualified load factor

    df["qualified_load_factor"] = (

        df["qualified_mean_demand"]

        .div(
            df["coverage_qualified_peak"].where(
                df["coverage_qualified_peak"] > 0
            )
        )

    )

    return df


# ==========================================
# 7. PROCESS ALL HISTORICAL MONTHS
# ==========================================

all_audits = []

all_demand_statistics = []

for month in months:

    month_label = pd.Timestamp(
        month
    ).strftime("%Y-%m")

    output_path, monthly_meta = (
        aggregate_month(month)
    )

    audit = validate_month(

        month_label,

        output_path,

        monthly_meta

    )

    demand_stats = (
        calculate_demand_statistics(

            month_label,

            output_path

        )
    )

    all_audits.append(audit)

    all_demand_statistics.append(
        demand_stats
    )

    print(
        f"{month_label} completed."
    )


# ==========================================
# 8. COMBINE AND SAVE REPORTS
# ==========================================

audit_df = pd.concat(

    all_audits,

    ignore_index=True

)

demand_df = pd.concat(

    all_demand_statistics,

    ignore_index=True

)

audit_df.to_csv(

    STATS_DIR
    / "interval_aggregation_audit.csv",

    index=False

)

demand_df.to_csv(

    STATS_DIR
    / "coincident_demand_statistics.csv",

    index=False

)

for level in LEVELS:

    subset = demand_df[
        demand_df["hierarchy_level"] == level
    ]

    subset.to_csv(

        STATS_DIR
        / f"{level}_coincident_demand.csv",

        index=False

    )


# ==========================================
# 9. FINAL VALIDATION
# ==========================================

print("\n--- FINAL AGGREGATION VALIDATION ---")

print(
    audit_df["status"].value_counts()
)

print(
    "Demand statistics rows:",
    f"{len(demand_df):,}"
)

print(

    "Intervals with sufficiently high coverage "
    "unavailable for groups:",

    int(
        (demand_df["qualified_intervals"] == 0).sum()
    )

)

valid_load_factors = demand_df[
    "observed_load_factor"
].dropna()

invalid_load_factors = (

    (valid_load_factors < 0)

    | (valid_load_factors > 1.000001)

).sum()

print(
    "Load factors outside expected range:",
    int(invalid_load_factors)
)


# ==========================================
# 10. SYSTEM DEMAND SUMMARY
# ==========================================

system_df = demand_df[

    demand_df["hierarchy_level"] == "system"

].copy()

system_df = system_df.sort_values(
    "month"
)

print("\n--- MONTHLY SYSTEM DEMAND SUMMARY ---")

print(

    system_df[
        [
            "month",
            "mean_demand",
            "coincident_peak_demand",
            "coincident_peak_time",
            "coverage_at_peak",
            "coverage_qualified_peak",
            "qualified_interval_percentage",
            "observed_load_factor"
        ]
    ].round(4).to_string(index=False)

)


# ==========================================
# 11. MONTHLY PEAK DEMAND PLOT
# ==========================================

print("\nGenerating visualizations...")

plt.figure(figsize=(13, 6))

plt.plot(

    system_df["month"],

    system_df["mean_demand"],

    marker="o",

    label="Average observed demand"

)

plt.plot(

    system_df["month"],

    system_df["coincident_peak_demand"],

    marker="s",

    label="Observed coincident peak"

)

plt.plot(

    system_df["month"],

    system_df["coverage_qualified_peak"],

    marker="^",

    linestyle="--",

    label="Peak with >=90% coverage"

)

plt.title(
    "Monthly System Coincident Demand"
)

plt.xlabel("Month")

plt.ylabel(
    "Recorded demand (kW-equivalent)"
)

plt.xticks(rotation=45)
plt.legend()

save_figure(
    "06_system_coincident_demand.png"
)


# ==========================================
# 12. PEAK-TO-AVERAGE RATIO
# ==========================================

plt.figure(figsize=(13, 6))

sns.barplot(

    data=system_df,

    x="month",

    y="peak_to_average_ratio",

    color="steelblue"

)

plt.title(
    "Monthly System Peak-to-Average Ratio"
)

plt.xlabel("Month")
plt.ylabel("Peak-to-Average Ratio")
plt.xticks(rotation=45)

save_figure(
    "07_system_peak_to_average_ratio.png"
)


# ==========================================
# 13. SYSTEM LOAD FACTOR
# ==========================================

plt.figure(figsize=(13, 6))

plt.plot(

    system_df["month"],

    system_df["observed_load_factor"],

    marker="o",

    label="Observed load factor"

)

plt.plot(

    system_df["month"],

    system_df["qualified_load_factor"],

    marker="s",

    linestyle="--",

    label="Coverage-qualified load factor"

)

plt.title(
    "Monthly System Load Factor"
)

plt.xlabel("Month")
plt.ylabel("Load Factor")

plt.ylim(0, 1.05)
plt.xticks(rotation=45)
plt.legend()

save_figure(
    "08_system_load_factor.png"
)


# ==========================================
# 14. SAVE COMPLETION SUMMARY
# ==========================================

print("\n--- OUTPUT LOCATIONS ---")

print("Interval datasets:", INTERVAL_DIR)

print("Statistics:", STATS_DIR)

print("Figures:", FIG_DIR)

con.close()

print(
    "\nCOINCIDENT DEMAND ANALYSIS COMPLETED."
)