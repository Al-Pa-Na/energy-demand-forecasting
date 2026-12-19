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

INTERVAL_DIR = Path(
    "data/processed/operational_features/hierarchy_intervals"
)

DAILY_DIR = Path(
    "data/processed/operational_features/daily_peak_statistics"
)

STATS_DIR = Path("outputs/operational_analysis/statistics")
FIG_DIR = Path("outputs/operational_analysis/figures")

DAILY_DIR.mkdir(parents=True, exist_ok=True)
STATS_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Int-kWh-I"

INTERVAL_MINUTES = 15
INTERVAL_HOURS = 0.25
INTERVALS_PER_DAY = 96

MIN_INTERVAL_COVERAGE = 90.0
MIN_DAILY_COVERAGE = 90.0

MIN_DAILY_INTERVALS = int(
    np.ceil(
        INTERVALS_PER_DAY
        * MIN_DAILY_COVERAGE / 100
    )
)

PEAK_DURATION_THRESHOLD = 0.90

GROUP_KEYS = """
    hierarchy_level,
    circle,
    division,
    substation,
    METER_CODE
"""

con = duckdb.connect()

con.execute("SET memory_limit = '2GB'")
con.execute("SET threads = 1")
con.execute("SET preserve_insertion_order = false")

sns.set_theme(style="whitegrid")

print("\n--- CONFIGURATION ---")

print("Target:", TARGET)
print("Memory limit: 2GB")
print("Threads: 1")
print("Expected daily intervals:", INTERVALS_PER_DAY)
print("Minimum interval coverage:", MIN_INTERVAL_COVERAGE)
print("Minimum qualified daily intervals:", MIN_DAILY_INTERVALS)

print(
    "Peak duration threshold:",
    PEAK_DURATION_THRESHOLD * 100,
    "%"
)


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
# 3. PREPARE HISTORICAL MONTHS
# ==========================================

months = pd.date_range(

    start="2025-10-01",

    end="2026-09-01",

    freq="MS"

)

print("\nHistorical months:", len(months))


# ==========================================
# 4. PREPARE HIERARCHY DATA
# ==========================================

def hierarchy_source(month_label):

    path = (

        INTERVAL_DIR

        / f"{month_label}.parquet"

    )

    if not path.exists():

        raise FileNotFoundError(
            f"Missing hierarchy interval file: {path}"
        )

    return f"""

        SELECT

            interval_time,

            hierarchy_level,

            circle,

            division,

            substation,

            CAST(NULL AS VARCHAR)
                AS METER_CODE,

            reporting_feeders,

            coverage_percentage,

            recorded_demand_kw_equivalent
                AS demand

        FROM read_parquet(
            '{path.as_posix()}'
        )

    """


# ==========================================
# 5. PREPARE FEEDER DATA
# ==========================================

def feeder_source(month):

    start_date = month.strftime(
        "%Y-%m-%d"
    )

    end_date = (

        month + pd.offsets.MonthBegin(1)

    ).strftime("%Y-%m-%d")

    path = (

        TRAIN_PATH

        if month < pd.Timestamp("2026-08-01")

        else VAL_PATH

    )

    return f"""

        SELECT

            INTERVAL_START_TIME
                AS interval_time,

            'feeder'
                AS hierarchy_level,

            circle,

            division,

            substation,

            METER_CODE,

            1 AS reporting_feeders,

            100.0 AS coverage_percentage,

            "{TARGET}" / {INTERVAL_HOURS}
                AS demand

        FROM read_parquet('{path}')

        WHERE

            INTERVAL_START_TIME >=
                TIMESTAMP '{start_date}'

            AND INTERVAL_START_TIME <
                TIMESTAMP '{end_date}'

            AND "{TARGET}" IS NOT NULL

            AND isfinite("{TARGET}")

    """


# ==========================================
# 6. DAILY PEAK ANALYSIS
# ==========================================

def calculate_daily_statistics(

    source_sql,

    output_path

):

    query = f"""

        WITH source_data AS (

            {source_sql}

        ),

        load_data AS (

            SELECT

                *,

                CAST(interval_time AS DATE)
                    AS day

            FROM source_data

        ),

        previous_readings AS (

            SELECT

                *,

                LAG(interval_time) OVER w
                    AS previous_time,

                LAG(demand) OVER w
                    AS previous_demand,

                LAG(coverage_percentage) OVER w
                    AS previous_coverage,

                LAG(reporting_feeders) OVER w
                    AS previous_reporting_feeders

            FROM load_data

            WINDOW w AS (

                PARTITION BY {GROUP_KEYS}

                ORDER BY interval_time

            )

        ),

        ramp_data AS (

            SELECT

                *,

                CASE

                    WHEN interval_time - previous_time
                        = INTERVAL '15 minutes'

                    AND coverage_percentage
                        >= {MIN_INTERVAL_COVERAGE}

                    AND previous_coverage
                        >= {MIN_INTERVAL_COVERAGE}

                    AND reporting_feeders
                        = previous_reporting_feeders

                    THEN demand - previous_demand

                    ELSE NULL

                END AS ramp_change

            FROM previous_readings

        ),

        daily_peak_reference AS (

            SELECT

                *,

                MAX(

                    CASE

                        WHEN coverage_percentage
                            >= {MIN_INTERVAL_COVERAGE}

                        THEN demand

                        ELSE NULL

                    END

                ) OVER (

                    PARTITION BY

                        {GROUP_KEYS},

                        day

                ) AS daily_qualified_peak

            FROM ramp_data

        ),

        daily_summary AS (

            SELECT

                {GROUP_KEYS},

                day,

                COUNT(*)
                    AS observed_intervals,

                COUNT(*) FILTER (

                    WHERE coverage_percentage
                        >= {MIN_INTERVAL_COVERAGE}

                ) AS qualified_intervals,

                AVG(coverage_percentage)
                    AS mean_interval_coverage,

                AVG(demand)
                    AS observed_mean_demand,

                MAX(demand)
                    AS observed_peak_demand,

                ARG_MAX(

                    interval_time,

                    demand

                    ORDER BY interval_time

                ) AS observed_peak_time,

                ARG_MAX(

                    coverage_percentage,

                    demand

                    ORDER BY interval_time

                ) AS coverage_at_observed_peak,

                AVG(demand) FILTER (

                    WHERE coverage_percentage
                        >= {MIN_INTERVAL_COVERAGE}

                ) AS qualified_mean_demand,

                MAX(demand) FILTER (

                    WHERE coverage_percentage
                        >= {MIN_INTERVAL_COVERAGE}

                ) AS qualified_peak_demand,

                ARG_MAX(

                    interval_time,

                    demand

                    ORDER BY interval_time

                ) FILTER (

                    WHERE coverage_percentage
                        >= {MIN_INTERVAL_COVERAGE}

                ) AS qualified_peak_time,

                COUNT(*) FILTER (

                    WHERE daily_qualified_peak > 0

                    AND coverage_percentage
                        >= {MIN_INTERVAL_COVERAGE}

                    AND demand >=

                        {PEAK_DURATION_THRESHOLD}

                        * daily_qualified_peak

                ) AS near_peak_intervals,

                COUNT(ramp_change)
                    AS valid_ramp_pairs,

                MAX(ramp_change) FILTER (

                    WHERE ramp_change > 0

                ) AS maximum_ramp_up,

                MIN(ramp_change) FILTER (

                    WHERE ramp_change < 0

                ) AS maximum_ramp_down,

                AVG(ABS(ramp_change))
                    AS mean_absolute_ramp

            FROM daily_peak_reference

            GROUP BY

                {GROUP_KEYS},

                day

        )

        SELECT

            *,

            100.0 * observed_intervals
                / {INTERVALS_PER_DAY}
                AS daily_observed_percentage,

            100.0 * qualified_intervals
                / {INTERVALS_PER_DAY}
                AS daily_qualified_percentage,

            qualified_intervals
                >= {MIN_DAILY_INTERVALS}
                AS reliable_day,

            CASE

                WHEN qualified_intervals
                    >= {MIN_DAILY_INTERVALS}

                THEN qualified_peak_demand

                ELSE NULL

            END AS reliable_peak_demand,

            CASE

                WHEN qualified_intervals
                    >= {MIN_DAILY_INTERVALS}

                THEN qualified_peak_time

                ELSE NULL

            END AS reliable_peak_time,

            CASE

                WHEN qualified_intervals
                    >= {MIN_DAILY_INTERVALS}

                    AND qualified_peak_demand > 0

                THEN near_peak_intervals
                    * {INTERVAL_HOURS}

                ELSE NULL

            END AS peak_duration_hours,

            CASE

                WHEN qualified_intervals
                    >= {MIN_DAILY_INTERVALS}

                    AND qualified_peak_demand > 0

                THEN qualified_mean_demand
                    / qualified_peak_demand

                ELSE NULL

            END AS daily_load_factor

        FROM daily_summary

    """

    con.execute(f"""

        COPY (

            {query}

        )

        TO '{output_path.as_posix()}'

        (

            FORMAT PARQUET,

            COMPRESSION ZSTD

        )

    """)


# ==========================================
# 7. DAILY OUTPUT VALIDATION
# ==========================================

def validate_daily_output(path):

    summary = con.execute(f"""

        SELECT

            COUNT(*) AS daily_rows,

            SUM(observed_intervals)
                AS source_intervals,

            COUNT(*) FILTER (

                WHERE observed_intervals
                    > {INTERVALS_PER_DAY}

                OR qualified_intervals
                    > observed_intervals

            ) AS invalid_interval_counts,

            COUNT(*) FILTER (

                WHERE reliable_day

                AND reliable_peak_demand IS NULL

            ) AS missing_reliable_peaks,

            COUNT(*) FILTER (

                WHERE qualified_peak_demand
                    > observed_peak_demand

            ) AS invalid_peak_values,

            COUNT(*) FILTER (

                WHERE daily_load_factor < 0

                OR daily_load_factor > 1.000001

            ) AS invalid_load_factors,

            COUNT(*) FILTER (

                WHERE peak_duration_hours > 24

                OR peak_duration_hours < 0

            ) AS invalid_peak_durations,

            COUNT(*) FILTER (

                WHERE reliable_day

            ) AS reliable_days

        FROM read_parquet(
            '{path.as_posix()}'
        )

    """).df().iloc[0]

    invalid_columns = [

        "invalid_interval_counts",

        "missing_reliable_peaks",

        "invalid_peak_values",

        "invalid_load_factors",

        "invalid_peak_durations"

    ]

    invalid_total = summary[
        invalid_columns
    ].sum()

    print(
        "Daily summary rows:",
        f"{int(summary['daily_rows']):,}"
    )

    print(
        "Reliable group-days:",
        f"{int(summary['reliable_days']):,}"
    )

    print(
        "Invalid interval counts:",
        int(summary["invalid_interval_counts"])
    )

    print(
        "Invalid peak values:",
        int(summary["invalid_peak_values"])
    )

    print(
        "Invalid load factors:",
        int(summary["invalid_load_factors"])
    )

    print(
        "Invalid peak durations:",
        int(summary["invalid_peak_durations"])
    )

    if invalid_total > 0:

        raise ValueError(
            "Daily peak validation failed."
        )

    print("Daily peak validation: PASS")

    return summary


# ==========================================
# 8. PROCESS ALL MONTHS
# ==========================================

audit_results = []

for month in months:

    month_label = month.strftime("%Y-%m")

    print(
        f"\n--- PROCESSING {month_label} ---"
    )

    sources = {

        "hierarchy":
            hierarchy_source(month_label),

        "feeder":
            feeder_source(month)

    }

    for source_name, source_sql in sources.items():

        print(
            f"\nAnalyzing {source_name} daily peaks..."
        )

        output_path = (

            DAILY_DIR

            / f"{month_label}_{source_name}.parquet"

        )

        calculate_daily_statistics(

            source_sql,

            output_path

        )

        audit = validate_daily_output(
            output_path
        ).to_dict()

        audit["month"] = month_label
        audit["source"] = source_name
        audit["status"] = "PASS"

        audit_results.append(audit)

        print(
            "Saved:",
            output_path.name
        )

    print(
        f"\n{month_label} completed."
    )


# ==========================================
# 9. SAVE VALIDATION AUDIT
# ==========================================

audit_df = pd.DataFrame(
    audit_results
)

audit_df.to_csv(

    STATS_DIR
    / "daily_peak_validation.csv",

    index=False

)

print("\n--- VALIDATION SUMMARY ---")

print(
    audit_df["status"].value_counts()
)


# ==========================================
# 10. LOAD GENERATED DAILY STATISTICS
# ==========================================

daily_glob = (

    DAILY_DIR / "*.parquet"

).as_posix()

con.execute(f"""

    CREATE OR REPLACE VIEW daily_statistics AS

    SELECT *

    FROM read_parquet('{daily_glob}')

    WHERE day >= DATE '2025-10-01'

      AND day < DATE '2026-10-01'

""")


# ==========================================
# 11. MONTHLY PEAK REPORT
# ==========================================

print("\nGenerating monthly peak reports...")

peak_report = con.execute(f"""

    SELECT

        DATE_TRUNC('month', day)
            AS month,

        {GROUP_KEYS},

        COUNT(*)
            AS observed_days,

        COUNT(*) FILTER (

            WHERE reliable_day

        ) AS reliable_days,

        AVG(daily_qualified_percentage)
            AS mean_daily_qualified_percentage,

        MAX(observed_peak_demand)
            AS maximum_observed_daily_peak,

        MAX(reliable_peak_demand)
            AS maximum_reliable_daily_peak,

        ARG_MAX(

            reliable_peak_time,

            reliable_peak_demand

            ORDER BY reliable_peak_time

        ) AS maximum_reliable_peak_time,

        AVG(reliable_peak_demand)
            AS average_reliable_daily_peak,

        AVG(peak_duration_hours)
            AS average_peak_duration_hours,

        AVG(daily_load_factor)
            AS average_daily_load_factor,

        MAX(maximum_ramp_up) FILTER (

            WHERE reliable_day

        ) AS maximum_ramp_up,

        MIN(maximum_ramp_down) FILTER (

            WHERE reliable_day

        ) AS maximum_ramp_down,

        SUM(valid_ramp_pairs)
            AS valid_ramp_pairs

    FROM daily_statistics

    GROUP BY ALL

    ORDER BY month, hierarchy_level

""").df()

peak_report["month"] = pd.to_datetime(
    peak_report["month"]
)

peak_report["calendar_days"] = (

    peak_report["month"]

    .dt.days_in_month

)

peak_report["reliable_day_percentage"] = (

    peak_report["reliable_days"]

    / peak_report["calendar_days"]

) * 100

peak_report.to_csv(

    STATS_DIR / "peak_demand_report.csv",

    index=False

)


# ==========================================
# 12. SYSTEM DAILY STATISTICS
# ==========================================

system_daily = con.execute("""

    SELECT *

    FROM daily_statistics

    WHERE hierarchy_level = 'system'

    ORDER BY day

""").df()

system_daily["day"] = pd.to_datetime(
    system_daily["day"]
)

system_daily.to_csv(

    STATS_DIR
    / "system_daily_peak_statistics.csv",

    index=False

)

reliable_system_days = system_daily[

    system_daily["reliable_day"]

].copy()

print("\n--- SYSTEM DAILY RELIABILITY ---")

print(
    "Observed system days:",
    len(system_daily)
)

print(
    "Reliable system days:",
    len(reliable_system_days)
)

print(
    "Unreliable observed system days:",

    len(system_daily)
    - len(reliable_system_days)

)


# ==========================================
# 13. HIGHEST RELIABLE DEMAND DAYS
# ==========================================

top_peak_days = reliable_system_days.nlargest(

    20,

    "reliable_peak_demand"

)

top_peak_days.to_csv(

    STATS_DIR
    / "highest_system_peak_days.csv",

    index=False

)

print("\n--- TOP 10 RELIABLE SYSTEM PEAK DAYS ---")

print(

    top_peak_days[
        [
            "day",

            "reliable_peak_demand",

            "reliable_peak_time",

            "daily_qualified_percentage",

            "peak_duration_hours"
        ]
    ].head(10).to_string(index=False)

)


# ==========================================
# 14. MONTHLY DAILY PEAK SUMMARY
# ==========================================

system_monthly = peak_report[

    peak_report["hierarchy_level"] == "system"

].copy()

print("\n--- MONTHLY DAILY PEAK SUMMARY ---")

print(

    system_monthly[
        [
            "month",

            "observed_days",

            "reliable_days",

            "reliable_day_percentage",

            "maximum_reliable_daily_peak",

            "average_peak_duration_hours",

            "maximum_ramp_up",

            "maximum_ramp_down"
        ]
    ].to_string(index=False)

)


# ==========================================
# 15. DAILY PEAK DEMAND PLOT
# ==========================================

print("\nGenerating visualizations...")

plt.figure(figsize=(15, 6))

plt.plot(

    system_daily["day"],

    system_daily["observed_peak_demand"],

    color="gray",

    alpha=0.5,

    label="Observed daily peak"

)

plt.scatter(

    reliable_system_days["day"],

    reliable_system_days["reliable_peak_demand"],

    s=12,

    color="steelblue",

    label="Reliable daily peak"

)

plt.title(
    "System Daily Peak Demand"
)

plt.xlabel("Date")

plt.ylabel(
    "Recorded demand (kW-equivalent)"
)

plt.legend()

save_figure(
    "09_system_daily_peak_demand.png"
)


# ==========================================
# 16. DAILY PEAK TIMING
# ==========================================

reliable_system_days["peak_hour"] = (

    pd.to_datetime(

        reliable_system_days[
            "reliable_peak_time"
        ]

    ).dt.hour

)

plt.figure(figsize=(12, 6))

sns.countplot(

    data=reliable_system_days,

    x="peak_hour",

    order=range(24),

    color="darkorange"

)

plt.title(
    "Reliable Daily Peak Timing Distribution"
)

plt.xlabel("Hour of Day (IST)")
plt.ylabel("Number of Days")

save_figure(
    "10_system_daily_peak_timing.png"
)


# ==========================================
# 17. PEAK DURATION DISTRIBUTION
# ==========================================

plt.figure(figsize=(12, 6))

sns.histplot(

    data=reliable_system_days,

    x="peak_duration_hours",

    bins=30,

    color="seagreen"

)

plt.title(
    "Daily Near-Peak Duration Distribution"
)

plt.xlabel(
    "Hours at or above 90% of daily qualified peak"
)

plt.ylabel("Number of Days")

save_figure(
    "11_system_peak_duration.png"
)


# ==========================================
# 18. DAILY MAXIMUM RAMP DISTRIBUTION
# ==========================================

fig, axes = plt.subplots(

    1,

    2,

    figsize=(14, 6)

)

sns.histplot(

    reliable_system_days[
        "maximum_ramp_up"
    ].dropna(),

    bins=30,

    color="indianred",

    ax=axes[0]

)

axes[0].set_title(
    "Daily Maximum Ramp-Up"
)

axes[0].set_xlabel(
    "Demand increase (kW-equivalent / 15 min)"
)

sns.histplot(

    reliable_system_days[
        "maximum_ramp_down"
    ].dropna(),

    bins=30,

    color="steelblue",

    ax=axes[1]

)

axes[1].set_title(
    "Daily Maximum Ramp-Down"
)

axes[1].set_xlabel(
    "Demand change (kW-equivalent / 15 min)"
)

save_figure(
    "12_system_daily_ramp_distribution.png"
)


# ==========================================
# 19. MONTHLY RELIABLE DAY COVERAGE
# ==========================================

system_monthly["month_label"] = (

    system_monthly["month"]

    .dt.strftime("%b %Y")

)

plt.figure(figsize=(13, 6))

sns.barplot(

    data=system_monthly,

    x="month_label",

    y="reliable_day_percentage",

    color="teal"

)

plt.title(
    "Monthly Percentage of Reliable System Days"
)

plt.xlabel("Month")

plt.ylabel(
    "Reliable Calendar Days (%)"
)

plt.ylim(0, 105)

plt.xticks(rotation=45)

save_figure(
    "13_system_reliable_days.png"
)


# ==========================================
# 20. FINAL SUMMARY
# ==========================================

print("\n--- DAILY PEAK ANALYSIS SUMMARY ---")

print(
    "Monthly hierarchy and feeder reports:",
    f"{len(peak_report):,}"
)

print(
    "Validation batches:",
    len(audit_df)
)

print("Daily datasets:", DAILY_DIR)

print("Statistics:", STATS_DIR)

print("Figures:", FIG_DIR)

con.close()

print(
    "\nDAILY PEAK ANALYSIS COMPLETED."
)