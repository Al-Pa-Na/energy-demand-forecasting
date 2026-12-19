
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

DATA_DIR = Path("data/processed/load_survey")

TRAIN_PATH = (
    DATA_DIR / "train" /
    "feeder_load_survey" / "*.parquet"
)

VAL_PATH = (
    DATA_DIR / "val" /
    "feeder_load_survey" / "*.parquet"
)

STATS_DIR = Path("outputs/analysis_reports/statistics")
FIG_DIR = Path("outputs/analysis_reports/figures")

STATS_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

con = duckdb.connect()

con.execute("SET memory_limit = '2GB'")
con.execute("SET threads = 2")
con.execute("SET preserve_insertion_order = false")

sns.set_theme(style="whitegrid")


# ==========================================
# 2. LOAD DATA
# ==========================================

print("\nLoading processed datasets...")

con.read_parquet(
    TRAIN_PATH.as_posix()
).create_view("train_data")

con.read_parquet(
    VAL_PATH.as_posix()
).create_view("val_data")

con.execute("""
    CREATE VIEW combined_data AS

    SELECT
        'train' AS dataset_split,
        METER_CODE AS meter_code,
        INTERVAL_END_TIME AS interval_end,
        "Int-kWh-I" AS raw_y

    FROM train_data

    UNION ALL

    SELECT
        'val' AS dataset_split,
        METER_CODE AS meter_code,
        INTERVAL_END_TIME AS interval_end,
        "Int-kWh-I" AS raw_y

    FROM val_data
""")

con.execute("""
    CREATE VIEW temporal_data AS

    WITH base AS (

        SELECT
            dataset_split,
            meter_code,

            interval_end - INTERVAL '15 minutes'
                AS t,

            CASE
                WHEN isfinite(raw_y)
                THEN raw_y
                ELSE NULL
            END AS y

        FROM combined_data
    )

    SELECT
        *,

        CAST(t AS DATE) AS day,

        DATE_TRUNC('month', t) AS month_start,

        ISODOW(t)::INTEGER AS day_of_week,

        EXTRACT(HOUR FROM t)::INTEGER AS hour,

        EXTRACT(HOUR FROM t)::INTEGER * 4
        +
        FLOOR(
            EXTRACT(MINUTE FROM t) / 15
        )::INTEGER AS slot,

        CASE
            WHEN ISODOW(t) >= 6
            THEN 'Weekend'
            ELSE 'Weekday'
        END AS day_type

    FROM base

    WHERE t >= TIMESTAMP '2025-10-01 00:00:00'
      AND t <  TIMESTAMP '2026-10-01 00:00:00'
""")

print("Datasets loaded successfully.")


# ==========================================
# 3. HELPER FUNCTIONS
# ==========================================

def save_figure(filename):

    plt.tight_layout()

    plt.savefig(
        FIG_DIR / filename,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()


def format_slot(slot):

    slot = int(slot)

    hour = slot // 4
    minute = (slot % 4) * 15

    return f"{hour:02d}:{minute:02d}"


def set_time_axis():

    ticks = np.arange(0, 96, 8)

    plt.xticks(
        ticks,
        [format_slot(s) for s in ticks],
        rotation=45
    )


# ==========================================
# 4. 15-MINUTE TEMPORAL PROFILE
# ==========================================

print("\nCalculating 15-minute temporal profiles...")

profile = con.execute("""
    SELECT
        dataset_split,
        day_of_week,
        day_type,
        slot,

        COUNT(y) AS valid_count,
        SUM(y) AS total_energy

    FROM temporal_data

    GROUP BY
        dataset_split,
        day_of_week,
        day_type,
        slot

    ORDER BY
        dataset_split,
        day_of_week,
        slot
""").fetchdf()

intraday = (
    profile.groupby(
        ["dataset_split", "slot"],
        as_index=False
    )
    .agg(
        valid_count=("valid_count", "sum"),
        total_energy=("total_energy", "sum")
    )
)

intraday["mean_energy"] = (
    intraday["total_energy"]
    /
    intraday["valid_count"].replace(0, np.nan)
)

intraday.to_csv(
    STATS_DIR / "intraday_profile.csv",
    index=False
)

plt.figure(figsize=(12, 6))

for split, group in intraday.groupby(
    "dataset_split"
):

    plt.plot(
        group["slot"],
        group["mean_energy"],
        label=split.capitalize(),
        linestyle="--" if split == "val" else "-"
    )

set_time_axis()

plt.xlabel("Time of day (IST)")
plt.ylabel("Mean energy per 15-minute reading (kWh)")
plt.title("Average 24-Hour Consumption Profile")
plt.legend()

save_figure("temporal_intraday_profile.png")


# ==========================================
# 5. WEEKDAY VS WEEKEND
# ==========================================

print("\nAnalyzing weekday and weekend patterns...")

weekday_weekend = (
    profile.groupby(
        ["dataset_split", "day_type", "slot"],
        as_index=False
    )
    .agg(
        valid_count=("valid_count", "sum"),
        total_energy=("total_energy", "sum")
    )
)

weekday_weekend["mean_energy"] = (
    weekday_weekend["total_energy"]
    /
    weekday_weekend["valid_count"].replace(
        0, np.nan
    )
)

weekday_weekend.to_csv(
    STATS_DIR / "weekday_weekend_profile.csv",
    index=False
)

weekday_train = weekday_weekend[
    weekday_weekend["dataset_split"] == "train"
]

plt.figure(figsize=(12, 6))

for day_type, group in weekday_train.groupby(
    "day_type"
):

    plt.plot(
        group["slot"],
        group["mean_energy"],
        label=day_type
    )

set_time_axis()

plt.xlabel("Time of day (IST)")
plt.ylabel("Mean energy per reading (kWh)")
plt.title("Weekday vs Weekend Consumption — Training")
plt.legend()

save_figure("temporal_weekday_weekend.png")


# ==========================================
# 6. HOURLY ANALYSIS
# ==========================================

print("\nCalculating hourly consumption profiles...")

profile["hour"] = profile["slot"] // 4

hourly = (
    profile.groupby(
        ["dataset_split", "hour"],
        as_index=False
    )
    .agg(
        valid_count=("valid_count", "sum"),
        total_energy=("total_energy", "sum")
    )
)

hourly["mean_energy"] = (
    hourly["total_energy"]
    /
    hourly["valid_count"].replace(0, np.nan)
)

hourly.to_csv(
    STATS_DIR / "hourly_profile.csv",
    index=False
)

hourly_train = hourly[
    hourly["dataset_split"] == "train"
]

plt.figure(figsize=(12, 6))

plt.bar(
    hourly_train["hour"],
    hourly_train["mean_energy"],
    color="steelblue"
)

plt.xticks(range(24))

plt.xlabel("Hour of day (IST)")
plt.ylabel("Mean energy per 15-minute reading (kWh)")
plt.title("Hourly Consumption Profile — Training")

save_figure("temporal_hourly_profile.png")


# ==========================================
# 7. DAY-OF-WEEK VS HOUR HEATMAP
# ==========================================

print("\nGenerating day-of-week heatmap...")

heatmap_data = (
    profile[
        profile["dataset_split"] == "train"
    ]
    .groupby(
        ["day_of_week", "hour"],
        as_index=False
    )
    .agg(
        valid_count=("valid_count", "sum"),
        total_energy=("total_energy", "sum")
    )
)

heatmap_data["mean_energy"] = (
    heatmap_data["total_energy"]
    /
    heatmap_data["valid_count"].replace(
        0, np.nan
    )
)

heatmap_matrix = heatmap_data.pivot(
    index="day_of_week",
    columns="hour",
    values="mean_energy"
)

heatmap_matrix = heatmap_matrix.reindex(
    index=range(1, 8),
    columns=range(24)
)

heatmap_matrix.index = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday"
]

plt.figure(figsize=(16, 6))

sns.heatmap(
    heatmap_matrix,
    cmap="YlOrRd",
    cbar_kws={
        "label": "Mean energy per reading (kWh)"
    }
)

plt.xlabel("Hour of day (IST)")
plt.ylabel("Day of week")

plt.title(
    "Day-of-Week vs Hour Consumption Heatmap"
)

save_figure("temporal_weekday_hour_heatmap.png")


# ==========================================
# 8. DAILY FEEDER ANALYSIS
# ==========================================

print("\nCalculating daily feeder statistics...")

daily_feeder = con.execute("""
    SELECT
        dataset_split,
        meter_code,
        day,

        COUNT(*) AS total_records,

        COUNT(y) AS valid_records,

        COUNT(DISTINCT slot)
            AS unique_slots,

        SUM(y) AS daily_energy,

        MAX(y) AS daily_peak,

        ARG_MAX(
            slot,
            y ORDER BY slot ASC
        ) AS peak_slot

    FROM temporal_data

    GROUP BY
        dataset_split,
        meter_code,
        day

    ORDER BY
        dataset_split,
        meter_code,
        day
""").fetchdf()

daily_feeder["day"] = pd.to_datetime(
    daily_feeder["day"]
)

daily_feeder["complete_day"] = (
    (daily_feeder["total_records"] == 96)
    &
    (daily_feeder["valid_records"] == 96)
    &
    (daily_feeder["unique_slots"] == 96)
)

daily_feeder["month_start"] = (
    daily_feeder["day"]
    .dt.to_period("M")
    .dt.to_timestamp()
)

print(
    "Observed feeder-days:",
    len(daily_feeder)
)

print(
    "Complete feeder-days:",
    daily_feeder["complete_day"].sum()
)

complete_days = daily_feeder[
    daily_feeder["complete_day"]
].copy()


# ==========================================
# 9. DAILY CONSUMPTION AND ROLLING AVERAGE
# ==========================================

print("\nCalculating daily consumption trends...")

daily_stats = (
    complete_days.groupby(
        ["dataset_split", "day"],
        as_index=False
    )
    .agg(
        complete_feeders=("meter_code", "nunique"),
        mean_daily_energy=("daily_energy", "mean"),
        median_daily_energy=("daily_energy", "median")
    )
)

daily_stats = daily_stats.sort_values("day")

rolling_parts = []

for split, group in daily_stats.groupby(
    "dataset_split"
):

    group = group.set_index("day").sort_index()

    group["rolling_7day_mean"] = (
        group["mean_daily_energy"]
        .rolling("7D", min_periods=7)
        .mean()
    )

    rolling_parts.append(
        group.reset_index()
    )

daily_stats = pd.concat(
    rolling_parts,
    ignore_index=True
)

daily_stats.to_csv(
    STATS_DIR / "daily_consumption_statistics.csv",
    index=False
)

plt.figure(figsize=(15, 6))

for split, group in daily_stats.groupby(
    "dataset_split"
):

    plt.plot(
        group["day"],
        group["mean_daily_energy"],
        alpha=0.25,
        label=f"{split} daily"
    )

    plt.plot(
        group["day"],
        group["rolling_7day_mean"],
        linewidth=2,
        label=f"{split} 7-day rolling mean"
    )

plt.xlabel("Date")
plt.ylabel("Mean daily energy per complete feeder (kWh)")
plt.title("Daily Consumption and 7-Day Rolling Average")
plt.legend()

save_figure("temporal_daily_rolling_average.png")


# ==========================================
# 10. MONTHLY COVERAGE ANALYSIS
# ==========================================

print("\nCalculating monthly reporting coverage...")

monthly = (
    daily_feeder.groupby(
        ["dataset_split", "month_start"],
        as_index=False
    )
    .agg(
        reporting_feeders=("meter_code", "nunique"),
        observed_records=("total_records", "sum"),
        valid_records=("valid_records", "sum"),
        observed_feeder_days=("day", "size"),
        complete_feeder_days=("complete_day", "sum")
    )
)

monthly["calendar_days"] = (
    monthly["month_start"].dt.days_in_month
)

monthly["expected_records_observed_feeders"] = (
    monthly["reporting_feeders"]
    *
    monthly["calendar_days"]
    *
    96
)

monthly["coverage_percentage"] = (
    100
    *
    monthly["valid_records"]
    /
    monthly["expected_records_observed_feeders"]
)


# ==========================================
# 11. COVERAGE-NORMALIZED MONTHLY TRENDS
# ==========================================

print("\nCalculating normalized monthly trends...")

monthly_complete = (
    complete_days.groupby(
        ["dataset_split", "month_start"],
        as_index=False
    )
    .agg(
        mean_daily_energy=("daily_energy", "mean"),
        median_daily_energy=("daily_energy", "median")
    )
)

monthly = monthly.merge(
    monthly_complete,
    on=["dataset_split", "month_start"],
    how="left"
)

# Calculate each feeder's average complete-day
# consumption within each month.

feeder_monthly = (
    complete_days.groupby(
        [
            "dataset_split",
            "meter_code",
            "month_start"
        ],
        as_index=False
    )
    .agg(
        complete_days=("day", "size"),
        mean_daily_energy=("daily_energy", "mean")
    )
)

feeder_monthly["calendar_days"] = (
    feeder_monthly["month_start"]
    .dt.days_in_month
)

feeder_monthly["complete_day_ratio"] = (
    feeder_monthly["complete_days"]
    /
    feeder_monthly["calendar_days"]
)

# Select a consistent training feeder cohort
# with at least 80% complete days in every
# training month.

train_feeder_monthly = feeder_monthly[
    feeder_monthly["dataset_split"] == "train"
].copy()

eligible_months = train_feeder_monthly[
    train_feeder_monthly[
        "complete_day_ratio"
    ] >= 0.80
]

required_months = monthly[
    monthly["dataset_split"] == "train"
]["month_start"].nunique()

eligible_counts = (
    eligible_months.groupby("meter_code")
    ["month_start"]
    .nunique()
)

common_feeders = eligible_counts[
    eligible_counts == required_months
].index

print(
    "Consistent training feeder cohort:",
    len(common_feeders)
)

fixed_cohort = train_feeder_monthly[
    train_feeder_monthly["meter_code"]
    .isin(common_feeders)
]

fixed_monthly = (
    fixed_cohort.groupby(
        "month_start",
        as_index=False
    )
    .agg(
        fixed_cohort_feeders=("meter_code", "nunique"),
        fixed_cohort_mean=("mean_daily_energy", "mean")
    )
)

monthly = monthly.merge(
    fixed_monthly,
    on="month_start",
    how="left"
)

monthly = monthly.sort_values("month_start")

monthly.to_csv(
    STATS_DIR / "monthly_temporal_statistics.csv",
    index=False
)

print("\n--- MONTHLY TEMPORAL STATISTICS ---")

print(
    monthly[
        [
            "dataset_split",
            "month_start",
            "reporting_feeders",
            "coverage_percentage",
            "complete_feeder_days",
            "mean_daily_energy",
            "fixed_cohort_mean"
        ]
    ].round(4).to_string(index=False)
)

plt.figure(figsize=(13, 6))

for split, group in monthly.groupby(
    "dataset_split"
):

    plt.plot(
        group["month_start"],
        group["mean_daily_energy"],
        marker="o",
        label=f"{split}: complete feeder-days"
    )

if not fixed_monthly.empty:

    plt.plot(
        fixed_monthly["month_start"],
        fixed_monthly["fixed_cohort_mean"],
        marker="s",
        linestyle="--",
        label="Consistent training feeder cohort"
    )

plt.xticks(rotation=45)

plt.xlabel("Month")
plt.ylabel("Average daily energy per feeder (kWh)")
plt.title("Coverage-Aware Monthly Consumption Trend")
plt.legend()

save_figure("temporal_monthly_consumption.png")


# ==========================================
# 12. MONTHLY COVERAGE VISUALIZATION
# ==========================================

plt.figure(figsize=(13, 6))

plt.bar(
    monthly["month_start"].dt.strftime("%b %Y"),
    monthly["coverage_percentage"],
    color="steelblue"
)

plt.axhline(
    100,
    linestyle="--",
    color="red",
    label="Full calendar coverage"
)

plt.xticks(rotation=45)

plt.xlabel("Month")
plt.ylabel("Reporting coverage (%)")
plt.title("Monthly Coverage of Observed Feeders")
plt.legend()

save_figure("temporal_monthly_coverage.png")


# ==========================================
# 13. DAILY PEAK TIMING ANALYSIS
# ==========================================

print("\nAnalyzing daily peak timing...")

peak_data = complete_days[
    complete_days["daily_peak"] > 0
].copy()

peak_data["peak_hour"] = (
    peak_data["peak_slot"].astype(int) // 4
)

peak_distribution = (
    peak_data.groupby(
        ["dataset_split", "peak_hour"],
        as_index=False
    )
    .size()
    .rename(columns={"size": "peak_count"})
)

peak_distribution["peak_percentage"] = (
    100
    *
    peak_distribution["peak_count"]
    /
    peak_distribution.groupby(
        "dataset_split"
    )["peak_count"].transform("sum")
)

peak_distribution.to_csv(
    STATS_DIR / "daily_peak_timing.csv",
    index=False
)

peak_train = peak_distribution[
    peak_distribution["dataset_split"] == "train"
]

plt.figure(figsize=(12, 6))

plt.bar(
    peak_train["peak_hour"],
    peak_train["peak_percentage"],
    color="coral"
)

plt.xticks(range(24))

plt.xlabel("Peak consumption hour (IST)")
plt.ylabel("Percentage of complete nonzero feeder-days")
plt.title("Distribution of Daily Feeder Peak Timings")

save_figure("temporal_daily_peak_timing.png")


# ==========================================
# 14. REPRESENTATIVE FEEDER PROFILES
# ==========================================

print("\nSelecting representative training feeders...")

feeder_summary = (
    complete_days[
        complete_days["dataset_split"] == "train"
    ]
    .groupby("meter_code", as_index=False)
    .agg(
        complete_days=("day", "size"),
        mean_daily_energy=("daily_energy", "mean")
    )
)

# Require at least 180 complete training days.

feeder_summary = feeder_summary[
    feeder_summary["complete_days"] >= 180
].sort_values("mean_daily_energy")

if not feeder_summary.empty:

    positions = [
        int((len(feeder_summary) - 1) * q)
        for q in [0.10, 0.50, 0.90]
    ]

    selected = (
        feeder_summary.iloc[positions]
        .drop_duplicates("meter_code")
        .reset_index(drop=True)
    )

    selected["profile_label"] = [
        f"Feeder {i + 1}"
        for i in range(len(selected))
    ]

    selected.to_csv(
        STATS_DIR / "representative_feeders.csv",
        index=False
    )

    con.register(
        "selected_feeders",
        selected[
            ["meter_code", "profile_label"]
        ]
    )

    feeder_profiles = con.execute("""
        SELECT
            s.profile_label,
            t.slot,
            AVG(t.y) AS mean_energy,
            COUNT(t.y) AS valid_count

        FROM temporal_data t

        INNER JOIN selected_feeders s
            ON t.meter_code = s.meter_code

        WHERE t.dataset_split = 'train'

        GROUP BY
            s.profile_label,
            t.slot

        ORDER BY
            s.profile_label,
            t.slot
    """).fetchdf()

    feeder_profiles.to_csv(
        STATS_DIR / "representative_feeder_profiles.csv",
        index=False
    )

    plt.figure(figsize=(12, 6))

    for label, group in feeder_profiles.groupby(
        "profile_label"
    ):

        plt.plot(
            group["slot"],
            group["mean_energy"],
            label=label
        )

    set_time_axis()

    plt.xlabel("Time of day (IST)")
    plt.ylabel("Mean energy per reading (kWh)")
    plt.title("Representative Feeder Load Profiles")
    plt.legend()

    save_figure("temporal_feeder_profiles.png")

else:

    print(
        "No feeders met the 180 complete-day "
        "selection requirement."
    )


# ==========================================
# 15. SUMMARY OF IMPORTANT FINDINGS
# ==========================================

print("\n--- TEMPORAL ANALYSIS SUMMARY ---")

train_intraday = intraday[
    intraday["dataset_split"] == "train"
].dropna(subset=["mean_energy"])

peak_row = train_intraday.loc[
    train_intraday["mean_energy"].idxmax()
]

minimum_row = train_intraday.loc[
    train_intraday["mean_energy"].idxmin()
]

print(
    "Average profile peak time:",
    format_slot(peak_row["slot"])
)

print(
    "Average profile peak consumption:",
    round(peak_row["mean_energy"], 4)
)

print(
    "Average profile minimum time:",
    format_slot(minimum_row["slot"])
)

print(
    "Average profile minimum consumption:",
    round(minimum_row["mean_energy"], 4)
)

if not peak_train.empty:

    common_peak = peak_train.loc[
        peak_train["peak_percentage"].idxmax()
    ]

    print(
        "Most common individual daily peak hour:",
        int(common_peak["peak_hour"])
    )

    print(
        "Percentage of feeder-days peaking "
        "during this hour:",
        round(common_peak["peak_percentage"], 2)
    )

print("\n========================================")
print("TASK 2.2 PROCESSING COMPLETE")
print("========================================")

print("Statistics saved to:", STATS_DIR)
print("Figures saved to:", FIG_DIR)

con.close()
