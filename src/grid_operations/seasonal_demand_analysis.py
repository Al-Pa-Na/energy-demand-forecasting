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

INTERVAL_DIR = Path(
    "data/processed/operational_features/hierarchy_intervals"
)

STATS_DIR = Path("outputs/operational_analysis/statistics")
FIG_DIR = Path("outputs/operational_analysis/figures")

STATS_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

CALENDAR_PATH = (
    STATS_DIR / "odisha_event_calendar.csv"
)

FEEDER_MONTHLY_PATH = (
    STATS_DIR / "feeder_monthly_load.csv"
)

TARGET = "Int-kWh-I"

START_DATE = pd.Timestamp("2025-10-01")

TRAIN_END = pd.Timestamp("2026-08-01")

FORECAST_START = pd.Timestamp("2026-10-01")

MIN_FEEDER_MONTHLY_COVERAGE = 90.0

MIN_INTERVAL_COVERAGE = 90.0

MIN_QUALIFIED_DAILY_INTERVALS = 87

MIN_TRAIN_MONTHS = 10

INTERVAL_HOURS = 0.25

SEASON_ORDER = [

    "winter",

    "summer",

    "monsoon",

    "post_monsoon"

]

SEASON_COLORS = {

    "winter": "steelblue",

    "summer": "darkorange",

    "monsoon": "seagreen",

    "post_monsoon": "mediumpurple"

}

con = duckdb.connect()

con.execute("SET memory_limit = '2GB'")
con.execute("SET threads = 1")
con.execute("SET preserve_insertion_order = false")

sns.set_theme(style="whitegrid")

print("\n--- CONFIGURATION ---")

print("Target:", TARGET)

print("Memory limit: 2GB")

print("Threads: 1")

print(
    "Minimum monthly feeder coverage:",
    MIN_FEEDER_MONTHLY_COVERAGE
)

print(
    "Minimum interval coverage:",
    MIN_INTERVAL_COVERAGE
)

print(
    "Minimum qualified daily intervals:",
    MIN_QUALIFIED_DAILY_INTERVALS
)


# ==========================================
# 2. HELPER FUNCTION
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
# 3. LOAD CALENDAR
# ==========================================

print("\n--- LOADING CALENDAR ---")

calendar_df = pd.read_csv(

    CALENDAR_PATH,

    parse_dates=["date"]

)

calendar_df = calendar_df[

    (

        calendar_df["date"] >= START_DATE

    )

    &

    (

        calendar_df["date"] < FORECAST_START

    )

].copy()

calendar_df["split"] = np.where(

    calendar_df["date"] < TRAIN_END,

    "train",

    "val"

)

calendar_df["day_type"] = np.where(

    calendar_df["is_weekend"] == 1,

    "weekend",

    "weekday"

)

calendar_df["normal_day"] = (

    (calendar_df["is_event_day"] == 0)

    &

    (calendar_df["is_pre_event_day"] == 0)

    &

    (calendar_df["is_post_event_day"] == 0)

    &

    (calendar_df["is_special_workday"] == 0)

)

print(
    "Historical calendar days:",
    len(calendar_df)
)

print(
    "Listed event days:",
    calendar_df["is_event_day"].sum()
)

print(
    "Normal calendar days:",
    calendar_df["normal_day"].sum()
)


# ==========================================
# 4. IDENTIFY FIXED FEEDER COHORT
# ==========================================

print("\n--- FIXED FEEDER COHORT ---")

feeder_monthly = pd.read_csv(

    FEEDER_MONTHLY_PATH,

    parse_dates=["month"]

)

feeder_train = feeder_monthly[

    feeder_monthly["split"] == "train"

].copy()

if feeder_train.duplicated(

    ["METER_CODE", "month"]

).any():

    raise ValueError(
        "Duplicate feeder-month records detected."
    )

cohort_summary = (

    feeder_train.groupby(

        "METER_CODE",

        as_index=False

    )

    .agg(

        observed_months=(

            "month",

            "nunique"

        ),

        minimum_monthly_coverage=(

            "coverage_percentage",

            "min"

        ),

        mean_monthly_coverage=(

            "coverage_percentage",

            "mean"

        ),

        circle_count=(

            "circle",

            "nunique"

        )

    )

)

cohort_summary["eligible"] = (

    (

        cohort_summary["observed_months"]

        == MIN_TRAIN_MONTHS

    )

    &

    (

        cohort_summary["minimum_monthly_coverage"]

        >= MIN_FEEDER_MONTHLY_COVERAGE

    )

    &

    (

        cohort_summary["circle_count"] == 1

    )

)

stable_feeders = cohort_summary[

    cohort_summary["eligible"]

].copy()

if stable_feeders.empty:

    raise ValueError(
        "No feeders satisfy fixed cohort requirements."
    )

feeder_metadata = feeder_train[

    [

        "METER_CODE",

        "circle"

    ]

].drop_duplicates()

# Only eligible feeders should participate
# in the one-to-one metadata join.

feeder_metadata = feeder_metadata[

    feeder_metadata["METER_CODE"].isin(

        stable_feeders["METER_CODE"]

    )

]

stable_feeders = stable_feeders.merge(

    feeder_metadata,

    on="METER_CODE",

    how="left",

    validate="one_to_one"

)

cohort_summary.to_csv(

    STATS_DIR
    / "seasonal_cohort_eligibility.csv",

    index=False

)

stable_feeders.to_csv(

    STATS_DIR
    / "fixed_seasonal_feeder_cohort.csv",

    index=False

)

print(

    "Training feeders:",

    len(cohort_summary)

)

print(

    "Eligible fixed-cohort feeders:",

    len(stable_feeders)

)

print(

    "Excluded feeders:",

    len(cohort_summary)
    - len(stable_feeders)

)

print(

    "Fixed cohort percentage:",

    round(

        len(stable_feeders)

        / len(cohort_summary)

        * 100,

        2

    )

)

print("\nFixed cohort feeders per circle:")

print(

    stable_feeders["circle"].value_counts()

)


# ==========================================
# 5. LOAD FULL NETWORK INTERVAL DATA
# ==========================================

print(
    "\n--- LOADING FULL NETWORK INTERVALS ---"
)

months = pd.date_range(

    "2025-10-01",

    "2026-09-01",

    freq="MS"

)

interval_files = [

    (

        INTERVAL_DIR

        / f"{month.strftime('%Y-%m')}.parquet"

    ).as_posix()

    for month in months

]

network_df = con.execute("""

    SELECT

        interval_time,

        hierarchy_level,

        circle,

        reporting_feeders,

        monthly_observed_feeders
            AS reference_feeders,

        coverage_percentage,

        recorded_demand_kw_equivalent
            AS demand

    FROM read_parquet(?)

    WHERE hierarchy_level IN (

        'system',

        'circle'

    )

""", [interval_files]).df()

network_df["panel"] = "full_network"

network_df["circle"] = (

    network_df["circle"]

    .fillna("ALL")

)

print(

    "Full network interval rows:",

    f"{len(network_df):,}"

)


# ==========================================
# 6. AGGREGATE FIXED FEEDER COHORT
# ==========================================

print(
    "\n--- AGGREGATING FIXED FEEDER COHORT ---"
)

con.register(

    "stable_feeder_ids",

    stable_feeders[

        [

            "METER_CODE",

            "circle"

        ]

    ]

)

fixed_df = con.execute(f"""

    SELECT

        f.INTERVAL_START_TIME
            AS interval_time,

        CASE GROUPING(f.circle)

            WHEN 1 THEN 'system'

            ELSE 'circle'

        END AS hierarchy_level,

        f.circle AS circle,

        COUNT(*) AS reporting_feeders,

        SUM(f."{TARGET}") / {INTERVAL_HOURS}
            AS demand

    FROM read_parquet('{TRAIN_PATH}') f

    INNER JOIN stable_feeder_ids s

        ON f.METER_CODE = s.METER_CODE

        AND f.circle = s.circle

    WHERE

        f.INTERVAL_START_TIME >=
            TIMESTAMP '2025-10-01'

        AND f.INTERVAL_START_TIME <
            TIMESTAMP '2026-08-01'

        AND f."{TARGET}" IS NOT NULL

        AND isfinite(f."{TARGET}")

    GROUP BY

        f.INTERVAL_START_TIME,

        ROLLUP(f.circle)

""").df()

con.unregister(
    "stable_feeder_ids"
)

fixed_df["circle"] = (

    fixed_df["circle"]

    .fillna("ALL")

)

fixed_circle_counts = (

    stable_feeders.groupby("circle")

    ["METER_CODE"]

    .nunique()

)

fixed_df["reference_feeders"] = (

    fixed_df["circle"]

    .map(fixed_circle_counts)

)

fixed_df.loc[

    fixed_df["hierarchy_level"] == "system",

    "reference_feeders"

] = len(stable_feeders)

fixed_df["coverage_percentage"] = (

    fixed_df["reporting_feeders"]

    / fixed_df["reference_feeders"]

    * 100

)

fixed_df["panel"] = "fixed_cohort"

print(

    "Fixed cohort interval rows:",

    f"{len(fixed_df):,}"

)


# ==========================================
# 7. COMBINE INTERVAL DATASETS
# ==========================================

print("\n--- COMBINING SEASONAL DATA ---")

interval_df = pd.concat(

    [

        network_df,

        fixed_df

    ],

    ignore_index=True

)

interval_df["interval_time"] = pd.to_datetime(

    interval_df["interval_time"]

)

interval_df["date"] = (

    interval_df["interval_time"]

    .dt.normalize()

)

interval_df["slot"] = (

    interval_df["interval_time"].dt.hour * 4

    +

    interval_df["interval_time"].dt.minute // 15

)

interval_df = interval_df.merge(

    calendar_df[

        [

            "date",

            "season",

            "split",

            "day_type",

            "normal_day",

            "is_event_day"

        ]

    ],

    on="date",

    how="left",

    validate="many_to_one"

)

if interval_df["season"].isna().any():

    raise ValueError(
        "Missing seasonal calendar information."
    )

if interval_df["reference_feeders"].isna().any():

    raise ValueError(
        "Missing reference feeder counts."
    )

if (

    interval_df["coverage_percentage"]

    > 100.000001

).any():

    raise ValueError(
        "Invalid interval coverage detected."
    )

if interval_df.duplicated(

    [

        "panel",

        "hierarchy_level",

        "circle",

        "interval_time"

    ]

).any():

    raise ValueError(
        "Duplicate interval records detected."
    )

interval_df["demand_per_reporting_feeder"] = (

    interval_df["demand"]

    / interval_df["reporting_feeders"]

)

interval_df["qualified_interval"] = (

    interval_df["coverage_percentage"]

    >= MIN_INTERVAL_COVERAGE

)

print(

    "Combined interval rows:",

    f"{len(interval_df):,}"

)

print(

    "Qualified interval rows:",

    f"{interval_df['qualified_interval'].sum():,}"

)

print("Interval validation: PASS")


# ==========================================
# 8. DAILY SEASONAL STATISTICS
# ==========================================

print(
    "\n--- CALCULATING DAILY SEASONAL STATISTICS ---"
)

daily_keys = [

    "panel",

    "hierarchy_level",

    "circle",

    "date",

    "season",

    "split",

    "day_type",

    "normal_day"

]

observed_daily = (

    interval_df.groupby(

        daily_keys,

        as_index=False

    )

    .agg(

        observed_intervals=(

            "demand",

            "count"

        )

    )

)

qualified_df = interval_df[

    interval_df["qualified_interval"]

].copy()

qualified_daily = (

    qualified_df.groupby(

        daily_keys,

        as_index=False

    )

    .agg(

        qualified_intervals=(

            "demand",

            "count"

        ),

        mean_daily_demand=(

            "demand",

            "mean"

        ),

        daily_peak_demand=(

            "demand",

            "max"

        ),

        mean_reporting_feeders=(

            "reporting_feeders",

            "mean"

        ),

        mean_demand_per_feeder=(

            "demand_per_reporting_feeder",

            "mean"

        ),

        mean_interval_coverage=(

            "coverage_percentage",

            "mean"

        )

    )

)

daily_stats = observed_daily.merge(

    qualified_daily,

    on=daily_keys,

    how="left",

    validate="one_to_one"

)

daily_stats["qualified_intervals"] = (

    daily_stats["qualified_intervals"]

    .fillna(0)

    .astype(int)

)

daily_stats["reliable_day"] = (

    daily_stats["qualified_intervals"]

    >= MIN_QUALIFIED_DAILY_INTERVALS

)

daily_stats["daily_load_factor"] = (

    daily_stats["mean_daily_demand"]

    .div(

        daily_stats["daily_peak_demand"].where(

            daily_stats["daily_peak_demand"] > 0

        )

    )

)

reliable_daily = daily_stats[

    daily_stats["reliable_day"]

].copy()

daily_stats.to_csv(

    STATS_DIR
    / "seasonal_daily_statistics.csv",

    index=False

)

print(

    "Daily group records:",

    f"{len(daily_stats):,}"

)

print(

    "Reliable daily group records:",

    f"{len(reliable_daily):,}"

)


# ==========================================
# 9. CROSS-CHECK PREVIOUS SYSTEM RELIABILITY
# ==========================================

previous_daily = pd.read_csv(

    STATS_DIR
    / "system_daily_peak_statistics.csv",

    parse_dates=["day"]

)

previous_daily = previous_daily.rename(

    columns={"day": "date"}

)

network_system_daily = daily_stats[

    (

        daily_stats["panel"]

        == "full_network"

    )

    &

    (

        daily_stats["hierarchy_level"]

        == "system"

    )

]

daily_audit = previous_daily[

    [

        "date",

        "reliable_day"

    ]

].merge(

    network_system_daily[

        [

            "date",

            "reliable_day"

        ]

    ],

    on="date",

    how="outer",

    suffixes=("_previous", "_current"),

    indicator=True,

    validate="one_to_one"

)

daily_audit["status"] = np.where(

    (

        daily_audit["_merge"] == "both"

    )

    &

    (

        daily_audit["reliable_day_previous"]

        == daily_audit["reliable_day_current"]

    ),

    "PASS",

    "FAIL"

)

daily_audit.to_csv(

    STATS_DIR
    / "seasonal_daily_reliability_audit.csv",

    index=False

)

print("\n--- DAILY RELIABILITY CROSS-CHECK ---")

print(
    daily_audit["status"].value_counts()
)

if (daily_audit["status"] == "FAIL").any():

    raise ValueError(
        "Daily reliability reconciliation failed."
    )


# ==========================================
# 10. SEASONAL DEMAND SUMMARY
# ==========================================

print("\n--- SEASONAL DEMAND SUMMARY ---")

summary_keys = [

    "panel",

    "hierarchy_level",

    "circle",

    "split",

    "season"

]


def summarize_seasonal_demand(data, scope):

    result = (

        data.groupby(

            summary_keys,

            as_index=False

        )

        .agg(

            reliable_days=(

                "date",

                "nunique"

            ),

            mean_demand=(

                "mean_daily_demand",

                "mean"

            ),

            median_daily_demand=(

                "mean_daily_demand",

                "median"

            ),

            demand_std=(

                "mean_daily_demand",

                "std"

            ),

            mean_daily_peak=(

                "daily_peak_demand",

                "mean"

            ),

            maximum_daily_peak=(

                "daily_peak_demand",

                "max"

            ),

            mean_daily_load_factor=(

                "daily_load_factor",

                "mean"

            ),

            mean_demand_per_feeder=(

                "mean_demand_per_feeder",

                "mean"

            ),

            mean_reporting_feeders=(

                "mean_reporting_feeders",

                "mean"

            ),

            mean_interval_coverage=(

                "mean_interval_coverage",

                "mean"

            )

        )

    )

    result["scope"] = scope

    calendar_reference = (

        calendar_df

        if scope == "all_reliable_days"

        else calendar_df[

            calendar_df["normal_day"]

        ]

    )

    expected_days = (

        calendar_reference.groupby(

            ["split", "season"],

            as_index=False

        )

        .agg(

            expected_calendar_days=(

                "date",

                "nunique"

            )

        )

    )

    result = result.merge(

        expected_days,

        on=["split", "season"],

        how="left",

        validate="many_to_one"

    )

    result["reliable_day_percentage"] = (

        result["reliable_days"]

        / result["expected_calendar_days"]

        * 100

    )

    return result


all_seasonal_summary = summarize_seasonal_demand(

    reliable_daily,

    "all_reliable_days"

)

normal_daily = reliable_daily[

    reliable_daily["normal_day"]

].copy()

normal_seasonal_summary = summarize_seasonal_demand(

    normal_daily,

    "normal_days_only"

)

seasonal_summary = pd.concat(

    [

        all_seasonal_summary,

        normal_seasonal_summary

    ],

    ignore_index=True

)

seasonal_summary.to_csv(

    STATS_DIR
    / "seasonal_demand_summary.csv",

    index=False

)

system_seasonal = seasonal_summary[

    seasonal_summary["hierarchy_level"]

    == "system"

].copy()

system_seasonal.to_csv(

    STATS_DIR
    / "system_seasonal_demand.csv",

    index=False

)

print(

    system_seasonal[

        [

            "panel",

            "split",

            "season",

            "scope",

            "reliable_days",

            "mean_demand",

            "mean_daily_peak",

            "mean_demand_per_feeder"

        ]

    ].to_string(

        index=False,

        float_format=lambda x: f"{x:.2f}"

    )

)


# ==========================================
# 11. FIXED COHORT SEASONAL CHANGE
# ==========================================

print(
    "\n--- TRAINING SEASONAL CHANGE ---"
)

comparison = system_seasonal[

    (

        system_seasonal["split"]

        == "train"

    )

    &

    (

        system_seasonal["scope"]

        == "normal_days_only"

    )

].copy()

winter_reference = comparison[

    comparison["season"] == "winter"

][

    [

        "panel",

        "mean_demand"

    ]

].rename(

    columns={

        "mean_demand":

            "winter_mean_demand"

    }

)

comparison = comparison.merge(

    winter_reference,

    on="panel",

    how="left",

    validate="many_to_one"

)

comparison["change_from_winter_percentage"] = (

    (

        comparison["mean_demand"]

        - comparison["winter_mean_demand"]

    )

    / comparison["winter_mean_demand"].where(

        comparison["winter_mean_demand"] > 0

    )

    * 100

)

comparison.to_csv(

    STATS_DIR
    / "seasonal_change_from_winter.csv",

    index=False

)

print(

    comparison[

        [

            "panel",

            "season",

            "mean_demand",

            "winter_mean_demand",

            "change_from_winter_percentage"

        ]

    ].to_string(

        index=False,

        float_format=lambda x: f"{x:.2f}"

    )

)


# ==========================================
# 12. WEEKDAY AND WEEKEND ANALYSIS
# ==========================================

print(
    "\n--- SEASONAL WEEKDAY-WEEKEND ANALYSIS ---"
)

weekday_weekend = (

    normal_daily.groupby(

        summary_keys + ["day_type"],

        as_index=False

    )

    .agg(

        reliable_days=(

            "date",

            "nunique"

        ),

        mean_demand=(

            "mean_daily_demand",

            "mean"

        ),

        mean_daily_peak=(

            "daily_peak_demand",

            "mean"

        ),

        mean_demand_per_feeder=(

            "mean_demand_per_feeder",

            "mean"

        )

    )

)

weekday_weekend.to_csv(

    STATS_DIR
    / "seasonal_weekday_weekend_summary.csv",

    index=False

)


# ==========================================
# 13. SEASONAL 15-MINUTE LOAD PROFILES
# ==========================================

print(
    "\n--- SEASONAL LOAD PROFILES ---"
)

eligible_days = normal_daily[

    [

        "panel",

        "hierarchy_level",

        "circle",

        "date"

    ]

].drop_duplicates()

profile_df = qualified_df.merge(

    eligible_days,

    on=[

        "panel",

        "hierarchy_level",

        "circle",

        "date"

    ],

    how="inner",

    validate="many_to_one"

)

seasonal_profiles = (

    profile_df.groupby(

        [

            "panel",

            "hierarchy_level",

            "circle",

            "split",

            "season",

            "slot"

        ],

        as_index=False

    )

    .agg(

        mean_demand=(

            "demand",

            "mean"

        ),

        mean_demand_per_feeder=(

            "demand_per_reporting_feeder",

            "mean"

        ),

        available_days=(

            "date",

            "nunique"

        )

    )

)

seasonal_profiles["hour"] = (

    seasonal_profiles["slot"] / 4

)

seasonal_profiles.to_csv(

    STATS_DIR
    / "seasonal_intraday_profiles.csv",

    index=False

)

print(

    "Seasonal profile records:",

    len(seasonal_profiles)

)


# ==========================================
# 14. SYSTEM SEASONAL DEMAND PLOT
# ==========================================

print("\nGenerating visualizations...")

plot_df = comparison[

    comparison["panel"] == "full_network"

]

plt.figure(figsize=(11, 6))

sns.barplot(

    data=plot_df,

    x="season",

    y="mean_demand",

    hue="season",

    order=SEASON_ORDER,

    palette=SEASON_COLORS,

    legend=False

)

plt.title(

    "Training System Demand by Season\n"

    "Reliable Normal Days Only"

)

plt.xlabel("Season")

plt.ylabel(

    "Mean Recorded Demand (kW-equivalent)"

)

save_figure(

    "27_system_seasonal_demand.png"

)


# ==========================================
# 15. FIXED COHORT COMPARISON
# ==========================================

plt.figure(figsize=(12, 6))

sns.barplot(

    data=comparison,

    x="season",

    y="change_from_winter_percentage",

    hue="panel",

    order=SEASON_ORDER

)

plt.axhline(

    0,

    color="black",

    linestyle="--"

)

plt.title(

    "Seasonal Demand Change Relative to Winter\n"

    "Full Network versus Fixed Feeder Cohort"

)

plt.xlabel("Season")

plt.ylabel(

    "Change Relative to Winter (%)"

)

save_figure(

    "28_fixed_cohort_seasonal_comparison.png"

)


# ==========================================
# 16. SEASONAL INTRADAY PROFILE
# ==========================================

system_profiles = seasonal_profiles[

    (

        seasonal_profiles["panel"]

        == "fixed_cohort"

    )

    &

    (

        seasonal_profiles["hierarchy_level"]

        == "system"

    )

    &

    (

        seasonal_profiles["split"]

        == "train"

    )

].copy()

plt.figure(figsize=(13, 7))

for season in SEASON_ORDER:

    subset = system_profiles[

        system_profiles["season"] == season

    ].sort_values("hour")

    if subset.empty:

        continue

    plt.plot(

        subset["hour"],

        subset["mean_demand"],

        color=SEASON_COLORS[season],

        label=season.replace("_", " ").title(),

        linewidth=2

    )

plt.title(

    "Training Seasonal 24-Hour Demand Profiles\n"

    "Fixed Feeder Cohort - Normal Days"

)

plt.xlabel("Hour of Day (IST)")

plt.ylabel(

    "Mean Recorded Demand (kW-equivalent)"

)

plt.xticks(range(0, 24, 2))

plt.legend()

save_figure(

    "29_seasonal_intraday_profiles.png"

)


# ==========================================
# 17. CIRCLE SEASONAL DEMAND HEATMAP
# ==========================================

circle_seasonal = seasonal_summary[

    (

        seasonal_summary["hierarchy_level"]

        == "circle"

    )

    &

    (

        seasonal_summary["panel"]

        == "fixed_cohort"

    )

    &

    (

        seasonal_summary["scope"]

        == "normal_days_only"

    )

    &

    (

        seasonal_summary["split"]

        == "train"

    )

].copy()

circle_seasonal.to_csv(

    STATS_DIR
    / "circle_seasonal_demand.csv",

    index=False

)

circle_winter = circle_seasonal[

    circle_seasonal["season"] == "winter"

][

    [

        "circle",

        "mean_demand"

    ]

].rename(

    columns={

        "mean_demand": "winter_demand"

    }

)

circle_change = circle_seasonal.merge(

    circle_winter,

    on="circle",

    how="left",

    validate="many_to_one"

)

circle_change["change_from_winter_percentage"] = (

    (

        circle_change["mean_demand"]

        - circle_change["winter_demand"]

    )

    / circle_change["winter_demand"].where(

        circle_change["winter_demand"] > 0

    )

    * 100

)

circle_change.to_csv(

    STATS_DIR
    / "circle_seasonal_change.csv",

    index=False

)

heatmap_data = circle_change.pivot(

    index="circle",

    columns="season",

    values="change_from_winter_percentage"

).reindex(columns=SEASON_ORDER)

if not heatmap_data.empty:

    plt.figure(figsize=(11, 7))

    sns.heatmap(

        heatmap_data,

        annot=True,

        fmt=".1f",

        cmap="RdYlBu_r",

        center=0,

        cbar_kws={

            "label":

                "Change Relative to Winter (%)"

        }

    )

    plt.title(

        "Circle-wise Seasonal Demand Changes\n"

        "Fixed Feeder Cohort"

    )

    plt.xlabel("Season")

    plt.ylabel("Circle")

    save_figure(

        "30_circle_seasonal_demand_heatmap.png"

    )


# ==========================================
# 18. SEASONAL WEEKDAY-WEEKEND PLOT
# ==========================================

weekday_plot = weekday_weekend[

    (

        weekday_weekend["panel"]

        == "fixed_cohort"

    )

    &

    (

        weekday_weekend["hierarchy_level"]

        == "system"

    )

    &

    (

        weekday_weekend["split"]

        == "train"

    )

]

plt.figure(figsize=(12, 6))

sns.barplot(

    data=weekday_plot,

    x="season",

    y="mean_demand",

    hue="day_type",

    order=SEASON_ORDER

)

plt.title(

    "Seasonal Weekday versus Weekend Demand\n"

    "Fixed Feeder Cohort"

)

plt.xlabel("Season")

plt.ylabel(

    "Mean Recorded Demand (kW-equivalent)"

)

save_figure(

    "31_seasonal_weekday_weekend.png"

)


# ==========================================
# 19. FINAL VALIDATION
# ==========================================

print("\n--- FINAL VALIDATION ---")

invalid_daily_intervals = (

    (

        daily_stats["observed_intervals"]

        > 96

    )

    |

    (

        daily_stats["qualified_intervals"]

        > daily_stats["observed_intervals"]

    )

).sum()

invalid_coverage = (

    seasonal_summary["reliable_day_percentage"]

    > 100.000001

).sum()

future_rows = (

    interval_df["date"]

    >= FORECAST_START

).sum()

fixed_validation_rows = (

    (

        interval_df["panel"]

        == "fixed_cohort"

    )

    &

    (

        interval_df["split"]

        != "train"

    )

).sum()

print(

    "Invalid daily interval counts:",

    int(invalid_daily_intervals)

)

print(

    "Invalid seasonal reliability percentages:",

    int(invalid_coverage)

)

print(

    "Future October records included:",

    int(future_rows)

)

print(

    "Fixed cohort validation records:",

    int(fixed_validation_rows)

)

if (

    invalid_daily_intervals > 0

    or invalid_coverage > 0

    or future_rows > 0

    or fixed_validation_rows > 0

):

    raise ValueError(
        "Seasonal analysis validation failed."
    )

print("Seasonal analysis validation: PASS")


# ==========================================
# 20. FINAL SUMMARY
# ==========================================

print("\n--- SEASONAL ANALYSIS SUMMARY ---")

print(

    "Fixed cohort feeders:",

    len(stable_feeders)

)

print(

    "Seasonal summary rows:",

    len(seasonal_summary)

)

print(

    "Seasonal profile rows:",

    len(seasonal_profiles)

)

print(

    "Reliable full network system days:",

    int(

        network_system_daily["reliable_day"].sum()

    )

)

print(

    "Reliable fixed cohort system days:",

    int(

        reliable_daily[

            (

                reliable_daily["panel"]

                == "fixed_cohort"

            )

            &

            (

                reliable_daily["hierarchy_level"]

                == "system"

            )

        ].shape[0]

    )

)

print("Statistics:", STATS_DIR)

print("Figures:", FIG_DIR)

con.close()

print(
    "\nSEASONAL DEMAND ANALYSIS COMPLETED."
)