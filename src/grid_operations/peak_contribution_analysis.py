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

CONTRIBUTION_DIR = Path(
    "data/processed/operational_features/peak_contributions"
)

STATS_DIR = Path("outputs/operational_analysis/statistics")
FIG_DIR = Path("outputs/operational_analysis/figures")

CONTRIBUTION_DIR.mkdir(
    parents=True,
    exist_ok=True
)

STATS_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

DAILY_REPORT = (
    STATS_DIR
    / "system_daily_peak_statistics.csv"
)

TARGET = "Int-kWh-I"

INTERVAL_HOURS = 0.25

MIN_INTERVAL_COVERAGE = 90.0

MIN_LDC_COVERAGE = 90.0

TOP_PEAK_HOURS = 4

TRAIN_END = pd.Timestamp(
    "2026-08-01"
)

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
    "Minimum interval coverage:",
    MIN_INTERVAL_COVERAGE
)

print(
    "Minimum monthly LDC coverage:",
    MIN_LDC_COVERAGE
)

print(
    "Number of empirical peak hours:",
    TOP_PEAK_HOURS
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
# 3. LOAD SYSTEM AND CIRCLE INTERVALS
# ==========================================

print("\n--- LOADING INTERVAL DATA ---")

months = pd.date_range(

    start="2025-10-01",

    end="2026-09-01",

    freq="MS"

)

interval_files = []

for month in months:

    path = (

        INTERVAL_DIR

        / f"{month.strftime('%Y-%m')}.parquet"

    )

    if not path.exists():

        raise FileNotFoundError(path)

    interval_files.append(
        path.as_posix()
    )

interval_df = con.execute("""

    SELECT

        interval_time,

        hierarchy_level,

        circle,

        reporting_feeders,

        coverage_percentage,

        total_recorded_energy_kwh,

        recorded_demand_kw_equivalent
            AS demand

    FROM read_parquet(?)

    WHERE hierarchy_level IN (
        'system',
        'circle'
    )

""", [interval_files]).df()

interval_df["interval_time"] = pd.to_datetime(
    interval_df["interval_time"]
)

interval_df["month"] = (

    interval_df["interval_time"]

    .dt.to_period("M")

    .astype(str)

)

system_df = interval_df[

    interval_df["hierarchy_level"] == "system"

].copy()

system_df = system_df.sort_values(
    "interval_time"
)

print(
    "System interval records:",
    f"{len(system_df):,}"
)

print(
    "Circle interval records:",

    f"{(interval_df['hierarchy_level'] == 'circle').sum():,}"
)


# ==========================================
# 4. LOAD RELIABLE DAILY PEAKS
# ==========================================

print("\n--- LOADING DAILY PEAK REPORT ---")

daily_df = pd.read_csv(

    DAILY_REPORT,

    parse_dates=[

        "day",

        "reliable_peak_time"

    ]

)

reliable_days = daily_df[

    daily_df["reliable_day"] == True

].copy()

if reliable_days.empty:

    raise ValueError(
        "No reliable daily peaks available."
    )

reliable_days["peak_hour"] = (

    reliable_days["reliable_peak_time"]

    .dt.hour

)

reliable_days["weekday"] = (

    reliable_days["day"]

    .dt.day_name()

)

reliable_days["month"] = (

    reliable_days["day"]

    .dt.to_period("M")

    .astype(str)

)

print(
    "Reliable system peak days:",
    len(reliable_days)
)


# ==========================================
# 5. LOAD DURATION CURVE ANALYSIS
# ==========================================

print("\n--- LOAD DURATION CURVES ---")

ldc_results = []

ldc_coverage_results = []

group_columns = [

    "month",

    "hierarchy_level",

    "circle"

]

for (month, level, circle), group in (

    interval_df.groupby(

        group_columns,

        dropna=False

    )

):

    month_date = pd.Timestamp(
        month + "-01"
    )

    expected_intervals = (

        month_date.days_in_month

        * 96

    )

    qualified = group[

        group["coverage_percentage"]

        >= MIN_INTERVAL_COVERAGE

    ].copy()

    qualified_count = len(
        qualified
    )

    qualified_percentage = (

        qualified_count

        / expected_intervals

        * 100

    )

    eligible = (

        qualified_percentage

        >= MIN_LDC_COVERAGE

    )

    ldc_coverage_results.append({

        "month": month,

        "hierarchy_level": level,

        "circle": circle,

        "expected_intervals": expected_intervals,

        "qualified_intervals": qualified_count,

        "qualified_percentage": qualified_percentage,

        "eligible_for_ldc": eligible

    })

    # Exclude insufficiently covered months

    if not eligible:

        continue

    sorted_demand = np.sort(

        qualified["demand"].to_numpy()

    )[::-1]

    ranks = np.arange(

        1,

        len(sorted_demand) + 1

    )

    curve = pd.DataFrame({

        "month": month,

        "hierarchy_level": level,

        "circle": circle,

        "rank": ranks,

        "exceedance_percentage": (

            ranks

            / len(sorted_demand)

            * 100

        ),

        "recorded_demand_kw_equivalent":
            sorted_demand

    })

    ldc_results.append(curve)


ldc_coverage_df = pd.DataFrame(
    ldc_coverage_results
)

ldc_coverage_df.to_csv(

    STATS_DIR / "ldc_coverage_summary.csv",

    index=False

)

if not ldc_results:

    raise ValueError(
        "No groups meet LDC coverage requirements."
    )

ldc_df = pd.concat(

    ldc_results,

    ignore_index=True

)

ldc_df.to_csv(

    STATS_DIR / "load_duration_curves.csv",

    index=False

)

print(

    "Eligible group-month combinations:",

    int(
        ldc_coverage_df["eligible_for_ldc"].sum()
    )

)

print(

    "Excluded group-month combinations:",

    int(
        (~ldc_coverage_df["eligible_for_ldc"]).sum()
    )

)

print("\n--- SYSTEM LDC COVERAGE ---")

print(

    ldc_coverage_df[

        ldc_coverage_df["hierarchy_level"]
        == "system"

    ][

        [

            "month",

            "qualified_intervals",

            "expected_intervals",

            "qualified_percentage",

            "eligible_for_ldc"

        ]

    ].to_string(index=False)

)


# ==========================================
# 6. SYSTEM LOAD DURATION CURVES
# ==========================================

system_ldc = ldc_df[

    ldc_df["hierarchy_level"] == "system"

]

plt.figure(figsize=(13, 7))

for month, group in (

    system_ldc.groupby("month")

):

    plt.plot(

        group["exceedance_percentage"],

        group["recorded_demand_kw_equivalent"],

        label=month

    )

plt.title(

    "Monthly System Load Duration Curves\n"

    "Coverage-qualified intervals only"

)

plt.xlabel(
    "Percentage of Qualified Intervals (%)"
)

plt.ylabel(
    "Recorded Demand (kW-equivalent)"
)

plt.xlim(0, 100)

plt.legend(

    ncol=3,

    fontsize=9

)

save_figure(
    "14_system_load_duration_curves.png"
)


# ==========================================
# 7. CIRCLE LOAD DURATION CURVES
# ==========================================

circle_ldc = ldc_df[

    ldc_df["hierarchy_level"] == "circle"

]

circle_coverage = ldc_coverage_df[

    (

        ldc_coverage_df["hierarchy_level"]

        == "circle"

    )

    &

    ldc_coverage_df["eligible_for_ldc"]

]

# Compare circles using a common eligible month

if not circle_coverage.empty:

    expected_circle_count = (

        interval_df.loc[

            interval_df["hierarchy_level"]
            == "circle",

            "circle"

        ].nunique()

    )

    common_months = (

        circle_coverage.groupby("month")

        ["circle"]

        .nunique()

    )

    common_months = common_months[

        common_months
        == expected_circle_count

    ].index.tolist()

    if common_months:

        # Use May when it is sufficiently covered.
        # Otherwise use the latest common month.

        selected_month = (

            "2026-05"

            if "2026-05" in common_months

            else sorted(common_months)[-1]

        )

        circle_plot = circle_ldc[

            circle_ldc["month"]
            == selected_month

        ]

        plt.figure(figsize=(12, 7))

        for circle, group in (

            circle_plot.groupby("circle")

        ):

            plt.plot(

                group[
                    "exceedance_percentage"
                ],

                group[
                    "recorded_demand_kw_equivalent"
                ],

                label=circle

            )

        plt.title(

            f"Circle Load Duration Curves "

            f"({selected_month})"

        )

        plt.xlabel(
            "Percentage of Qualified Intervals (%)"
        )

        plt.ylabel(
            "Recorded Demand (kW-equivalent)"
        )

        plt.legend()

        save_figure(
            "15_circle_load_duration_curves.png"
        )

        print(
            "Common circle LDC month:",
            selected_month
        )

    else:

        print(
            "No common sufficiently covered "
            "month for all circles."
        )


# ==========================================
# 8. MONTHLY PEAK-HOUR HEATMAP
# ==========================================

print("\n--- PEAK-HOUR ANALYSIS ---")

all_month_labels = [

    month.strftime("%Y-%m")

    for month in months

]

peak_counts = pd.crosstab(

    reliable_days["month"],

    reliable_days["peak_hour"]

).reindex(

    index=all_month_labels,

    columns=range(24),

    fill_value=0

)

monthly_reliable_counts = (

    peak_counts.sum(axis=1)

)

peak_percentages = (

    peak_counts.div(

        monthly_reliable_counts.replace(
            0,
            np.nan
        ),

        axis=0

    ) * 100

)

peak_counts.to_csv(

    STATS_DIR
    / "monthly_peak_hour_counts.csv"

)

peak_percentages.to_csv(

    STATS_DIR
    / "monthly_peak_hour_percentages.csv"

)

plt.figure(figsize=(16, 8))

sns.heatmap(

    peak_percentages,

    cmap="YlOrRd",

    annot=True,

    fmt=".0f",

    mask=peak_percentages.isna(),

    cbar_kws={

        "label": "Reliable Daily Peaks (%)"

    }

)

plt.title(

    "Monthly Distribution of Reliable Peak Hours"

)

plt.xlabel("Hour of Day (IST)")

plt.ylabel("Month")

save_figure(
    "16_monthly_peak_hour_heatmap.png"
)


# ==========================================
# 9. WEEKDAY PEAK-HOUR HEATMAP
# ==========================================

weekday_order = [

    "Monday",

    "Tuesday",

    "Wednesday",

    "Thursday",

    "Friday",

    "Saturday",

    "Sunday"

]

weekday_counts = pd.crosstab(

    reliable_days["weekday"],

    reliable_days["peak_hour"]

).reindex(

    index=weekday_order,

    columns=range(24),

    fill_value=0

)

weekday_percentages = (

    weekday_counts.div(

        weekday_counts.sum(axis=1).replace(
            0,
            np.nan
        ),

        axis=0

    ) * 100

)

weekday_percentages.to_csv(

    STATS_DIR
    / "weekday_peak_hour_percentages.csv"

)

plt.figure(figsize=(16, 6))

sns.heatmap(

    weekday_percentages,

    cmap="YlOrRd",

    annot=True,

    fmt=".0f",

    cbar_kws={

        "label": "Reliable Daily Peaks (%)"

    }

)

plt.title(

    "Weekday versus Peak Hour"

)

plt.xlabel("Hour of Day (IST)")

plt.ylabel("Weekday")

save_figure(
    "17_weekday_peak_hour_heatmap.png"
)


# ==========================================
# 10. EMPIRICAL PEAK-HOUR IDENTIFICATION
# ==========================================

# Use training data only to avoid defining
# evaluation windows using validation targets.

training_peaks = reliable_days[

    reliable_days["day"] < TRAIN_END

]

if training_peaks.empty:

    raise ValueError(
        "No reliable training peak days."
    )

hour_counts = (

    training_peaks["peak_hour"]

    .value_counts()

    .reindex(range(24), fill_value=0)

    .rename_axis("hour")

    .reset_index(name="peak_count")

)

hour_counts["peak_percentage"] = (

    hour_counts["peak_count"]

    / len(training_peaks)

    * 100

)

hour_counts = hour_counts.sort_values(

    ["peak_count", "hour"],

    ascending=[False, True]

)

hour_counts["selected_peak_hour"] = (

    False

)

selected_indices = hour_counts[

    hour_counts["peak_count"] > 0

].head(TOP_PEAK_HOURS).index

hour_counts.loc[

    selected_indices,

    "selected_peak_hour"

] = True

hour_counts.to_csv(

    STATS_DIR
    / "empirical_peak_hours.csv",

    index=False

)

print(
    "\n--- EMPIRICAL PEAK HOURS (TRAIN ONLY) ---"
)

print(

    hour_counts[

        hour_counts["selected_peak_hour"]

    ].to_string(index=False)

)


# ==========================================
# 11. PREPARE PEAK CONTRIBUTION EVENTS
# ==========================================

print("\n--- FEEDER PEAK CONTRIBUTION ---")

events = reliable_days[

    [

        "day",

        "reliable_peak_time",

        "reliable_peak_demand"

    ]

].rename(columns={

    "reliable_peak_time": "peak_time",

    "reliable_peak_demand":
        "system_peak_demand"

})

if events["peak_time"].duplicated().any():

    raise ValueError(
        "Duplicate peak event timestamps."
    )

reference_intervals = system_df[

    [

        "interval_time",

        "reporting_feeders",

        "total_recorded_energy_kwh"

    ]

].rename(columns={

    "interval_time": "peak_time",

    "total_recorded_energy_kwh":
        "expected_peak_energy_kwh"

})

events = events.merge(

    reference_intervals,

    on="peak_time",

    how="left",

    validate="one_to_one"

)

if events[

    "expected_peak_energy_kwh"

].isna().any():

    raise ValueError(
        "Peak timestamps missing in "
        "system interval data."
    )

if not np.allclose(

    events["system_peak_demand"],

    events["expected_peak_energy_kwh"]
    / INTERVAL_HOURS,

    rtol=1e-8,

    atol=1e-6

):

    raise ValueError(
        "System peak demand values disagree."
    )

events["split"] = np.where(

    events["day"] < TRAIN_END,

    "train",

    "val"

)

print(
    "Reliable peak events:",
    len(events)
)


# ==========================================
# 12. EXTRACT FEEDER READINGS AT PEAKS
# ==========================================

contribution_files = []

for split_name, path in [

    ("train", TRAIN_PATH),

    ("val", VAL_PATH)

]:

    split_events = events[

        events["split"] == split_name

    ][["peak_time"]].copy()

    if split_events.empty:

        continue

    con.register(

        "peak_events",

        split_events

    )

    output_path = (

        CONTRIBUTION_DIR

        / f"{split_name}_peak_contributions.parquet"

    )

    con.execute(f"""

        COPY (

            SELECT

                p.peak_time,

                f.METER_CODE,

                f.circle,

                f.division,

                f.substation,

                f."{TARGET}"
                    AS recorded_energy_kwh

            FROM read_parquet('{path}') f

            INNER JOIN peak_events p

                ON f.INTERVAL_START_TIME
                    = p.peak_time

            WHERE

                f."{TARGET}" IS NOT NULL

                AND isfinite(f."{TARGET}")

        )

        TO '{output_path.as_posix()}'

        (

            FORMAT PARQUET,

            COMPRESSION ZSTD

        )

    """)

    con.unregister("peak_events")

    contribution_files.append(

        output_path.as_posix()

    )

    print(

        f"{split_name.upper()} "

        "peak contributions saved."

    )


# ==========================================
# 13. LOAD CONTRIBUTION DATA
# ==========================================

if not contribution_files:

    raise ValueError(
        "No peak contribution files generated."
    )

# Register the generated files as a DuckDB relation

con.read_parquet(

    contribution_files

).create_view(

    "peak_contributions"

)

duplicate_count = con.execute("""

    SELECT COUNT(*)

    FROM (

        SELECT

            peak_time,

            METER_CODE

        FROM peak_contributions

        GROUP BY peak_time, METER_CODE

        HAVING COUNT(*) > 1

    )

""").fetchone()[0]

if duplicate_count > 0:

    raise ValueError(
        "Duplicate feeder readings at peak events."
    )


# ==========================================
# 14. VALIDATE PEAK CONTRIBUTIONS
# ==========================================

print(
    "\n--- PEAK CONTRIBUTION RECONCILIATION ---"
)

actual_events = con.execute("""

    SELECT

        peak_time,

        COUNT(*) AS actual_feeder_records,

        SUM(recorded_energy_kwh)
            AS feeder_energy_sum

    FROM peak_contributions

    GROUP BY peak_time

""").df()

audit = events.merge(

    actual_events,

    on="peak_time",

    how="outer",

    indicator=True,

    validate="one_to_one"

)

audit["energy_difference"] = (

    audit["feeder_energy_sum"]

    - audit["expected_peak_energy_kwh"]

)

audit["energy_match"] = np.isclose(

    audit["feeder_energy_sum"],

    audit["expected_peak_energy_kwh"],

    rtol=1e-8,

    atol=1e-6

)

audit["records_match"] = (

    audit["actual_feeder_records"]

    == audit["reporting_feeders"]

)

audit["status"] = np.where(

    (audit["_merge"] == "both")

    & audit["energy_match"]

    & audit["records_match"],

    "PASS",

    "FAIL"

)

audit.to_csv(

    STATS_DIR
    / "peak_contribution_reconciliation.csv",

    index=False

)

print(
    audit["status"].value_counts()
)

if (audit["status"] == "FAIL").any():

    raise ValueError(
        "Peak contribution reconciliation failed."
    )


# ==========================================
# 15. HIERARCHICAL PEAK CONTRIBUTIONS
# ==========================================

contribution_df = con.execute("""

    SELECT

        CASE GROUPING_ID(

            circle,

            division,

            substation,

            METER_CODE

        )

            WHEN 15 THEN 'system'

            WHEN 7 THEN 'circle'

            WHEN 3 THEN 'division'

            WHEN 1 THEN 'substation'

            WHEN 0 THEN 'feeder'

        END AS hierarchy_level,

        circle,

        division,

        substation,

        METER_CODE,

        COUNT(DISTINCT peak_time)
            AS observed_peak_events,

        SUM(recorded_energy_kwh)
            AS total_peak_energy_kwh

    FROM peak_contributions

    GROUP BY ROLLUP(

        circle,

        division,

        substation,

        METER_CODE

    )

""").df()

system_total = contribution_df.loc[

    contribution_df["hierarchy_level"]
    == "system",

    "total_peak_energy_kwh"

].iloc[0]

if system_total <= 0:

    raise ValueError(
        "Total system peak energy is not positive."
    )

contribution_df["contribution_percentage"] = (

    contribution_df["total_peak_energy_kwh"]

    / system_total

    * 100

)

contribution_df["peak_event_coverage"] = (

    contribution_df["observed_peak_events"]

    / len(events)

    * 100

)

contribution_df["mean_demand_when_reporting"] = (

    contribution_df["total_peak_energy_kwh"]

    / contribution_df["observed_peak_events"]

    / INTERVAL_HOURS

)


# ==========================================
# 16. CONTRIBUTION PERCENTAGE VALIDATION
# ==========================================

print(
    "\n--- HIERARCHICAL CONTRIBUTION VALIDATION ---"
)

for level in [

    "circle",

    "division",

    "substation",

    "feeder"

]:

    total = contribution_df.loc[

        contribution_df["hierarchy_level"]
        == level,

        "contribution_percentage"

    ].sum()

    status = (

        "PASS"

        if np.isclose(

            total,

            100.0,

            atol=1e-6

        )

        else "FAIL"

    )

    print(

        f"{level.capitalize():<15}"

        f": {total:.6f}% - {status}"

    )

    if status == "FAIL":

        raise ValueError(
            "Hierarchy contribution sum failed."
        )

contribution_df.to_csv(

    STATS_DIR
    / "hierarchical_peak_contributions.csv",

    index=False

)

feeder_contribution = contribution_df[

    contribution_df["hierarchy_level"]
    == "feeder"

].sort_values(

    "contribution_percentage",

    ascending=False

)

feeder_contribution.to_csv(

    STATS_DIR
    / "feeder_peak_contributions.csv",

    index=False

)

print(
    "\n--- TOP 10 PEAK-CONTRIBUTING FEEDERS ---"
)

print(

    feeder_contribution[

        [

            "METER_CODE",

            "contribution_percentage",

            "observed_peak_events",

            "peak_event_coverage"

        ]

    ].head(10).round(4).to_string(index=False)

)


# ==========================================
# 17. FEEDER CONTRIBUTION PLOT
# ==========================================

plt.figure(figsize=(12, 8))

sns.barplot(

    data=feeder_contribution.head(15),

    x="contribution_percentage",

    y="METER_CODE",

    color="steelblue"

)

plt.title(

    "Top 15 Feeder Contributions "

    "During Reliable System Peaks"

)

plt.xlabel(
    "Contribution to Recorded Peak Energy (%)"
)

plt.ylabel("Feeder")

save_figure(
    "18_top_feeder_peak_contributions.png"
)


# ==========================================
# 18. CIRCLE AND DIVISION CONTRIBUTIONS
# ==========================================

for level in ["circle", "division"]:

    subset = contribution_df[

        contribution_df["hierarchy_level"]
        == level

    ].copy()

    if level == "division":

        subset["group_label"] = (

            subset["circle"]

            + " / "

            + subset["division"]

        )

    else:

        subset["group_label"] = (
            subset["circle"]
        )

    subset = subset.sort_values(

        "contribution_percentage",

        ascending=False

    )

    plt.figure(figsize=(12, 7))

    sns.barplot(

        data=subset.head(15),

        x="contribution_percentage",

        y="group_label",

        color="seagreen"

    )

    plt.title(

        f"{level.capitalize()} Contribution "

        "During Reliable System Peaks"

    )

    plt.xlabel(
        "Contribution to Recorded Peak Energy (%)"
    )

    plt.ylabel(level.capitalize())

    filename = (

        "19_circle_peak_contributions.png"

        if level == "circle"

        else "20_division_peak_contributions.png"

    )

    save_figure(filename)


# ==========================================
# 19. INTERVAL-LEVEL RAMP ANALYSIS
# ==========================================

print("\n--- SYSTEM INTERVAL RAMP ANALYSIS ---")

# Process within each month

monthly_groups = system_df.groupby(
    "month"
)

system_df["previous_time"] = (

    monthly_groups["interval_time"]

    .shift(1)

)

system_df["previous_demand"] = (

    monthly_groups["demand"]

    .shift(1)

)

system_df["previous_coverage"] = (

    monthly_groups["coverage_percentage"]

    .shift(1)

)

system_df["previous_reporting_feeders"] = (

    monthly_groups["reporting_feeders"]

    .shift(1)

)

valid_ramps = (

    (

        system_df["interval_time"]

        - system_df["previous_time"]

        == pd.Timedelta(minutes=15)

    )

    &

    (

        system_df["coverage_percentage"]

        >= MIN_INTERVAL_COVERAGE

    )

    &

    (

        system_df["previous_coverage"]

        >= MIN_INTERVAL_COVERAGE

    )

    &

    (

        system_df["reporting_feeders"]

        == system_df[
            "previous_reporting_feeders"
        ]

    )

)

ramp_df = system_df[
    valid_ramps
].copy()

ramp_df["ramp_change"] = (

    ramp_df["demand"]

    - ramp_df["previous_demand"]

)

ramp_df["absolute_ramp_change"] = (

    ramp_df["ramp_change"].abs()

)

ramp_df.to_csv(

    STATS_DIR
    / "system_interval_ramps.csv",

    index=False

)

if not ramp_df.empty:

    plt.figure(figsize=(12, 6))

    sns.histplot(

        ramp_df["ramp_change"],

        bins=100,

        color="slateblue"

    )

    plt.axvline(

        0,

        color="black",

        linestyle="--"

    )

    plt.title(
        "System 15-Minute Ramp Distribution"
    )

    plt.xlabel(

        "Demand Change "

        "(kW-equivalent per 15 min)"

    )

    plt.ylabel("Number of Intervals")

    save_figure(
        "21_system_interval_ramp_distribution.png"
    )


# ==========================================
# 20. FINAL SUMMARY
# ==========================================

print("\n--- FINAL PEAK ANALYSIS SUMMARY ---")

print(

    "Reliable peak events:",

    len(events)

)

print(

    "Peak reconciliation checks passed:",

    int(
        (audit["status"] == "PASS").sum()
    )

)

print(

    "Feeders contributing during system peaks:",

    feeder_contribution["METER_CODE"].nunique()

)

print(

    "Valid system interval ramp pairs:",

    f"{len(ramp_df):,}"

)

print(

    "Maximum ramp-up:",

    ramp_df["ramp_change"].max()

)

print(

    "Maximum ramp-down:",

    ramp_df["ramp_change"].min()

)

print("\n--- OUTPUT LOCATIONS ---")

print(
    "Peak contribution data:",
    CONTRIBUTION_DIR
)

print("Statistics:", STATS_DIR)

print("Figures:", FIG_DIR)

con.close()

print(
    "\nPEAK CONTRIBUTION ANALYSIS COMPLETED."
)