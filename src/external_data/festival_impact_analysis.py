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

STATS_DIR = Path("outputs/operational_analysis/statistics")
FIG_DIR = Path("outputs/operational_analysis/figures")

STATS_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

CALENDAR_PATH = (
    STATS_DIR / "odisha_event_calendar.csv"
)

DAILY_PATH = (
    STATS_DIR / "system_daily_peak_statistics.csv"
)

TARGET = "Int-kWh-I"

TRAIN_END = pd.Timestamp("2026-08-01")
FORECAST_START = pd.Timestamp("2026-10-01")

MAX_CONTROL_DISTANCE = 35
MAX_CONTROL_DAYS = 4
MIN_CONTROL_DAYS = 2

MIN_INTERVAL_COVERAGE = 90.0
MIN_FEEDER_OVERLAP = 90.0
MIN_MATCHED_SLOTS = 87

INTERVAL_HOURS = 0.25

con = duckdb.connect()

con.execute("SET memory_limit = '2GB'")
con.execute("SET threads = 1")
con.execute("SET preserve_insertion_order = false")

sns.set_theme(style="whitegrid")

print("\n--- CONFIGURATION ---")

print("Target:", TARGET)
print("Maximum control distance:", MAX_CONTROL_DISTANCE)
print("Maximum control days:", MAX_CONTROL_DAYS)
print("Minimum valid control days:", MIN_CONTROL_DAYS)
print("Minimum interval coverage:", MIN_INTERVAL_COVERAGE)
print("Minimum feeder overlap:", MIN_FEEDER_OVERLAP)
print("Minimum matched slots:", MIN_MATCHED_SLOTS)
print("Memory limit: 2GB")
print("Threads: 1")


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


def percentage_change(event_value, control_value):

    if control_value <= 0:

        return np.nan

    return (

        (event_value - control_value)

        / control_value

        * 100

    )


# ==========================================
# 3. LOAD EVENT CALENDAR
# ==========================================

print("\n--- LOADING EVENT CALENDAR ---")

calendar_df = pd.read_csv(

    CALENDAR_PATH,

    parse_dates=["date"]

)

calendar_df = calendar_df[

    calendar_df["date"] < FORECAST_START

].copy()

calendar_df["split"] = np.where(

    calendar_df["date"] < TRAIN_END,

    "train",

    "val"

)

daily_df = pd.read_csv(

    DAILY_PATH,

    parse_dates=["day"]

)

daily_df = daily_df.rename(columns={

    "day": "date"

})

analysis_calendar = calendar_df.merge(

    daily_df[

        [

            "date",

            "reliable_day",

            "daily_qualified_percentage"

        ]

    ],

    on="date",

    how="left",

    validate="one_to_one"

)

analysis_calendar["reliable_day"] = (

    analysis_calendar["reliable_day"]

    .eq(True)

)

event_days = analysis_calendar[

    analysis_calendar["is_event_day"] == 1

].copy()

normal_days = analysis_calendar[

    (analysis_calendar["is_event_day"] == 0)

    &

    (analysis_calendar["is_pre_event_day"] == 0)

    &

    (analysis_calendar["is_post_event_day"] == 0)

    &

    (analysis_calendar["is_special_workday"] == 0)

    &

    analysis_calendar["reliable_day"]

].copy()

print("Historical calendar days:", len(calendar_df))

print("Historical event days:", len(event_days))

print(

    "Reliable event days:",

    int(event_days["reliable_day"].sum())

)

print("Eligible normal days:", len(normal_days))


# ==========================================
# 4. LOAD INTERVAL COVERAGE REFERENCE
# ==========================================

print(
    "\n--- LOADING COVERAGE REFERENCE ---"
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

reference_df = con.execute("""

    SELECT

        CAST(interval_time AS DATE)
            AS date,

        CAST(

            EXTRACT(HOUR FROM interval_time) * 4

            + FLOOR(

                EXTRACT(MINUTE FROM interval_time)
                / 15

            )

            AS INTEGER

        ) AS slot,

        hierarchy_level,

        circle,

        reporting_feeders,

        coverage_percentage

    FROM read_parquet(?)

    WHERE hierarchy_level IN (

        'system',

        'circle'

    )

""", [interval_files]).df()

reference_df["date"] = pd.to_datetime(

    reference_df["date"]

)

print(

    "Coverage reference rows:",

    f"{len(reference_df):,}"

)


# ==========================================
# 5. SELECT MATCHED CONTROL DAYS
# ==========================================

def select_control_days(event):

    candidates = normal_days[

        (

            normal_days["day_of_week"]

            == event["day_of_week"]

        )

        &

        (

            normal_days["season"]

            == event["season"]

        )

        &

        (

            normal_days["split"]

            == event["split"]

        )

    ].copy()

    candidates["distance_days"] = (

        candidates["date"]

        - event["date"]

    ).abs().dt.days

    candidates = candidates[

        (

            candidates["distance_days"] > 0

        )

        &

        (

            candidates["distance_days"]

            <= MAX_CONTROL_DISTANCE

        )

    ].copy()

    candidates["same_month"] = (

        candidates["date"].dt.to_period("M")

        == event["date"].to_period("M")

    )

    candidates = candidates.sort_values(

        [

            "same_month",

            "distance_days",

            "date"

        ],

        ascending=[False, True, True]

    )

    return candidates.head(
        MAX_CONTROL_DAYS
    )


# ==========================================
# 6. MATCH FEEDERS AND 15-MINUTE SLOTS
# ==========================================

def match_feeder_readings(

    event_date,

    control_dates,

    split

):

    path = (

        TRAIN_PATH

        if split == "train"

        else VAL_PATH

    )

    selected_dates = [

        event_date,

        *control_dates

    ]

    date_conditions = []

    for date in selected_dates:

        date = pd.Timestamp(date)

        start = date.strftime("%Y-%m-%d")

        end = (

            date + pd.Timedelta(days=1)

        ).strftime("%Y-%m-%d")

        date_conditions.append(f"""

            (

                INTERVAL_START_TIME >=
                    TIMESTAMP '{start}'

                AND INTERVAL_START_TIME <
                    TIMESTAMP '{end}'

            )

        """)

    date_filter = " OR ".join(

        date_conditions

    )

    event_date_str = event_date.strftime(

        "%Y-%m-%d"

    )

    matched = con.execute(f"""

        WITH selected_data AS (

            SELECT

                CAST(

                    INTERVAL_START_TIME AS DATE

                ) AS load_day,

                CAST(

                    EXTRACT(

                        HOUR FROM INTERVAL_START_TIME

                    ) * 4

                    + FLOOR(

                        EXTRACT(

                            MINUTE FROM INTERVAL_START_TIME

                        ) / 15

                    )

                    AS INTEGER

                ) AS slot,

                METER_CODE,

                circle,

                "{TARGET}" AS energy

            FROM read_parquet('{path}')

            WHERE ({date_filter})

              AND "{TARGET}" IS NOT NULL

              AND isfinite("{TARGET}")

        ),

        event_readings AS (

            SELECT *

            FROM selected_data

            WHERE load_day
                = DATE '{event_date_str}'

        ),

        control_readings AS (

            SELECT *

            FROM selected_data

            WHERE load_day
                != DATE '{event_date_str}'

        )

        SELECT

            c.load_day AS control_date,

            e.slot,

            CASE GROUPING(e.circle)

                WHEN 1 THEN 'system'

                ELSE 'circle'

            END AS hierarchy_level,

            e.circle AS circle,

            COUNT(*) AS matched_feeders,

            SUM(e.energy)
                AS matched_event_energy_kwh,

            SUM(c.energy)
                AS matched_control_energy_kwh

        FROM event_readings e

        INNER JOIN control_readings c

            ON e.METER_CODE = c.METER_CODE

            AND e.slot = c.slot

            AND e.circle = c.circle

        GROUP BY

            c.load_day,

            e.slot,

            ROLLUP(e.circle)

    """).df()

    matched["control_date"] = pd.to_datetime(

        matched["control_date"]

    )

    matched["event_date"] = event_date

    return matched


# ==========================================
# 7. CHECK COVERAGE AND FEEDER OVERLAP
# ==========================================

def validate_matched_slots(matched, event_date):

    keys = [

        "slot",

        "hierarchy_level",

        "circle"

    ]

    event_reference = reference_df[

        reference_df["date"] == event_date

    ][

        keys + [

            "reporting_feeders",

            "coverage_percentage"

        ]

    ].rename(columns={

        "reporting_feeders":
            "event_reporting_feeders",

        "coverage_percentage":
            "event_coverage"

    })

    control_reference = reference_df.rename(

        columns={

            "date": "control_date",

            "reporting_feeders":
                "control_reporting_feeders",

            "coverage_percentage":
                "control_coverage"

        }

    )

    matched = matched.merge(

        event_reference,

        on=keys,

        how="left",

        validate="many_to_one"

    )

    matched = matched.merge(

        control_reference,

        on=["control_date"] + keys,

        how="left",

        validate="many_to_one"

    )

    if matched[

        [

            "event_reporting_feeders",

            "control_reporting_feeders"

        ]

    ].isna().any().any():

        raise ValueError(
            "Missing interval coverage reference."
        )

    minimum_reporting = matched[

        [

            "event_reporting_feeders",

            "control_reporting_feeders"

        ]

    ].min(axis=1)

    if (

        matched["matched_feeders"]

        > minimum_reporting

    ).any():

        raise ValueError(

            "Matched feeder counts exceed "

            "the original reporting counts."

        )

    maximum_reporting = matched[

        [

            "event_reporting_feeders",

            "control_reporting_feeders"

        ]

    ].max(axis=1)

    matched["feeder_overlap_percentage"] = (

        matched["matched_feeders"]

        / maximum_reporting

        * 100

    )

    matched["qualified_slot"] = (

        (

            matched["event_coverage"]

            >= MIN_INTERVAL_COVERAGE

        )

        &

        (

            matched["control_coverage"]

            >= MIN_INTERVAL_COVERAGE

        )

        &

        (

            matched["feeder_overlap_percentage"]

            >= MIN_FEEDER_OVERLAP

        )

    )

    return matched


# ==========================================
# 8. CALCULATE MATCHED PAIR IMPACT
# ==========================================

def calculate_pair_statistics(

    matched,

    event

):

    results = []

    for (control_date, level, circle), group in (

        matched.groupby(

            [

                "control_date",

                "hierarchy_level",

                "circle"

            ],

            dropna=False

        )

    ):

        qualified = group[

            group["qualified_slot"]

        ]

        matched_slots = len(qualified)

        eligible = (

            matched_slots >= MIN_MATCHED_SLOTS

        )

        event_mean = np.nan
        control_mean = np.nan

        event_peak = np.nan
        control_peak = np.nan

        demand_change = np.nan
        peak_change = np.nan

        if eligible:

            event_mean = (

                qualified[

                    "matched_event_energy_kwh"

                ].mean()

                / INTERVAL_HOURS

            )

            control_mean = (

                qualified[

                    "matched_control_energy_kwh"

                ].mean()

                / INTERVAL_HOURS

            )

            event_peak = (

                qualified[

                    "matched_event_energy_kwh"

                ].max()

                / INTERVAL_HOURS

            )

            control_peak = (

                qualified[

                    "matched_control_energy_kwh"

                ].max()

                / INTERVAL_HOURS

            )

            demand_change = percentage_change(

                event_mean,

                control_mean

            )

            peak_change = percentage_change(

                event_peak,

                control_peak

            )

        results.append({

            "event_date": event["date"],

            "event_name": event["event_name"],

            "is_festival": event["is_festival"],

            "season": event["season"],

            "split": event["split"],

            "control_date": control_date,

            "distance_days": abs(

                (

                    control_date - event["date"]

                ).days

            ),

            "hierarchy_level": level,

            "circle": circle,

            "matched_slots": len(group),

            "qualified_matched_slots": matched_slots,

            "mean_feeder_overlap": (

                qualified[

                    "feeder_overlap_percentage"

                ].mean()

            ),

            "mean_matched_feeders": (

                qualified["matched_feeders"].mean()

            ),

            "event_mean_demand": event_mean,

            "control_mean_demand": control_mean,

            "event_peak_demand": event_peak,

            "control_peak_demand": control_peak,

            "demand_change_percentage": demand_change,

            "peak_change_percentage": peak_change,

            "eligible_pair": eligible

        })

    return results


# ==========================================
# 9. ANALYZE ALL HISTORICAL EVENT DAYS
# ==========================================

print(
    "\n--- HISTORICAL EVENT MATCHING ---"
)

pair_results = []

event_audit = []

candidate_matches = []

for _, event in event_days.iterrows():

    event_date = event["date"]

    print(

        f"\nEvent: {event['event_name']} "

        f"({event_date.date()})"

    )

    audit = {

        "event_date": event_date,

        "event_name": event["event_name"],

        "reliable_day": event["reliable_day"],

        "selected_controls": 0,

        "valid_system_pairs": 0

    }

    # Exclude unreliable event days

    if not event["reliable_day"]:

        audit["status"] = "UNRELIABLE_EVENT_DAY"

        event_audit.append(audit)

        print(
            "Skipped: insufficient event-day coverage."
        )

        continue

    controls = select_control_days(event)

    audit["selected_controls"] = len(controls)

    print(
        "Candidate control days:",
        len(controls)
    )

    for _, control in controls.iterrows():

        candidate_matches.append({

            "event_date": event_date,

            "event_name": event["event_name"],

            "control_date": control["date"],

            "distance_days": control["distance_days"],

            "same_month": control["same_month"],

            "split": event["split"]

        })

    if len(controls) < MIN_CONTROL_DAYS:

        audit["status"] = "INSUFFICIENT_CONTROLS"

        event_audit.append(audit)

        print(
            "Skipped: insufficient control days."
        )

        continue

    matched = match_feeder_readings(

        event_date,

        controls["date"].tolist(),

        event["split"]

    )

    if matched.empty:

        audit["status"] = "NO_MATCHED_READINGS"

        event_audit.append(audit)

        print("Skipped: no matching feeder records.")

        continue

    matched = validate_matched_slots(

        matched,

        event_date

    )

    statistics = calculate_pair_statistics(

        matched,

        event

    )

    pair_results.extend(
        statistics
    )

    valid_system_pairs = sum(

        (

            row["hierarchy_level"]
            == "system"

        )

        and row["eligible_pair"]

        and pd.notna(

            row["demand_change_percentage"]

        )

        for row in statistics

    )

    audit["valid_system_pairs"] = (

        valid_system_pairs

    )

    audit["status"] = (

        "PASS"

        if valid_system_pairs >= MIN_CONTROL_DAYS

        else "INSUFFICIENT_QUALIFIED_PAIRS"

    )

    event_audit.append(audit)

    print(

        "Qualified system control pairs:",

        valid_system_pairs

    )

    print(

        "Event status:",

        audit["status"]

    )


# ==========================================
# 10. SAVE MATCHING AUDITS
# ==========================================

audit_df = pd.DataFrame(
    event_audit
)

audit_df.to_csv(

    STATS_DIR
    / "festival_matching_audit.csv",

    index=False

)

pd.DataFrame(

    candidate_matches

).to_csv(

    STATS_DIR
    / "festival_control_dates.csv",

    index=False

)

print("\n--- EVENT MATCHING SUMMARY ---")

print(
    audit_df["status"].value_counts()
)

if not pair_results:

    raise ValueError(
        "No matched event-control pairs found."
    )

pairs_df = pd.DataFrame(
    pair_results
)

pairs_df.to_csv(

    STATS_DIR
    / "festival_matched_pair_statistics.csv",

    index=False

)


# ==========================================
# 11. SUMMARIZE EVENT IMPACT
# ==========================================

valid_pairs = pairs_df[

    pairs_df["eligible_pair"]

    &

    pairs_df["demand_change_percentage"].notna()

].copy()

if valid_pairs.empty:

    raise ValueError(
        "No qualified event-control pairs."
    )

event_summary = (

    valid_pairs.groupby(

        [

            "event_date",

            "event_name",

            "is_festival",

            "season",

            "split",

            "hierarchy_level",

            "circle"

        ],

        dropna=False,

        as_index=False

    )

    .agg(

        valid_control_days=(

            "control_date",

            "nunique"

        ),

        mean_event_demand=(

            "event_mean_demand",

            "mean"

        ),

        mean_control_demand=(

            "control_mean_demand",

            "mean"

        ),

        median_demand_change_percentage=(

            "demand_change_percentage",

            "median"

        ),

        minimum_demand_change_percentage=(

            "demand_change_percentage",

            "min"

        ),

        maximum_demand_change_percentage=(

            "demand_change_percentage",

            "max"

        ),

        median_peak_change_percentage=(

            "peak_change_percentage",

            "median"

        ),

        mean_feeder_overlap=(

            "mean_feeder_overlap",

            "mean"

        )

    )

)

event_summary["sufficient_controls"] = (

    event_summary["valid_control_days"]

    >= MIN_CONTROL_DAYS

)

event_summary["demand_direction"] = np.select(

    [

        ~event_summary["sufficient_controls"],

        event_summary[
            "median_demand_change_percentage"
        ] > 0,

        event_summary[
            "median_demand_change_percentage"
        ] < 0

    ],

    [

        "insufficient_controls",

        "increase",

        "decrease"

    ],

    default="no_change"

)

event_summary.to_csv(

    STATS_DIR
    / "festival_impact_report.csv",

    index=False

)


# ==========================================
# 12. SYSTEM EVENT IMPACT REPORT
# ==========================================

system_summary = event_summary[

    (

        event_summary["hierarchy_level"]

        == "system"

    )

    &

    event_summary["sufficient_controls"]

].copy()

system_summary = system_summary.sort_values(

    "event_date"

)

system_summary.to_csv(

    STATS_DIR
    / "system_festival_impact.csv",

    index=False

)

print(
    "\n--- SYSTEM EVENT IMPACT SUMMARY ---"
)

print(

    system_summary[

        [

            "event_date",

            "event_name",

            "valid_control_days",

            "median_demand_change_percentage",

            "median_peak_change_percentage",

            "mean_feeder_overlap",

            "demand_direction"

        ]

    ].to_string(

        index=False,

        float_format=lambda x: f"{x:.2f}"

    )

)


# ==========================================
# 13. TRAINING-ONLY FESTIVAL FINDINGS
# ==========================================

# Use training-only results when making
# modelling and feature-selection decisions.

training_summary = system_summary[

    (

        system_summary["split"]

        == "train"

    )

    &

    (

        system_summary["is_festival"]

        == 1

    )

].copy()

training_summary.to_csv(

    STATS_DIR
    / "training_festival_impact.csv",

    index=False

)

print(
    "\n--- TRAINING FESTIVAL IMPACT ---"
)

print(

    "Training festival days analyzed:",

    len(training_summary)

)

print(

    "Festival days showing increased demand:",

    int(

        (

            training_summary[
                "demand_direction"
            ] == "increase"

        ).sum()

    )

)

print(

    "Festival days showing decreased demand:",

    int(

        (

            training_summary[
                "demand_direction"
            ] == "decrease"

        ).sum()

    )

)


# ==========================================
# 14. SYSTEM EVENT IMPACT VISUALIZATION
# ==========================================

if not system_summary.empty:

    plot_df = system_summary.copy()

    plot_df["event_label"] = (

        plot_df["event_name"]

        + " ("

        + plot_df["event_date"].dt.strftime(
            "%d %b %Y"
        )

        + ")"

    )

    plot_df = plot_df.sort_values(

        "median_demand_change_percentage"

    )

    colors = np.where(

        plot_df[
            "median_demand_change_percentage"
        ] >= 0,

        "seagreen",

        "indianred"

    )

    plt.figure(

        figsize=(

            13,

            max(8, len(plot_df) * 0.4)

        )

    )

    plt.barh(

        plot_df["event_label"],

        plot_df[
            "median_demand_change_percentage"
        ],

        color=colors

    )

    plt.axvline(

        0,

        color="black",

        linestyle="--"

    )

    plt.title(

        "Historical Event-Day Demand Changes\n"

        "Compared with Matched Normal Days"

    )

    plt.xlabel(

        "Median Demand Change (%)"

    )

    plt.ylabel("Event")

    save_figure(

        "24_system_festival_demand_impact.png"

    )


# ==========================================
# 15. CIRCLE EVENT IMPACT HEATMAP
# ==========================================

circle_summary = event_summary[

    (

        event_summary["hierarchy_level"]

        == "circle"

    )

    &

    event_summary["sufficient_controls"]

].copy()

circle_summary.to_csv(

    STATS_DIR
    / "circle_festival_impact.csv",

    index=False

)

if not circle_summary.empty:

    circle_summary["event_label"] = (

        circle_summary["event_name"]

        + " ("

        + circle_summary[
            "event_date"
        ].dt.strftime("%d %b")

        + ")"

    )

    heatmap_data = circle_summary.pivot_table(

        index="event_label",

        columns="circle",

        values="median_demand_change_percentage",

        aggfunc="median"

    )

    plt.figure(

        figsize=(

            13,

            max(8, len(heatmap_data) * 0.4)

        )

    )

    sns.heatmap(

        heatmap_data,

        cmap="RdYlGn",

        center=0,

        annot=True,

        fmt=".1f",

        mask=heatmap_data.isna(),

        cbar_kws={

            "label": "Demand Change (%)"

        }

    )

    plt.title(

        "Circle-wise Event Demand Impact"

    )

    plt.xlabel("Circle")

    plt.ylabel("Event")

    save_figure(

        "25_circle_festival_impact_heatmap.png"

    )


# ==========================================
# 16. EVENT PEAK DEMAND VISUALIZATION
# ==========================================

if not system_summary.empty:

    peak_plot = system_summary[

        system_summary[
            "median_peak_change_percentage"
        ].notna()

    ].copy()

    if not peak_plot.empty:

        peak_plot["event_label"] = (

            peak_plot["event_name"]

            + " ("

            + peak_plot[
                "event_date"
            ].dt.strftime("%d %b")

            + ")"

        )

        peak_plot = peak_plot.sort_values(

            "median_peak_change_percentage"

        )

        peak_colors = np.where(

            peak_plot[
                "median_peak_change_percentage"
            ] >= 0,

            "seagreen",

            "indianred"

        )

        plt.figure(

            figsize=(

                13,

                max(8, len(peak_plot) * 0.4)

            )

        )

        plt.barh(

            peak_plot["event_label"],

            peak_plot[
                "median_peak_change_percentage"
            ],

            color=peak_colors

        )

        plt.axvline(

            0,

            color="black",

            linestyle="--"

        )

        plt.title(

            "Event Impact on Matched-Slot Peak Demand"

        )

        plt.xlabel(

            "Median Peak Demand Change (%)"

        )

        save_figure(

            "26_festival_peak_demand_impact.png"

        )


# ==========================================
# 17. FINAL VALIDATION
# ==========================================

print("\n--- FINAL VALIDATION ---")

invalid_overlap = (

    valid_pairs["mean_feeder_overlap"]

    < MIN_FEEDER_OVERLAP - 1e-6

).sum()

invalid_slots = (

    valid_pairs["qualified_matched_slots"]

    < MIN_MATCHED_SLOTS

).sum()

future_dates = (

    (pairs_df["event_date"] >= FORECAST_START)

    |

    (

        pairs_df["control_date"]

        >= FORECAST_START

    )

).sum()

print(

    "Invalid qualified feeder overlaps:",

    int(invalid_overlap)

)

print(

    "Invalid qualified slot counts:",

    int(invalid_slots)

)

print(

    "Future October dates included:",

    int(future_dates)

)

if (

    invalid_overlap > 0

    or invalid_slots > 0

    or future_dates > 0

):

    raise ValueError(
        "Festival analysis validation failed."
    )

print("Festival impact validation: PASS")


# ==========================================
# 18. FINAL SUMMARY
# ==========================================

print("\n--- FESTIVAL IMPACT SUMMARY ---")

print(

    "Historical event days:",

    len(event_days)

)

print(

    "Successfully analyzed system event days:",

    len(system_summary)

)

print(

    "System and circle matched pairs:",

    f"{len(pairs_df):,}"

)

print(

    "Qualified matched pairs:",

    f"{len(valid_pairs):,}"

)

print(

    "System event days showing demand increase:",

    int(

        (

            system_summary["demand_direction"]

            == "increase"

        ).sum()

    )

)

print(

    "System event days showing demand decrease:",

    int(

        (

            system_summary["demand_direction"]

            == "decrease"

        ).sum()

    )

)

print("Statistics:", STATS_DIR)
print("Figures:", FIG_DIR)

con.close()

print(

    "\nFESTIVAL IMPACT ANALYSIS COMPLETED."

)