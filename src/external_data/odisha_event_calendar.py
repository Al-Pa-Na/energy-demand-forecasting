from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns


# ==========================================
# 1. CONFIGURATION
# ==========================================

STATS_DIR = Path("outputs/operational_analysis/statistics")
FIG_DIR = Path("outputs/operational_analysis/figures")

CALENDAR_DIR = Path(
    "data/processed/operational_features/calendar"
)

STATS_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)
CALENDAR_DIR.mkdir(parents=True, exist_ok=True)

START_DATE = "2025-10-01"
END_DATE = "2026-10-31"

FORECAST_CUTOFF = "2026-09-30"

sns.set_theme(style="whitegrid")

print("\n--- CONFIGURATION ---")
print("Calendar start:", START_DATE)
print("Calendar end:", END_DATE)
print("Forecast cutoff:", FORECAST_CUTOFF)


# ==========================================
# 2. VERIFIED SOURCE REGISTRY
# ==========================================

SOURCES = {

    "odisha_2025": {

        "known_from": "2025-02-28",

        "url": (
            "https://odisha.gov.in/sites/default/"
            "files/2025-02/"
            "Odisha-Govt-Calendar-2025.pdf"
        )

    },

    "odisha_2026": {

        "known_from": "2025-11-11",

        "url": (
            "https://revenue.odisha.gov.in/"
            "sites/default/files/2025-11/42428.pdf"
        )

    },

    "diwali_revision_2025": {

        "known_from": "2025-10-18",

        "url": (
            "https://revenue.odisha.gov.in/en/"
            "communication/declaration-holidays"
        )

    },

    "diwali_workday_revision": {

        "known_from": "2025-10-18",

        "url": (
            "https://www.newindianexpress.com/"
            "states/odisha/2025/Oct/19/"
            "odisha-government-declares-"
            "diwali-holidays-on-october-20-21"
        )

    },

    "eid_revision_2026": {

        "known_from": "2026-05-25",

        "url": (
            "https://revenue.odisha.gov.in/en/news/"
            "notification-observe-eid-ul-zuha-"
            "holiday-28052026-instead-27052026"
        )

    }

}


# ==========================================
# 3. EVENT REGISTRY
# ==========================================

# Format:
#
# date,
# event name,
# event group,
# event type,
# holiday classification,
# source


EVENTS = [

    # --------------------------------------
    # 2025
    # --------------------------------------

    (
        "2025-09-29", "Maha Saptami",
        "durga_puja", "festival",
        "government", "odisha_2025"
    ),

    (
        "2025-09-30", "Maha Ashtami",
        "durga_puja", "festival",
        "government", "odisha_2025"
    ),

    (
        "2025-10-01", "Maha Navami",
        "durga_puja", "festival",
        "government", "odisha_2025"
    ),

    (
        "2025-10-02", "Vijaya Dashami",
        "durga_puja", "festival",
        "government", "odisha_2025"
    ),

    (
        "2025-10-02", "Gandhi Jayanti",
        "gandhi_jayanti", "commemorative",
        "government", "odisha_2025"
    ),

    (
        "2025-10-07", "Kumar Purnima",
        "kumar_purnima", "festival",
        "government", "odisha_2025"
    ),

    (
        "2025-10-20", "Diwali Additional Holiday",
        "diwali", "festival",
        "government", "diwali_revision_2025"
    ),

    (
        "2025-10-21", "Diwali",
        "diwali", "festival",
        "government", "odisha_2025"
    ),

    (
        "2025-10-25", "Replacement Working Day",
        "working_day_override", "administrative",
        "working_override", "diwali_workday_revision"
    ),

    (
        "2025-10-31", "Anla Navami",
        "anla_navami", "festival",
        "optional", "odisha_2025"
    ),

    (
        "2025-11-05", "Rasa Purnima",
        "rasa_purnima", "festival",
        "government", "odisha_2025"
    ),

    (
        "2025-11-12", "Prathamastami",
        "prathamastami", "festival",
        "optional", "odisha_2025"
    ),

    (
        "2025-12-24", "Christmas Eve",
        "christmas", "festival",
        "optional", "odisha_2025"
    ),

    (
        "2025-12-25", "Christmas",
        "christmas", "festival",
        "government", "odisha_2025"
    ),

    # --------------------------------------
    # JANUARY 2026
    # --------------------------------------

    (
        "2026-01-06", "Guru Gobind Singh Jayanti",
        "guru_gobind_singh", "commemorative",
        "optional", "odisha_2026"
    ),

    (
        "2026-01-14", "Makar Sankranti",
        "makar_sankranti", "festival",
        "government", "odisha_2026"
    ),

    (
        "2026-01-23", "Netaji and Surendra Sai Jayanti",
        "national_commemoration", "commemorative",
        "government", "odisha_2026"
    ),

    (
        "2026-01-23", "Basanta Panchami",
        "basanta_panchami", "festival",
        "government", "odisha_2026"
    ),

    (
        "2026-01-26", "Republic Day",
        "republic_day", "commemorative",
        "government", "odisha_2026"
    ),

    # --------------------------------------
    # FEBRUARY 2026
    # --------------------------------------

    (
        "2026-02-15", "Maha Shivaratri",
        "shivaratri", "festival",
        "weekend_listed", "odisha_2026"
    ),

    # --------------------------------------
    # MARCH 2026
    # --------------------------------------

    (
        "2026-03-03", "Dola Purnima",
        "holi", "festival",
        "government", "odisha_2026"
    ),

    (
        "2026-03-04", "Holi",
        "holi", "festival",
        "government", "odisha_2026"
    ),

    (
        "2026-03-17", "Shab-e-Qadr",
        "shab_e_qadr", "festival",
        "optional", "odisha_2026"
    ),

    (
        "2026-03-21", "Eid-ul-Fitr",
        "eid_fitr", "festival",
        "government", "odisha_2026"
    ),

    (
        "2026-03-27", "Rama Navami",
        "rama_navami", "festival",
        "government", "odisha_2026"
    ),

    # --------------------------------------
    # APRIL 2026
    # --------------------------------------

    (
        "2026-04-01", "Utkal Divas",
        "utkal_divas", "commemorative",
        "government", "odisha_2026"
    ),

    (
        "2026-04-03", "Good Friday",
        "good_friday", "festival",
        "government", "odisha_2026"
    ),

    (
        "2026-04-04", "Easter Saturday",
        "easter", "festival",
        "optional", "odisha_2026"
    ),

    (
        "2026-04-14", "Pana Sankranti",
        "pana_sankranti", "festival",
        "government", "odisha_2026"
    ),

    (
        "2026-04-14", "Ambedkar Jayanti",
        "ambedkar_jayanti", "commemorative",
        "government", "odisha_2026"
    ),

    # --------------------------------------
    # MAY 2026
    # --------------------------------------

    (
        "2026-05-01", "Buddha Purnima",
        "buddha_purnima", "festival",
        "government", "odisha_2026"
    ),

    (
        "2026-05-01", "Raghunath Murmu Jayanti",
        "raghunath_murmu", "commemorative",
        "government", "odisha_2026"
    ),

    (
        "2026-05-16", "Sabitri Amavasya",
        "sabitri", "festival",
        "government", "odisha_2026"
    ),

    (
        "2026-05-22", "Raja Ram Mohan Roy Jayanti",
        "ram_mohan_roy", "commemorative",
        "optional", "odisha_2026"
    ),

    (
        "2026-05-27", "Eid-ul-Adha Scheduled",
        "eid_adha", "festival",
        "government", "odisha_2026"
    ),

    (
        "2026-05-28", "Eid-ul-Adha Revised",
        "eid_adha", "festival",
        "government", "eid_revision_2026"
    ),

    # --------------------------------------
    # JUNE 2026
    # --------------------------------------

    (
        "2026-06-14", "Pahili Raja",
        "raja", "festival",
        "weekend_listed", "odisha_2026"
    ),

    (
        "2026-06-15", "Raja Sankranti",
        "raja", "festival",
        "government", "odisha_2026"
    ),

    (
        "2026-06-26", "Muharram",
        "muharram", "festival",
        "government", "odisha_2026"
    ),

    # --------------------------------------
    # JULY 2026
    # --------------------------------------

    (
        "2026-07-16", "Rath Yatra",
        "rath_yatra", "festival",
        "government", "odisha_2026"
    ),

    (
        "2026-07-24", "Bahuda Yatra",
        "bahuda_yatra", "festival",
        "optional", "odisha_2026"
    ),

    # --------------------------------------
    # AUGUST 2026
    # --------------------------------------

    (
        "2026-08-15", "Independence Day",
        "independence_day", "commemorative",
        "government", "odisha_2026"
    ),

    (
        "2026-08-20", "Brahmo Samaj Foundation Day",
        "brahmo_samaj", "commemorative",
        "optional", "odisha_2026"
    ),

    (
        "2026-08-26", "Milad-un-Nabi",
        "milad_un_nabi", "festival",
        "government", "odisha_2026"
    ),

    (
        "2026-08-27", "Jhulana Purnima",
        "jhulana_purnima", "festival",
        "government", "odisha_2026"
    ),

    # --------------------------------------
    # SEPTEMBER 2026
    # --------------------------------------

    (
        "2026-09-04", "Janmashtami",
        "janmashtami", "festival",
        "government", "odisha_2026"
    ),

    (
        "2026-09-14", "Ganesh Puja",
        "ganesh_puja", "festival",
        "government", "odisha_2026"
    ),

    (
        "2026-09-15", "Nuakhai",
        "nuakhai", "festival",
        "government", "odisha_2026"
    ),

    (
        "2026-09-16", "Day After Nuakhai",
        "nuakhai", "festival",
        "government", "odisha_2026"
    ),

    # --------------------------------------
    # OCTOBER 2026 — FORECAST PERIOD
    # --------------------------------------

    (
        "2026-10-02", "Gandhi Jayanti",
        "gandhi_jayanti", "commemorative",
        "government", "odisha_2026"
    ),

    (
        "2026-10-10", "Mahalaya",
        "mahalaya", "festival",
        "weekend_listed", "odisha_2026"
    ),

    (
        "2026-10-17", "Maha Saptami",
        "durga_puja", "festival",
        "government", "odisha_2026"
    ),

    (
        "2026-10-18", "Maha Ashtami",
        "durga_puja", "festival",
        "weekend_listed", "odisha_2026"
    ),

    (
        "2026-10-19", "Maha Navami",
        "durga_puja", "festival",
        "government", "odisha_2026"
    ),

    (
        "2026-10-20", "Vijaya Dashami",
        "durga_puja", "festival",
        "government", "odisha_2026"
    ),

    (
        "2026-10-25", "Kumar Purnima",
        "kumar_purnima", "festival",
        "weekend_listed", "odisha_2026"
    )

]


# ==========================================
# 4. PREPARE EVENT DATAFRAME
# ==========================================

events_df = pd.DataFrame(

    EVENTS,

    columns=[

        "date",

        "event_name",

        "event_group",

        "event_type",

        "holiday_type",

        "source_id"

    ]

)

events_df["date"] = pd.to_datetime(
    events_df["date"]
)

events_df["known_from"] = pd.to_datetime(

    events_df["source_id"].map(

        lambda x: SOURCES[x]["known_from"]

    )

)

events_df["source_url"] = (

    events_df["source_id"].map(

        lambda x: SOURCES[x]["url"]

    )

)

events_df["known_until"] = pd.NaT

# Original Eid-ul-Adha date was superseded.
# Preserve it only for earlier forecast cutoffs.

events_df.loc[

    (

        events_df["event_name"]

        == "Eid-ul-Adha Scheduled"

    ),

    "known_until"

] = pd.Timestamp("2026-05-25")

events_df = events_df.sort_values(

    ["date", "event_name"]

)


# ==========================================
# 5. EVENT REGISTRY VALIDATION
# ==========================================

print("\n--- EVENT REGISTRY VALIDATION ---")

duplicates = events_df.duplicated(

    subset=[

        "date",

        "event_name",

        "source_id"

    ]

).sum()

missing_sources = events_df[

    "source_url"

].isna().sum()

invalid_announcement_dates = (

    events_df["known_from"]

    > events_df["date"]

).sum()

print("Duplicate event entries:", duplicates)

print("Missing sources:", missing_sources)

print(
    "Invalid announcement dates:",
    invalid_announcement_dates
)

if (

    duplicates > 0

    or missing_sources > 0

    or invalid_announcement_dates > 0

):

    raise ValueError(
        "Event registry validation failed."
    )

events_df.to_csv(

    STATS_DIR
    / "odisha_event_registry.csv",

    index=False

)

print("Event registry: PASS")


# ==========================================
# 6. CALENDAR-BASED SEASON CLASSIFICATION
# ==========================================

def identify_season(month):

    if month in [12, 1, 2]:

        return "winter"

    elif month in [3, 4, 5]:

        return "summer"

    elif month in [6, 7, 8, 9]:

        return "monsoon"

    else:

        return "post_monsoon"


# ==========================================
# 7. BUILD AS-OF-DATE CALENDAR
# ==========================================

def build_calendar(as_of_date):

    as_of_date = pd.Timestamp(as_of_date)

    # Use only events that were known by
    # the specified forecasting cutoff.

    known_events = events_df[

        (

            events_df["known_from"]

            <= as_of_date

        )

        &

        (

            events_df["known_until"].isna()

            |

            (

                events_df["known_until"]

                > as_of_date

            )

        )

    ].copy()

    calendar = pd.DataFrame({

        "date": pd.date_range(

            START_DATE,

            END_DATE,

            freq="D"

        )

    })

    # --------------------------------------
    # Standard calendar features
    # --------------------------------------

    calendar["year"] = (
        calendar["date"].dt.year
    )

    calendar["month"] = (
        calendar["date"].dt.month
    )

    calendar["day_of_month"] = (
        calendar["date"].dt.day
    )

    calendar["day_of_week"] = (
        calendar["date"].dt.dayofweek
    )

    calendar["day_name"] = (
        calendar["date"].dt.day_name()
    )

    calendar["day_of_year"] = (
        calendar["date"].dt.dayofyear
    )

    calendar["is_weekend"] = (

        calendar["day_of_week"]

        .isin([5, 6])

        .astype(int)

    )

    calendar["season"] = (

        calendar["month"]

        .apply(identify_season)

    )

    # --------------------------------------
    # Event and holiday indicators
    # --------------------------------------

    actual_events = known_events[

        known_events["event_type"]

        != "administrative"

    ]

    event_dates = set(

        actual_events["date"]

    )

    festival_dates = set(

        actual_events.loc[

            actual_events["event_type"]
            == "festival",

            "date"

        ]

    )

    commemorative_dates = set(

        actual_events.loc[

            actual_events["event_type"]
            == "commemorative",

            "date"

        ]

    )

    holiday_dates = set(

        known_events.loc[

            known_events["holiday_type"]
            == "government",

            "date"

        ]

    )

    optional_dates = set(

        known_events.loc[

            known_events["holiday_type"]
            == "optional",

            "date"

        ]

    )

    workday_overrides = set(

        known_events.loc[

            known_events["holiday_type"]
            == "working_override",

            "date"

        ]

    )

    listed_weekend_dates = set(

        known_events.loc[

            known_events["holiday_type"]
            == "weekend_listed",

            "date"

        ]

    )

    calendar["is_event_day"] = (

        calendar["date"]

        .isin(event_dates)

        .astype(int)

    )

    calendar["is_festival"] = (

        calendar["date"]

        .isin(festival_dates)

        .astype(int)

    )

    calendar["is_commemorative_day"] = (

        calendar["date"]

        .isin(commemorative_dates)

        .astype(int)

    )

    calendar["is_government_holiday"] = (

        calendar["date"]

        .isin(holiday_dates)

        .astype(int)

    )

    calendar["is_optional_holiday"] = (

        calendar["date"]

        .isin(optional_dates)

        .astype(int)

    )

    calendar["is_special_workday"] = (

        calendar["date"]

        .isin(workday_overrides)

        .astype(int)

    )

    calendar["is_weekend_listed_event"] = (

        calendar["date"]

        .isin(listed_weekend_dates)

        .astype(int)

    )

    # --------------------------------------
    # Event names
    # --------------------------------------

    event_names = (

        actual_events.groupby("date")

        ["event_name"]

        .agg(" | ".join)

    )

    calendar["event_name"] = (

        calendar["date"]

        .map(event_names)

        .fillna("None")

    )

    # --------------------------------------
    # Pre-event and post-event features
    # --------------------------------------

    calendar["is_pre_event_day"] = (

        (

            calendar["date"]

            + pd.Timedelta(days=1)

        ).isin(event_dates)

        &

        (calendar["is_event_day"] == 0)

    ).astype(int)

    calendar["is_post_event_day"] = (

        (

            calendar["date"]

            - pd.Timedelta(days=1)

        ).isin(event_dates)

        &

        (calendar["is_event_day"] == 0)

    ).astype(int)

    # --------------------------------------
    # Individual event indicators
    # --------------------------------------

    # Use a stable schema across all cutoffs.

    all_event_groups = sorted(

        events_df.loc[

            events_df["event_type"]
            != "administrative",

            "event_group"

        ].unique()

    )

    for event_group in all_event_groups:

        group_dates = set(

            actual_events.loc[

                actual_events["event_group"]

                == event_group,

                "date"

            ]

        )

        calendar[f"event_{event_group}"] = (

            calendar["date"]

            .isin(group_dates)

            .astype(int)

        )

    return calendar


# ==========================================
# 8. GENERATE MAIN CALENDAR
# ==========================================

print("\n--- GENERATING MAIN CALENDAR ---")

calendar_df = build_calendar(
    FORECAST_CUTOFF
)

expected_days = len(

    pd.date_range(

        START_DATE,

        END_DATE,

        freq="D"

    )

)

if len(calendar_df) != expected_days:

    raise ValueError(
        "Unexpected calendar length."
    )

if calendar_df["date"].duplicated().any():

    raise ValueError(
        "Duplicate calendar dates."
    )

if calendar_df.isna().any().any():

    raise ValueError(
        "Missing calendar values."
    )

calendar_df.to_csv(

    STATS_DIR
    / "odisha_event_calendar.csv",

    index=False

)

calendar_df.to_parquet(

    CALENDAR_DIR
    / "odisha_calendar.parquet",

    index=False

)

print("Calendar records:", len(calendar_df))

print("Calendar columns:", len(calendar_df.columns))

print(
    "Listed event days:",
    calendar_df["is_event_day"].sum()
)

print(
    "Festival days:",
    calendar_df["is_festival"].sum()
)

print(
    "Government holiday dates:",
    calendar_df["is_government_holiday"].sum()
)

print("Calendar validation: PASS")


# ==========================================
# 9. GENERATE BACKTEST-SAFE CALENDARS
# ==========================================

print(
    "\n--- BACKTEST CALENDAR GENERATION ---"
)

BACKTEST_CUTOFFS = [

    "2026-04-30",

    "2026-05-31",

    "2026-06-30",

    "2026-07-31",

    "2026-08-31",

    "2026-09-30"

]

for cutoff in BACKTEST_CUTOFFS:

    fold_calendar = build_calendar(
        cutoff
    )

    filename = (

        f"calendar_asof_{cutoff}.parquet"

    )

    fold_calendar.to_parquet(

        CALENDAR_DIR / filename,

        index=False

    )

    print(

        "Saved:", filename,

        "| Rows:", len(fold_calendar)

    )


# ==========================================
# 10. VALIDATE EVENT REVISIONS
# ==========================================

print("\n--- EVENT REVISION VALIDATION ---")

before_revision = build_calendar(
    "2026-04-30"
)

after_revision = build_calendar(
    "2026-05-31"
)

old_before = before_revision.loc[

    before_revision["date"]

    == pd.Timestamp("2026-05-27"),

    "event_eid_adha"

].iloc[0]

old_after = after_revision.loc[

    after_revision["date"]

    == pd.Timestamp("2026-05-27"),

    "event_eid_adha"

].iloc[0]

new_after = after_revision.loc[

    after_revision["date"]

    == pd.Timestamp("2026-05-28"),

    "event_eid_adha"

].iloc[0]

revision_pass = (

    old_before == 1

    and old_after == 0

    and new_after == 1

)

print(

    "May 27 event before revision:",

    old_before

)

print(

    "May 27 event after revision:",

    old_after

)

print(

    "May 28 event after revision:",

    new_after

)

print(

    "Eid revision validation:",

    "PASS" if revision_pass else "FAIL"

)

if not revision_pass:

    raise ValueError(
        "Calendar revision validation failed."
    )


# ==========================================
# 11. OCTOBER FORECAST CALENDAR
# ==========================================

print(
    "\n--- OCTOBER 2026 FORECAST CALENDAR ---"
)

october_calendar = calendar_df[

    (

        calendar_df["date"]

        >= pd.Timestamp("2026-10-01")

    )

    &

    (

        calendar_df["date"]

        < pd.Timestamp("2026-11-01")

    )

].copy()

october_calendar.to_csv(

    STATS_DIR
    / "october_2026_event_calendar.csv",

    index=False

)

october_events = october_calendar[

    october_calendar["is_event_day"] == 1

]

print(

    "October calendar days:",

    len(october_calendar)

)

print(

    "October listed event days:",

    len(october_events)

)

print(

    october_events[

        [

            "date",

            "day_name",

            "event_name",

            "is_festival",

            "is_government_holiday"

        ]

    ].to_string(index=False)

)

if len(october_calendar) != 31:

    raise ValueError(
        "October calendar must contain 31 days."
    )

if len(october_events) != 7:

    raise ValueError(
        "Review October event registry."
    )


# ==========================================
# 12. MONTHLY EVENT SUMMARY
# ==========================================

calendar_df["year_month"] = (

    calendar_df["date"]

    .dt.to_period("M")

    .astype(str)

)

monthly_summary = (

    calendar_df.groupby("year_month")

    .agg(

        calendar_days=("date", "count"),

        event_days=("is_event_day", "sum"),

        festival_days=("is_festival", "sum"),

        government_holidays=(

            "is_government_holiday",

            "sum"

        ),

        weekend_days=("is_weekend", "sum")

    )

    .reset_index()

)

monthly_summary.to_csv(

    STATS_DIR
    / "monthly_event_summary.csv",

    index=False

)

print("\n--- MONTHLY EVENT SUMMARY ---")

print(
    monthly_summary.to_string(index=False)
)


# ==========================================
# 13. SEASON DISTRIBUTION
# ==========================================

season_summary = (

    calendar_df["season"]

    .value_counts()

    .rename_axis("season")

    .reset_index(name="calendar_days")

)

season_summary.to_csv(

    STATS_DIR
    / "calendar_season_summary.csv",

    index=False

)


# ==========================================
# 14. VISUALIZATIONS
# ==========================================

print("\nGenerating visualizations...")

plt.figure(figsize=(13, 6))

sns.barplot(

    data=monthly_summary,

    x="year_month",

    y="festival_days",

    color="darkorange"

)

plt.title(
    "Monthly Distribution of Listed Festival Days"
)

plt.xlabel("Month")
plt.ylabel("Festival Days")
plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig(

    FIG_DIR
    / "22_monthly_festival_distribution.png",

    dpi=200,

    bbox_inches="tight"

)

plt.close()


# ==========================================
# 15. OCTOBER EVENT TIMELINE
# ==========================================

plt.figure(figsize=(14, 6))

plt.scatter(

    october_calendar["day_of_month"],

    october_calendar["is_event_day"],

    c=np.where(

        october_calendar["is_festival"] == 1,

        "darkorange",

        np.where(

            october_calendar["is_event_day"] == 1,

            "steelblue",

            "lightgray"

        )

    ),

    s=70

)

for _, row in october_events.iterrows():

    plt.annotate(

        row["event_name"],

        (

            row["day_of_month"],

            1

        ),

        rotation=60,

        fontsize=9,

        xytext=(0, 10),

        textcoords="offset points",

        ha="left"

    )

plt.title(
    "October 2026 Event Calendar"
)

plt.xlabel("Day of Month")

plt.yticks(

    [0, 1],

    ["Normal Day", "Listed Event"]

)

plt.xticks(range(1, 32))

plt.ylim(-0.2, 2.2)

plt.tight_layout()

plt.savefig(

    FIG_DIR
    / "23_october_event_timeline.png",

    dpi=200,

    bbox_inches="tight"

)

plt.close()


# ==========================================
# 16. FINAL SUMMARY
# ==========================================

print("\n--- FINAL CALENDAR SUMMARY ---")

print("Total calendar days:", len(calendar_df))

print(
    "October forecast days:",
    len(october_calendar)
)

print(
    "October event days:",
    len(october_events)
)

print(
    "Backtest calendars generated:",
    len(BACKTEST_CUTOFFS)
)

print("Calendar datasets:", CALENDAR_DIR)
print("Statistics:", STATS_DIR)
print("Figures:", FIG_DIR)

print(
    "\nODISHA EVENT CALENDAR COMPLETED."
)