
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

TEST_PATH = (
    DATA_DIR / "test" /
    "feeder_load_survey" / "*.parquet"
)

STATS_DIR = Path("outputs/analysis_reports/statistics")
FIG_DIR = Path("outputs/analysis_reports/figures")

STATS_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Int-kWh-I"

HISTORY_START = "2025-10-01"
CUTOFF = "2026-10-01"
TEST_END = "2026-11-01"

EXPECTED_TEST_ROWS = 3771493

LAGS = [1, 4, 96, 192, 672, 1344]

METADATA_COLUMNS = [

    "circle",
    "division",
    "substation",
    "feeder_mask_id",
    "multiplying_factor"

]

ELECTRICAL_COLUMNS = [

    "IR", "IY", "IB",

    "VR", "VY", "VB",

    "Int-kVAh-I",
    "Int-kVAh-E",

    "Int-kVArh-Q1",
    "Int-kVArh-Q2",
    "Int-kVArh-Q3",
    "Int-kVArh-Q4",

    "Int-kWh-E",

    "THD-IR",
    "THD-IY",
    "THD-IB",

    "THD-VR",
    "THD-VY",
    "THD-VB",

    "TermTemp",
    "CSQ"

]

con = duckdb.connect()

con.execute("SET memory_limit = '2GB'")
con.execute("SET threads = 1")
con.execute("SET preserve_insertion_order = false")

sns.set_theme(style="whitegrid")

print("\n--- CONFIGURATION ---")

print("Forecast cutoff:", CUTOFF)
print("Forecast end:", TEST_END)
print("Target variable:", TARGET)
print("Memory limit: 2GB")
print("Threads: 1")


# ==========================================
# 2. LOAD PROCESSED DATASETS
# ==========================================

print("\nLoading processed datasets...")

con.read_parquet(
    TRAIN_PATH.as_posix()
).create_view("train_input")

con.read_parquet(
    VAL_PATH.as_posix()
).create_view("val_input")

con.read_parquet(
    TEST_PATH.as_posix()
).create_view("test_input")

test_columns = con.execute("""
    DESCRIBE test_input
""").fetchdf()["column_name"].tolist()

print("\n--- PROCESSED TEST SCHEMA ---")

for column in test_columns:

    print(column)

required_keys = [

    "METER_CODE",
    "INTERVAL_END_TIME"

]

for column in required_keys:

    if column not in test_columns:

        raise ValueError(
            f"Required test key missing: {column}"
        )


# ==========================================
# 3. CREATE HISTORICAL DATA VIEW
# ==========================================

con.execute(f"""

    CREATE VIEW historical_data AS

    WITH combined AS (

        SELECT

            METER_CODE AS meter_code,

            INTERVAL_END_TIME
                - INTERVAL '15 minutes' AS t,

            "{TARGET}" AS y

        FROM train_input

        UNION ALL

        SELECT

            METER_CODE AS meter_code,

            INTERVAL_END_TIME
                - INTERVAL '15 minutes' AS t,

            "{TARGET}" AS y

        FROM val_input
    )

    SELECT

        *,

        ISODOW(t)::INTEGER AS dow,

        EXTRACT(HOUR FROM t)::INTEGER * 4

        +

        FLOOR(

            EXTRACT(MINUTE FROM t) / 15

        )::INTEGER AS slot

    FROM combined

    WHERE t >= TIMESTAMP '{HISTORY_START}'

      AND t < TIMESTAMP '{CUTOFF}'

      AND isfinite(y)

""")

print("\nHistorical data view created.")


# ==========================================
# 4. CREATE OCTOBER TEST KEY VIEW
# ==========================================

con.execute("""

    CREATE VIEW test_keys AS

    WITH base AS (

        SELECT

            METER_CODE AS meter_code,

            INTERVAL_END_TIME AS interval_end,

            INTERVAL_END_TIME
                - INTERVAL '15 minutes' AS t

        FROM test_input
    )

    SELECT

        *,

        ISODOW(t)::INTEGER AS dow,

        EXTRACT(HOUR FROM t)::INTEGER * 4

        +

        FLOOR(

            EXTRACT(MINUTE FROM t) / 15

        )::INTEGER AS slot

    FROM base

""")

test_summary = con.execute("""

    SELECT

        COUNT(*) AS total_rows,

        COUNT(DISTINCT meter_code)
            AS total_feeders,

        MIN(t) AS first_interval,

        MAX(t) AS last_interval

    FROM test_keys

""").fetchdf().iloc[0]

TOTAL_TEST_ROWS = int(
    test_summary["total_rows"]
)

TOTAL_TEST_FEEDERS = int(
    test_summary["total_feeders"]
)

print("\n--- TEST KEY VALIDATION ---")

print("Test records:", TOTAL_TEST_ROWS)
print("Test feeders:", TOTAL_TEST_FEEDERS)
print("First interval:", test_summary["first_interval"])
print("Last interval:", test_summary["last_interval"])

if TOTAL_TEST_ROWS != EXPECTED_TEST_ROWS:

    raise ValueError(
        "Unexpected October test row count."
    )

invalid_keys = con.execute(f"""

    SELECT COUNT(*)

    FROM test_keys

    WHERE meter_code IS NULL

       OR t IS NULL

       OR t < TIMESTAMP '{CUTOFF}'

       OR t >= TIMESTAMP '{TEST_END}'

""").fetchone()[0]

if invalid_keys > 0:

    raise ValueError(
        f"Invalid test keys found: {invalid_keys}"
    )

print("Test key validation: PASS")


# ==========================================
# 5. VERIFY PROHIBITED TEST FEATURES
# ==========================================

print("\nChecking withheld electrical features...")

unexpected_electrical = [

    c for c in ELECTRICAL_COLUMNS + [TARGET]

    if c in test_columns

]

if unexpected_electrical:

    print(

        "WARNING: Unexpected electrical column names "
        "found in processed test schema."

    )

    print(unexpected_electrical)

    print(

        "These columns remain prohibited "
        "as actual October inputs."

    )

else:

    print(
        "Withheld electrical columns absent: PASS"
    )


# ==========================================
# 6. FEATURE AVAILABILITY HELPERS
# ==========================================

availability_rows = []


def add_feature(

    name,

    category,

    decision,

    available_rows=None,

    reason=""

):

    if available_rows is None:

        percentage = np.nan

    else:

        percentage = (

            100 * available_rows / TOTAL_TEST_ROWS

        )

    availability_rows.append({

        "feature": name,

        "category": category,

        "decision": decision,

        "available_rows": available_rows,

        "availability_percentage": percentage,

        "reason": reason

    })


def save_figure(filename):

    plt.tight_layout()

    plt.savefig(

        FIG_DIR / filename,

        dpi=200,

        bbox_inches="tight"

    )

    plt.close()


# ==========================================
# 7. CALENDAR FEATURE AVAILABILITY
# ==========================================

calendar_features = [

    "meter_code",

    "interval_start_time",

    "hour",

    "minute",

    "slot_of_day",

    "day_of_week",

    "is_weekend",

    "day_of_month",

    "day_of_year",

    "month",

    "slot_sin",

    "slot_cos",

    "weekday_sin",

    "weekday_cos"

]

for feature in calendar_features:

    add_feature(

        feature,

        "Known in advance",

        "Candidate",

        TOTAL_TEST_ROWS,

        "Derived from supplied test keys."

    )

print("\nCalendar feature availability: PASS")


# ==========================================
# 8. STATIC METADATA AUDIT
# ==========================================

print("\nAuditing static metadata...")

metadata_rows = []

for column in METADATA_COLUMNS:

    if column not in test_columns:

        count = 0

    elif column == "multiplying_factor":

        count = con.execute(f"""

            SELECT COUNT(*)

            FROM test_input

            WHERE TRY_CAST(

                "{column}" AS DOUBLE

            ) > 0

            AND isfinite(

                TRY_CAST("{column}" AS DOUBLE)

            )

        """).fetchone()[0]

    else:

        count = con.execute(f"""

            SELECT COUNT(*)

            FROM test_input

            WHERE "{column}" IS NOT NULL

              AND TRIM(

                  CAST("{column}" AS VARCHAR)

              ) <> ''

        """).fetchone()[0]

    metadata_rows.append({

        "feature": column,

        "available_rows": count,

        "availability_percentage": (

            100 * count / TOTAL_TEST_ROWS

        )

    })

    add_feature(

        column,

        "Static metadata",

        (
            "Investigate"
            if column == "multiplying_factor"
            else "Candidate"
        ),

        count,

        "Static feeder information."

    )

metadata_report = pd.DataFrame(

    metadata_rows

)

metadata_report.to_csv(

    STATS_DIR / "metadata_availability.csv",

    index=False

)

print("\n--- METADATA AVAILABILITY ---")

print(

    metadata_report.round(4)

    .to_string(index=False)

)


# ==========================================
# 9. IDENTIFY COLD-START FEEDERS
# ==========================================

print("\nChecking historical feeder availability...")

con.execute("""

    CREATE TEMP TABLE historical_feeders AS

    SELECT

        meter_code,

        COUNT(*) AS historical_readings,

        MIN(t) AS first_observation,

        MAX(t) AS last_observation

    FROM historical_data

    GROUP BY meter_code

""")

con.execute("""

    CREATE TEMP TABLE test_feeder_counts AS

    SELECT

        meter_code,

        COUNT(*) AS test_rows

    FROM test_keys

    GROUP BY meter_code

""")

feeder_history = con.execute("""

    SELECT

        t.meter_code,

        t.test_rows,

        COALESCE(

            h.historical_readings,

            0

        ) AS historical_readings,

        h.first_observation,

        h.last_observation

    FROM test_feeder_counts t

    LEFT JOIN historical_feeders h

        ON t.meter_code = h.meter_code

""").fetchdf()

feeder_history["history_status"] = np.where(

    feeder_history["historical_readings"] > 0,

    "Historical data available",

    "Cold start"

)

feeder_history.to_csv(

    STATS_DIR / "test_feeder_history_availability.csv",

    index=False

)

cold_feeders = feeder_history[

    feeder_history["historical_readings"] == 0

]

cold_rows = int(

    cold_feeders["test_rows"].sum()

)

known_feeders = (

    TOTAL_TEST_FEEDERS - len(cold_feeders)

)

print("\n--- FEEDER HISTORY SUMMARY ---")

print("Total test feeders:", TOTAL_TEST_FEEDERS)

print("Feeders with history:", known_feeders)

print("Cold-start feeders:", len(cold_feeders))

print("Cold-start test rows:", cold_rows)


# ==========================================
# 10. HISTORICAL PROFILE AVAILABILITY
# ==========================================

print("\nAuditing historical profile availability...")

# Aggregate test keys to reduce the size
# of the profile availability joins.

con.execute("""

    CREATE TEMP TABLE test_profile_keys AS

    SELECT

        meter_code,

        dow,

        slot,

        COUNT(*) AS requested_rows

    FROM test_keys

    GROUP BY

        meter_code,

        dow,

        slot

""")


def profile_availability(

    group_columns,

    history_condition="TRUE"

):

    group_sql = ", ".join(

        group_columns

    )

    join_condition = " AND ".join(

        f"t.{c} = h.{c}"

        for c in group_columns

    )

    query = f"""

        WITH available_profiles AS (

            SELECT DISTINCT

                {group_sql}

            FROM historical_data

            WHERE {history_condition}

        )

        SELECT

            COALESCE(

                SUM(t.requested_rows),

                0

            )

        FROM test_profile_keys t

        INNER JOIN available_profiles h

            ON {join_condition}

    """

    return int(

        con.execute(query).fetchone()[0]

    )


profile_specs = [

    (

        "historical_feeder_mean",

        ["meter_code"],

        "TRUE"

    ),

    (

        "historical_slot_mean",

        ["meter_code", "slot"],

        "TRUE"

    ),

    (

        "historical_weekday_slot_mean",

        ["meter_code", "dow", "slot"],

        "TRUE"

    ),

    (

        "recent_28day_feeder_mean",

        ["meter_code"],

        f"t >= TIMESTAMP '{CUTOFF}' "
        "- INTERVAL '28 days'"

    ),

    (

        "recent_28day_slot_mean",

        ["meter_code", "slot"],

        f"t >= TIMESTAMP '{CUTOFF}' "
        "- INTERVAL '28 days'"

    ),

    (

        "previous_october_slot_mean",

        ["meter_code", "slot"],

        "t >= TIMESTAMP '2025-10-01' "
        "AND t < TIMESTAMP '2025-11-01'"

    )

]

profile_rows = []

for feature, columns, condition in profile_specs:

    print("Checking:", feature)

    available = profile_availability(

        columns,

        condition

    )

    if available > TOTAL_TEST_ROWS:

        raise ValueError(

            f"Profile row count mismatch: {feature}"

        )

    profile_rows.append({

        "feature": feature,

        "available_rows": available,

        "missing_rows": (

            TOTAL_TEST_ROWS - available

        ),

        "availability_percentage": (

            100 * available / TOTAL_TEST_ROWS

        )

    })

    add_feature(

        feature,

        "Historical profile",

        "Candidate with fallback",

        available,

        "Calculated exclusively before October."

    )

profile_report = pd.DataFrame(

    profile_rows

)

profile_report.to_csv(

    STATS_DIR / "historical_profile_availability.csv",

    index=False

)

print("\n--- HISTORICAL PROFILE AVAILABILITY ---")

print(

    profile_report.round(4)

    .to_string(index=False)

)


# ==========================================
# 11. ACTUAL HISTORICAL LAG AVAILABILITY
# ==========================================

print("\nAuditing historical lag availability...")

max_lag_minutes = max(LAGS) * 15

con.execute(f"""

    CREATE TEMP TABLE recent_history_keys AS

    SELECT DISTINCT

        meter_code,

        t

    FROM historical_data

    WHERE t >=

        TIMESTAMP '{CUTOFF}'

        - INTERVAL '{max_lag_minutes} minutes'

""")

lag_rows = []

for lag in LAGS:

    minutes = lag * 15

    print(
        f"Checking lag {lag}..."
    )

    # Theoretical eligibility:
    # required lag timestamp precedes October.

    eligible = con.execute(f"""

        SELECT COUNT(*)

        FROM test_keys

        WHERE t - INTERVAL '{minutes} minutes'

            < TIMESTAMP '{CUTOFF}'

    """).fetchone()[0]

    # Actual availability:
    # the required historical reading exists.

    available = con.execute(f"""

        SELECT COUNT(*)

        FROM test_keys t

        INNER JOIN recent_history_keys h

            ON t.meter_code = h.meter_code

           AND h.t =

               t.t - INTERVAL '{minutes} minutes'

        WHERE

            t.t - INTERVAL '{minutes} minutes'

            < TIMESTAMP '{CUTOFF}'

    """).fetchone()[0]

    if available > eligible:

        raise ValueError(

            f"Lag availability mismatch: {lag}"

        )

    missing_history = eligible - available

    unavailable_future = (

        TOTAL_TEST_ROWS - eligible

    )

    lag_rows.append({

        "lag": lag,

        "hours": lag / 4,

        "eligible_rows": eligible,

        "available_rows": available,

        "missing_historical_rows": missing_history,

        "unavailable_future_rows": unavailable_future,

        "availability_percentage": (

            100 * available / TOTAL_TEST_ROWS

        ),

        "coverage_of_eligible_rows": (

            100 * available / eligible

            if eligible > 0

            else np.nan

        )

    })

    add_feature(

        f"actual_target_lag_{lag}",

        "Partially available lag",

        "Not a complete-month standalone feature",

        available,

        "Only available when the original lag "
        "timestamp precedes the forecast cutoff "
        "and the observation exists."

    )

lag_report = pd.DataFrame(lag_rows)

lag_report.to_csv(

    STATS_DIR / "october_lag_availability.csv",

    index=False

)

print("\n--- OCTOBER LAG AVAILABILITY ---")

print(

    lag_report.round(4)

    .to_string(index=False)

)


# ==========================================
# 12. ADD REMAINING FEATURES TO AUDIT
# ==========================================

for feature in [

    "historical_feeder_median",

    "historical_feeder_std",

    "historical_zero_percentage",

    "historical_reporting_coverage",

    "historical_current_mean",

    "historical_voltage_mean",

    "historical_apparent_energy_mean",

    "historical_terminal_temperature_mean",

    "historical_THD_mean"

]:

    add_feature(

        feature,

        "Historical statistic",

        "Candidate - further availability audit",

        None,

        "Allowed if calculated before each cutoff "
        "using sufficient valid history."

    )

for column in ELECTRICAL_COLUMNS:

    add_feature(

        column,

        "Unavailable future telemetry",

        "Exclude actual October values",

        0,

        "Actual electrical measurement withheld."

    )

add_feature(

    TARGET,

    "Prediction target",

    "Label only",

    0,

    "Actual October imported energy is withheld."

)

add_feature(

    "holiday_indicator",

    "External future-known feature",

    "Pending verified calendar",

    None,

    "Use a calendar known before forecast origin."

)

add_feature(

    "festival_indicator",

    "External future-known feature",

    "Pending verified calendar",

    None,

    "Coordinate with grid operations workstream."

)

add_feature(

    "october_weather_forecast",

    "External forecast feature",

    "Conditional",

    None,

    "Only use forecasts available at forecast origin. "
    "Do not use observed future weather."

)

add_feature(

    "recursive_predicted_lag",

    "Model-generated feature",

    "Conditional",

    None,

    "Generated previous predictions, not actual "
    "future consumption."

)


# ==========================================
# 13. SAVE FEATURE AVAILABILITY MATRIX
# ==========================================

availability = pd.DataFrame(

    availability_rows

)

availability.to_csv(

    STATS_DIR / "feature_availability.csv",

    index=False

)

print("\n--- FEATURE CATEGORY SUMMARY ---")

category_summary = (

    availability.groupby("category")

    .size()

    .rename("feature_count")

    .reset_index()

)

print(

    category_summary.to_string(index=False)

)


# ==========================================
# 14. PLOT ACTUAL LAG AVAILABILITY
# ==========================================

print("\nGenerating lag availability figure...")

plot_data = lag_report.copy()

plot_data["available_pct"] = (

    100 * plot_data["available_rows"]

    / TOTAL_TEST_ROWS

)

plot_data["missing_history_pct"] = (

    100 * plot_data["missing_historical_rows"]

    / TOTAL_TEST_ROWS

)

plot_data["future_pct"] = (

    100 * plot_data["unavailable_future_rows"]

    / TOTAL_TEST_ROWS

)

labels = plot_data["lag"].astype(str)

plt.figure(figsize=(12, 6))

plt.bar(

    labels,

    plot_data["available_pct"],

    color="seagreen",

    label="Available historical readings"

)

plt.bar(

    labels,

    plot_data["missing_history_pct"],

    bottom=plot_data["available_pct"],

    color="orange",

    label="Missing historical readings"

)

plt.bar(

    labels,

    plot_data["future_pct"],

    bottom=(

        plot_data["available_pct"]

        + plot_data["missing_history_pct"]

    ),

    color="lightgray",

    label="Requires future actual readings"

)

plt.xlabel("Lag")

plt.ylabel("Percentage of October test rows")

plt.title("Actual October Lag Feature Availability")

plt.ylim(0, 100)

plt.legend()

save_figure(

    "availability_october_lags.png"

)


# ==========================================
# 15. PLOT HISTORICAL PROFILE AVAILABILITY
# ==========================================

plt.figure(figsize=(12, 6))

plt.barh(

    profile_report["feature"],

    profile_report["availability_percentage"],

    color="steelblue"

)

plt.xlim(0, 100)

plt.xlabel("Percentage of October test rows")

plt.title("Historical Profile Availability")

for i, value in enumerate(

    profile_report["availability_percentage"]

):

    plt.text(

        max(0, value - 1),

        i,

        f"{value:.2f}%",

        va="center",

        ha="right"

    )

save_figure(

    "availability_historical_profiles.png"

)


# ==========================================
# 16. PLOT FEEDER HISTORY DISTRIBUTION
# ==========================================

plt.figure(figsize=(8, 5))

plt.bar(

    [

        "Feeders with history",

        "Cold-start feeders"

    ],

    [

        known_feeders,

        len(cold_feeders)

    ],

    color=[

        "seagreen",

        "coral"

    ]

)

plt.ylabel("Number of October feeders")

plt.title("Historical Data Availability by Feeder")

save_figure(

    "availability_feeder_history.png"

)


# ==========================================
# 17. DOCUMENT FORECAST INFORMATION POLICY
# ==========================================

policy = """

# Forecast Information Policy

## Primary configuration: Fixed-origin full-month forecast

- Forecast origin: 1 October 2026, 00:00 IST.
- Predict all supplied October test keys.
- Use historical measurements from before the origin.
- Use static metadata and future-known calendar features.
- Do not use observed October targets or electrical telemetry.
- Historical statistics must be rebuilt at every
  chronological backtesting cutoff.
- Missing historical features require documented fallbacks.
- Recursive predictions may be used but must not be
  confused with actual future readings.

## Secondary configuration: Day-ahead operational forecast

- Simulate forecasting each subsequent day.
- Actual readings from previous completed days may be used
  only if they would realistically be available at that origin.
- Evaluate this configuration separately.
- Do not present day-ahead validation scores as fixed-origin
  full-month forecasting accuracy.

## External data

- Holiday and festival features must be known in advance.
- Weather forecasts must have been issued before the
  corresponding forecast origin.
- Observed future weather must not be used as if it were
  known at prediction time.

"""

Path(

    "outputs/analysis_reports/forecast_information_policy.md"

).write_text(

    policy.strip() + "\n",

    encoding="utf-8"

)


# ==========================================
# 18. COMPLETION
# ==========================================

print("\n========================================")
print("TASK 2.5 PROCESSING COMPLETE")
print("========================================")

print("Test records:", TOTAL_TEST_ROWS)

print("Test feeders:", TOTAL_TEST_FEEDERS)

print("Audited feature entries:", len(availability))

print("Statistics saved to:", STATS_DIR)

print("Figures saved to:", FIG_DIR)

con.close()
