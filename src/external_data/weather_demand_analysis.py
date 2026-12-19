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

WEATHER_DIR = Path(
    "data/processed/operational_features/weather"
)

STATS_DIR = Path("outputs/operational_analysis/statistics")

FIG_DIR = Path("outputs/operational_analysis/figures")

TEST_PATH = (
    "data/processed/load_survey/test/"
    "feeder_load_survey/*.parquet"
)

HISTORICAL_WEATHER_PATH = (
    WEATHER_DIR / "historical_weather_eda_only.parquet"
)

FORECAST_WEATHER_PATH = (
    WEATHER_DIR / "october_2026_weather_features.parquet"
)

DAILY_DEMAND_PATH = (
    STATS_DIR / "seasonal_daily_statistics.csv"
)

MAPPING_PATH = (
    STATS_DIR / "circle_weather_location_mapping.csv"
)

FORECAST_START = pd.Timestamp("2026-10-01")

FORECAST_END = pd.Timestamp("2026-11-01")

EXPECTED_TEST_ROWS = 3_771_493

MIN_CORRELATION_SAMPLES = 30

MIN_ADJUSTMENT_GROUP = 3

COOLING_REFERENCE_TEMP = 24.0

STATS_DIR.mkdir(parents=True, exist_ok=True)

FIG_DIR.mkdir(parents=True, exist_ok=True)

con = duckdb.connect()

con.execute("SET memory_limit = '2GB'")
con.execute("SET threads = 1")
con.execute("SET preserve_insertion_order = false")

sns.set_theme(style="whitegrid")

print("\n--- CONFIGURATION ---")

print("Memory limit: 2GB")
print("Threads: 1")

print(
    "Minimum correlation samples:",
    MIN_CORRELATION_SAMPLES
)

print(
    "Minimum calendar adjustment group:",
    MIN_ADJUSTMENT_GROUP
)

print(
    "Expected October prediction records:",
    f"{EXPECTED_TEST_ROWS:,}"
)

print("Actual historical weather: EDA only")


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


def calculate_correlations(x, y):

    data = pd.DataFrame({

        "x": x,

        "y": y

    }).dropna()

    data = data[

        np.isfinite(data["x"])

        &

        np.isfinite(data["y"])

    ]

    sample_count = len(data)

    if (

        sample_count < MIN_CORRELATION_SAMPLES

        or data["x"].nunique() < 2

        or data["y"].nunique() < 2

    ):

        return sample_count, np.nan, np.nan

    pearson = data["x"].corr(

        data["y"]

    )

    # Spearman = Pearson correlation of ranks.

    spearman = data["x"].rank().corr(

        data["y"].rank()

    )

    return sample_count, pearson, spearman


# ==========================================
# 3. LOAD HISTORICAL WEATHER
# ==========================================

print("\n--- LOADING HISTORICAL WEATHER ---")

weather = pd.read_parquet(

    HISTORICAL_WEATHER_PATH

)

weather["weather_time"] = pd.to_datetime(

    weather["weather_time"]

)

if (

    weather["weather_time"]

    >= FORECAST_START

).any():

    raise ValueError(

        "Actual October weather detected."

    )

weather["date"] = (

    weather["weather_time"]

    .dt.normalize()

)

weather["cooling_proxy"] = (

    weather["temperature_2m"]

    - COOLING_REFERENCE_TEMP

).clip(lower=0)

print(

    "Historical weather records:",

    f"{len(weather):,}"

)

print(

    "Weather locations:",

    weather["weather_location"].nunique()

)


# ==========================================
# 4. DAILY WEATHER AGGREGATION
# ==========================================

print("\n--- DAILY WEATHER AGGREGATION ---")

instantaneous_weather = (

    weather.groupby(

        [

            "weather_location",

            "date"

        ],

        as_index=False

    )

    .agg(

        available_weather_hours=(

            "weather_time",

            "count"

        ),

        mean_temperature=(

            "temperature_2m",

            "mean"

        ),

        maximum_temperature=(

            "temperature_2m",

            "max"

        ),

        minimum_temperature=(

            "temperature_2m",

            "min"

        ),

        mean_humidity=(

            "relative_humidity_2m",

            "mean"

        ),

        mean_apparent_temperature=(

            "apparent_temperature",

            "mean"

        ),

        mean_wind_speed=(

            "wind_speed_10m",

            "mean"

        ),

        mean_cloud_cover=(

            "cloud_cover",

            "mean"

        ),

        mean_cooling_proxy=(

            "cooling_proxy",

            "mean"

        )

    )

)

# Precipitation and solar radiation describe
# the hour preceding the timestamp.
#
# Shift these measurements to the beginning
# of their respective hourly intervals.

preceding_hour = weather[

    [

        "weather_location",

        "weather_time",

        "precipitation",

        "shortwave_radiation"

    ]

].copy()

preceding_hour["date"] = (

    preceding_hour["weather_time"]

    - pd.Timedelta(hours=1)

).dt.normalize()

accumulated_weather = (

    preceding_hour.groupby(

        [

            "weather_location",

            "date"

        ],

        as_index=False

    )

    .agg(

        accumulated_weather_hours=(

            "weather_time",

            "count"

        ),

        daily_precipitation=(

            "precipitation",

            "sum"

        ),

        mean_solar_radiation=(

            "shortwave_radiation",

            "mean"

        )

    )

)

# Do not treat incomplete accumulated-variable
# days as complete daily measurements.

incomplete_accumulation = (

    accumulated_weather["accumulated_weather_hours"]

    != 24

)

accumulated_weather.loc[

    incomplete_accumulation,

    [

        "daily_precipitation",

        "mean_solar_radiation"

    ]

] = np.nan

daily_weather = instantaneous_weather.merge(

    accumulated_weather,

    on=[

        "weather_location",

        "date"

    ],

    how="left",

    validate="one_to_one"

)

daily_weather.to_csv(

    STATS_DIR

    / "historical_daily_weather_statistics.csv",

    index=False

)

print(

    "Daily weather records:",

    len(daily_weather)

)

print(

    "Incomplete daily instantaneous weather:",

    (

        daily_weather["available_weather_hours"]

        != 24

    ).sum()

)

print(

    "Incomplete daily accumulated weather:",

    (

        daily_weather["accumulated_weather_hours"]

        != 24

    ).sum()

)


# ==========================================
# 5. LOAD DAILY ELECTRICITY DEMAND
# ==========================================

print("\n--- LOADING DAILY DEMAND ---")

demand = pd.read_csv(

    DAILY_DEMAND_PATH,

    parse_dates=["date"]

)

# Use only reliable circle-level demand.

demand = demand[

    (

        demand["hierarchy_level"]

        == "circle"

    )

    &

    (

        demand["reliable_day"] == True

    )

].copy()

mapping = pd.read_csv(MAPPING_PATH)

if mapping["circle"].duplicated().any():

    raise ValueError(

        "Duplicate circle-weather mapping."

    )

demand = demand.merge(

    mapping[

        [

            "circle",

            "weather_location"

        ]

    ],

    on="circle",

    how="left",

    validate="many_to_one"

)

if demand["weather_location"].isna().any():

    raise ValueError(

        "Missing circle-weather mapping."

    )

print(

    "Reliable circle-demand records:",

    len(demand)

)


# ==========================================
# 6. JOIN WEATHER AND ELECTRICITY DATA
# ==========================================

print("\n--- WEATHER-DEMAND JOIN ---")

merged = demand.merge(

    daily_weather,

    on=[

        "weather_location",

        "date"

    ],

    how="left",

    validate="many_to_one",

    indicator=True

)

unmatched = (

    merged["_merge"] != "both"

).sum()

print(

    "Demand rows before join:",

    len(demand)

)

print(

    "Demand rows after join:",

    len(merged)

)

print(

    "Unmatched weather records:",

    unmatched

)

if (

    len(merged) != len(demand)

    or unmatched > 0

):

    raise ValueError(

        "Weather-demand join validation failed."

    )

merged = merged.drop(columns="_merge")

merged["year_month"] = (

    merged["date"]

    .dt.to_period("M")

    .astype(str)

)

# Retain a clear separation from model features.

merged["usage"] = "retrospective_eda_only"

merged.to_csv(

    STATS_DIR

    / "historical_weather_demand_eda.csv",

    index=False

)

print("Weather-demand join: PASS")


# ==========================================
# 7. DEFINE WEATHER VARIABLES AND TARGETS
# ==========================================

WEATHER_FEATURES = [

    "mean_temperature",

    "maximum_temperature",

    "minimum_temperature",

    "mean_humidity",

    "mean_apparent_temperature",

    "daily_precipitation",

    "mean_wind_speed",

    "mean_cloud_cover",

    "mean_solar_radiation",

    "mean_cooling_proxy"

]

DEMAND_TARGETS = [

    "mean_daily_demand",

    "mean_demand_per_feeder"

]


# ==========================================
# 8. CALENDAR-ADJUSTED CORRELATION
# ==========================================

def calendar_adjusted_correlation(

    group,

    weather_feature,

    target

):

    selected = group[

        [

            weather_feature,

            target,

            "year_month",

            "day_type"

        ]

    ].dropna().copy()

    if selected.empty:

        return 0, np.nan, np.nan

    calendar_groups = [

        "year_month",

        "day_type"

    ]

    group_sizes = selected.groupby(

        calendar_groups

    )[weather_feature].transform(

        "count"

    )

    selected = selected[

        group_sizes >= MIN_ADJUSTMENT_GROUP

    ].copy()

    if len(selected) < MIN_CORRELATION_SAMPLES:

        return len(selected), np.nan, np.nan

    selected["weather_residual"] = (

        selected[weather_feature]

        -

        selected.groupby(

            calendar_groups

        )[weather_feature].transform("mean")

    )

    selected["demand_residual"] = (

        selected[target]

        -

        selected.groupby(

            calendar_groups

        )[target].transform("mean")

    )

    return calculate_correlations(

        selected["weather_residual"],

        selected["demand_residual"]

    )


# ==========================================
# 9. WEATHER-DEMAND CORRELATION ANALYSIS
# ==========================================

print(

    "\n--- WEATHER-DEMAND CORRELATION ---"

)

correlation_results = []

for scope in [

    "all_reliable_days",

    "normal_days_only"

]:

    if scope == "normal_days_only":

        analysis_data = merged[

            merged["normal_day"] == True

        ]

    else:

        analysis_data = merged

    for (panel, split, circle), group in (

        analysis_data.groupby(

            [

                "panel",

                "split",

                "circle"

            ]

        )

    ):

        for target in DEMAND_TARGETS:

            for feature in WEATHER_FEATURES:

                raw_count, raw_p, raw_s = (

                    calculate_correlations(

                        group[feature],

                        group[target]

                    )

                )

                adjusted_count, adjusted_p, adjusted_s = (

                    calendar_adjusted_correlation(

                        group,

                        feature,

                        target

                    )

                )

                correlation_results.append({

                    "panel": panel,

                    "split": split,

                    "circle": circle,

                    "scope": scope,

                    "target": target,

                    "weather_feature": feature,

                    "raw_samples": raw_count,

                    "raw_pearson": raw_p,

                    "raw_spearman": raw_s,

                    "adjusted_samples": adjusted_count,

                    "adjusted_pearson": adjusted_p,

                    "adjusted_spearman": adjusted_s

                })

correlation_df = pd.DataFrame(

    correlation_results

)

correlation_df.to_csv(

    STATS_DIR

    / "weather_demand_correlation_report.csv",

    index=False

)

print(

    "Correlation report rows:",

    len(correlation_df)

)


# ==========================================
# 10. TRAINING-ONLY FEATURE RELATIONSHIPS
# ==========================================

# The primary analysis uses:
#
# 1. Training data only.
# 2. Fixed feeder cohort.
# 3. Reliable normal days.
# 4. Demand per reporting feeder.

primary_correlations = correlation_df[

    (

        correlation_df["panel"]

        == "fixed_cohort"

    )

    &

    (

        correlation_df["split"]

        == "train"

    )

    &

    (

        correlation_df["scope"]

        == "normal_days_only"

    )

    &

    (

        correlation_df["target"]

        == "mean_demand_per_feeder"

    )

].copy()

primary_correlations.to_csv(

    STATS_DIR

    / "training_weather_correlations.csv",

    index=False

)

print(

    "\n--- TRAINING WEATHER CORRELATIONS ---"

)

print(

    primary_correlations[

        [

            "circle",

            "weather_feature",

            "raw_samples",

            "raw_pearson",

            "adjusted_samples",

            "adjusted_pearson",

            "adjusted_spearman"

        ]

    ].round(4).to_string(index=False)

)


# ==========================================
# 11. CROSS-CIRCLE CORRELATION SUMMARY
# ==========================================

feature_summary = (

    primary_correlations.groupby(

        "weather_feature",

        as_index=False

    )

    .agg(

        valid_raw_circles=(

            "raw_pearson",

            "count"

        ),

        median_raw_pearson=(

            "raw_pearson",

            "median"

        ),

        median_raw_spearman=(

            "raw_spearman",

            "median"

        ),

        valid_adjusted_circles=(

            "adjusted_pearson",

            "count"

        ),

        median_adjusted_pearson=(

            "adjusted_pearson",

            "median"

        ),

        median_adjusted_spearman=(

            "adjusted_spearman",

            "median"

        )

    )

)

feature_summary["absolute_adjusted_pearson"] = (

    feature_summary["median_adjusted_pearson"]

    .abs()

)

feature_summary = feature_summary.sort_values(

    "absolute_adjusted_pearson",

    ascending=False,

    na_position="last"

)

feature_summary.to_csv(

    STATS_DIR

    / "weather_feature_correlation_summary.csv",

    index=False

)

print(

    "\n--- CROSS-CIRCLE WEATHER SUMMARY ---"

)

print(

    feature_summary.round(4).to_string(

        index=False

    )

)


# ==========================================
# 12. TEMPERATURE RESPONSE ANALYSIS
# ==========================================

print(

    "\n--- TEMPERATURE RESPONSE ANALYSIS ---"

)

training_daily = merged[

    (

        merged["panel"]

        == "fixed_cohort"

    )

    &

    (

        merged["split"]

        == "train"

    )

    &

    (

        merged["normal_day"] == True

    )

].copy()

training_daily["temperature_bin"] = (

    np.floor(

        training_daily["mean_temperature"]

        / 2

    ) * 2

)

temperature_response = (

    training_daily.groupby(

        [

            "circle",

            "temperature_bin"

        ],

        as_index=False

    )

    .agg(

        available_days=(

            "date",

            "nunique"

        ),

        mean_temperature=(

            "mean_temperature",

            "mean"

        ),

        mean_demand_per_feeder=(

            "mean_demand_per_feeder",

            "mean"

        )

    )

)

temperature_response = temperature_response[

    temperature_response["available_days"] >= 5

]

temperature_response.to_csv(

    STATS_DIR

    / "temperature_demand_response.csv",

    index=False

)


# ==========================================
# 13. RAW CORRELATION HEATMAP
# ==========================================

print("\nGenerating visualizations...")

raw_heatmap = primary_correlations.pivot(

    index="weather_feature",

    columns="circle",

    values="raw_pearson"

)

plt.figure(figsize=(12, 8))

sns.heatmap(

    raw_heatmap,

    annot=True,

    fmt=".2f",

    cmap="RdBu_r",

    center=0,

    vmin=-1,

    vmax=1,

    cbar_kws={

        "label": "Pearson Correlation"

    }

)

plt.title(

    "Historical Weather-Demand Correlations\n"

    "Fixed Cohort - Training Normal Days"

)

plt.xlabel("Circle")
plt.ylabel("Weather Variable")

save_figure(

    "36_weather_demand_correlation_heatmap.png"

)


# ==========================================
# 14. CALENDAR-ADJUSTED CORRELATION HEATMAP
# ==========================================

adjusted_heatmap = primary_correlations.pivot(

    index="weather_feature",

    columns="circle",

    values="adjusted_pearson"

)

plt.figure(figsize=(12, 8))

sns.heatmap(

    adjusted_heatmap,

    annot=True,

    fmt=".2f",

    cmap="RdBu_r",

    center=0,

    vmin=-1,

    vmax=1,

    cbar_kws={

        "label": "Adjusted Pearson Correlation"

    }

)

plt.title(

    "Weather-Demand Correlations After "

    "Calendar Adjustment"

)

plt.xlabel("Circle")
plt.ylabel("Weather Variable")

save_figure(

    "37_calendar_adjusted_weather_correlation.png"

)


# ==========================================
# 15. RAW VS ADJUSTED CORRELATION
# ==========================================

correlation_plot = feature_summary.melt(

    id_vars="weather_feature",

    value_vars=[

        "median_raw_pearson",

        "median_adjusted_pearson"

    ],

    var_name="correlation_type",

    value_name="correlation"

)

plt.figure(figsize=(13, 8))

sns.barplot(

    data=correlation_plot,

    x="correlation",

    y="weather_feature",

    hue="correlation_type"

)

plt.axvline(

    0,

    color="black",

    linestyle="--"

)

plt.title(

    "Raw versus Calendar-Adjusted "

    "Weather Correlations"

)

plt.xlabel("Median Cross-Circle Correlation")

plt.ylabel("Weather Variable")

save_figure(

    "38_raw_vs_adjusted_weather_correlations.png"

)


# ==========================================
# 16. TEMPERATURE-DEMAND RESPONSE CURVES
# ==========================================

if not temperature_response.empty:

    plt.figure(figsize=(12, 7))

    sns.lineplot(

        data=temperature_response,

        x="temperature_bin",

        y="mean_demand_per_feeder",

        hue="circle",

        marker="o"

    )

    plt.title(

        "Electricity Demand Response to Temperature\n"

        "Fixed Cohort - Reliable Training Normal Days"

    )

    plt.xlabel("Daily Mean Temperature Bin (°C)")

    plt.ylabel(

        "Recorded Demand per Reporting Feeder"

    )

    save_figure(

        "39_temperature_demand_response.png"

    )


# ==========================================
# 17. LOAD OCTOBER WEATHER FEATURES
# ==========================================

print(

    "\n--- OCTOBER WEATHER FEATURE VALIDATION ---"

)

october_weather = pd.read_parquet(

    FORECAST_WEATHER_PATH

)

october_weather["weather_time"] = pd.to_datetime(

    october_weather["weather_time"]

)

reference_end = pd.to_datetime(

    october_weather["reference_period_end"]

)

invalid_sources = (

    (

        reference_end >= FORECAST_START

    )

    |

    (

        october_weather["weather_feature_type"]

        != "historical_reference_profile"

    )

).sum()

duplicate_keys = october_weather.duplicated(

    [

        "circle",

        "weather_time"

    ]

).sum()

invalid_weather_times = (

    (

        october_weather["weather_time"]

        < FORECAST_START

    )

    |

    (

        october_weather["weather_time"]

        >= FORECAST_END

    )

).sum()

weather_feature_columns = [

    column

    for column in october_weather.columns

    if column.startswith("climate_")

]

if not weather_feature_columns:

    raise ValueError(

        "No reference weather features found."

    )

missing_weather_features = (

    october_weather[weather_feature_columns]

    .isna()

    .sum()

    .sum()

)

print(

    "October hourly weather rows:",

    len(october_weather)

)

print(

    "Weather feature columns:",

    len(weather_feature_columns)

)

print(

    "Duplicate weather keys:",

    duplicate_keys

)

print(

    "Invalid reference sources:",

    invalid_sources

)

print(

    "Invalid October weather timestamps:",

    invalid_weather_times

)

print(

    "Missing weather feature values:",

    missing_weather_features

)

if (

    len(october_weather) != 3720

    or duplicate_keys > 0

    or invalid_sources > 0

    or invalid_weather_times > 0

    or missing_weather_features > 0

):

    raise ValueError(

        "October weather feature validation failed."

    )

print("October weather feature validation: PASS")


# ==========================================
# 18. TEST DATA FEATURE JOIN AUDIT
# ==========================================

print(

    "\n--- OCTOBER TEST WEATHER JOIN AUDIT ---"

)

con.register(

    "forecast_weather",

    october_weather

)

test_records = con.execute(f"""

    SELECT COUNT(*)

    FROM read_parquet('{TEST_PATH}')

""").fetchone()[0]

# weather_time represents the hour containing
# each electricity interval's starting time.

join_audit = con.execute(f"""

    SELECT

        COUNT(*) AS joined_records,

        COUNT(w.weather_time)
            AS matched_weather_records,

        COUNT(*) FILTER (

            WHERE w.weather_time IS NULL

        ) AS unmatched_weather_records

    FROM read_parquet('{TEST_PATH}') t

    LEFT JOIN forecast_weather w

        ON t.circle = w.circle

        AND DATE_TRUNC(

            'hour',

            t.INTERVAL_START_TIME

        ) = w.weather_time

""").df()

join_audit["original_test_records"] = (

    test_records

)

join_audit["additional_rows"] = (

    join_audit["joined_records"]

    - test_records

)

join_audit["weather_availability_percentage"] = (

    join_audit["matched_weather_records"]

    / test_records

    * 100

)

join_audit["status"] = np.where(

    (

        join_audit["original_test_records"]

        == EXPECTED_TEST_ROWS

    )

    &

    (

        join_audit["joined_records"]

        == test_records

    )

    &

    (

        join_audit["unmatched_weather_records"]

        == 0

    ),

    "PASS",

    "FAIL"

)

join_audit.to_csv(

    STATS_DIR

    / "test_weather_feature_join_audit.csv",

    index=False

)

print(

    join_audit.to_string(index=False)

)

if (join_audit["status"] != "PASS").any():

    raise ValueError(

        "October test weather join failed."

    )


# ==========================================
# 19. CIRCLE-WISE FEATURE AVAILABILITY
# ==========================================

circle_availability = con.execute(f"""

    SELECT

        t.circle,

        COUNT(*) AS test_records,

        COUNT(w.weather_time)
            AS available_weather_records,

        100.0 * COUNT(w.weather_time)

            / NULLIF(COUNT(*), 0)

            AS availability_percentage

    FROM read_parquet('{TEST_PATH}') t

    LEFT JOIN forecast_weather w

        ON t.circle = w.circle

        AND DATE_TRUNC(

            'hour',

            t.INTERVAL_START_TIME

        ) = w.weather_time

    GROUP BY t.circle

    ORDER BY t.circle

""").df()

circle_availability.to_csv(

    STATS_DIR

    / "circle_weather_feature_availability.csv",

    index=False

)

print(

    "\n--- CIRCLE WEATHER AVAILABILITY ---"

)

print(

    circle_availability.to_string(index=False)

)

con.unregister("forecast_weather")


# ==========================================
# 20. FEATURE FEASIBILITY REGISTRY
# ==========================================

feature_registry = pd.DataFrame({

    "feature": weather_feature_columns,

    "source": "ERA5 historical reference profile",

    "reference_period": "2020-2024",

    "available_for_full_october": True,

    "requires_actual_october_weather": False,

    "recommended_usage": "candidate_feature",

    "requires_ablation_testing": True

})

feature_registry.to_csv(

    STATS_DIR

    / "weather_feature_feasibility.csv",

    index=False

)

print(

    "\n--- WEATHER FEATURE FEASIBILITY ---"

)

print(

    feature_registry[

        [

            "feature",

            "available_for_full_october",

            "requires_actual_october_weather",

            "recommended_usage"

        ]

    ].to_string(index=False)

)


# ==========================================
# 21. SAVE EXTERNAL DATA FEASIBILITY REPORT
# ==========================================

report_lines = [

    "# External Weather Data Feasibility",

    "",

    "## Selected source",

    "Open-Meteo Historical Weather API, "

    "using Copernicus ERA5 reanalysis.",

    "",

    "## Geographic mapping",

    "Four approximate public geographical "

    "locations are mapped to the five utility circles.",

    "These are not verified feeder coordinates.",

    "",

    "## Historical weather analysis",

    "Actual historical weather is used only for "

    "retrospective demand analysis.",

    "Primary correlations use fixed-cohort, "

    "training-only reliable normal days.",

    "Calendar-adjusted correlations remove "

    "average month and weekday/weekend effects.",

    "",

    "## Fixed-origin forecasting policy",

    "October weather features are derived from "

    "the 2020-2024 historical reference period.",

    "Actual October 2026 weather is not used.",

    "",

    "## Feature join validation",

    f"Expected test records: {EXPECTED_TEST_ROWS:,}",

    f"Actual test records: {test_records:,}",

    f"Weather feature columns: {len(weather_feature_columns)}",

    "Test weather join: PASS",

    "",

    "## Limitations",

    "- Weather proxies do not represent exact feeder conditions.",

    "- Reference profiles cannot predict individual extreme events.",

    "- Correlation does not establish causal demand impacts.",

    "- Actual future weather is not available to a fixed-origin model.",

    "- Reference profiles overlap with calendar features.",

    "- Model ablation testing is required to establish incremental value.",

    "- No confirmed feeder-level cyclone or weather-outage labels exist.",

    "",

    "## Sources",

    "https://open-meteo.com/en/docs/historical-weather-api",

    "https://open-meteo.com/en/license",

    "https://open-meteo.com/en/terms",

    "https://cds.climate.copernicus.eu/",

    "https://power.larc.nasa.gov/",

    "https://dsp.imdpune.gov.in/",

    "https://rsmcnewdelhi.imd.gov.in/"

]

(STATS_DIR / "external_data_feasibility.md").write_text(

    "\n".join(report_lines),

    encoding="utf-8"

)


# ==========================================
# 22. FINAL SUMMARY
# ==========================================

print(

    "\n--- WEATHER ANALYSIS SUMMARY ---"

)

print(

    "Weather-demand EDA records:",

    len(merged)

)

print(

    "Correlation report rows:",

    len(correlation_df)

)

print(

    "Primary training correlation rows:",

    len(primary_correlations)

)

print(

    "Available forecast weather features:",

    len(weather_feature_columns)

)

print(

    "October test weather availability:",

    f"{join_audit['weather_availability_percentage'].iloc[0]:.2f}%"

)

print(

    "Additional test rows created:",

    int(join_audit["additional_rows"].iloc[0])

)

print(

    "Actual October weather used: NO"

)

print("Statistics:", STATS_DIR)

print("Figures:", FIG_DIR)

con.close()

print(

    "\nWEATHER DEMAND ANALYSIS COMPLETED."

)