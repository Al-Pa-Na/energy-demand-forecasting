from pathlib import Path
import json
import time

import requests
import pandas as pd
import numpy as np

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


# ==========================================
# 1. CONFIGURATION
# ==========================================

WEATHER_DIR = Path(
    "data/processed/operational_features/weather"
)

CACHE_DIR = WEATHER_DIR / "api_cache"

STATS_DIR = Path("outputs/operational_analysis/statistics")
FIG_DIR = Path("outputs/operational_analysis/figures")

for directory in [

    WEATHER_DIR,
    CACHE_DIR,
    STATS_DIR,
    FIG_DIR

]:

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

API_URL = (
    "https://archive-api.open-meteo.com/v1/archive"
)

MODEL = "era5"

TIMEZONE = "Asia/Kolkata"

# Historical reference period

CLIMATE_START = "2020-01-01"
CLIMATE_END = "2024-12-31"

# Observed-weather period for EDA only

HISTORICAL_START = "2025-10-01"
HISTORICAL_END = "2026-09-30"

# Electricity forecasting calendar

FEATURE_START = "2025-10-01"
FEATURE_END = "2026-10-31"

FORECAST_START = pd.Timestamp("2026-10-01")

COOLING_REFERENCE_TEMP = 24.0

WEATHER_VARIABLES = [

    "temperature_2m",

    "relative_humidity_2m",

    "apparent_temperature",

    "precipitation",

    "wind_speed_10m",

    "cloud_cover",

    "shortwave_radiation"

]

sns.set_theme(style="whitegrid")

print("\n--- CONFIGURATION ---")
print("Weather model:", MODEL)
print("Timezone:", TIMEZONE)
print("Historical reference:", CLIMATE_START, CLIMATE_END)
print("Observed-weather EDA:", HISTORICAL_START, HISTORICAL_END)
print("Feature calendar:", FEATURE_START, FEATURE_END)
print("Weather variables:", len(WEATHER_VARIABLES))
print("Actual October 2026 weather excluded")


# ==========================================
# 2. REPRESENTATIVE PUBLIC LOCATIONS
# ==========================================

# Approximate public geographic locations.
# These are not actual feeder coordinates.

LOCATIONS = {

    "bhubaneswar": {

        "latitude": 20.27,

        "longitude": 85.83

    },

    "cuttack": {

        "latitude": 20.47,

        "longitude": 85.93

    },

    "paradeep": {

        "latitude": 20.30,

        "longitude": 86.68

    },

    "dhenkanal": {

        "latitude": 20.67,

        "longitude": 85.60

    }

}

CIRCLE_MAPPING = {

    "BBSR-01": "bhubaneswar",

    "BBSR-02": "bhubaneswar",

    "CUTTACK": "cuttack",

    "PARADEEP": "paradeep",

    "DHENKANAL": "dhenkanal"

}

mapping_df = pd.DataFrame({

    "circle": list(CIRCLE_MAPPING.keys()),

    "weather_location": list(
        CIRCLE_MAPPING.values()
    )

})

mapping_df["latitude"] = (

    mapping_df["weather_location"].map(

        lambda x: LOCATIONS[x]["latitude"]

    )

)

mapping_df["longitude"] = (

    mapping_df["weather_location"].map(

        lambda x: LOCATIONS[x]["longitude"]

    )

)

mapping_df["mapping_type"] = (
    "approximate_city_proxy"
)

mapping_df.to_csv(

    STATS_DIR
    / "circle_weather_location_mapping.csv",

    index=False

)

print("\n--- WEATHER LOCATION MAPPING ---")

print(
    mapping_df.to_string(index=False)
)

print(

    "Unique weather locations:",

    len(LOCATIONS)

)


# ==========================================
# 3. CONFIGURE REQUEST SESSION
# ==========================================

session = requests.Session()

retry_strategy = Retry(

    total=4,

    backoff_factor=2,

    status_forcelist=[

        429,

        500,

        502,

        503,

        504

    ],

    allowed_methods=["GET"],

    respect_retry_after_header=True

)

adapter = HTTPAdapter(

    max_retries=retry_strategy

)

session.mount("https://", adapter)


# ==========================================
# 4. WEATHER VALIDATION FUNCTION
# ==========================================

def validate_weather_response(

    payload,

    location,

    start_date,

    end_date

):

    if "hourly" not in payload:

        raise ValueError(

            f"Missing hourly weather data: "

            f"{location}"

        )

    if payload.get("utc_offset_seconds") != 19800:

        raise ValueError(

            f"Unexpected UTC offset: {location}"

        )

    hourly = payload["hourly"]

    missing_variables = [

        variable

        for variable in WEATHER_VARIABLES

        if variable not in hourly

    ]

    if missing_variables:

        raise ValueError(

            f"Missing variables: {missing_variables}"

        )

    df = pd.DataFrame(hourly)

    df = df.rename(

        columns={"time": "weather_time"}

    )

    df["weather_time"] = pd.to_datetime(

        df["weather_time"]

    )

    expected_times = pd.date_range(

        start=pd.Timestamp(start_date),

        end=(

            pd.Timestamp(end_date)

            + pd.Timedelta(days=1)

        ),

        freq="h",

        inclusive="left"

    )

    if not np.array_equal(

        df["weather_time"].to_numpy(),

        expected_times.to_numpy()

    ):

        raise ValueError(

            f"Unexpected hourly timestamps: "

            f"{location}"

        )

    if df["weather_time"].duplicated().any():

        raise ValueError(

            "Duplicate weather timestamps detected."

        )

    df[WEATHER_VARIABLES] = (

        df[WEATHER_VARIABLES]

        .apply(pd.to_numeric, errors="coerce")

    )

    missing_values = (

        df[WEATHER_VARIABLES].isna().sum().sum()

    )

    invalid_values = (

        ~np.isfinite(

            df[WEATHER_VARIABLES].to_numpy()

        )

    ).sum()

    if missing_values > 0 or invalid_values > 0:

        raise ValueError(

            f"Missing or invalid weather readings "

            f"for {location}"

        )

    invalid_humidity = (

        (

            df["relative_humidity_2m"] < 0

        )

        |

        (

            df["relative_humidity_2m"] > 100

        )

    ).sum()

    invalid_cloud_cover = (

        (

            df["cloud_cover"] < 0

        )

        |

        (

            df["cloud_cover"] > 100

        )

    ).sum()

    negative_weather_values = (

        df[

            [

                "precipitation",

                "wind_speed_10m",

                "shortwave_radiation"

            ]

        ] < -1e-8

    ).sum().sum()

    if (

        invalid_humidity > 0

        or invalid_cloud_cover > 0

        or negative_weather_values > 0

    ):

        raise ValueError(

            "Weather physical range validation failed."

        )

    df["weather_location"] = location

    df["requested_latitude"] = (

        LOCATIONS[location]["latitude"]

    )

    df["requested_longitude"] = (

        LOCATIONS[location]["longitude"]

    )

    df["returned_latitude"] = payload.get(

        "latitude",

        np.nan

    )

    df["returned_longitude"] = payload.get(

        "longitude",

        np.nan

    )

    return df


# ==========================================
# 5. DOWNLOAD WEATHER DATA
# ==========================================

def fetch_weather(

    location,

    start_date,

    end_date

):

    cache_path = CACHE_DIR / (

        f"{location}_{MODEL}_"

        f"{start_date}_{end_date}.json"

    )

    if cache_path.exists():

        print(

            "Loading cached weather:",

            cache_path.name

        )

        with open(

            cache_path,

            "r",

            encoding="utf-8"

        ) as file:

            payload = json.load(file)

    else:

        print(

            f"Downloading {location}: "

            f"{start_date} to {end_date}"

        )

        params = {

            "latitude": LOCATIONS[location][
                "latitude"
            ],

            "longitude": LOCATIONS[location][
                "longitude"
            ],

            "start_date": start_date,

            "end_date": end_date,

            "hourly": ",".join(
                WEATHER_VARIABLES
            ),

            "timezone": TIMEZONE,

            "models": MODEL,

            "temperature_unit": "celsius",

            "wind_speed_unit": "kmh",

            "precipitation_unit": "mm"

        }

        response = session.get(

            API_URL,

            params=params,

            timeout=180

        )

        response.raise_for_status()

        payload = response.json()

        # Validate before caching the response.

        validate_weather_response(

            payload,

            location,

            start_date,

            end_date

        )

        with open(

            cache_path,

            "w",

            encoding="utf-8"

        ) as file:

            json.dump(

                payload,

                file

            )

        time.sleep(1)

    df = validate_weather_response(

        payload,

        location,

        start_date,

        end_date

    )

    print(

        "Weather rows:",

        f"{len(df):,}",

        "| Validation: PASS"

    )

    return df


# ==========================================
# 6. GENERATE YEARLY DOWNLOAD WINDOWS
# ==========================================

def create_yearly_windows(

    start_date,

    end_date

):

    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)

    windows = []

    for year in range(

        start.year,

        end.year + 1

    ):

        window_start = max(

            start,

            pd.Timestamp(f"{year}-01-01")

        )

        window_end = min(

            end,

            pd.Timestamp(f"{year}-12-31")

        )

        windows.append(

            (

                window_start.strftime(
                    "%Y-%m-%d"
                ),

                window_end.strftime(
                    "%Y-%m-%d"
                )

            )

        )

    return windows


# ==========================================
# 7. DOWNLOAD HISTORICAL REFERENCE WEATHER
# ==========================================

print(

    "\n--- DOWNLOADING 2020-2024 "

    "REFERENCE WEATHER ---"

)

reference_frames = []

reference_windows = create_yearly_windows(

    CLIMATE_START,

    CLIMATE_END

)

for location in LOCATIONS:

    for start_date, end_date in reference_windows:

        weather = fetch_weather(

            location,

            start_date,

            end_date

        )

        reference_frames.append(weather)

reference_weather = pd.concat(

    reference_frames,

    ignore_index=True

)

reference_weather.to_parquet(

    WEATHER_DIR
    / "reference_weather_2020_2024.parquet",

    index=False

)

print(

    "\nHistorical reference weather rows:",

    f"{len(reference_weather):,}"

)


# ==========================================
# 8. DOWNLOAD HISTORICAL WEATHER FOR EDA
# ==========================================

print(

    "\n--- DOWNLOADING HISTORICAL "

    "WEATHER FOR EDA ---"

)

historical_frames = []

historical_windows = create_yearly_windows(

    HISTORICAL_START,

    HISTORICAL_END

)

for location in LOCATIONS:

    for start_date, end_date in historical_windows:

        weather = fetch_weather(

            location,

            start_date,

            end_date

        )

        historical_frames.append(weather)

historical_weather = pd.concat(

    historical_frames,

    ignore_index=True

)

historical_weather["data_usage"] = (

    "retrospective_eda_only"

)

historical_weather.to_parquet(

    WEATHER_DIR
    / "historical_weather_eda_only.parquet",

    index=False

)

print(

    "Historical EDA weather rows:",

    f"{len(historical_weather):,}"

)


# ==========================================
# 9. VALIDATE COMPLETE WEATHER DATASETS
# ==========================================

print("\n--- WEATHER DATASET VALIDATION ---")

validation_results = []

for name, df, start, end in [

    (

        "reference_weather",

        reference_weather,

        CLIMATE_START,

        CLIMATE_END

    ),

    (

        "historical_weather",

        historical_weather,

        HISTORICAL_START,

        HISTORICAL_END

    )

]:

    expected_hours = len(

        pd.date_range(

            start,

            pd.Timestamp(end)

            + pd.Timedelta(days=1),

            freq="h",

            inclusive="left"

        )

    )

    expected_rows = (

        expected_hours

        * len(LOCATIONS)

    )

    duplicate_rows = df.duplicated(

        [

            "weather_location",

            "weather_time"

        ]

    ).sum()

    missing_values = (

        df[WEATHER_VARIABLES]

        .isna()

        .sum()

        .sum()

    )

    future_records = (

        df["weather_time"]

        >= FORECAST_START

    ).sum()

    status = (

        "PASS"

        if (

            len(df) == expected_rows

            and duplicate_rows == 0

            and missing_values == 0

            and future_records == 0

        )

        else "FAIL"

    )

    validation_results.append({

        "dataset": name,

        "actual_rows": len(df),

        "expected_rows": expected_rows,

        "duplicate_rows": duplicate_rows,

        "missing_values": missing_values,

        "future_october_records": future_records,

        "status": status

    })

weather_audit = pd.DataFrame(

    validation_results

)

weather_audit.to_csv(

    STATS_DIR / "weather_data_validation.csv",

    index=False

)

print(

    weather_audit.to_string(index=False)

)

if (weather_audit["status"] != "PASS").any():

    raise ValueError(

        "Weather dataset validation failed."

    )


# ==========================================
# 10. BUILD HISTORICAL WEATHER PROFILES
# ==========================================

print(

    "\n--- HISTORICAL WEATHER "

    "REFERENCE PROFILES ---"

)

reference_weather["month"] = (

    reference_weather["weather_time"]

    .dt.month

)

reference_weather["hour"] = (

    reference_weather["weather_time"]

    .dt.hour

)

reference_weather["rain_indicator"] = (

    reference_weather["precipitation"]

    >= 0.1

).astype(int)

reference_weather["cooling_proxy"] = (

    reference_weather["temperature_2m"]

    - COOLING_REFERENCE_TEMP

).clip(lower=0)

weather_profile = (

    reference_weather.groupby(

        [

            "weather_location",

            "month",

            "hour"

        ],

        as_index=False

    )

    .agg(

        weather_reference_samples=(

            "temperature_2m",

            "count"

        ),

        climate_temperature_mean=(

            "temperature_2m",

            "mean"

        ),

        climate_temperature_std=(

            "temperature_2m",

            "std"

        ),

        climate_temperature_p10=(

            "temperature_2m",

            lambda x: x.quantile(0.10)

        ),

        climate_temperature_p90=(

            "temperature_2m",

            lambda x: x.quantile(0.90)

        ),

        climate_humidity_mean=(

            "relative_humidity_2m",

            "mean"

        ),

        climate_apparent_temperature_mean=(

            "apparent_temperature",

            "mean"

        ),

        climate_precipitation_mean=(

            "precipitation",

            "mean"

        ),

        climate_rain_probability=(

            "rain_indicator",

            "mean"

        ),

        climate_wind_speed_mean=(

            "wind_speed_10m",

            "mean"

        ),

        climate_cloud_cover_mean=(

            "cloud_cover",

            "mean"

        ),

        climate_solar_radiation_mean=(

            "shortwave_radiation",

            "mean"

        ),

        climate_cooling_proxy_mean=(

            "cooling_proxy",

            "mean"

        )

    )

)

weather_profile.to_csv(

    STATS_DIR

    / "historical_weather_reference_profiles.csv",

    index=False

)

print(

    "Weather reference profile rows:",

    len(weather_profile)

)

print(

    "Expected profile rows:",

    len(LOCATIONS) * 12 * 24

)


# ==========================================
# 11. GENERATE FORECAST-SAFE FEATURES
# ==========================================

print(

    "\n--- GENERATING FORECAST-SAFE "

    "WEATHER FEATURES ---"

)

feature_hours = pd.DataFrame({

    "weather_time": pd.date_range(

        start=FEATURE_START,

        end=(

            pd.Timestamp(FEATURE_END)

            + pd.Timedelta(days=1)

        ),

        freq="h",

        inclusive="left"

    )

})

features = feature_hours.merge(

    mapping_df[

        [

            "circle",

            "weather_location"

        ]

    ],

    how="cross"

)

features["month"] = (

    features["weather_time"]

    .dt.month

)

features["hour"] = (

    features["weather_time"]

    .dt.hour

)

features = features.merge(

    weather_profile,

    on=[

        "weather_location",

        "month",

        "hour"

    ],

    how="left",

    validate="many_to_one"

)

features["reference_period_start"] = (

    CLIMATE_START

)

features["reference_period_end"] = (

    CLIMATE_END

)

features["weather_feature_type"] = (

    "historical_reference_profile"

)

features = features.sort_values(

    [

        "circle",

        "weather_time"

    ]

)

features.to_parquet(

    WEATHER_DIR

    / "circle_hourly_weather_features.parquet",

    index=False

)

october_features = features[

    features["weather_time"]

    >= FORECAST_START

].copy()

october_features.to_parquet(

    WEATHER_DIR

    / "october_2026_weather_features.parquet",

    index=False

)

print(

    "Total generated hourly feature rows:",

    f"{len(features):,}"

)

print(

    "October hourly feature rows:",

    f"{len(october_features):,}"

)


# ==========================================
# 12. VALIDATE FORECAST WEATHER FEATURES
# ==========================================

print(

    "\n--- FORECAST FEATURE VALIDATION ---"

)

expected_feature_rows = (

    len(feature_hours)

    * len(CIRCLE_MAPPING)

)

expected_october_rows = (

    31 * 24 * len(CIRCLE_MAPPING)

)

duplicate_features = features.duplicated(

    [

        "circle",

        "weather_time"

    ]

).sum()

missing_feature_values = (

    features.isna().sum().sum()

)

invalid_reference_dates = (

    pd.to_datetime(

        features["reference_period_end"]

    )

    >= START_OF_ELECTRICITY_DATA

).sum() if False else (

    pd.to_datetime(

        features["reference_period_end"]

    )

    >= pd.Timestamp(FEATURE_START)

).sum()

invalid_rain_probability = (

    (

        features["climate_rain_probability"] < 0

    )

    |

    (

        features["climate_rain_probability"] > 1

    )

).sum()

print(

    "Expected feature rows:",

    expected_feature_rows

)

print(

    "Expected October feature rows:",

    expected_october_rows

)

print(

    "Duplicate feature rows:",

    duplicate_features

)

print(

    "Missing feature values:",

    missing_feature_values

)

print(

    "Invalid reference dates:",

    invalid_reference_dates

)

print(

    "Invalid rain probabilities:",

    invalid_rain_probability

)

if (

    len(features) != expected_feature_rows

    or len(october_features) != expected_october_rows

    or duplicate_features > 0

    or missing_feature_values > 0

    or invalid_reference_dates > 0

    or invalid_rain_probability > 0

):

    raise ValueError(

        "Forecast weather feature validation failed."

    )

print("Forecast weather feature validation: PASS")


# ==========================================
# 13. MONTHLY WEATHER SUMMARY
# ==========================================

monthly_weather = (

    reference_weather.groupby(

        [

            "weather_location",

            "month"

        ],

        as_index=False

    )

    .agg(

        mean_temperature=(

            "temperature_2m",

            "mean"

        ),

        mean_humidity=(

            "relative_humidity_2m",

            "mean"

        ),

        mean_apparent_temperature=(

            "apparent_temperature",

            "mean"

        ),

        mean_hourly_precipitation=(

            "precipitation",

            "mean"

        ),

        mean_wind_speed=(

            "wind_speed_10m",

            "mean"

        ),

        mean_solar_radiation=(

            "shortwave_radiation",

            "mean"

        )

    )

)

monthly_weather.to_csv(

    STATS_DIR

    / "monthly_weather_reference_summary.csv",

    index=False

)

print("\n--- MONTHLY TEMPERATURE SUMMARY ---")

print(

    monthly_weather.pivot(

        index="month",

        columns="weather_location",

        values="mean_temperature"

    ).round(2).to_string()

)


# ==========================================
# 14. VISUALIZATION HELPER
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
# 15. MONTHLY TEMPERATURE PROFILES
# ==========================================

print("\nGenerating visualizations...")

plt.figure(figsize=(12, 6))

sns.lineplot(

    data=monthly_weather,

    x="month",

    y="mean_temperature",

    hue="weather_location",

    marker="o"

)

plt.title(

    "Historical Monthly Temperature Profiles\n"

    "2020-2024 Reference Period"

)

plt.xlabel("Month")
plt.ylabel("Mean Temperature (°C)")
plt.xticks(range(1, 13))

save_figure(

    "32_monthly_temperature_profiles.png"

)


# ==========================================
# 16. MONTHLY HUMIDITY PROFILES
# ==========================================

plt.figure(figsize=(12, 6))

sns.lineplot(

    data=monthly_weather,

    x="month",

    y="mean_humidity",

    hue="weather_location",

    marker="o"

)

plt.title(

    "Historical Monthly Humidity Profiles\n"

    "2020-2024 Reference Period"

)

plt.xlabel("Month")
plt.ylabel("Mean Relative Humidity (%)")
plt.xticks(range(1, 13))

save_figure(

    "33_monthly_humidity_profiles.png"

)


# ==========================================
# 17. MONTHLY PRECIPITATION PROFILE
# ==========================================

plt.figure(figsize=(12, 6))

sns.lineplot(

    data=monthly_weather,

    x="month",

    y="mean_hourly_precipitation",

    hue="weather_location",

    marker="o"

)

plt.title(

    "Historical Monthly Precipitation Profiles"

)

plt.xlabel("Month")
plt.ylabel("Mean Hourly Precipitation (mm)")
plt.xticks(range(1, 13))

save_figure(

    "34_monthly_precipitation_profiles.png"

)


# ==========================================
# 18. OCTOBER TEMPERATURE PROFILE
# ==========================================

october_profile = weather_profile[

    weather_profile["month"] == 10

]

plt.figure(figsize=(12, 6))

sns.lineplot(

    data=october_profile,

    x="hour",

    y="climate_temperature_mean",

    hue="weather_location",

    marker="o"

)

plt.title(

    "Typical October Hourly Temperature\n"

    "Based on 2020-2024 Historical Weather"

)

plt.xlabel("Hour of Day (IST)")
plt.ylabel("Reference Temperature (°C)")
plt.xticks(range(0, 24, 2))

save_figure(

    "35_october_reference_temperature.png"

)


# ==========================================
# 19. SAVE WEATHER FEATURE POLICY
# ==========================================

policy = pd.DataFrame([

    {

        "dataset":

            "reference_weather_2020_2024.parquet",

        "usage":

            "Build historical weather profiles",

        "model_feature_allowed":

            "Yes, through derived reference profiles"

    },

    {

        "dataset":

            "historical_weather_eda_only.parquet",

        "usage":

            "Retrospective weather-demand analysis",

        "model_feature_allowed":

            "No direct fixed-origin future-weather join"

    },

    {

        "dataset":

            "circle_hourly_weather_features.parquet",

        "usage":

            "Consistent historical reference features",

        "model_feature_allowed":

            "Yes"

    },

    {

        "dataset":

            "october_2026_weather_features.parquet",

        "usage":

            "October reference-weather features",

        "model_feature_allowed":

            "Yes"

    },

    {

        "dataset":

            "Actual October 2026 weather",

        "usage":

            "Excluded from acquisition",

        "model_feature_allowed":

            "No"

    }

])

policy.to_csv(

    STATS_DIR / "weather_feature_usage_policy.csv",

    index=False

)

attribution_text = """
Weather data provided by Open-Meteo.

Underlying dataset: Copernicus ERA5 reanalysis.

Source:
https://open-meteo.com/en/docs/historical-weather-api

Licence information:
https://open-meteo.com/en/license

API terms:
https://open-meteo.com/en/terms

Modifications:
Weather observations were validated, aggregated by
location, calendar month and hour, and mapped to
representative utility-circle location proxies.

Limitations:
Coordinates are approximate public city locations,
not verified feeder coordinates or circle boundaries.

Reference profiles cover 2020-2024 and represent
typical historical conditions rather than actual
October 2026 weather forecasts.

Historical electricity-period weather observations
are restricted to retrospective EDA unless their
availability at a forecasting cutoff is established.
"""

(WEATHER_DIR / "weather_data_attribution.txt").write_text(

    attribution_text.strip(),

    encoding="utf-8"

)


# ==========================================
# 20. FINAL SUMMARY
# ==========================================

print(

    "\n--- WEATHER ACQUISITION SUMMARY ---"

)

print(

    "Weather locations:",

    len(LOCATIONS)

)

print(

    "Utility circles mapped:",

    len(CIRCLE_MAPPING)

)

print(

    "Reference weather rows:",

    f"{len(reference_weather):,}"

)

print(

    "Historical EDA weather rows:",

    f"{len(historical_weather):,}"

)

print(

    "Weather reference profiles:",

    len(weather_profile)

)

print(

    "Generated feature rows:",

    f"{len(features):,}"

)

print(

    "October forecast weather feature rows:",

    f"{len(october_features):,}"

)

print(

    "Actual October weather downloaded: NO"

)

print("Weather datasets:", WEATHER_DIR)
print("Statistics:", STATS_DIR)
print("Figures:", FIG_DIR)

session.close()

print(

    "\nWEATHER DATA ACQUISITION COMPLETED."

)