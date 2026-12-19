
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

STATS_DIR = Path("outputs/analysis_reports/statistics")
FIG_DIR = Path("outputs/analysis_reports/figures")

STATS_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Int-kWh-I"

START_DATE = "2025-10-01"
END_DATE = "2026-08-01"

HISTORY_CUTOFF = "2026-05-01"

SAMPLE_MODULUS = 200
MIN_PAIRS = 96

FEATURES = [

    # Phase currents
    "IR", "IY", "IB",

    # Phase voltages
    "VR", "VY", "VB",

    # Apparent energy
    "Int-kVAh-I",
    "Int-kVAh-E",

    # Reactive energy
    "Int-kVArh-Q1",
    "Int-kVArh-Q2",
    "Int-kVArh-Q3",
    "Int-kVArh-Q4",

    # Exported active energy
    "Int-kWh-E",

    # Current THD
    "THD-IR",
    "THD-IY",
    "THD-IB",

    # Voltage THD
    "THD-VR",
    "THD-VY",
    "THD-VB",

    # Other electrical parameters
    "TermTemp",
    "CSQ"
]

ALL_COLUMNS = [TARGET] + FEATURES

con = duckdb.connect()

con.execute("SET memory_limit = '2GB'")
con.execute("SET threads = 1")
con.execute("SET preserve_insertion_order = false")

sns.set_theme(style="whitegrid")

print("\n--- CONFIGURATION ---")
print("Target:", TARGET)
print("Electrical features:", len(FEATURES))
print("Training data only")
print("Memory limit: 2GB")
print("Threads: 1")


# ==========================================
# 2. HELPER FUNCTIONS
# ==========================================

def quote(column):

    return '"' + column.replace('"', '""') + '"'


def save_figure(filename):

    plt.tight_layout()

    plt.savefig(
        FIG_DIR / filename,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()


def clean_correlation_values(df):

    return df.replace(
        [np.inf, -np.inf],
        np.nan
    )


# ==========================================
# 3. LOAD AND VALIDATE TRAINING DATA
# ==========================================

print("\nLoading training dataset...")

con.read_parquet(
    TRAIN_PATH
).create_view("train_data")

available_columns = con.execute("""
    DESCRIBE train_data
""").fetchdf()["column_name"].tolist()

required_columns = [

    "METER_CODE",
    "INTERVAL_END_TIME",

] + ALL_COLUMNS

missing_columns = [

    column
    for column in required_columns
    if column not in available_columns

]

if missing_columns:

    raise ValueError(
        f"Missing columns: {missing_columns}"
    )

print("All required columns are available.")


# ==========================================
# 4. CREATE CLEAN ANALYTICAL VIEW
# ==========================================

clean_expressions = []

for column in ALL_COLUMNS:

    q = quote(column)

    clean_expressions.append(f"""
        CASE
            WHEN isfinite({q})
            THEN {q}
            ELSE NULL
        END AS {q}
    """)

clean_sql = ", ".join(
    clean_expressions
)

con.execute(f"""

    CREATE VIEW correlation_data AS

    WITH base AS (

        SELECT

            METER_CODE AS meter_code,

            INTERVAL_END_TIME
            - INTERVAL '15 minutes' AS t,

            {clean_sql}

        FROM train_data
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

    WHERE t >= TIMESTAMP '{START_DATE}'

      AND t < TIMESTAMP '{END_DATE}'

""")

total_rows = con.execute("""
    SELECT COUNT(*)
    FROM correlation_data
""").fetchone()[0]

print("Training records:", f"{total_rows:,}")


# ==========================================
# 5. FULL-DATA PEARSON CORRELATION
# ==========================================

print("\nCalculating full-data Pearson correlations...")

target_sql = quote(TARGET)

pearson_expressions = []

for i, feature in enumerate(FEATURES):

    feature_sql = quote(feature)

    pearson_expressions.append(f"""

        CORR(

            {target_sql},
            {feature_sql}

        ) AS corr_{i}

    """)

    pearson_expressions.append(f"""

        COUNT(*) FILTER (

            WHERE {target_sql} IS NOT NULL

              AND {feature_sql} IS NOT NULL

        ) AS pairs_{i}

    """)

pearson_sql = ", ".join(
    pearson_expressions
)

pearson_result = con.execute(f"""

    SELECT {pearson_sql}

    FROM correlation_data

""").fetchdf().iloc[0]

report_rows = []

for i, feature in enumerate(FEATURES):

    report_rows.append({

        "feature": feature,

        "pearson_full": pearson_result[
            f"corr_{i}"
        ],

        "valid_pairs": int(

            pearson_result[f"pairs_{i}"]

        )

    })

correlation_report = pd.DataFrame(
    report_rows
)

correlation_report = (
    clean_correlation_values(
        correlation_report
    )
)

print("Full-data Pearson analysis completed.")


# ==========================================
# 6. SAMPLE FOR CORRELATION MATRICES
# ==========================================

print("\nPreparing deterministic visualization sample...")

column_sql = ", ".join(

    quote(c)
    for c in ALL_COLUMNS

)

sample = con.execute(f"""

    SELECT {column_sql}

    FROM correlation_data

    WHERE HASH(meter_code, t)
        % {SAMPLE_MODULUS} = 0

""").fetchdf()

if sample.empty:

    raise ValueError(
        "No observations in correlation sample."
    )

print(
    "Sample size:",
    f"{len(sample):,}"
)

print(
    "Sample percentage:",
    round(100 * len(sample) / total_rows, 4)
)


# ==========================================
# 7. PEARSON AND SPEARMAN MATRICES
# ==========================================

print("\nCalculating Pearson correlation matrix...")

pearson_matrix = sample[
    ALL_COLUMNS
].corr(

    method="pearson",

    min_periods=MIN_PAIRS

)

print("\nCalculating Spearman correlation matrix...")

spearman_matrix = sample[
    ALL_COLUMNS
].corr(

    method="spearman",

    min_periods=MIN_PAIRS

)

pearson_matrix.to_csv(

    STATS_DIR / "pearson_correlation_matrix.csv"

)

spearman_matrix.to_csv(

    STATS_DIR / "spearman_correlation_matrix.csv"

)

correlation_report[
    "pearson_sample"
] = correlation_report["feature"].map(

    pearson_matrix[TARGET]

)

correlation_report[
    "spearman_sample"
] = correlation_report["feature"].map(

    spearman_matrix[TARGET]

)


# ==========================================
# 8. WITHIN-FEEDER PEARSON CORRELATION
# ==========================================

print("\nCalculating within-feeder correlations...")

feeder_expressions = []

for feature in FEATURES:

    q = quote(feature)

    feeder_expressions.append(f"""

        CASE

            WHEN COUNT(*) FILTER (

                WHERE {target_sql} IS NOT NULL

                  AND {q} IS NOT NULL

            ) >= {MIN_PAIRS}

            THEN CORR(

                {target_sql},
                {q}

            )

            ELSE NULL

        END AS {q}

    """)

feeder_sql = ", ".join(
    feeder_expressions
)

feeder_correlations = con.execute(f"""

    SELECT

        meter_code,

        {feeder_sql}

    FROM correlation_data

    GROUP BY meter_code

    ORDER BY meter_code

""").fetchdf()

feeder_correlations = (
    clean_correlation_values(
        feeder_correlations
    )
)

feeder_correlations.to_csv(

    STATS_DIR / "feeder_electrical_correlations.csv",

    index=False

)

print(
    "Feeders analyzed:",
    len(feeder_correlations)
)

within_feeder_median = (
    feeder_correlations[FEATURES]
    .median()
)

within_feeder_count = (
    feeder_correlations[FEATURES]
    .count()
)

correlation_report[
    "median_within_feeder_pearson"
] = correlation_report["feature"].map(

    within_feeder_median

)

correlation_report[
    "valid_feeders"
] = correlation_report["feature"].map(

    within_feeder_count

)


# ==========================================
# 9. FINAL ELECTRICAL CORRELATION REPORT
# ==========================================

correlation_report[
    "abs_pearson_full"
] = correlation_report[
    "pearson_full"
].abs()

correlation_report[
    "abs_spearman_sample"
] = correlation_report[
    "spearman_sample"
].abs()

correlation_report[
    "available_as_actual_october_feature"
] = "No"

correlation_report = (
    correlation_report.sort_values(

        "abs_pearson_full",

        ascending=False

    )
)

correlation_report.to_csv(

    STATS_DIR / "correlation_report.csv",

    index=False

)

print("\n--- ELECTRICAL CORRELATION SUMMARY ---")

print(

    correlation_report[

        [

            "feature",

            "pearson_full",

            "spearman_sample",

            "median_within_feeder_pearson",

            "valid_feeders"

        ]

    ].round(4).to_string(index=False)

)


# ==========================================
# 10. PEARSON HEATMAP
# ==========================================

print("\nGenerating Pearson heatmap...")

plt.figure(figsize=(18, 15))

sns.heatmap(

    pearson_matrix,

    annot=True,

    fmt=".2f",

    cmap="RdBu_r",

    vmin=-1,

    vmax=1,

    center=0,

    annot_kws={

        "size": 7

    },

    cbar_kws={

        "label": "Pearson correlation"

    }

)

plt.title(
    "Electrical Parameter Pearson Correlation Matrix "
    "(Training Sample)"
)

save_figure(
    "correlation_pearson_heatmap.png"
)


# ==========================================
# 11. SPEARMAN HEATMAP
# ==========================================

print("Generating Spearman heatmap...")

plt.figure(figsize=(18, 15))

sns.heatmap(

    spearman_matrix,

    annot=True,

    fmt=".2f",

    cmap="RdBu_r",

    vmin=-1,

    vmax=1,

    center=0,

    annot_kws={

        "size": 7

    },

    cbar_kws={

        "label": "Spearman correlation"

    }

)

plt.title(
    "Electrical Parameter Spearman Correlation Matrix "
    "(Training Sample)"
)

save_figure(
    "correlation_spearman_heatmap.png"
)


# ==========================================
# 12. TARGET CORRELATION COMPARISON
# ==========================================

print("Generating target correlation comparison...")

plot_data = correlation_report.sort_values(

    "abs_pearson_full",

    ascending=True

)

y = np.arange(len(plot_data))

plt.figure(figsize=(12, 11))

plt.barh(

    y - 0.18,

    plot_data["pearson_sample"],

    height=0.35,

    label="Pearson (sample)",

    color="steelblue"

)

plt.barh(

    y + 0.18,

    plot_data["spearman_sample"],

    height=0.35,

    label="Spearman (sample)",

    color="teal"

)

plt.yticks(
    y,
    plot_data["feature"]
)

plt.axvline(
    0,
    color="black",
    linewidth=0.8
)

plt.xlim(-1, 1)

plt.xlabel("Correlation with imported energy")
plt.ylabel("Electrical parameter")

plt.title(
    "Pearson vs Spearman Target Correlation"
)

plt.legend()

save_figure(
    "correlation_target_comparison.png"
)


# ==========================================
# 13. OVERALL VS WITHIN-FEEDER CORRELATION
# ==========================================

print(
    "Generating within-feeder correlation comparison..."
)

plt.figure(figsize=(12, 11))

plt.barh(

    y - 0.18,

    plot_data["pearson_full"],

    height=0.35,

    color="steelblue",

    label="Overall Pearson"

)

plt.barh(

    y + 0.18,

    plot_data["median_within_feeder_pearson"],

    height=0.35,

    color="coral",

    label="Median within-feeder Pearson"

)

plt.yticks(
    y,
    plot_data["feature"]
)

plt.axvline(
    0,
    color="black",
    linewidth=0.8
)

plt.xlim(-1, 1)

plt.xlabel("Correlation with imported energy")
plt.ylabel("Electrical parameter")

plt.title(
    "Overall vs Within-Feeder Target Correlation"
)

plt.legend()

save_figure(
    "correlation_within_feeder_comparison.png"
)


# ==========================================
# 14. BUILD HISTORICAL CONSUMPTION PROFILES
# ==========================================

print("\nBuilding historical consumption profiles...")

print(
    "Profile construction: October 2025 - April 2026"
)

print(
    "Profile evaluation: May 2026 - July 2026"
)

# Historical average for each feeder

con.execute(f"""

    CREATE TEMP TABLE historical_feeder AS

    SELECT

        meter_code,

        AVG({target_sql}) AS historical_feeder_mean

    FROM correlation_data

    WHERE t < TIMESTAMP '{HISTORY_CUTOFF}'

    GROUP BY meter_code

""")

# Historical average for every feeder
# and 15-minute time slot

con.execute(f"""

    CREATE TEMP TABLE historical_slot AS

    SELECT

        meter_code,

        slot,

        AVG({target_sql}) AS historical_slot_mean

    FROM correlation_data

    WHERE t < TIMESTAMP '{HISTORY_CUTOFF}'

    GROUP BY

        meter_code,

        slot

""")

# Historical average for every feeder,
# time slot and day of week

con.execute(f"""

    CREATE TEMP TABLE historical_weekday_slot AS

    SELECT

        meter_code,

        dow,

        slot,

        AVG({target_sql}) AS historical_weekday_slot_mean

    FROM correlation_data

    WHERE t < TIMESTAMP '{HISTORY_CUTOFF}'

    GROUP BY

        meter_code,

        dow,

        slot

""")

print("Historical profiles created successfully.")


# ==========================================
# 15. EVALUATE HISTORICAL FEATURES
# ==========================================

con.execute(f"""

    CREATE VIEW historical_evaluation AS

    SELECT

        t.meter_code,

        t.t,

        t.{target_sql} AS actual_energy,

        f.historical_feeder_mean,

        s.historical_slot_mean,

        w.historical_weekday_slot_mean

    FROM correlation_data t

    LEFT JOIN historical_feeder f

        ON t.meter_code = f.meter_code

    LEFT JOIN historical_slot s

        ON t.meter_code = s.meter_code

       AND t.slot = s.slot

    LEFT JOIN historical_weekday_slot w

        ON t.meter_code = w.meter_code

       AND t.dow = w.dow

       AND t.slot = w.slot

    WHERE t.t >= TIMESTAMP '{HISTORY_CUTOFF}'

""")

evaluation_rows = con.execute(f"""

    SELECT COUNT(*)

    FROM correlation_data

    WHERE t >= TIMESTAMP '{HISTORY_CUTOFF}'

""").fetchone()[0]

joined_rows = con.execute("""

    SELECT COUNT(*)

    FROM historical_evaluation

""").fetchone()[0]

if joined_rows != evaluation_rows:

    raise ValueError(
        "Historical profile join changed row count."
    )

print("Historical profile join validation: PASS")


# ==========================================
# 16. HISTORICAL FEATURE CORRELATIONS
# ==========================================

HISTORICAL_FEATURES = [

    "historical_feeder_mean",

    "historical_slot_mean",

    "historical_weekday_slot_mean"

]

historical_expressions = []

for i, feature in enumerate(
    HISTORICAL_FEATURES
):

    historical_expressions.append(f"""

        CORR(

            actual_energy,

            {feature}

        ) AS corr_{i}

    """)

    historical_expressions.append(f"""

        COUNT(*) FILTER (

            WHERE actual_energy IS NOT NULL

              AND {feature} IS NOT NULL

        ) AS pairs_{i}

    """)

historical_sql = ", ".join(
    historical_expressions
)

historical_values = con.execute(f"""

    SELECT {historical_sql}

    FROM historical_evaluation

""").fetchdf().iloc[0]

# Sample the evaluation records before joining any historical profiles.
# Join one profile at a time in Pandas to reduce DuckDB peak memory use.

print("\nPreparing memory-efficient historical sample...")

historical_sample = con.execute(f"""
    SELECT
        meter_code,
        t,
        dow,
        slot,
        {target_sql} AS actual_energy

    FROM correlation_data

    WHERE t >= TIMESTAMP '{HISTORY_CUTOFF}'
      AND HASH(meter_code, t) % {SAMPLE_MODULUS} = 0
""").fetchdf()

sample_rows = len(historical_sample)

if sample_rows == 0:
    raise ValueError("Historical evaluation sample is empty.")

print("Historical sample rows:", f"{sample_rows:,}")

profile_tables = [
    (
        "historical_feeder",
        ["meter_code"],
        "historical_feeder_mean"
    ),
    (
        "historical_slot",
        ["meter_code", "slot"],
        "historical_slot_mean"
    ),
    (
        "historical_weekday_slot",
        ["meter_code", "dow", "slot"],
        "historical_weekday_slot_mean"
    )
]

for table_name, join_keys, feature_name in profile_tables:

    print("Joining historical profile:", feature_name)

    lookup_columns = ", ".join(join_keys + [feature_name])

    lookup = con.execute(f"""
        SELECT {lookup_columns}
        FROM {table_name}
    """).fetchdf()

    historical_sample = historical_sample.merge(
        lookup,
        on=join_keys,
        how="left",
        validate="many_to_one"
    )

    if len(historical_sample) != sample_rows:
        raise ValueError(
            f"Sample row count changed after joining {table_name}"
        )

    del lookup

historical_sample = historical_sample[
    ["actual_energy"] + HISTORICAL_FEATURES
]

print("Historical sample join validation: PASS")
print("Historical sample prepared successfully.")


historical_spearman = (

    historical_sample.corr(

        method="spearman",

        min_periods=MIN_PAIRS

    )["actual_energy"]

)

historical_rows = []

for i, feature in enumerate(
    HISTORICAL_FEATURES
):

    pair_count = int(

        historical_values[f"pairs_{i}"]

    )

    historical_rows.append({

        "feature": feature,

        "pearson_correlation": (
            historical_values[f"corr_{i}"]
        ),

        "spearman_sample": (
            historical_spearman[feature]
        ),

        "valid_pairs": pair_count,

        "availability_percentage": (

            100 * pair_count / evaluation_rows

        ),

        "profile_cutoff": HISTORY_CUTOFF

    })

historical_report = pd.DataFrame(
    historical_rows
)

historical_report = (
    clean_correlation_values(
        historical_report
    )
)

historical_report.to_csv(

    STATS_DIR / "historical_feature_correlations.csv",

    index=False

)

print("\n--- HISTORICAL FEATURE CORRELATIONS ---")

print(

    historical_report.round(4)

    .to_string(index=False)

)


# ==========================================
# 17. HISTORICAL FEATURE VISUALIZATION
# ==========================================

plt.figure(figsize=(11, 6))

historical_labels = [

    "Feeder mean",

    "Feeder slot mean",

    "Feeder weekday-slot mean"

]

x = np.arange(
    len(historical_report)
)

plt.bar(

    x - 0.18,

    historical_report["pearson_correlation"],

    width=0.35,

    color="steelblue",

    label="Pearson (full)"

)

plt.bar(

    x + 0.18,

    historical_report["spearman_sample"],

    width=0.35,

    color="teal",

    label="Spearman (sample)"

)

plt.xticks(
    x,
    historical_labels
)

plt.ylim(-1, 1)

plt.axhline(
    0,
    color="black",
    linewidth=0.8
)

plt.ylabel("Correlation with future consumption")

plt.title(
    "Historical Profile Correlation "
    "on Later Training Months"
)

plt.legend()

save_figure(
    "correlation_historical_features.png"
)


# ==========================================
# 18. COMPLETION
# ==========================================

print("\n========================================")
print("TASK 2.4 PROCESSING COMPLETE")
print("========================================")

print(
    "Electrical features analyzed:",
    len(FEATURES)
)

print(
    "Training records analyzed:",
    f"{total_rows:,}"
)

print(
    "Historical evaluation records:",
    f"{evaluation_rows:,}"
)

print("Statistics saved to:", STATS_DIR)
print("Figures saved to:", FIG_DIR)

con.close()
