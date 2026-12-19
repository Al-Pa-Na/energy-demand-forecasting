
import argparse
from pathlib import Path

import duckdb
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


# ==========================================
# 1. CONFIGURATION
# ==========================================

parser = argparse.ArgumentParser()

parser.add_argument("--train", required=True)
parser.add_argument("--val", required=True)

parser.add_argument("--batches", type=int, default=16)
parser.add_argument("--threads", type=int, default=2)

args = parser.parse_args()

NUM_BATCHES = args.batches

if NUM_BATCHES < 1 or args.threads < 1:
    parser.error("Batches and threads must be positive.")

STATS_DIR = Path("outputs/analysis_reports/statistics")
FIG_DIR = Path("outputs/analysis_reports/figures")

STATS_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

con = duckdb.connect()

con.execute("SET memory_limit = '2GB'")
con.execute(f"SET threads = {args.threads}")
con.execute("SET preserve_insertion_order = false")

print("\n--- CONFIGURATION ---")
print("Memory limit: 2GB")
print("Threads:", args.threads)
print("Feeder batches:", NUM_BATCHES)


# ==========================================
# 2. LOAD PROCESSED DATA
# ==========================================

print("\nLoading processed datasets...")

con.read_parquet(args.train).create_view("train_data")
con.read_parquet(args.val).create_view("val_data")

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
    CREATE VIEW target_data AS

    SELECT
        *,

        interval_end - INTERVAL '15 minutes'
            AS interval_start,

        DATE_TRUNC(
            'month',
            interval_end - INTERVAL '15 minutes'
        ) AS month_start,

        CASE
            WHEN isfinite(raw_y) THEN raw_y
            ELSE NULL
        END AS y

    FROM combined_data
""")

print("Datasets loaded successfully.")


# ==========================================
# 3. COMMON STATISTICAL AGGREGATIONS
# ==========================================

statistics = """
    COUNT(*) AS total_rows,

    COUNT(y) AS valid_readings,

    COUNT(*) FILTER (
        WHERE raw_y IS NULL
    ) AS null_count,

    COUNT(*) FILTER (
        WHERE raw_y IS NOT NULL
        AND NOT isfinite(raw_y)
    ) AS non_finite_count,

    AVG(y) AS mean,

    STDDEV_SAMP(y) AS std_dev,

    MIN(y) AS minimum,

    MAX(y) AS maximum,

    APPROX_QUANTILE(
        y,
        [0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99]
    ) AS quantiles,

    SKEWNESS(y) AS skewness,

    COUNT(*) FILTER (
        WHERE y = 0
    ) AS zero_count,

    COUNT(*) FILTER (
        WHERE y < 0
    ) AS negative_count,

    100.0 * COUNT(*) FILTER (
        WHERE y = 0
    ) / NULLIF(COUNT(y), 0)
        AS zero_percentage,

    100.0 * COUNT(*) FILTER (
        WHERE y < 0
    ) / NULLIF(COUNT(y), 0)
        AS negative_percentage,

    CASE
        WHEN AVG(y) > 0
        THEN STDDEV_SAMP(y) / AVG(y)
        ELSE NULL
    END AS coefficient_of_variation
"""


# ==========================================
# 4. STATISTICS FUNCTION
# ==========================================

def calculate_statistics(
    group_columns,
    where_clause="TRUE",
    include_feeder_count=False
):

    group_sql = ", ".join(group_columns)

    feeder_count_sql = ""

    if include_feeder_count:
        feeder_count_sql = """
            COUNT(DISTINCT meter_code) AS feeder_count,
        """

    query = f"""
        WITH grouped_stats AS (

            SELECT
                {group_sql},

                {feeder_count_sql}

                {statistics}

            FROM target_data

            WHERE {where_clause}

            GROUP BY {group_sql}
        )

        SELECT
            * EXCLUDE (quantiles),

            quantiles[1] AS p01,
            quantiles[2] AS p05,
            quantiles[3] AS p25,
            quantiles[4] AS median,
            quantiles[5] AS p75,
            quantiles[6] AS p95,
            quantiles[7] AS p99

        FROM grouped_stats

        ORDER BY {group_sql}
    """

    df = con.execute(query).fetchdf()

    # Arrange columns in a consistent order

    ordered_columns = list(group_columns)

    if include_feeder_count:
        ordered_columns.append("feeder_count")

    ordered_columns.extend([
        "total_rows",
        "valid_readings",
        "null_count",
        "non_finite_count",
        "mean",
        "median",
        "std_dev",
        "minimum",
        "maximum",
        "p01",
        "p05",
        "p25",
        "p75",
        "p95",
        "p99",
        "skewness",
        "zero_count",
        "negative_count",
        "zero_percentage",
        "negative_percentage",
        "coefficient_of_variation"
    ])

    return df[ordered_columns]


# ==========================================
# 5. OVERALL STATISTICS
# ==========================================

print("\nCalculating overall target statistics...")

overall_stats = calculate_statistics(
    group_columns=["dataset_split"]
)

overall_stats.to_csv(
    STATS_DIR / "target_statistics.csv",
    index=False
)

print("\n--- OVERALL TARGET STATISTICS ---")
print(overall_stats.T.to_string())


# ==========================================
# 6. MONTHLY STATISTICS
# ==========================================

print("\nCalculating monthly statistics...")

monthly_stats = calculate_statistics(
    group_columns=[
        "dataset_split",
        "month_start"
    ],
    include_feeder_count=True
)

monthly_stats = monthly_stats.sort_values(
    ["month_start", "dataset_split"]
)

monthly_stats.to_csv(
    STATS_DIR / "monthly_target_statistics.csv",
    index=False
)

print("\n--- MONTHLY STATISTICS ---")

print(
    monthly_stats[
        [
            "dataset_split",
            "month_start",
            "feeder_count",
            "mean",
            "median",
            "std_dev",
            "zero_percentage"
        ]
    ].to_string(index=False)
)


# ==========================================
# 7. FEEDER-WISE STATISTICS
# MEMORY-EFFICIENT BATCH PROCESSING
# ==========================================

print("\nCalculating feeder-wise statistics...")

feeder_batches = []

for batch in range(NUM_BATCHES):

    print(
        f"Processing feeder batch "
        f"{batch + 1}/{NUM_BATCHES}..."
    )

    batch_stats = calculate_statistics(
        group_columns=[
            "dataset_split",
            "meter_code"
        ],
        where_clause=(
            f"HASH(meter_code) % "
            f"{NUM_BATCHES} = {batch}"
        )
    )

    feeder_batches.append(batch_stats)

    print(
        f"Completed batch {batch + 1}: "
        f"{len(batch_stats)} feeder-split groups"
    )

feeder_stats = pd.concat(
    feeder_batches,
    ignore_index=True
)

feeder_stats = feeder_stats.sort_values(
    ["dataset_split", "meter_code"]
)

feeder_stats.to_csv(
    STATS_DIR / "feeder_target_statistics.csv",
    index=False
)

print("\n--- FEEDER-WISE STATISTICS SUMMARY ---")

print(
    feeder_stats.groupby("dataset_split")["meter_code"]
    .nunique()
    .to_string()
)

print(
    "\nTotal feeder-split groups:",
    len(feeder_stats)
)


# ==========================================
# 8. VALIDATE AGGREGATION COMPLETENESS
# ==========================================

print("\n--- AGGREGATION VALIDATION ---")

overall_counts = (
    overall_stats
    .set_index("dataset_split")["total_rows"]
    .sort_index()
)

monthly_counts = (
    monthly_stats
    .groupby("dataset_split")["total_rows"]
    .sum()
    .sort_index()
)

feeder_counts = (
    feeder_stats
    .groupby("dataset_split")["total_rows"]
    .sum()
    .sort_index()
)

if not monthly_counts.equals(overall_counts):
    raise ValueError("Monthly row count mismatch.")

if not feeder_counts.equals(overall_counts):
    raise ValueError("Feeder row count mismatch.")

if feeder_stats.duplicated(
    ["dataset_split", "meter_code"]
).any():
    raise ValueError("Duplicate feeder-split groups found.")

print("Monthly record count: PASS")
print("Feeder-wise record count: PASS")
print("Feeder group uniqueness: PASS")


# ==========================================
# 9. SAMPLE TRAINING DATA FOR VISUALIZATION
# ==========================================

print("\nPreparing visualization sample...")

sample = con.execute("""
    SELECT y

    FROM target_data

    WHERE dataset_split = 'train'
    AND y IS NOT NULL
    AND HASH(meter_code, interval_start) % 200 = 0
""").fetchdf()

values = sample["y"]

print("Visualization sample size:", len(values))

if values.empty:
    raise ValueError("No valid training observations found.")


# ==========================================
# 10. TARGET DISTRIBUTION
# ==========================================

print("Generating target distribution...")

plt.figure(figsize=(10, 6))

plt.hist(
    values,
    bins=100,
    color="steelblue",
    edgecolor="none"
)

plt.xlabel("Imported Energy (kWh)")
plt.ylabel("Frequency")

plt.title(
    "Training Target Distribution"
)

plt.tight_layout()

plt.savefig(
    FIG_DIR / "target_distribution.png",
    dpi=200
)

plt.close()


# ==========================================
# 11. LOG-TRANSFORMED DISTRIBUTION
# ==========================================

print("Generating log-transformed distribution...")

non_negative = values[values >= 0]

if not non_negative.empty:

    log_values = np.log1p(non_negative)

    plt.figure(figsize=(10, 6))

    plt.hist(
        log_values,
        bins=100,
        color="teal",
        edgecolor="none"
    )

    plt.xlabel("log(1 + Imported Energy)")
    plt.ylabel("Frequency")

    plt.title(
        "Log-Transformed Target Distribution"
    )

    plt.tight_layout()

    plt.savefig(
        FIG_DIR / "target_log_distribution.png",
        dpi=200
    )

    plt.close()

    print(
        "Original sample skewness:",
        round(non_negative.skew(), 4)
    )

    print(
        "Log-transformed sample skewness:",
        round(log_values.skew(), 4)
    )


# ==========================================
# 12. MONTHLY BOXPLOTS
# ==========================================

print("Generating monthly boxplots...")

monthly_stats["month_start"] = pd.to_datetime(
    monthly_stats["month_start"]
)

train_months = monthly_stats[
    (monthly_stats["dataset_split"] == "train")
    &
    (
        monthly_stats["month_start"]
        >= pd.Timestamp("2025-10-01")
    )
].copy()

train_months = train_months.dropna(
    subset=[
        "median",
        "p25",
        "p75",
        "p05",
        "p95"
    ]
)

box_stats = []

for _, row in train_months.iterrows():

    box_stats.append({
        "label": row["month_start"].strftime("%b %Y"),
        "med": row["median"],
        "q1": row["p25"],
        "q3": row["p75"],
        "whislo": row["p05"],
        "whishi": row["p95"],
        "fliers": []
    })

if box_stats:

    fig, ax = plt.subplots(figsize=(14, 6))

    ax.bxp(
        box_stats,
        showfliers=False,
        patch_artist=True,
        boxprops={
            "facecolor": "lightblue"
        }
    )

    ax.set_xlabel("Month")
    ax.set_ylabel("Imported Energy (kWh)")

    ax.set_title(
        "Monthly Target Distribution "
        "(5th–95th Percentile Whiskers)"
    )

    plt.xticks(rotation=45)

    plt.tight_layout()

    plt.savefig(
        FIG_DIR / "monthly_target_boxplot.png",
        dpi=200
    )

    plt.close()


# ==========================================
# 13. FEEDER MEAN CONSUMPTION DISTRIBUTION
# ==========================================

print("Generating feeder consumption distribution...")

train_feeders = feeder_stats[
    feeder_stats["dataset_split"] == "train"
]

plt.figure(figsize=(10, 6))

plt.hist(
    train_feeders["mean"].dropna(),
    bins=60,
    color="darkcyan",
    edgecolor="none"
)

plt.xlabel(
    "Mean Feeder Consumption (kWh per interval)"
)

plt.ylabel("Number of Feeders")

plt.title(
    "Distribution of Feeder Mean Consumption"
)

plt.tight_layout()

plt.savefig(
    FIG_DIR / "feeder_consumption_distribution.png",
    dpi=200
)

plt.close()


# ==========================================
# 14. FEEDER VARIABILITY DISTRIBUTION
# ==========================================

print("Generating feeder variability distribution...")

cv_values = (
    train_feeders["coefficient_of_variation"]
    .replace([np.inf, -np.inf], np.nan)
    .dropna()
)

plt.figure(figsize=(10, 6))

plt.hist(
    cv_values,
    bins=60,
    color="mediumpurple",
    edgecolor="none"
)

plt.xlabel("Coefficient of Variation")
plt.ylabel("Number of Feeders")
plt.title("Feeder-wise Consumption Variability")

plt.tight_layout()

plt.savefig(
    FIG_DIR / "feeder_variability_distribution.png",
    dpi=200
)

plt.close()


# ==========================================
# 15. COMPLETION
# ==========================================

print("\n========================================")
print("TASK 2.1 PROCESSING COMPLETE")
print("========================================")

print("\nTotal records analyzed:")
print(f"{overall_stats['total_rows'].sum():,}")

print("\nStatistics saved to:", STATS_DIR)
print("Figures saved to:", FIG_DIR)

con.close()
