
from pathlib import Path

import duckdb
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from statsmodels.tsa.stattools import acf, pacf
from statsmodels.tsa.seasonal import MSTL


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

START_DATE = "2025-10-01"
END_DATE = "2026-08-01"

LAGS = [1, 4, 96, 192, 672, 1344]

NUM_BATCHES = 16

MIN_VALID_PAIRS = 2688

MIN_CONTIGUOUS_DAYS = 21
MAX_CONTIGUOUS_DAYS = 42

STRONG_CORRELATION = 0.60

FULL_INDEX = pd.date_range(
    start=START_DATE,
    end=END_DATE,
    freq="15min",
    inclusive="left"
)

con = duckdb.connect()

con.execute("SET memory_limit = '2GB'")
con.execute("SET threads = 2")
con.execute(
    "SET preserve_insertion_order = false"
)

sns.set_theme(style="whitegrid")

print("\n--- CONFIGURATION ---")
print("Training period:", START_DATE, "to July 31, 2026")
print("Expected intervals per feeder:", len(FULL_INDEX))
print("Lags:", LAGS)
print("Number of batches:", NUM_BATCHES)


# ==========================================
# 2. LOAD TRAINING DATA
# ==========================================

con.read_parquet(
    TRAIN_PATH
).create_view("train_data")

con.execute(f"""
    CREATE VIEW seasonality_data AS

    WITH base AS (

        SELECT
            METER_CODE AS meter_code,

            INTERVAL_END_TIME
            - INTERVAL '15 minutes' AS t,

            CASE
                WHEN isfinite("Int-kWh-I")
                THEN "Int-kWh-I"
                ELSE NULL
            END AS y

        FROM train_data
    )

    SELECT *

    FROM base

    WHERE t >= TIMESTAMP '{START_DATE}'
      AND t <  TIMESTAMP '{END_DATE}'
""")

print("\nTraining dataset loaded successfully.")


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


def reconstruct_series(group):

    timestamps = pd.to_datetime(group["t"])

    if timestamps.duplicated().any():

        raise ValueError(
            "Duplicate timestamps detected."
        )

    if not timestamps.isin(FULL_INDEX).all():

        raise ValueError(
            "Unexpected timestamp alignment."
        )

    series = pd.Series(
        group["y"].to_numpy(dtype=float),
        index=timestamps
    )

    series = (
        series.sort_index()
        .reindex(FULL_INDEX)
    )

    return series


def longest_valid_segment(values):

    valid = np.isfinite(values)

    padded = np.r_[
        False,
        valid,
        False
    ].astype(np.int8)

    transitions = np.flatnonzero(
        np.diff(padded)
    )

    starts = transitions[::2]
    ends = transitions[1::2]

    if len(starts) == 0:
        return 0, 0

    lengths = ends - starts

    longest = np.argmax(lengths)

    return (
        int(starts[longest]),
        int(ends[longest])
    )


def calculate_lag_correlation(values, lag):

    if len(values) <= lag:
        return np.nan, 0

    previous = values[:-lag]
    current = values[lag:]

    valid_pairs = (
        np.isfinite(previous)
        &
        np.isfinite(current)
    )

    pair_count = int(
        valid_pairs.sum()
    )

    if pair_count < MIN_VALID_PAIRS:

        return np.nan, pair_count

    previous = previous[valid_pairs]
    current = current[valid_pairs]

    if (
        np.ptp(previous) == 0
        or
        np.ptp(current) == 0
    ):

        return np.nan, pair_count

    correlation = np.corrcoef(
        previous,
        current
    )[0, 1]

    return float(correlation), pair_count


def seasonal_strength(seasonal, residual):

    denominator = np.var(
        seasonal + residual
    )

    if denominator <= 0:
        return np.nan

    return max(
        0.0,
        1.0 - np.var(residual) / denominator
    )


# ==========================================
# 4. FEEDER-WISE LAG ANALYSIS
# ==========================================

print("\nCalculating feeder-wise lag correlations...")

results = []

for batch in range(NUM_BATCHES):

    print(
        f"\nProcessing batch "
        f"{batch + 1}/{NUM_BATCHES}"
    )

    batch_data = con.execute(f"""
        SELECT
            meter_code,
            t,
            y

        FROM seasonality_data

        WHERE HASH(meter_code)
            % {NUM_BATCHES} = {batch}

    """).fetchdf()

    for meter_code, group in batch_data.groupby(
        "meter_code",
        sort=False
    ):

        series = reconstruct_series(group)

        values = series.to_numpy(
            dtype=float
        )

        valid_count = int(
            np.isfinite(values).sum()
        )

        coverage_percentage = (
            100 * valid_count / len(FULL_INDEX)
        )

        start, end = longest_valid_segment(
            values
        )

        longest_slots = end - start

        row = {
            "meter_code": meter_code,
            "valid_readings": valid_count,
            "coverage_percentage": coverage_percentage,
            "longest_contiguous_slots": longest_slots,
            "longest_contiguous_days": (
                longest_slots / 96
            ),
            "mean_energy": series.mean()
        }

        for lag in LAGS:

            corr, pair_count = (
                calculate_lag_correlation(
                    values,
                    lag
                )
            )

            row[f"corr_lag_{lag}"] = corr

            row[f"valid_pairs_lag_{lag}"] = (
                pair_count
            )

        results.append(row)

    print(
        "Total feeders processed:",
        len(results)
    )

    del batch_data


lag_results = pd.DataFrame(results)

if lag_results.empty:

    raise ValueError(
        "No feeder data was analyzed."
    )

lag_results = lag_results.sort_values(
    "meter_code"
)

if lag_results["meter_code"].duplicated().any():

    raise ValueError(
        "Duplicate feeder statistics detected."
    )

expected_records = con.execute("""
    SELECT COUNT(y)
    FROM seasonality_data
""").fetchone()[0]

analyzed_records = int(
    lag_results["valid_readings"].sum()
)

if analyzed_records != expected_records:

    raise ValueError(
        "Feeder record count mismatch."
    )

print("\nLag aggregation validation: PASS")
print("Valid readings analyzed:", analyzed_records)


# ==========================================
# 5. CLASSIFY FEEDER DEPENDENCIES
# ==========================================

print("\nClassifying feeder dependencies...")

def classify_feeder(row):

    daily = row["corr_lag_96"]
    weekly = row["corr_lag_672"]

    if (
        not np.isfinite(daily)
        or
        not np.isfinite(weekly)
    ):

        return "Insufficient information"

    if (
        daily >= STRONG_CORRELATION
        and
        weekly >= STRONG_CORRELATION
    ):

        return "Strong daily and weekly lag"

    if daily >= STRONG_CORRELATION:

        return "Strong daily lag only"

    if weekly >= STRONG_CORRELATION:

        return "Strong weekly lag only"

    return "Weaker daily and weekly lags"


lag_results["dependency_category"] = (
    lag_results.apply(
        classify_feeder,
        axis=1
    )
)

lag_results.to_csv(
    STATS_DIR / "feeder_lag_correlations.csv",
    index=False
)

category_summary = (
    lag_results["dependency_category"]
    .value_counts()
    .rename_axis("category")
    .reset_index(name="feeder_count")
)

category_summary["percentage"] = (
    100
    *
    category_summary["feeder_count"]
    /
    len(lag_results)
)

category_summary.to_csv(
    STATS_DIR / "feeder_seasonality_categories.csv",
    index=False
)

print("\n--- FEEDER DEPENDENCY CATEGORIES ---")

print(
    category_summary.round(4)
    .to_string(index=False)
)


# ==========================================
# 6. OVERALL LAG CORRELATION SUMMARY
# ==========================================

print("\nCalculating overall lag summary...")

summary_rows = []

for lag in LAGS:

    correlations = (
        lag_results[f"corr_lag_{lag}"]
        .replace(
            [np.inf, -np.inf],
            np.nan
        )
        .dropna()
    )

    valid_feeders = len(correlations)

    strong_feeders = int(
        (
            correlations >= STRONG_CORRELATION
        ).sum()
    )

    summary_rows.append({

        "lag": lag,
        "hours": lag / 4,

        "valid_feeders": valid_feeders,

        "mean_correlation": correlations.mean(),

        "median_correlation": correlations.median(),

        "p25_correlation": correlations.quantile(0.25),

        "p75_correlation": correlations.quantile(0.75),

        "strong_positive_feeders": strong_feeders,

        "strong_positive_percentage": (
            100 * strong_feeders / valid_feeders
            if valid_feeders > 0
            else np.nan
        ),

        "median_valid_pairs": (
            lag_results.loc[
                correlations.index,
                f"valid_pairs_lag_{lag}"
            ].median()
        )

    })

lag_summary = pd.DataFrame(
    summary_rows
)

lag_summary.to_csv(
    STATS_DIR / "lag_correlation_summary.csv",
    index=False
)

print("\n--- OVERALL LAG CORRELATION SUMMARY ---")

print(
    lag_summary.round(4)
    .to_string(index=False)
)


# ==========================================
# 7. LAG CORRELATION DISTRIBUTION
# ==========================================

plt.figure(figsize=(12, 6))

boxplot_data = []

boxplot_labels = []

for lag in LAGS:

    values = (
        lag_results[f"corr_lag_{lag}"]
        .dropna()
        .to_numpy()
    )

    if len(values) > 0:

        boxplot_data.append(values)

        boxplot_labels.append(
            str(lag)
        )

if boxplot_data:

    plt.boxplot(
        boxplot_data,
        showfliers=False,
        patch_artist=True,
        boxprops={
            "facecolor": "lightblue"
        }
    )

    plt.xticks(
        range(1, len(boxplot_labels) + 1),
        boxplot_labels
    )

    plt.axhline(
        STRONG_CORRELATION,
        color="red",
        linestyle="--",
        label="Strong positive correlation threshold"
    )

    plt.xlabel("Lag (15-minute intervals)")
    plt.ylabel("Pearson correlation")
    plt.title("Distribution of Feeder Lag Correlations")
    plt.legend()

    save_figure(
        "seasonality_lag_distribution.png"
    )

else:

    plt.close()


# ==========================================
# 8. OVERALL MEDIAN LAG CORRELATION
# ==========================================

plt.figure(figsize=(10, 6))

plt.bar(
    lag_summary["lag"].astype(str),
    lag_summary["median_correlation"],
    color="steelblue"
)

plt.axhline(
    STRONG_CORRELATION,
    color="red",
    linestyle="--",
    label="Strong positive correlation threshold"
)

plt.axhline(
    0,
    color="black",
    linewidth=0.8
)

plt.xlabel("Lag")
plt.ylabel("Median feeder correlation")
plt.title("Median Correlation Across Feeders")
plt.legend()

save_figure(
    "seasonality_median_lag_correlation.png"
)


# ==========================================
# 9. FEEDER CATEGORY DISTRIBUTION
# ==========================================

plt.figure(figsize=(12, 6))

plt.barh(
    category_summary["category"],
    category_summary["percentage"],
    color="teal"
)

plt.xlabel("Percentage of training feeders")
plt.ylabel("Dependency category")
plt.title("Feeder Lag Dependency Categories")

save_figure(
    "seasonality_feeder_categories.png"
)


# ==========================================
# 10. SELECT REPRESENTATIVE FEEDERS
# ==========================================

print("\nSelecting representative feeders...")

eligible = lag_results[
    (
        lag_results["longest_contiguous_slots"]
        >= MIN_CONTIGUOUS_DAYS * 96
    )
    &
    lag_results["corr_lag_96"].notna()
    &
    (lag_results["mean_energy"] > 0)
].copy()

eligible = eligible.sort_values("corr_lag_96")

print(
    "Feeders eligible for detailed analysis:",
    len(eligible)
)

decomposition_rows = []

if not eligible.empty:

    positions = [
        int((len(eligible) - 1) * q)
        for q in [0.10, 0.50, 0.90]
    ]

    selected = (
        eligible.iloc[positions]
        .drop_duplicates("meter_code")
        .reset_index(drop=True)
    )

    selected["profile_label"] = [
        f"Feeder_{i + 1}"
        for i in range(len(selected))
    ]

    selected.to_csv(
        STATS_DIR / "seasonality_representative_feeders.csv",
        index=False
    )

    # Consume remaining DuckDB query results
    while con.fetchmany(10000):
        pass

    # Register representative feeders
    con.register(
        "selected_feeders",
        selected[["meter_code", "profile_label"]].copy()
    )

    selected_data = con.execute("""
        SELECT
            t.meter_code,
            s.profile_label,
            t.t,
            t.y
        FROM seasonality_data t
        INNER JOIN selected_feeders s
            ON t.meter_code = s.meter_code
    """).fetchdf()


    # ======================================
    # 11. ACF AND PACF ANALYSIS
    # ======================================

    for label, group in selected_data.groupby(
        "profile_label"
    ):

        print(
            "\nAnalyzing:",
            label
        )

        series = reconstruct_series(group)

        values = series.to_numpy(
            dtype=float
        )

        start, end = longest_valid_segment(
            values
        )

        if end - start > MAX_CONTIGUOUS_DAYS * 96:

            start = end - MAX_CONTIGUOUS_DAYS * 96

        segment = series.iloc[
            start:end
        ].copy()

        if np.ptp(segment.to_numpy()) == 0:

            print(
                "Skipping constant segment."
            )

            continue

        print(
            "Continuous segment:",
            segment.index.min(),
            "to",
            segment.index.max()
        )

        print(
            "Number of observations:",
            len(segment)
        )

        max_acf_lag = min(
            1344,
            len(segment) - 1
        )

        max_pacf_lag = min(
            672,
            len(segment) // 2 - 1
        )

        acf_values = acf(
            segment.to_numpy(),
            nlags=max_acf_lag,
            fft=True
        )

        pacf_values = pacf(
            segment.to_numpy(),
            nlags=max_pacf_lag,
            method="ldb"
        )

        acf_df = pd.DataFrame({
            "lag": np.arange(len(acf_values)),
            "acf": acf_values
        })

        pacf_df = pd.DataFrame({
            "lag": np.arange(len(pacf_values)),
            "pacf": pacf_values
        })

        acf_df.to_csv(
            STATS_DIR / f"{label}_acf.csv",
            index=False
        )

        pacf_df.to_csv(
            STATS_DIR / f"{label}_pacf.csv",
            index=False
        )

        fig, axes = plt.subplots(
            2,
            1,
            figsize=(14, 8)
        )

        axes[0].plot(
            acf_df["lag"],
            acf_df["acf"],
            color="steelblue",
            linewidth=1.2
        )

        axes[0].axhline(
            0,
            linewidth=0.8,
            color="black"
        )

        for seasonal_lag in [
            96, 192, 672, 1344
        ]:

            axes[0].axvline(
                seasonal_lag,
                color="gray",
                linestyle="--",
                alpha=0.5
            )

        axes[0].set_title(
            f"{label} - Autocorrelation Function"
        )

        axes[0].set_xlabel("Lag")
        axes[0].set_ylabel("ACF")

        axes[1].vlines(
            pacf_df["lag"],
            0,
            pacf_df["pacf"],
            color="darkcyan",
            linewidth=0.8
        )

        axes[1].axhline(
            0,
            linewidth=0.8,
            color="black"
        )

        for seasonal_lag in [
            96, 192, 672
        ]:

            axes[1].axvline(
                seasonal_lag,
                color="gray",
                linestyle="--",
                alpha=0.5
            )

        axes[1].set_title(
            f"{label} - Partial Autocorrelation Function"
        )

        axes[1].set_xlabel("Lag")
        axes[1].set_ylabel("PACF")

        save_figure(
            f"seasonality_{label}_acf_pacf.png"
        )


        # ==================================
        # 12. MULTIPLE SEASONAL DECOMPOSITION
        # ==================================

        print(
            "Performing MSTL decomposition..."
        )

        segment = segment.asfreq(
            "15min"
        )

        decomposition = MSTL(
            segment,

            periods=(
                96,
                672
            ),

            stl_kwargs={
                "robust": False
            }

        ).fit()

        components = pd.DataFrame({

            "observed": segment,

            "trend": decomposition.trend,

            "daily_seasonality": (
                decomposition.seasonal[
                    "seasonal_96"
                ]
            ),

            "weekly_seasonality": (
                decomposition.seasonal[
                    "seasonal_672"
                ]
            ),

            "residual": decomposition.resid

        })

        components.to_csv(
            STATS_DIR / f"{label}_decomposition.csv",
            index_label="timestamp"
        )

        daily_strength = seasonal_strength(

            components[
                "daily_seasonality"
            ].to_numpy(),

            components[
                "residual"
            ].to_numpy()
        )

        weekly_strength = seasonal_strength(

            components[
                "weekly_seasonality"
            ].to_numpy(),

            components[
                "residual"
            ].to_numpy()
        )

        decomposition_rows.append({

            "profile_label": label,

            "segment_start": segment.index.min(),

            "segment_end": segment.index.max(),

            "segment_days": len(segment) / 96,

            "daily_seasonal_strength": daily_strength,

            "weekly_seasonal_strength": weekly_strength

        })

        fig, axes = plt.subplots(
            5,
            1,
            figsize=(15, 13),
            sharex=True
        )

        plot_components = [

            ("observed", "Original consumption"),

            ("trend", "Trend"),

            ("daily_seasonality", "Daily seasonality"),

            ("weekly_seasonality", "Weekly seasonality"),

            ("residual", "Residual")

        ]

        colors = [
            "steelblue",
            "orange",
            "green",
            "purple",
            "gray"
        ]

        for ax, (column, title), color in zip(
            axes,
            plot_components,
            colors
        ):

            ax.plot(
                components.index,
                components[column],
                color=color,
                linewidth=1
            )

            ax.set_title(title)

            ax.set_ylabel("kWh")

        axes[-1].set_xlabel("Date")

        fig.suptitle(
            f"{label} - Daily and Weekly Seasonality",
            fontsize=15
        )

        fig.tight_layout(
            rect=[0, 0, 1, 0.97]
        )

        save_figure(
            f"seasonality_{label}_decomposition.png"
        )

        print(
            "Daily seasonal strength:",
            round(daily_strength, 4)
        )

        print(
            "Weekly seasonal strength:",
            round(weekly_strength, 4)
        )

else:

    print(
        "No suitable contiguous feeder segments. "
        "Detailed ACF/PACF and decomposition skipped."
    )


# ==========================================
# 13. DECOMPOSITION SUMMARY
# ==========================================

decomposition_summary = pd.DataFrame(
    decomposition_rows
)

if not decomposition_summary.empty:

    decomposition_summary.to_csv(
        STATS_DIR / "seasonal_strength_summary.csv",
        index=False
    )

    print(
        "\n--- SEASONAL STRENGTH SUMMARY ---"
    )

    print(
        decomposition_summary.round(4)
        .to_string(index=False)
    )


# ==========================================
# 14. GENERATE SEASONALITY REPORT
# ==========================================

report_path = Path(
    "outputs/analysis_reports/seasonality_report.md"
)

report_lines = [

    "# Seasonality Analysis Report",

    "",

    "## Analysis scope",

    f"- Training feeders analyzed: {len(lag_results)}",

    f"- Valid readings analyzed: {analyzed_records}",

    "- Training period: October 2025 to July 2026.",

    "- All lag calculations respect exact timestamps.",

    "- Missing observations were not imputed.",

    "- Validation and test data were excluded.",

    "",

    "## Lag correlation summary",

    ""

]

for _, row in lag_summary.iterrows():

    report_lines.append(

        f"- Lag {int(row['lag'])}: "
        f"median correlation "
        f"{row['median_correlation']:.4f}; "
        f"{int(row['valid_feeders'])} eligible feeders."

    )

report_lines.extend([

    "",

    "## Feeder dependency categories",

    ""

])

for _, row in category_summary.iterrows():

    report_lines.append(

        f"- {row['category']}: "
        f"{row['feeder_count']} feeders "
        f"({row['percentage']:.2f}%)."

    )

report_lines.extend([

    "",

    "## Detailed seasonal decomposition",

    ""

])

if not decomposition_summary.empty:

    for _, row in decomposition_summary.iterrows():

        report_lines.append(

            f"- {row['profile_label']}: "
            f"daily strength "
            f"{row['daily_seasonal_strength']:.4f}; "
            f"weekly strength "
            f"{row['weekly_seasonal_strength']:.4f}."

        )

else:

    report_lines.append(
        "No suitable nonconstant continuous segments "
        "were decomposed."
    )

report_lines.extend([

    "",

    "## Limitations",

    "",

    "- Correlation does not establish causation "
    "or forecast accuracy.",

    "- Strong correlation at weekly lags may also "
    "reflect repeated daily patterns.",

    "- Representative feeder decomposition is based "
    "on selected continuous historical segments.",

    "- The 0.60 correlation threshold is an "
    "exploratory classification rule.",

    "- October actual target readings cannot be "
    "used to generate lag features."

])

report_path.write_text(
    "\n".join(report_lines),
    encoding="utf-8"
)


# ==========================================
# 15. COMPLETION
# ==========================================

print("\n========================================")
print("TASK 2.3 PROCESSING COMPLETE")
print("========================================")

print("Feeders analyzed:", len(lag_results))

print(
    "Detailed decompositions completed:",
    len(decomposition_summary)
)

print("Statistics saved to:", STATS_DIR)
print("Figures saved to:", FIG_DIR)
print("Report saved to:", report_path)

if decomposition_summary.empty:

    print(
        "WARNING: Detailed seasonal decomposition "
        "requires further investigation."
    )

con.close()
