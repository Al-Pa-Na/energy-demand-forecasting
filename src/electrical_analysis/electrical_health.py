import argparse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ==========================================
# CONFIGURATION
# ==========================================

PARAMETERS = {}

# Voltage THD parameters
for phase in ["R", "Y", "B"]:

    PARAMETERS[f"THD-V{phase}"] = {
        "category": "Voltage THD",
        "unit": "%",
        "context_column": f"V{phase}",
        "threshold": 5.0,
        "secondary_threshold": 100.0,
        "nonnegative": True
    }

# Current THD parameters
for phase in ["R", "Y", "B"]:

    PARAMETERS[f"THD-I{phase}"] = {
        "category": "Current THD",
        "unit": "%",
        "context_column": f"I{phase}",
        "threshold": 10.0,
        "secondary_threshold": 100.0,
        "nonnegative": True
    }

# Additional meter health parameters
PARAMETERS["TermTemp"] = {
    "category": "Temperature",
    "unit": "C",
    "context_column": None,
    "threshold": 50.0,
    "secondary_threshold": 60.0,
    "nonnegative": False
}

PARAMETERS["CSQ"] = {
    "category": "Communication Quality",
    "unit": "Index",
    "context_column": None,
    "threshold": None,
    "secondary_threshold": None,
    "nonnegative": True
}


# ==========================================
# ANALYSE ONE ELECTRICAL PARAMETER
# ==========================================

def analyse_parameter(
    con,
    path,
    split,
    parameter,
    config
):

    print(f"Processing {split}: {parameter}")

    category = config["category"]
    unit = config["unit"]

    threshold = config["threshold"]

    secondary_threshold = config[
        "secondary_threshold"
    ]

    context_column = config["context_column"]

    # ======================================
    # VALIDITY CONDITIONS
    # ======================================

    valid_condition = "isfinite(value)"

    if config["nonnegative"]:

        valid_condition += " AND value >= 0"

    # For THD, verify the associated
    # phase voltage/current is positive.

    if context_column is not None:

        context_selection = f"""

            CAST("{context_column}" AS DOUBLE)
                AS context_value
        """

        context_conditions = """

            COALESCE(

                isfinite(context_value)
                AND context_value >= 0,

                FALSE

            ) AS context_valid,

            COALESCE(

                isfinite(context_value)
                AND context_value > 0,

                FALSE

            ) AS context_positive
        """

    else:

        # For temperature and CSQ, use
        # all three positive voltages as context.

        context_selection = """

            CAST(VR AS DOUBLE) AS vr,
            CAST(VY AS DOUBLE) AS vy,
            CAST(VB AS DOUBLE) AS vb
        """

        context_conditions = """

            COALESCE(

                isfinite(vr)
                AND isfinite(vy)
                AND isfinite(vb)

                AND vr >= 0
                AND vy >= 0
                AND vb >= 0,

                FALSE

            ) AS context_valid,

            COALESCE(

                isfinite(vr)
                AND isfinite(vy)
                AND isfinite(vb)

                AND vr > 0
                AND vy > 0
                AND vb > 0,

                FALSE

            ) AS context_positive
        """

    # ======================================
    # EXPLORATORY THRESHOLDS
    # ======================================

    if threshold is not None:

        high_condition = f"value > {threshold}"

    else:

        high_condition = "FALSE"

    if secondary_threshold is not None:

        extreme_condition = (
            f"value > {secondary_threshold}"
        )

    else:

        extreme_condition = "FALSE"

    # ======================================
    # ANALYSIS QUERY
    # ======================================

    cte = f"""

    WITH base AS (

        SELECT

            METER_CODE,

            CAST("{parameter}" AS DOUBLE)
                AS value,

            {context_selection}

        FROM read_parquet(?)

    ),

    classified AS (

        SELECT *,

            COALESCE(
                {valid_condition},
                FALSE
            ) AS valid_value,

            {context_conditions}

        FROM base
    )
    """

    # Shared aggregate statistics

    statistics = f"""

        COUNT(*) AS total_rows,

        COUNT(*) FILTER (
            WHERE valid_value
        ) AS valid_rows,

        COUNT(*) FILTER (
            WHERE value IS NULL
        ) AS null_count,

        COUNT(*) FILTER (
            WHERE value IS NOT NULL
            AND NOT isfinite(value)
        ) AS non_finite_count,

        COUNT(*) FILTER (
            WHERE isfinite(value)
            AND value < 0
        ) AS negative_count,

        COUNT(*) FILTER (
            WHERE valid_value
            AND value = 0
        ) AS zero_count,

        COUNT(*) FILTER (
            WHERE valid_value
            AND value > 0
        ) AS positive_count,

        MIN(value) FILTER (
            WHERE valid_value
        ) AS minimum,

        MAX(value) FILTER (
            WHERE valid_value
        ) AS maximum,

        AVG(value) FILTER (
            WHERE valid_value
        ) AS mean,

        STDDEV_SAMP(value) FILTER (
            WHERE valid_value
        ) AS std_dev,

        AVG(value) FILTER (
            WHERE valid_value
            AND value > 0
        ) AS mean_positive,

        -- Optional threshold checks

        COUNT(*) FILTER (
            WHERE valid_value
            AND {high_condition}
        ) AS high_readings,

        COUNT(*) FILTER (
            WHERE valid_value
            AND {extreme_condition}
        ) AS extreme_readings,

        -- Exact-value frequency checks

        COUNT(*) FILTER (
            WHERE valid_value
            AND value = 99
        ) AS value_99_count,

        COUNT(*) FILTER (
            WHERE valid_value
            AND value = 254
        ) AS value_254_count,

        COUNT(*) FILTER (
            WHERE valid_value
            AND value = 255
        ) AS value_255_count,

        -- Contextual consistency checks

        COUNT(*) FILTER (
            WHERE valid_value
            AND context_valid
        ) AS valid_context_rows,

        COUNT(*) FILTER (
            WHERE valid_value
            AND context_positive
        ) AS positive_context_rows,

        COUNT(*) FILTER (
            WHERE valid_value
            AND context_positive
            AND value = 0
        ) AS zero_with_positive_context,

        COUNT(*) FILTER (
            WHERE valid_value
            AND context_positive
            AND value > 0
        ) AS positive_with_positive_context,

        COUNT(*) FILTER (
            WHERE valid_value
            AND context_positive
            AND {high_condition}
        ) AS high_with_positive_context,

        COUNT(*) FILTER (
            WHERE valid_value
            AND context_valid
            AND NOT context_positive
            AND value > 0
        ) AS positive_with_nonpositive_context

    """

    # ======================================
    # OVERALL STATISTICS
    # ======================================

    overall_query = cte + f"""

        SELECT

            {statistics},

            APPROX_QUANTILE(

                CASE WHEN valid_value
                    THEN value
                END,

                0.50

            ) AS median,

            APPROX_QUANTILE(

                CASE WHEN valid_value
                    AND value > 0
                    THEN value
                END,

                0.50

            ) AS median_positive,

            APPROX_QUANTILE(

                CASE WHEN valid_value
                    AND value > 0
                    THEN value
                END,

                0.95

            ) AS p95_positive,

            APPROX_QUANTILE(

                CASE WHEN valid_value
                    AND value > 0
                    THEN value
                END,

                0.99

            ) AS p99_positive

        FROM classified
    """

    overall = con.execute(

        overall_query,
        [path]

    ).df()

    # ======================================
    # FEEDER-LEVEL STATISTICS
    # ======================================

    feeder_query = cte + f"""

        SELECT

            METER_CODE,

            {statistics}

        FROM classified

        GROUP BY METER_CODE
    """

    feeders = con.execute(

        feeder_query,
        [path]

    ).df()

    # ======================================
    # DERIVED PERCENTAGES
    # ======================================

    for df in [overall, feeders]:

        df.insert(0, "dataset_split", split)

        df.insert(1, "parameter", parameter)

        df.insert(2, "category", category)

        df.insert(3, "unit", unit)

        df["threshold"] = threshold

        df["secondary_threshold"] = (
            secondary_threshold
        )

        denominator = df["valid_rows"].replace(
            0, np.nan
        )

        df["zero_pct"] = (
            100 * df["zero_count"] / denominator
        )

        df["positive_pct"] = (
            100 * df["positive_count"] / denominator
        )

        df["high_pct"] = (
            100 * df["high_readings"] / denominator
        )

        df["extreme_pct"] = (
            100 * df["extreme_readings"] / denominator
        )

        df["value_99_pct"] = (
            100 * df["value_99_count"] / denominator
        )

        df["value_254_pct"] = (
            100 * df["value_254_count"] / denominator
        )

        df["value_255_pct"] = (
            100 * df["value_255_count"] / denominator
        )

        context_denominator = df[
            "positive_context_rows"
        ].replace(0, np.nan)

        df["zero_with_positive_context_pct"] = (

            100 * df["zero_with_positive_context"]

            / context_denominator
        )

        df["high_with_positive_context_pct"] = (

            100 * df["high_with_positive_context"]

            / context_denominator
        )

        # CSQ does not have a validated
        # numerical threshold.

        if threshold is None:

            df["high_readings"] = np.nan
            df["high_pct"] = np.nan

            df["high_with_positive_context"] = np.nan

            df[
                "high_with_positive_context_pct"
            ] = np.nan

        if secondary_threshold is None:

            df["extreme_readings"] = np.nan
            df["extreme_pct"] = np.nan

    print(f"  Completed: {parameter}")

    return overall, feeders


# ==========================================
# DATASET ANALYSIS
# ==========================================

def analyse_dataset(con, path, split):

    print(f"\n{'=' * 60}")

    print(f"ANALYSING {split.upper()} DATASET")

    print(f"{'=' * 60}")

    schema = con.execute(

        "DESCRIBE SELECT * FROM read_parquet(?)",

        [path]

    ).df()

    available = {

        col.lower()

        for col in schema["column_name"]
    }

    required = [

        "METER_CODE",

        "VR", "VY", "VB",

        "IR", "IY", "IB"

    ] + list(PARAMETERS)

    missing = [

        col for col in required

        if col.lower() not in available
    ]

    if missing:

        raise ValueError(
            f"Missing required columns: {missing}"
        )

    print("All required columns are available.")

    overall_results = []

    feeder_results = []

    for parameter, config in PARAMETERS.items():

        overall, feeders = analyse_parameter(

            con,

            path,

            split,

            parameter,

            config
        )

        overall_results.append(overall)

        feeder_results.append(feeders)

    return (

        pd.concat(
            overall_results,
            ignore_index=True
        ),

        pd.concat(
            feeder_results,
            ignore_index=True
        )
    )


# ==========================================
# FIGURE GENERATION
# ==========================================

def generate_figures(summary, figures_dir):

    thd_parameters = [

        "THD-VR", "THD-VY", "THD-VB",

        "THD-IR", "THD-IY", "THD-IB"
    ]

    train = summary[

        summary["dataset_split"] == "train"

    ].set_index("parameter")

    val = summary[

        summary["dataset_split"] == "val"

    ].set_index("parameter")

    width = 0.35

    x = np.arange(len(thd_parameters))

    # ======================================
    # FIGURE 15: ZERO THD PATTERNS
    # ======================================

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.bar(

        x - width / 2,

        train.loc[
            thd_parameters,
            "zero_with_positive_context_pct"
        ],

        width,

        label="Train"
    )

    ax.bar(

        x + width / 2,

        val.loc[
            thd_parameters,
            "zero_with_positive_context_pct"
        ],

        width,

        label="Validation"
    )

    ax.set_xticks(x, thd_parameters)

    ax.set_ylabel(
        "Zero THD among positive phase readings (%)"
    )

    ax.set_title(
        "Zero THD Reporting with Positive Voltage or Current"
    )

    ax.legend()

    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()

    fig.savefig(

        figures_dir / "15_thd_zero_patterns.png",

        dpi=200
    )

    plt.close(fig)

    # ======================================
    # FIGURE 16: ELEVATED THD
    # ======================================

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.bar(

        x - width / 2,

        train.loc[
            thd_parameters,
            "high_with_positive_context_pct"
        ],

        width,

        label="Train"
    )

    ax.bar(

        x + width / 2,

        val.loc[
            thd_parameters,
            "high_with_positive_context_pct"
        ],

        width,

        label="Validation"
    )

    ax.set_xticks(x, thd_parameters)

    ax.set_ylabel("Eligible readings (%)")

    ax.set_title(
        "Elevated THD Screening: Voltage > 5%, Current > 10%"
    )

    ax.legend()

    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()

    fig.savefig(

        figures_dir / "16_elevated_thd_patterns.png",

        dpi=200
    )

    plt.close(fig)

    # ======================================
    # FIGURE 17: EXTREME THD VALUES
    # ======================================

    fig, ax = plt.subplots(figsize=(12, 6))

    train_extreme = (

        train.loc[
            thd_parameters,
            "value_254_pct"
        ]

        + train.loc[
            thd_parameters,
            "value_255_pct"
        ]
    )

    val_extreme = (

        val.loc[
            thd_parameters,
            "value_254_pct"
        ]

        + val.loc[
            thd_parameters,
            "value_255_pct"
        ]
    )

    ax.bar(

        x - width / 2,

        train_extreme,

        width,

        label="Train"
    )

    ax.bar(

        x + width / 2,

        val_extreme,

        width,

        label="Validation"
    )

    ax.set_xticks(x, thd_parameters)

    ax.set_ylabel("Valid readings (%)")

    ax.set_title(
        "Frequency of Exact THD Values 254 and 255"
    )

    ax.legend()

    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()

    fig.savefig(

        figures_dir / "17_extreme_thd_values.png",

        dpi=200
    )

    plt.close(fig)

    # ======================================
    # FIGURE 18: TEMPERATURE COMPARISON
    # ======================================

    temperature_columns = [

        "mean",
        "median",
        "p95_positive",
        "maximum"
    ]

    labels = [

        "Mean",
        "Median",
        "Positive P95",
        "Maximum"
    ]

    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.bar(

        x - width / 2,

        train.loc["TermTemp", temperature_columns]
        .astype(float).to_numpy(),

        width,

        label="Train"
    )

    ax.bar(

        x + width / 2,

        val.loc["TermTemp", temperature_columns]
        .astype(float).to_numpy(),

        width,

        label="Validation"
    )

    ax.set_xticks(x, labels)

    ax.set_ylabel("Terminal temperature (°C)")

    ax.set_title(
        "Meter Terminal Temperature Statistics"
    )

    ax.legend()

    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()

    fig.savefig(

        figures_dir / "18_terminal_temperature.png",

        dpi=200
    )

    plt.close(fig)

    # ======================================
    # FIGURE 19: METER HEALTH INDICATORS
    # ======================================

    labels = [

        "Temperature\nZero",

        "Temperature\nAbove 50°C",

        "Temperature\nAbove 60°C",

        "CSQ\nZero",

        "CSQ\n99"
    ]

    keys = [

        ("TermTemp", "zero_pct"),

        ("TermTemp", "high_pct"),

        ("TermTemp", "extreme_pct"),

        ("CSQ", "zero_pct"),

        ("CSQ", "value_99_pct")
    ]

    train_values = [

        float(train.loc[parameter, column])

        for parameter, column in keys
    ]

    val_values = [

        float(val.loc[parameter, column])

        for parameter, column in keys
    ]

    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.bar(

        x - width / 2,

        train_values,

        width,

        label="Train"
    )

    ax.bar(

        x + width / 2,

        val_values,

        width,

        label="Validation"
    )

    ax.set_xticks(x, labels)

    ax.set_ylabel("Valid readings (%)")

    ax.set_title(
        "Meter Temperature and Communication Indicators"
    )

    ax.legend()

    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()

    fig.savefig(

        figures_dir / "19_meter_health_indicators.png",

        dpi=200
    )

    plt.close(fig)

    print("\nAll five figures generated successfully.")


# ==========================================
# MAIN EXECUTION
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--train", required=True)

    parser.add_argument("--val", required=True)

    parser.add_argument(

        "--memory-limit",

        default="1GB"
    )

    parser.add_argument(

        "--threads",

        type=int,

        default=1
    )

    parser.add_argument(

        "--output-dir",

        default="outputs/electrical_analysis"
    )

    args = parser.parse_args()

    output_dir = Path(args.output_dir)

    statistics_dir = output_dir / "statistics"

    figures_dir = output_dir / "figures"

    temp_dir = output_dir / "duckdb_temp"

    for directory in [

        statistics_dir,

        figures_dir,

        temp_dir
    ]:

        directory.mkdir(

            parents=True,

            exist_ok=True
        )

    con = duckdb.connect()

    con.execute(

        f"SET memory_limit = '{args.memory_limit}'"
    )

    con.execute(

        f"SET threads = {args.threads}"
    )

    con.execute(

        "SET preserve_insertion_order = false"
    )

    temp_path = str(

        temp_dir.resolve()

    ).replace("\\", "/").replace("'", "''")

    con.execute(

        f"SET temp_directory = '{temp_path}'"
    )

    print("\n--- CONFIGURATION ---")

    print(f"Memory limit: {args.memory_limit}")

    print(f"Threads: {args.threads}")

    print("Voltage THD screening threshold: 5%")

    print("Current THD screening threshold: 10%")

    print("Temperature screening thresholds: 50°C, 60°C")

    try:

        train_overall, train_feeders = analyse_dataset(

            con,

            args.train,

            "train"
        )

        val_overall, val_feeders = analyse_dataset(

            con,

            args.val,

            "val"
        )

        summary = pd.concat(

            [train_overall, val_overall],

            ignore_index=True
        )

        feeder_summary = pd.concat(

            [train_feeders, val_feeders],

            ignore_index=True
        )

        # Save statistics before plotting

        summary.to_csv(

            statistics_dir /
            "electrical_health_summary.csv",

            index=False
        )

        feeder_summary.to_csv(

            statistics_dir /
            "feeder_electrical_health.csv",

            index=False
        )

        display_columns = [

            "parameter",

            "minimum",

            "maximum",

            "mean",

            "median",

            "median_positive",

            "zero_pct",

            "high_pct",

            "extreme_pct",

            "value_254_count",

            "value_255_count",

            "zero_with_positive_context_pct",

            "high_with_positive_context_pct"
        ]

        print("\n--- TRAIN ELECTRICAL HEALTH SUMMARY ---")

        print(

            summary[
                summary["dataset_split"] == "train"
            ][display_columns]

            .round(6)

            .to_string(index=False)
        )

        print("\n--- VALIDATION ELECTRICAL HEALTH SUMMARY ---")

        print(

            summary[
                summary["dataset_split"] == "val"
            ][display_columns]

            .round(6)

            .to_string(index=False)
        )

        print("\n--- METER HEALTH DETAILS ---")

        meter_health = summary[

            summary["parameter"].isin(
                ["TermTemp", "CSQ"]
            )
        ]

        print(

            meter_health[[

                "dataset_split",

                "parameter",

                "zero_count",

                "zero_pct",

                "high_readings",

                "extreme_readings",

                "value_99_count",

                "value_99_pct",

                "p95_positive",

                "p99_positive"

            ]]

            .round(6)

            .to_string(index=False)
        )

        print("\n--- DATA QUALITY SUMMARY ---")

        print(

            summary.groupby("dataset_split")[[

                "null_count",

                "non_finite_count",

                "negative_count"

            ]].sum().to_string()
        )

        print("\n--- GENERATING FIGURES ---")

        generate_figures(

            summary,

            figures_dir
        )

        print("\n--- OUTPUT FILES ---")

        print(

            statistics_dir /
            "electrical_health_summary.csv"
        )

        print(

            statistics_dir /
            "feeder_electrical_health.csv"
        )

        for number in range(15, 20):

            for file in sorted(

                figures_dir.glob(f"{number}_*.png")

            ):

                print(file)

        print("\nTask 3.6 completed successfully.")

    finally:

        con.close()


if __name__ == "__main__":
    main()