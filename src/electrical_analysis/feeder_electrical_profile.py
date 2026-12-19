import argparse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ==========================================
# CONFIGURATION
# ==========================================

KEYS = [

    "dataset_split",

    "METER_CODE"
]

METADATA_COLUMNS = [

    "METER_CODE",

    "circle",

    "division",

    "substation",

    "feeder_mask_id",

    "multiplying_factor"
]


# ==========================================
# LOAD AND VALIDATE CSV REPORTS
# ==========================================

def load_report(directory, filename):

    path = directory / filename

    if not path.exists():

        raise FileNotFoundError(

            f"Required report not found: {path}"
        )

    df = pd.read_csv(

        path,

        dtype={"METER_CODE": "string"}
    )

    print(f"Loaded {filename}: {len(df):,} rows")

    return df


def validate_keys(df, source_name):

    missing = [

        col for col in KEYS

        if col not in df.columns
    ]

    if missing:

        raise ValueError(

            f"{source_name}: missing keys {missing}"
        )

    if df[KEYS].isna().any().any():

        raise ValueError(

            f"{source_name}: null merge keys found."
        )

    if df.duplicated(KEYS).any():

        raise ValueError(

            f"{source_name}: duplicate feeder-split keys found."
        )


# ==========================================
# SAFE MERGE
# ==========================================

def merge_report(
    profile,
    report,
    selected_columns,
    prefix,
    source_name
):

    validate_keys(report, source_name)

    missing = [

        col for col in selected_columns

        if col not in report.columns
    ]

    if missing:

        raise ValueError(

            f"{source_name}: missing columns {missing}"
        )

    profile_keys = set(

        map(tuple, profile[KEYS].to_numpy())
    )

    report_keys = set(

        map(tuple, report[KEYS].to_numpy())
    )

    if profile_keys != report_keys:

        raise ValueError(

            f"{source_name}: feeder coverage differs. "

            f"Missing keys: "

            f"{len(profile_keys - report_keys)}. "

            f"Unexpected keys: "

            f"{len(report_keys - profile_keys)}."
        )

    # Check that reports used the same number
    # of observations per feeder.

    if "total_rows" in report.columns:

        row_check = profile[

            KEYS + ["total_rows"]

        ].merge(

            report[KEYS + ["total_rows"]],

            on=KEYS,

            suffixes=("_base", "_report"),

            validate="one_to_one"
        )

        if (

            row_check["total_rows_base"]

            != row_check["total_rows_report"]

        ).any():

            raise ValueError(

                f"{source_name}: observation counts differ. "

                "Check whether the reports were generated "

                "from the same dataset version."
            )

    selected = report[

        KEYS + selected_columns

    ].copy()

    selected = selected.rename(

        columns={

            col: f"{prefix}_{col}"

            for col in selected_columns
        }
    )

    before = len(profile)

    profile = profile.merge(

        selected,

        on=KEYS,

        how="left",

        validate="one_to_one"
    )

    if len(profile) != before:

        raise RuntimeError(

            f"{source_name}: merge changed the row count."
        )

    print(f"  Merge passed: {source_name}")

    return profile


# ==========================================
# BUILD CONSOLIDATED ELECTRICAL PROFILES
# ==========================================

def build_profiles(statistics_dir):

    print("\n--- LOADING FEEDER REPORTS ---")

    # ======================================
    # TASK 3.4: POWER CONSISTENCY
    # ======================================

    power = load_report(

        statistics_dir,

        "feeder_power_consistency.csv"
    )

    validate_keys(power, "Power consistency")

    profile = power[KEYS + ["total_rows"]].copy()

    profile = merge_report(

        profile,

        power,

        [

            "mean_active_power_import",

            "max_active_power_import",

            "std_active_power_import",

            "mean_active_power_export",

            "mean_apparent_power_import",

            "mean_net_active_power",

            "positive_energy_zero_current_pct",

            "positive_energy_zero_voltage_pct"
        ],

        "power",

        "Energy and power consistency"
    )

    # ======================================
    # TASK 3.2: VOLTAGE AND CURRENT
    # ======================================

    voltage_current = load_report(

        statistics_dir,

        "feeder_voltage_current.csv"
    )

    profile = merge_report(

        profile,

        voltage_current,

        [

            "mean_vr",

            "mean_vy",

            "mean_vb",

            "mean_ir",

            "mean_iy",

            "mean_ib",

            "mean_voltage",

            "mean_current",

            "mean_all_positive_voltage",

            "mean_all_positive_current",

            "mean_voltage_imbalance",

            "p95_voltage_imbalance",

            "mean_current_imbalance",

            "p95_current_imbalance",

            "all_voltage_zero_pct",

            "all_current_zero_pct",

            "partial_voltage_zero_pct",

            "partial_current_zero_pct",

            "low_voltage_rows_pct",

            "high_voltage_rows_pct",

            "voltage_imbalance_above_5_pct",

            "current_imbalance_above_10_pct"
        ],

        "vc",

        "Voltage and current analysis"
    )

    # ======================================
    # TASK 3.5: POWER FACTOR
    # ======================================

    pf = load_report(

        statistics_dir,

        "feeder_power_factor.csv"
    )

    for direction in ["import", "export"]:

        subset = pf[

            pf["direction"] == direction

        ].copy()

        profile = merge_report(

            profile,

            subset,

            [

                "valid_pf_rows",

                "valid_pf_pct",

                "undefined_pf_pct",

                "mean_pf",

                "std_pf",

                "energy_weighted_pf",

                "low_pf_pct",

                "unity_pf_pct"
            ],

            f"pf_{direction}",

            f"Power factor - {direction}"
        )

    # ======================================
    # TASK 3.6: ELECTRICAL HEALTH
    # ======================================

    health = load_report(

        statistics_dir,

        "feeder_electrical_health.csv"
    )

    health_parameters = [

        "THD-VR",

        "THD-VY",

        "THD-VB",

        "THD-IR",

        "THD-IY",

        "THD-IB",

        "TermTemp",

        "CSQ"
    ]

    for parameter in health_parameters:

        subset = health[

            health["parameter"] == parameter

        ].copy()

        prefix = parameter.lower().replace(

            "-", "_"
        )

        if parameter.startswith("THD"):

            selected_columns = [

                "mean",

                "mean_positive",

                "zero_pct",

                "high_pct",

                "extreme_pct",

                "value_254_pct",

                "value_255_pct",

                "zero_with_positive_context_pct"
            ]

        elif parameter == "TermTemp":

            selected_columns = [

                "mean",

                "minimum",

                "maximum",

                "std_dev",

                "zero_pct",

                "high_pct",

                "extreme_pct"
            ]

        else:

            selected_columns = [

                "mean",

                "std_dev",

                "zero_pct",

                "value_99_pct",

                "zero_with_positive_context_pct"
            ]

        profile = merge_report(

            profile,

            subset,

            selected_columns,

            prefix,

            f"Electrical health - {parameter}"
        )

    # ======================================
    # TASK 3.7: OUTAGE AND MISSINGNESS
    # ======================================

    outages = load_report(

        statistics_dir,

        "feeder_outage_statistics.csv"
    )

    profile = merge_report(

        profile,

        outages,

        [

            "first_observation",

            "last_observation",

            "zero_import_rows",

            "net_export_rows",

            "suspected_outage_rows",

            "suspected_outage_pct",

            "suspected_outage_events",

            "mean_event_minutes",

            "maximum_event_minutes",

            "total_outage_minutes",

            "energized_zero_energy_pct",

            "missing_intervals",

            "missing_gap_events",

            "longest_missing_gap_intervals",

            "internal_missing_pct",

            "outage_zero_temperature_rows",

            "outage_zero_csq_rows"
        ],

        "outage",

        "Outage and missingness analysis"
    )

    # ======================================
    # TASK 3.8: ELECTRICAL ANOMALIES
    # ======================================

    anomalies = load_report(

        statistics_dir,

        "feeder_anomaly_statistics.csv"
    )

    profile = merge_report(

        profile,

        anomalies,

        [

            "invalid_measurement",

            "invalid_target",

            "rows_with_data_quality_flags",

            "rows_with_consistency_flags",

            "rows_with_operating_flags",

            "rows_with_reporting_flags",

            "review_flagged_pct",

            "multiple_review_flags_pct",

            "high_demand_peak",

            "peak_reference_rows",

            "peaks_with_data_quality_flags",

            "peaks_with_review_flags",

            "peaks_without_review_flags"
        ],

        "anomaly",

        "Electrical anomaly analysis"
    )

    # ======================================
    # DERIVED ELECTRICAL FEATURES
    # ======================================

    profile["mean_recorded_energy_kwh"] = (

        profile["power_mean_active_power_import"]

        * 0.25
    )

    profile["maximum_recorded_energy_kwh"] = (

        profile["power_max_active_power_import"]

        * 0.25
    )

    profile["recorded_power_cv"] = (

        profile["power_std_active_power_import"]

        / profile[

            "power_mean_active_power_import"

        ].replace(0, np.nan)
    )

    profile["zero_import_pct"] = (

        100 * profile["outage_zero_import_rows"]

        / profile["total_rows"]
    )

    profile["net_export_pct"] = (

        100 * profile["outage_net_export_rows"]

        / profile["total_rows"]
    )

    profile["consistency_warning_pct"] = (

        100 * profile[

            "anomaly_rows_with_consistency_flags"

        ] / profile["total_rows"]
    )

    profile["operating_review_pct"] = (

        100 * profile[

            "anomaly_rows_with_operating_flags"

        ] / profile["total_rows"]
    )

    # Mean voltage THD across phase-level averages

    profile["mean_voltage_thd"] = profile[

        [

            "thd_vr_mean",

            "thd_vy_mean",

            "thd_vb_mean"
        ]

    ].mean(axis=1, skipna=False)

    # Mean current THD across phase-level averages

    profile["mean_current_thd"] = profile[

        [

            "thd_ir_mean",

            "thd_iy_mean",

            "thd_ib_mean"
        ]

    ].mean(axis=1, skipna=False)

    # Event duration remains undefined for feeders
    # with no suspected outage events.

    profile["outage_event_rate_per_1000_rows"] = (

        1000 * profile[

            "outage_suspected_outage_events"

        ] / profile["total_rows"]
    )

    # Preserve unknown values rather than filling
    # all undefined statistics with zero.

    profile = profile.replace(

        [np.inf, -np.inf],

        np.nan
    )

    print("\nElectrical profile consolidation completed.")

    return profile


# ==========================================
# LOAD STATIC METADATA
# ==========================================

def load_metadata(con, train_path, val_path, test_path):

    print("\n--- LOADING FEEDER METADATA ---")

    metadata_frames = []

    columns = ", ".join(METADATA_COLUMNS)

    for split, path in [

        ("train", train_path),

        ("val", val_path),

        ("test", test_path)

    ]:

        metadata = con.execute(f"""

            SELECT DISTINCT

                {columns}

            FROM read_parquet(?)

        """, [path]).df()

        metadata["METER_CODE"] = (

            metadata["METER_CODE"].astype("string")
        )

        print(

            f"{split}: "

            f"{metadata['METER_CODE'].nunique():,} feeders"
        )

        metadata_frames.append(metadata)

    metadata = pd.concat(

        metadata_frames,

        ignore_index=True

    ).drop_duplicates()

    if metadata["METER_CODE"].isna().any():

        raise ValueError("Null metadata feeder key.")

    if metadata.duplicated("METER_CODE").any():

        raise ValueError(

            "Conflicting static metadata found for "

            "one or more feeders across datasets."
        )

    print(f"Unique observed feeder metadata: {len(metadata):,}")

    return metadata


# ==========================================
# EXPLORATORY FEEDER CLASSIFICATION
# ==========================================

def classify_feeders(profile):

    print("\n--- FEEDER CLASSIFICATION ---")

    train_values = profile.loc[

        profile["dataset_split"] == "train",

        "mean_recorded_energy_kwh"

    ].dropna()

    if train_values.empty:

        raise ValueError("No valid training demand profiles.")

    # Training-only demand thresholds

    low_threshold = train_values.quantile(1 / 3)

    high_threshold = train_values.quantile(2 / 3)

    print(

        f"Low recorded-demand reference: "

        f"{low_threshold:.6f} kWh"
    )

    print(

        f"High recorded-demand reference: "

        f"{high_threshold:.6f} kWh"
    )

    energy = profile["mean_recorded_energy_kwh"]

    profile["recorded_demand_category"] = np.select(

        [

            energy.isna(),

            energy <= low_threshold,

            energy <= high_threshold
        ],

        [

            "Unknown",

            "Low",

            "Medium"
        ],

        default="High"
    )

    # Exploratory missing-data categories

    missing_pct = profile[

        "outage_internal_missing_pct"
    ]

    profile["missingness_category"] = np.select(

        [

            missing_pct.isna(),

            missing_pct <= 1,

            missing_pct <= 10
        ],

        [

            "Unknown",

            "Low",

            "Moderate"
        ],

        default="High"
    )

    # Observed suspected outage frequency categories

    outage_pct = profile[

        "outage_suspected_outage_pct"
    ]

    profile["outage_frequency_category"] = np.select(

        [

            outage_pct.isna(),

            outage_pct == 0,

            outage_pct <= 1,

            outage_pct <= 5
        ],

        [

            "Unknown",

            "None observed",

            "Low",

            "Moderate"
        ],

        default="High"
    )

    return profile


# ==========================================
# TRAIN-VALIDATION COMPARISON
# ==========================================

def compare_profiles(profile):

    print("\n--- TRAIN-VALIDATION PROFILE COMPARISON ---")

    metrics = [

        "mean_recorded_energy_kwh",

        "pf_import_energy_weighted_pf",

        "vc_mean_voltage",

        "vc_mean_current",

        "vc_mean_voltage_imbalance",

        "vc_mean_current_imbalance",

        "mean_voltage_thd",

        "mean_current_thd",

        "termtemp_mean",

        "outage_suspected_outage_pct",

        "outage_internal_missing_pct",

        "anomaly_review_flagged_pct"
    ]

    train = profile[

        profile["dataset_split"] == "train"

    ][["METER_CODE"] + metrics]

    val = profile[

        profile["dataset_split"] == "val"

    ][["METER_CODE"] + metrics]

    comparison = train.merge(

        val,

        on="METER_CODE",

        how="inner",

        suffixes=("_train", "_val"),

        validate="one_to_one"
    )

    train_keys = set(train["METER_CODE"])

    val_keys = set(val["METER_CODE"])

    print(

        f"Common feeders: {len(comparison):,}"
    )

    print(

        f"Training-only feeders: "

        f"{len(train_keys - val_keys):,}"
    )

    print(

        f"Validation-only feeders: "

        f"{len(val_keys - train_keys):,}"
    )

    change_summary = []

    for metric in metrics:

        change_column = f"{metric}_change"

        comparison[change_column] = (

            comparison[f"{metric}_val"]

            - comparison[f"{metric}_train"]
        )

        changes = comparison[change_column]

        change_summary.append({

            "metric": metric,

            "comparable_feeders": changes.notna().sum(),

            "mean_change": changes.mean(),

            "median_change": changes.median(),

            "p05_change": changes.quantile(0.05),

            "p95_change": changes.quantile(0.95)
        })

    return (

        comparison,

        pd.DataFrame(change_summary)
    )


# ==========================================
# OCTOBER TEST PROFILE COVERAGE
# ==========================================

def audit_test_coverage(con, test_path, profile):

    print("\n--- TEST FEEDER PROFILE COVERAGE ---")

    test = con.execute("""

        SELECT

            METER_CODE,

            COUNT(*) AS test_rows

        FROM read_parquet(?)

        GROUP BY METER_CODE

    """, [test_path]).df()

    test["METER_CODE"] = (

        test["METER_CODE"].astype("string")
    )

    train_keys = set(

        profile.loc[

            profile["dataset_split"] == "train",

            "METER_CODE"
        ]
    )

    val_keys = set(

        profile.loc[

            profile["dataset_split"] == "val",

            "METER_CODE"
        ]
    )

    test["has_train_profile"] = (

        test["METER_CODE"].isin(train_keys)
    )

    test["has_val_profile"] = (

        test["METER_CODE"].isin(val_keys)
    )

    test["has_any_historical_profile"] = (

        test["has_train_profile"]

        | test["has_val_profile"]
    )

    test_feeders = len(test)

    total_test_rows = int(

        test["test_rows"].sum()
    )

    train_covered_feeders = int(

        test["has_train_profile"].sum()
    )

    history_covered_feeders = int(

        test["has_any_historical_profile"].sum()
    )

    train_covered_rows = int(

        test.loc[

            test["has_train_profile"],

            "test_rows"

        ].sum()
    )

    history_covered_rows = int(

        test.loc[

            test["has_any_historical_profile"],

            "test_rows"

        ].sum()
    )

    coverage = pd.DataFrame([{

        "test_feeders": test_feeders,

        "test_rows": total_test_rows,

        "train_profile_feeders":

            train_covered_feeders,

        "val_profile_feeders":

            int(test["has_val_profile"].sum()),

        "any_historical_profile_feeders":

            history_covered_feeders,

        "feeders_without_train_profile":

            test_feeders - train_covered_feeders,

        "feeders_without_any_history":

            test_feeders - history_covered_feeders,

        "train_profile_feeder_coverage_pct":

            100 * train_covered_feeders / test_feeders,

        "historical_profile_feeder_coverage_pct":

            100 * history_covered_feeders / test_feeders,

        "train_profile_row_coverage_pct":

            100 * train_covered_rows / total_test_rows,

        "historical_profile_row_coverage_pct":

            100 * history_covered_rows / total_test_rows
    }])

    print(

        coverage.T.to_string(header=False)
    )

    return test, coverage


# ==========================================
# FIGURE GENERATION
# ==========================================

def generate_figures(profile, comparison, figures_dir):

    train = profile[

        profile["dataset_split"] == "train"
    ]

    val = profile[

        profile["dataset_split"] == "val"
    ]

    # ======================================
    # FIGURE 27: DEMAND CATEGORIES
    # ======================================

    category_counts = pd.crosstab(

        profile["recorded_demand_category"],

        profile["dataset_split"]

    ).reindex(

        ["Low", "Medium", "High", "Unknown"],

        fill_value=0
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    category_counts.plot(

        kind="bar",

        ax=ax,

        color=["steelblue", "darkorange"]
    )

    ax.set_xlabel("Recorded-demand category")

    ax.set_ylabel("Number of feeders")

    ax.set_title(
        "Feeder Classification by Recorded Demand"
    )

    ax.tick_params(axis="x", rotation=0)

    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()

    fig.savefig(

        figures_dir /

        "27_feeder_demand_categories.png",

        dpi=200
    )

    plt.close(fig)

    # ======================================
    # FIGURE 28: OUTAGE AND MISSINGNESS
    # ======================================

    fig, axes = plt.subplots(

        1, 2, figsize=(14, 6)

    )

    for ax, data, split in [

        (axes[0], train, "Training"),

        (axes[1], val, "Validation")

    ]:

        points = ax.scatter(

            data["outage_internal_missing_pct"],

            data["outage_suspected_outage_pct"],

            c=data["mean_recorded_energy_kwh"],

            cmap="viridis",

            s=22,

            alpha=0.65
        )

        ax.set_xlabel("Internal missing intervals (%)")

        ax.set_ylabel("Suspected outage intervals (%)")

        ax.set_title(split)

        ax.grid(alpha=0.25)

        fig.colorbar(

            points,

            ax=ax,

            label="Mean recorded energy (kWh)"
        )

    fig.suptitle(

        "Feeder Missingness and Suspected Outage Behaviour"
    )

    fig.tight_layout()

    fig.savefig(

        figures_dir /

        "28_feeder_outage_missingness.png",

        dpi=200
    )

    plt.close(fig)

    # ======================================
    # FIGURE 29: POWER FACTOR COMPARISON
    # ======================================

    fig, ax = plt.subplots(figsize=(10, 7))

    ax.scatter(

        comparison[

            "pf_import_energy_weighted_pf_train"
        ],

        comparison[

            "pf_import_energy_weighted_pf_val"
        ],

        alpha=0.55,

        s=20,

        color="steelblue"
    )

    ax.plot(

        [0, 1],

        [0, 1],

        linestyle="--",

        color="red",

        label="No change"
    )

    ax.set_xlabel("Training energy-weighted PF")

    ax.set_ylabel("Validation energy-weighted PF")

    ax.set_title(

        "Power Factor Stability Across Common Feeders"
    )

    ax.set_xlim(0, 1.01)

    ax.set_ylim(0, 1.01)

    ax.legend()

    ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(

        figures_dir /

        "29_feeder_power_factor_stability.png",

        dpi=200
    )

    plt.close(fig)

    # ======================================
    # FIGURE 30: DEMAND CHANGE
    # ======================================

    x = comparison[

        "mean_recorded_energy_kwh_train"
    ]

    y = comparison[

        "mean_recorded_energy_kwh_val"
    ]

    valid_points = (

        x.notna() & y.notna()
    )

    fig, ax = plt.subplots(figsize=(9, 7))

    ax.scatter(

        x[valid_points],

        y[valid_points],

        s=22,

        alpha=0.6,

        color="steelblue"
    )

    if valid_points.any():

        maximum = max(

            x[valid_points].max(),

            y[valid_points].max(),

            0.01
        )

        ax.plot(

            [0, maximum],

            [0, maximum],

            linestyle="--",

            color="red",

            label="No change"
        )

        ax.legend()

    ax.set_xlabel("Training mean recorded energy (kWh)")

    ax.set_ylabel("Validation mean recorded energy (kWh)")

    ax.set_title(

        "Recorded Demand Changes for Common Feeders"
    )

    ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(

        figures_dir /

        "30_feeder_demand_stability.png",

        dpi=200
    )

    plt.close(fig)

    print("\nAll four figures generated successfully.")


# ==========================================
# MAIN EXECUTION
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--train", required=True)

    parser.add_argument("--val", required=True)

    parser.add_argument("--test", required=True)

    parser.add_argument(

        "--output-dir",

        default="outputs/electrical_analysis"
    )

    parser.add_argument(

        "--memory-limit",

        default="1GB"
    )

    parser.add_argument(

        "--threads",

        type=int,

        default=1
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

    try:

        profile = build_profiles(statistics_dir)

        metadata = load_metadata(

            con,

            args.train,

            args.val,

            args.test
        )

        # Merge static metadata

        profile = profile.merge(

            metadata,

            on="METER_CODE",

            how="left",

            validate="many_to_one",

            indicator=True
        )

        if (profile["_merge"] != "both").any():

            raise ValueError(

                "Some feeder profiles lack matching metadata."
            )

        profile = profile.drop(columns=["_merge"])

        profile = classify_feeders(profile)

        comparison, change_summary = compare_profiles(

            profile
        )

        test_coverage, coverage_summary = (

            audit_test_coverage(

                con,

                args.test,

                profile
            )
        )

        train_profile = profile[

            profile["dataset_split"] == "train"

        ].copy()

        val_profile = profile[

            profile["dataset_split"] == "val"

        ].copy()

        # ==================================
        # SAVE OUTPUTS
        # ==================================

        reports = {

            "feeder_electrical_profile.csv":

                profile,

            "train_feeder_electrical_profile.csv":

                train_profile,

            "val_feeder_electrical_profile.csv":

                val_profile,

            "feeder_profile_comparison.csv":

                comparison,

            "feeder_profile_change_summary.csv":

                change_summary,

            "test_feeder_profile_coverage.csv":

                test_coverage,

            "test_profile_coverage_summary.csv":

                coverage_summary
        }

        for filename, df in reports.items():

            df.to_csv(

                statistics_dir / filename,

                index=False
            )

        # ==================================
        # DISPLAY RESULTS
        # ==================================

        print("\n--- FINAL PROFILE SUMMARY ---")

        print(f"Training profiles: {len(train_profile):,}")

        print(f"Validation profiles: {len(val_profile):,}")

        print(f"Total feeder-split profiles: {len(profile):,}")

        print(f"Total profile columns: {len(profile.columns):,}")

        print("\n--- RECORDED-DEMAND CATEGORIES ---")

        print(

            pd.crosstab(

                profile["recorded_demand_category"],

                profile["dataset_split"]

            ).to_string()
        )

        print("\n--- MISSINGNESS CATEGORIES ---")

        print(

            pd.crosstab(

                profile["missingness_category"],

                profile["dataset_split"]

            ).to_string()
        )

        print("\n--- SUSPECTED OUTAGE CATEGORIES ---")

        print(

            pd.crosstab(

                profile["outage_frequency_category"],

                profile["dataset_split"]

            ).to_string()
        )

        print("\n--- MATCHED FEEDER CHANGE SUMMARY ---")

        print(

            change_summary.round(6)

            .to_string(index=False)
        )

        print("\n--- PROFILE FEATURE MISSINGNESS ---")

        missingness = profile.isna().mean().mul(100)

        print(

            missingness[missingness > 0]

            .sort_values(ascending=False)

            .head(15)

            .round(6)

            .to_string()
        )

        print("\n--- GENERATING FIGURES ---")

        generate_figures(

            profile,

            comparison,

            figures_dir
        )

        print("\n--- OUTPUT FILES ---")

        for filename in reports:

            print(statistics_dir / filename)

        for number in range(27, 31):

            for file in sorted(

                figures_dir.glob(f"{number}_*.png")

            ):

                print(file)

        print("\nTask 3.9 completed successfully.")

    finally:

        con.close()


if __name__ == "__main__":
    main()