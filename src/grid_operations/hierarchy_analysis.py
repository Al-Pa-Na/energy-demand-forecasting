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

STATS_DIR = Path("outputs/operational_analysis/statistics")
FIG_DIR = Path("outputs/operational_analysis/figures")

STATS_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Int-kWh-I"

INTERVALS_PER_DAY = 96

SPLITS = {
    "train": {
        "path": TRAIN_PATH,
        "start": "2025-10-01",
        "end": "2026-08-01"
    },
    "val": {
        "path": VAL_PATH,
        "start": "2026-08-01",
        "end": "2026-10-01"
    }
}

LEVEL_ORDER = [
    "system",
    "circle",
    "division",
    "substation",
    "feeder"
]

con = duckdb.connect()

con.execute("SET memory_limit = '2GB'")
con.execute("SET threads = 1")
con.execute("SET preserve_insertion_order = false")

sns.set_theme(style="whitegrid")

print("\n--- CONFIGURATION ---")
print("Target:", TARGET)
print("Memory limit: 2GB")
print("Threads: 1")
print("Intervals per day:", INTERVALS_PER_DAY)
print("Energy convention: recorded values")
print("Multiplying factor not reapplied")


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


# ==========================================
# 3. LOAD HISTORICAL DATA
# ==========================================

def load_split(split_name, config):

    path = config["path"]

    print(f"\n--- LOADING {split_name.upper()} DATA ---")

    con.execute(f"""
        CREATE OR REPLACE VIEW historical_data AS

        SELECT
            METER_CODE,
            INTERVAL_START_TIME,
            circle,
            division,
            substation,
            "{TARGET}" AS energy

        FROM read_parquet('{path}')

        WHERE
            INTERVAL_START_TIME >= TIMESTAMP '{config["start"]}'
            AND INTERVAL_START_TIME < TIMESTAMP '{config["end"]}'
    """)

    required_columns = [
        "METER_CODE",
        "INTERVAL_START_TIME",
        "circle",
        "division",
        "substation",
        "energy"
    ]

    schema = con.execute("""
        DESCRIBE historical_data
    """).df()

    missing = [
        col for col in required_columns
        if col not in schema["column_name"].tolist()
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    audit = con.execute("""
        SELECT
            COUNT(*) AS total_records,

            COUNT(DISTINCT METER_CODE)
                AS unique_feeders,

            COUNT(*) FILTER (
                WHERE energy IS NULL
                OR NOT isfinite(energy)
            ) AS invalid_energy_records,

            COUNT(*) FILTER (
                WHERE circle IS NULL
                   OR division IS NULL
                   OR substation IS NULL
                   OR METER_CODE IS NULL
                   OR TRIM(circle) = ''
                   OR TRIM(division) = ''
                   OR TRIM(substation) = ''
                   OR TRIM(METER_CODE) = ''
            ) AS invalid_hierarchy_records

        FROM historical_data
    """).df().iloc[0]

    print(
        "Historical records:",
        f"{int(audit['total_records']):,}"
    )

    print(
        "Unique feeders:",
        int(audit["unique_feeders"])
    )

    print(
        "Invalid target records:",
        int(audit["invalid_energy_records"])
    )

    print(
        "Invalid hierarchy records:",
        int(audit["invalid_hierarchy_records"])
    )

    if audit["total_records"] == 0:
        raise ValueError("No historical records found.")

    if audit["invalid_hierarchy_records"] > 0:
        raise ValueError(
            "Invalid hierarchy labels detected."
        )

    return audit


# ==========================================
# 4. MONTHLY HIERARCHICAL AGGREGATION
# ==========================================

def aggregate_hierarchy(split_name):

    print("\nCalculating monthly hierarchical statistics...")

    df = con.execute("""
        SELECT
            DATE_TRUNC(
                'month',
                INTERVAL_START_TIME
            ) AS month,

            CASE GROUPING_ID(
                circle,
                division,
                substation,
                METER_CODE
            )
                WHEN 15 THEN 'system'
                WHEN 7 THEN 'circle'
                WHEN 3 THEN 'division'
                WHEN 1 THEN 'substation'
                WHEN 0 THEN 'feeder'
            END AS hierarchy_level,

            circle,
            division,
            substation,
            METER_CODE,

            COUNT(DISTINCT METER_CODE)
                AS observed_feeders,

            COUNT(*) AS observed_records,

            SUM(energy)
                AS total_recorded_energy_kwh,

            AVG(energy)
                AS mean_feeder_interval_energy_kwh

        FROM historical_data

        WHERE energy IS NOT NULL
          AND isfinite(energy)

        GROUP BY
            DATE_TRUNC(
                'month',
                INTERVAL_START_TIME
            ),

            ROLLUP(
                circle,
                division,
                substation,
                METER_CODE
            )

        ORDER BY month, hierarchy_level

    """).df()

    df.insert(0, "split", split_name)

    return df


# ==========================================
# 5. COVERAGE CALCULATION
# ==========================================

def calculate_coverage(df):

    df["month"] = pd.to_datetime(df["month"])

    df["days_in_month"] = (
        df["month"].dt.days_in_month
    )

    df["expected_intervals_per_feeder"] = (
        df["days_in_month"]
        * INTERVALS_PER_DAY
    )

    df["expected_records"] = (
        df["observed_feeders"]
        * df["expected_intervals_per_feeder"]
    )

    df["coverage_percentage"] = np.where(

        df["expected_records"] > 0,

        (
            df["observed_records"]
            / df["expected_records"]
        ) * 100,

        np.nan
    )

    df["missing_records_estimate"] = (
        df["expected_records"]
        - df["observed_records"]
    )

    return df


# ==========================================
# 6. ENERGY CONTRIBUTION
# ==========================================

def calculate_contribution(df):

    system_totals = (
        df.loc[
            df["hierarchy_level"] == "system",
            [
                "split",
                "month",
                "total_recorded_energy_kwh"
            ]
        ]
        .rename(columns={
            "total_recorded_energy_kwh":
                "system_recorded_energy_kwh"
        })
    )

    df = df.merge(
        system_totals,
        on=["split", "month"],
        how="left",
        validate="many_to_one"
    )

    df["energy_contribution_percentage"] = np.where(

        df["system_recorded_energy_kwh"] > 0,

        (
            df["total_recorded_energy_kwh"]
            / df["system_recorded_energy_kwh"]
        ) * 100,

        np.nan
    )

    return df


# ==========================================
# 7. PROCESS TRAIN AND VALIDATION
# ==========================================

results = []

for split_name, config in SPLITS.items():

    load_split(split_name, config)

    summary = aggregate_hierarchy(split_name)

    summary = calculate_coverage(summary)

    results.append(summary)

    print(
        f"{split_name.upper()} summary rows:",
        f"{len(summary):,}"
    )

    print("Aggregation completed.")


hierarchy_df = pd.concat(
    results,
    ignore_index=True
)

hierarchy_df = calculate_contribution(
    hierarchy_df
)


# ==========================================
# 8. HIERARCHY RECONCILIATION
# ==========================================

print("\n--- HIERARCHY RECONCILIATION ---")

reconciliation_results = []

for (split, month), monthly_data in (
    hierarchy_df.groupby(["split", "month"])
):

    system = monthly_data[
        monthly_data["hierarchy_level"] == "system"
    ].iloc[0]

    system_energy = system[
        "total_recorded_energy_kwh"
    ]

    system_records = system[
        "observed_records"
    ]

    for level in LEVEL_ORDER[1:]:

        level_data = monthly_data[
            monthly_data["hierarchy_level"] == level
        ]

        level_energy = level_data[
            "total_recorded_energy_kwh"
        ].sum()

        level_records = level_data[
            "observed_records"
        ].sum()

        energy_difference = (
            level_energy - system_energy
        )

        records_difference = (
            level_records - system_records
        )

        energy_pass = np.isclose(
            level_energy,
            system_energy,
            rtol=1e-8,
            atol=1e-6
        )

        records_pass = (
            records_difference == 0
        )

        status = (
            "PASS"
            if energy_pass and records_pass
            else "FAIL"
        )

        reconciliation_results.append({

            "split": split,
            "month": month,
            "hierarchy_level": level,
            "system_energy_kwh": system_energy,
            "hierarchy_energy_kwh": level_energy,
            "energy_difference_kwh": energy_difference,
            "records_difference": records_difference,
            "status": status

        })


reconciliation_df = pd.DataFrame(
    reconciliation_results
)

print(
    reconciliation_df["status"].value_counts()
)

reconciliation_df.to_csv(
    STATS_DIR / "hierarchy_reconciliation.csv",
    index=False
)

if (reconciliation_df["status"] != "PASS").any():

    raise ValueError(
        "Hierarchy reconciliation failed."
    )

if (
    hierarchy_df["coverage_percentage"] > 100.000001
).any():

    raise ValueError(
        "Coverage exceeds 100%. "
        "Check duplicate keys or timestamp alignment."
    )


# ==========================================
# 9. SAVE HIERARCHY REPORTS
# ==========================================

hierarchy_df.to_csv(
    STATS_DIR / "hierarchy_load_analysis.csv",
    index=False
)

for level in LEVEL_ORDER:

    level_df = hierarchy_df[
        hierarchy_df["hierarchy_level"] == level
    ]

    level_df.to_csv(
        STATS_DIR / f"{level}_monthly_load.csv",
        index=False
    )

    print(
        f"{level.capitalize()} statistics saved:",
        f"{len(level_df):,} rows"
    )


# ==========================================
# 10. HIERARCHY SUMMARY
# ==========================================

print("\n--- HIERARCHY SUMMARY ---")

for level in LEVEL_ORDER:

    subset = hierarchy_df[
        hierarchy_df["hierarchy_level"] == level
    ]

    identifier_columns = {
        "system": [],
        "circle": ["circle"],
        "division": ["circle", "division"],
        "substation": [
            "circle",
            "division",
            "substation"
        ],
        "feeder": ["METER_CODE"]
    }[level]

    if level == "system":
        count = 1

    else:
        count = (
            subset[identifier_columns]
            .drop_duplicates()
            .shape[0]
        )

    print(
        f"{level.capitalize():<15}:",
        f"{count:,}"
    )


# ==========================================
# 11. SYSTEM MONTHLY ENERGY PLOT
# ==========================================

print("\nGenerating visualizations...")

system_df = hierarchy_df[
    hierarchy_df["hierarchy_level"] == "system"
].copy()

system_df = system_df.sort_values("month")

system_df["month_label"] = (
    system_df["month"].dt.strftime("%b %Y")
)

plt.figure(figsize=(13, 6))

sns.barplot(
    data=system_df,
    x="month_label",
    y="total_recorded_energy_kwh",
    hue="split",
    dodge=False
)

plt.title(
    "System Monthly Recorded Energy"
)

plt.xlabel("Month")
plt.ylabel("Recorded Energy (kWh)")
plt.xticks(rotation=45)

save_figure(
    "01_system_monthly_energy.png"
)


# ==========================================
# 12. SYSTEM DATA COVERAGE PLOT
# ==========================================

plt.figure(figsize=(13, 6))

sns.lineplot(
    data=system_df,
    x="month_label",
    y="coverage_percentage",
    marker="o"
)

plt.title(
    "Monthly Coverage of Observed Feeders"
)

plt.xlabel("Month")
plt.ylabel("Data Coverage (%)")
plt.ylim(0, 105)
plt.xticks(rotation=45)

save_figure(
    "02_system_monthly_coverage.png"
)


# ==========================================
# 13. HIERARCHY ENERGY COMPARISONS
# ==========================================

def plot_hierarchy_energy(
    level,
    identifier_columns,
    filename,
    top_n=15
):

    subset = hierarchy_df[
        hierarchy_df["hierarchy_level"] == level
    ].copy()

    summary = (
        subset.groupby(
            identifier_columns,
            as_index=False
        )["total_recorded_energy_kwh"]
        .sum()
    )

    summary["group_label"] = (
        summary[identifier_columns]
        .astype(str)
        .agg(" / ".join, axis=1)
    )

    summary = summary.nlargest(
        top_n,
        "total_recorded_energy_kwh"
    )

    plt.figure(figsize=(12, 8))

    sns.barplot(
        data=summary,
        x="total_recorded_energy_kwh",
        y="group_label",
        color="steelblue"
    )

    plt.title(
        f"{level.capitalize()}-wise "
        "Total Recorded Energy\n"
        "October 2025 - September 2026"
    )

    plt.xlabel("Recorded Energy (kWh)")
    plt.ylabel(level.capitalize())

    save_figure(filename)


plot_hierarchy_energy(

    "circle",
    ["circle"],
    "03_circle_energy_comparison.png"

)

plot_hierarchy_energy(

    "division",
    ["circle", "division"],
    "04_division_energy_comparison.png"

)

plot_hierarchy_energy(

    "substation",
    ["circle", "division", "substation"],
    "05_substation_energy_comparison.png"

)


# ==========================================
# 14. FINAL SYSTEM SUMMARY
# ==========================================

print("\n--- MONTHLY SYSTEM SUMMARY ---")

print(

    system_df[
        [
            "month_label",
            "split",
            "observed_feeders",
            "observed_records",
            "expected_records",
            "coverage_percentage",
            "total_recorded_energy_kwh"
        ]
    ].to_string(index=False)

)

print("\n--- OUTPUT LOCATIONS ---")
print("Statistics:", STATS_DIR)
print("Figures:", FIG_DIR)

con.close()

print("\nHIERARCHICAL AGGREGATION COMPLETED.")