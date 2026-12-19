import argparse
import shutil
import tempfile
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ==========================================
# MEMORY-EFFICIENT MF ANALYSIS
# ==========================================

VERSION = "3.1 - Disk-based processing and figure recovery"


def sql_path(path):
    return "'" + str(path).replace("\\", "/").replace("'", "''") + "'"


# ==========================================
# VALIDATE INPUT COLUMNS
# ==========================================

def validate_columns(con, path):

    required = [
        "METER_CODE",
        "multiplying_factor",
        "VR", "VY", "VB",
        "IR", "IY", "IB",
        "Int-kVAh-I",
        "Int-kVAh-E",
        "Int-kWh-I"
    ]

    schema = con.execute(
        "DESCRIBE SELECT * FROM read_parquet(?)",
        [path]
    ).df()

    available = {
        col.lower()
        for col in schema["column_name"]
    }

    missing = [
        col for col in required
        if col.lower() not in available
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    print("Required column validation: PASS")


# ==========================================
# PROGRESS BAR
# ==========================================

def show_progress(current, total):

    percentage = 100 * current / total
    filled = int(percentage / 5)

    bar = "#" * filled + "-" * (20 - filled)

    print(
        f"Progress: [{bar}] {percentage:.1f}%",
        flush=True
    )


# ==========================================
# PREPARE INTERMEDIATE PARQUET FILES
# ==========================================

def prepare_batches(
    con,
    path,
    split,
    work_dir,
    batches
):

    print(
        f"\nPreparing {split} intermediate files...",
        flush=True
    )

    batch_dir = work_dir / split

    batch_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    total_rows = con.execute(
        "SELECT COUNT(*) FROM read_parquet(?)",
        [path]
    ).fetchone()[0]

    print(f"Original rows: {total_rows:,}")

    batch_files = []

    query = """
    WITH base AS (

        SELECT

            METER_CODE,

            CAST(multiplying_factor AS DOUBLE) AS mf,

            CAST(VR AS DOUBLE) AS vr,
            CAST(VY AS DOUBLE) AS vy,
            CAST(VB AS DOUBLE) AS vb,

            CAST(IR AS DOUBLE) AS ir,
            CAST(IY AS DOUBLE) AS iy,
            CAST(IB AS DOUBLE) AS ib,

            CAST("Int-kVAh-I" AS DOUBLE)
                AS recorded_kvah,

            CAST("Int-kVAh-E" AS DOUBLE)
                AS exported_kvah,

            CAST("Int-kWh-I" AS DOUBLE)
                AS recorded_kwh

        FROM read_parquet({source})

        WHERE hash(METER_CODE) % {batches} = {batch}

    ),

    derived AS (

        SELECT *,

            (
                vr * ir +
                vy * iy +
                vb * ib
            ) * 0.25 / 1000.0 AS estimated_kvah,

            COALESCE(
                isfinite(mf) AND mf > 0,
                FALSE
            ) AS valid_mf,

            COALESCE(

                isfinite(vr) AND vr > 0 AND
                isfinite(vy) AND vy > 0 AND
                isfinite(vb) AND vb > 0 AND

                isfinite(ir) AND ir > 0 AND
                isfinite(iy) AND iy > 0 AND
                isfinite(ib) AND ib > 0 AND

                isfinite(recorded_kvah) AND
                recorded_kvah > 0 AND

                isfinite(exported_kvah) AND
                exported_kvah = 0,

                FALSE

            ) AS valid_electrical

        FROM base

    ),

    ratios AS (

        SELECT *,

            CASE

                WHEN valid_mf
                AND valid_electrical
                AND isfinite(estimated_kvah)
                AND estimated_kvah > 0
                AND isfinite(
                    recorded_kvah / estimated_kvah
                )
                AND recorded_kvah / estimated_kvah > 0

                THEN recorded_kvah / estimated_kvah

            END AS energy_ratio,

            CASE

                WHEN valid_mf
                AND isfinite(recorded_kwh)
                AND recorded_kwh >= 0
                AND isfinite(recorded_kwh * mf)

                THEN recorded_kwh * mf

            END AS hypothetical_scaled_kwh

        FROM derived

    )

    SELECT

        METER_CODE,

        mf AS multiplying_factor,

        valid_mf,

        recorded_kvah,

        estimated_kvah,

        recorded_kwh,

        hypothetical_scaled_kwh,

        energy_ratio,

        CASE WHEN energy_ratio > 0
            THEN ABS(LOG10(energy_ratio))
        END AS h1_error,

        CASE WHEN energy_ratio > 0
            THEN ABS(
                LOG10(energy_ratio) + LOG10(mf)
            )
        END AS h2_error,

        CASE WHEN energy_ratio > 0
            THEN ABS(
                LOG10(energy_ratio) - LOG10(mf)
            )
        END AS h3_error

    FROM ratios
    """

    processed_rows = 0

    for batch in range(batches):

        print(
            f"\nPreparing batch {batch + 1}/{batches}",
            flush=True
        )

        output_file = (
            batch_dir / f"batch_{batch:03d}.parquet"
        )

        batch_query = query.format(
            source=sql_path(path),
            batches=batches,
            batch=batch
        )

        copy_query = f"""
        COPY (
            {batch_query}
        )
        TO {sql_path(output_file)}
        (
            FORMAT PARQUET,
            COMPRESSION ZSTD,
            ROW_GROUP_SIZE 16384
        )
        """

        con.execute(copy_query)

        rows = con.execute(
            "SELECT COUNT(*) FROM read_parquet(?)",
            [str(output_file)]
        ).fetchone()[0]

        processed_rows += rows

        if rows > 0:
            batch_files.append(output_file)
        else:
            output_file.unlink(missing_ok=True)

        print(f"Batch rows: {rows:,}")

        print(
            f"Processed: {processed_rows:,}"
            f"/{total_rows:,}"
        )

        show_progress(batch + 1, batches)

    if processed_rows != total_rows:

        raise RuntimeError(
            "Intermediate row coverage mismatch: "
            f"{processed_rows:,} != {total_rows:,}"
        )

    if not batch_files:
        raise RuntimeError("No input records found.")

    print("\nIntermediate data coverage: PASS")

    return batch_dir, batch_files, total_rows


# ==========================================
# COMMON STATISTICS
# ==========================================

BASIC_STATS = """

    COUNT(*) AS total_rows,

    COUNT(DISTINCT METER_CODE)
        AS distinct_feeders,

    COUNT(*) FILTER (
        WHERE valid_mf
    ) AS valid_mf_rows,

    COUNT(*) FILTER (
        WHERE NOT valid_mf
    ) AS invalid_mf_rows,

    COUNT(energy_ratio)
        AS eligible_rows,

    AVG(recorded_kvah) FILTER (
        WHERE energy_ratio IS NOT NULL
    ) AS mean_recorded_kvah,

    AVG(estimated_kvah) FILTER (
        WHERE energy_ratio IS NOT NULL
    ) AS mean_estimated_kvah,

    AVG(recorded_kwh) FILTER (
        WHERE hypothetical_scaled_kwh IS NOT NULL
    ) AS mean_original_kwh,

    AVG(hypothetical_scaled_kwh)
        AS mean_hypothetical_scaled_kwh,

    COUNT(*) FILTER (
        WHERE h1_error <= LOG10(2)
    ) AS h1_within_factor_2,

    COUNT(*) FILTER (
        WHERE h2_error <= LOG10(2)
    ) AS h2_within_factor_2,

    COUNT(*) FILTER (
        WHERE h3_error <= LOG10(2)
    ) AS h3_within_factor_2

"""


# Each quantile calculation is executed separately
# to reduce simultaneous aggregation memory.

QUANTILE_STATS = {

    "energy_ratio_p05":
        "APPROX_QUANTILE(energy_ratio, 0.05)",

    "energy_ratio_median":
        "APPROX_QUANTILE(energy_ratio, 0.50)",

    "energy_ratio_p95":
        "APPROX_QUANTILE(energy_ratio, 0.95)",

    "h1_median_log_error":
        "APPROX_QUANTILE(h1_error, 0.50)",

    "h2_median_log_error":
        "APPROX_QUANTILE(h2_error, 0.50)",

    "h3_median_log_error":
        "APPROX_QUANTILE(h3_error, 0.50)"

}


# ==========================================
# CALCULATE OVERALL STATISTICS
# ==========================================

def calculate_overall(con, batch_dir, split):

    print(
        "\nCalculating overall basic statistics...",
        flush=True
    )

    source = str(batch_dir / "*.parquet")

    overall = con.execute(
        f"""
        SELECT
            {BASIC_STATS}
        FROM read_parquet(?)
        """,
        [source]
    ).df()

    # Calculate each percentile independently.

    for index, (name, expression) in enumerate(
        QUANTILE_STATS.items(),
        start=1
    ):

        print(
            f"Overall quantile "
            f"{index}/{len(QUANTILE_STATS)}: {name}",
            flush=True
        )

        value = con.execute(
            f"""
            SELECT {expression}
            FROM read_parquet(?)
            """,
            [source]
        ).fetchone()[0]

        overall[name] = value

    overall.insert(
        0,
        "dataset_split",
        split
    )

    print("Overall statistics completed.")

    return overall


# ==========================================
# CALCULATE MF GROUP STATISTICS
# ==========================================

def calculate_mf_groups(con, batch_dir, split):

    print(
        "\nCalculating MF group statistics...",
        flush=True
    )

    source = str(batch_dir / "*.parquet")

    mf_values = con.execute(
        """
        SELECT DISTINCT multiplying_factor
        FROM read_parquet(?)
        ORDER BY multiplying_factor
        """,
        [source]
    ).fetchall()

    mf_parts = []

    total_groups = len(mf_values)

    for index, (mf_value,) in enumerate(
        mf_values,
        start=1
    ):

        print(
            f"\nMF group {index}/{total_groups}: "
            f"{mf_value}",
            flush=True
        )

        result = con.execute(
            f"""
            SELECT
                {BASIC_STATS}

            FROM read_parquet(?)

            WHERE multiplying_factor
                IS NOT DISTINCT FROM CAST(? AS DOUBLE)
            """,
            [source, mf_value]
        ).df()

        result.insert(
            0,
            "multiplying_factor",
            mf_value
        )

        # Calculate one quantile at a time.

        for name, expression in QUANTILE_STATS.items():

            value = con.execute(
                f"""
                SELECT {expression}

                FROM read_parquet(?)

                WHERE multiplying_factor
                    IS NOT DISTINCT FROM CAST(? AS DOUBLE)
                """,
                [source, mf_value]
            ).fetchone()[0]

            result[name] = value

        mf_parts.append(result)

        show_progress(index, total_groups)

    if not mf_parts:
        raise RuntimeError("No MF groups found.")

    mf_summary = pd.concat(
        mf_parts,
        ignore_index=True
    )

    mf_summary.insert(
        0,
        "dataset_split",
        split
    )

    print("\nMF group statistics completed.")

    return mf_summary


# ==========================================
# CALCULATE FEEDER-WISE STATISTICS
# ==========================================

def calculate_feeders(con, batch_files, split):

    print(
        "\nCalculating feeder-wise statistics...",
        flush=True
    )

    feeder_parts = []

    total_batches = len(batch_files)

    quantile_columns = ",\n".join(

        f"{expression} AS {name}"

        for name, expression
        in QUANTILE_STATS.items()

    )

    for index, batch_file in enumerate(
        batch_files,
        start=1
    ):

        print(
            f"\nAnalysing feeder batch "
            f"{index}/{total_batches}",
            flush=True
        )

        try:

            result = con.execute(
                f"""
                SELECT

                    METER_CODE,

                    multiplying_factor,

                    {BASIC_STATS},

                    {quantile_columns}

                FROM read_parquet(?)

                GROUP BY
                    METER_CODE,
                    multiplying_factor
                """,
                [str(batch_file)]
            ).df()

        except duckdb.OutOfMemoryException:

            # Automatic fallback:
            # process one feeder/MF group at a time.

            print(
                "Batch exceeded memory limit. "
                "Switching to individual feeder processing.",
                flush=True
            )

            groups = con.execute(
                """
                SELECT DISTINCT
                    METER_CODE,
                    multiplying_factor

                FROM read_parquet(?)
                """,
                [str(batch_file)]
            ).fetchall()

            individual_parts = []

            for meter, mf in groups:

                feeder_result = con.execute(
                    f"""
                    SELECT

                        {BASIC_STATS},

                        {quantile_columns}

                    FROM read_parquet(?)

                    WHERE METER_CODE
                        IS NOT DISTINCT FROM ?

                    AND multiplying_factor
                        IS NOT DISTINCT FROM
                            CAST(? AS DOUBLE)
                    """,
                    [
                        str(batch_file),
                        meter,
                        mf
                    ]
                ).df()

                feeder_result.insert(
                    0,
                    "multiplying_factor",
                    mf
                )

                feeder_result.insert(
                    0,
                    "METER_CODE",
                    meter
                )

                individual_parts.append(
                    feeder_result
                )

            result = pd.concat(
                individual_parts,
                ignore_index=True
            )

        feeder_parts.append(result)

        print(
            f"Feeder groups: {len(result):,}"
        )

        print(
            f"Rows analysed: "
            f"{int(result['total_rows'].sum()):,}"
        )

        show_progress(index, total_batches)

    feeder_summary = pd.concat(
        feeder_parts,
        ignore_index=True
    )

    feeder_summary.insert(
        0,
        "dataset_split",
        split
    )

    print("\nFeeder-wise statistics completed.")

    return feeder_summary


# ==========================================
# ADD DERIVED METRICS
# ==========================================

def calculate_metrics(results):

    results = results.copy()

    results["eligible_pct"] = (

        100 * results["eligible_rows"]

        / results["total_rows"].replace(
            0,
            np.nan
        )

    )

    for h in ["h1", "h2", "h3"]:

        results[f"{h}_agreement_pct"] = (

            100 * results[f"{h}_within_factor_2"]

            / results["eligible_rows"].replace(
                0,
                np.nan
            )

        )

    error_columns = [

        "h1_median_log_error",

        "h2_median_log_error",

        "h3_median_log_error"

    ]

    hypothesis_names = {

        "h1_median_log_error":
            "H1 - Original scale",

        "h2_median_log_error":
            "H2 - Recorded energy x MF",

        "h3_median_log_error":
            "H3 - Estimated energy x MF"

    }

    def best_relationship(row):

        if row["eligible_rows"] < 100:
            return "Insufficient data"

        errors = row[error_columns].dropna()

        if errors.empty:
            return "Insufficient data"

        best_error = errors.min()

        tied = errors.index[

            np.isclose(

                errors.to_numpy(dtype=float),

                best_error,

                atol=1e-8,

                rtol=1e-8

            )

        ]

        if len(tied) > 1:
            return "Inconclusive - equivalent fit"

        return hypothesis_names[
            errors.idxmin()
        ]

    results["best_relationship"] = results.apply(

        best_relationship,

        axis=1

    )

    return results


# ==========================================
# VERIFY COMPLETE DATA COVERAGE
# ==========================================

def verify_coverage(
    overall,
    mf_summary,
    feeder_summary,
    original_rows
):

    print("\n--- DATA COVERAGE VERIFICATION ---")

    overall_rows = int(
        overall["total_rows"].iloc[0]
    )

    mf_rows = int(
        mf_summary["total_rows"].sum()
    )

    feeder_rows = int(
        feeder_summary["total_rows"].sum()
    )

    print(f"Original rows : {original_rows:,}")
    print(f"Overall rows  : {overall_rows:,}")
    print(f"MF group rows : {mf_rows:,}")
    print(f"Feeder rows   : {feeder_rows:,}")

    if not (

        original_rows
        == overall_rows
        == mf_rows
        == feeder_rows

    ):

        raise RuntimeError(
            "Row coverage verification failed."
        )

    overall_eligible = int(
        overall["eligible_rows"].iloc[0]
    )

    mf_eligible = int(
        mf_summary["eligible_rows"].sum()
    )

    feeder_eligible = int(
        feeder_summary["eligible_rows"].sum()
    )

    if not (

        overall_eligible
        == mf_eligible
        == feeder_eligible

    ):

        raise RuntimeError(
            "Eligible row coverage mismatch."
        )

    duplicate_groups = feeder_summary.duplicated(

        subset=[
            "METER_CODE",
            "multiplying_factor"
        ]

    ).sum()

    if duplicate_groups > 0:

        raise RuntimeError(
            f"Duplicate feeder groups: "
            f"{duplicate_groups}"
        )

    print("Row coverage verification: PASS")
    print("Eligible row verification: PASS")
    print("Duplicate group verification: PASS")
    print("Data coverage: 100%")


# ==========================================
# ANALYSE ONE DATASET SPLIT
# ==========================================

def analyse_dataset(
    con,
    path,
    split,
    work_dir,
    batches
):

    print(f"\n{'=' * 60}")
    print(f"ANALYSING {split.upper()} DATASET")
    print(f"{'=' * 60}")

    validate_columns(con, path)

    # Stage 1: Disk-based intermediate processing

    print("\n[1/5] Preparing disk-based batches")

    batch_dir, batch_files, total_rows = prepare_batches(

        con,
        path,
        split,
        work_dir,
        batches

    )

    # Stage 2: Overall statistics

    print("\n[2/5] Overall statistics")

    overall = calculate_overall(

        con,
        batch_dir,
        split

    )

    # Stage 3: MF group statistics

    print("\n[3/5] MF group statistics")

    mf_summary = calculate_mf_groups(

        con,
        batch_dir,
        split

    )

    # Stage 4: Feeder statistics

    print("\n[4/5] Feeder-wise statistics")

    feeder_summary = calculate_feeders(

        con,
        batch_files,
        split

    )

    # Stage 5: Verification

    print("\n[5/5] Verifying data coverage")

    verify_coverage(

        overall,
        mf_summary,
        feeder_summary,
        total_rows

    )

    overall = calculate_metrics(overall)

    mf_summary = calculate_metrics(mf_summary)

    feeder_summary = calculate_metrics(
        feeder_summary
    )

    # Delete temporary intermediate files
    # after successful split analysis.

    shutil.rmtree(batch_dir)

    print(
        f"\n{split.upper()} analysis completed."
    )

    return overall, mf_summary, feeder_summary


# ==========================================
# GENERATE VISUALIZATIONS
# ==========================================

def generate_figures(
    overall,
    mf_summary,
    figures_dir
):

    train_mf = mf_summary[

        mf_summary["dataset_split"] == "train"

    ].copy()

    # DuckDB results may contain object columns when groups have NULLs.
    # Convert only the plotting copy; leave saved statistics unchanged.
    for column in ("multiplying_factor", "energy_ratio_median", "distinct_feeders"):
        train_mf[column] = pd.to_numeric(
            train_mf[column], errors="coerce"
        ).astype(float)

    train_mf = train_mf[

        train_mf["multiplying_factor"].notna()

        & np.isfinite(
            train_mf["multiplying_factor"]
        )

        & (train_mf["multiplying_factor"] > 0)

    ].sort_values("multiplying_factor")

    # ======================================
    # FIGURE 05: MF DISTRIBUTION
    # ======================================

    print("Generating Figure 05...")

    if not train_mf.empty:

        fig, ax = plt.subplots(
            figsize=(12, 6)
        )

        ax.bar(

            train_mf["multiplying_factor"]
            .map(lambda v: f"{v:g}"),

            train_mf["distinct_feeders"],

            color="steelblue"

        )

        ax.set_xlabel("Multiplying Factor")

        ax.set_ylabel("Number of Feeders")

        ax.set_title(
            "Multiplying Factor Distribution - Train"
        )

        ax.tick_params(
            axis="x",
            rotation=60
        )

        ax.grid(
            axis="y",
            alpha=0.25
        )

        fig.tight_layout()

        fig.savefig(

            figures_dir / "05_mf_distribution.png",

            dpi=200

        )

        plt.close(fig)

    # ======================================
    # FIGURE 06: HYPOTHESIS COMPARISON
    # ======================================

    print("Generating Figure 06...")

    train = overall[

        overall["dataset_split"] == "train"

    ].iloc[0]

    val = overall[

        overall["dataset_split"] == "val"

    ].iloc[0]

    columns = [

        "h1_agreement_pct",

        "h2_agreement_pct",

        "h3_agreement_pct"

    ]

    labels = [

        "H1: Original\nScale",

        "H2: Recorded\nEnergy x MF",

        "H3: Estimated\nEnergy x MF"

    ]

    x = np.arange(3)

    width = 0.35

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    ax.bar(

        x - width / 2,

        [train[c] for c in columns],

        width,

        label="Train"

    )

    ax.bar(

        x + width / 2,

        [val[c] for c in columns],

        width,

        label="Validation"

    )

    ax.set_xticks(x, labels)

    ax.set_ylabel(
        "Eligible readings within a factor of 2 (%)"
    )

    ax.set_title(
        "Comparison of Energy Scaling Relationships"
    )

    ax.set_ylim(0, 105)

    ax.legend()

    ax.grid(
        axis="y",
        alpha=0.25
    )

    fig.tight_layout()

    fig.savefig(

        figures_dir /
        "06_scaling_hypotheses_comparison.png",

        dpi=200

    )

    plt.close(fig)

    # ======================================
    # FIGURE 07: ENERGY RATIO BY MF
    # ======================================

    print("Generating Figure 07...")

    plot_data = train_mf[

        train_mf["energy_ratio_median"].notna()

        & np.isfinite(
            train_mf["energy_ratio_median"]
        )

        & (train_mf["energy_ratio_median"] > 0)

    ]

    if not plot_data.empty:

        fig, ax = plt.subplots(
            figsize=(12, 6)
        )

        ax.scatter(

            plot_data["multiplying_factor"],

            plot_data["energy_ratio_median"],

            s=60,

            alpha=0.75

        )

        ax.axhline(

            1.0,

            linestyle="--",

            color="green",

            label="Original scale agreement"

        )

        ax.set_xscale("log")

        ax.set_yscale("log")

        ax.set_xlabel("Multiplying Factor")

        ax.set_ylabel(
            "Median Recorded / Estimated Energy"
        )

        ax.set_title(
            "Energy Consistency Across MF Values"
        )

        ax.legend()

        ax.grid(alpha=0.25)

        fig.tight_layout()

        fig.savefig(

            figures_dir /
            "07_mf_energy_ratio.png",

            dpi=200

        )

        plt.close(fig)

    print("Figure generation completed.")


# ==========================================
# SAVE RESULTS
# ==========================================

def save_results(
    overall,
    mf_summary,
    feeder_summary,
    stats_dir
):

    overall.to_csv(

        stats_dir / "mf_analysis.csv",

        index=False

    )

    mf_summary.to_csv(

        stats_dir / "mf_group_statistics.csv",

        index=False

    )

    feeder_summary.to_csv(

        stats_dir / "mf_feeder_analysis.csv",

        index=False

    )


# ==========================================
# MAIN EXECUTION
# ==========================================

def main():

    parser = argparse.ArgumentParser(

        description=(
            "Disk-based multiplying factor analysis "
            "for low-memory systems."
        )

    )

    parser.add_argument(
        "--train",
        help="Training Parquet input (required for full analysis)"
    )

    parser.add_argument(
        "--val",
        help="Validation Parquet input (required for full analysis)"
    )

    parser.add_argument(
        "--figures-only",
        action="store_true",
        help="Regenerate figures from existing CSVs without reading Parquet data"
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

    parser.add_argument(
        "--batches",
        type=int,
        default=64
    )

    parser.add_argument(
        "--output-dir",
        default="outputs/electrical_analysis"
    )

    args = parser.parse_args()

    if args.figures_only:
        output_dir = Path(args.output_dir).resolve()
        stats_dir = output_dir / "statistics"
        figures_dir = output_dir / "figures"

        overall_path = stats_dir / "mf_analysis.csv"
        groups_path = stats_dir / "mf_group_statistics.csv"

        missing = [str(p) for p in (overall_path, groups_path) if not p.is_file()]
        if missing:
            parser.error("Saved CSV files not found: " + ", ".join(missing))

        overall = pd.read_csv(overall_path)
        mf_summary = pd.read_csv(groups_path)

        if not {"train", "val"}.issubset(set(overall["dataset_split"])):
            parser.error("Saved overall CSV must contain both train and val results.")

        figures_dir.mkdir(parents=True, exist_ok=True)
        print(f"Version: {VERSION}")
        print("Figures-only mode: using existing CSV results.")
        generate_figures(overall, mf_summary, figures_dir)

        print("\n--- FIGURES ---")
        for figure in sorted(figures_dir.glob("0[5-7]_*.png")):
            print(figure)
        print("\nExisting CSV files and original datasets unchanged.")
        return

    if not args.train or not args.val:
        parser.error("--train and --val are required unless --figures-only is used")

    if args.batches < 1:

        parser.error(
            "--batches must be positive"
        )

    if args.threads < 1:

        parser.error(
            "--threads must be positive"
        )

    # ======================================
    # OUTPUT DIRECTORIES
    # ======================================

    output_dir = Path(
        args.output_dir
    ).resolve()

    stats_dir = output_dir / "statistics"

    figures_dir = output_dir / "figures"

    temp_dir = output_dir / "duckdb_temp"

    stats_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    figures_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    temp_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Use a unique working directory
    # to avoid mixing files from previous runs.

    work_dir = Path(

        tempfile.mkdtemp(

            prefix="mf_work_",

            dir=output_dir

        )

    )

    # ======================================
    # CHECK DISK SPACE
    # ======================================

    free_space = (

        shutil.disk_usage(output_dir).free

        / (1024 ** 3)

    )

    print(
        f"\nAvailable disk space: "
        f"{free_space:.2f} GB"
    )

    if free_space < 5:

        print(
            "WARNING: Low disk space. "
            "Temporary files may require several GB."
        )

    # ======================================
    # DUCKDB CONFIGURATION
    # ======================================

    con = duckdb.connect()

    try:

        con.execute(

            "SET temp_directory = ?",

            [str(temp_dir)]

        )

        con.execute(

            "SET memory_limit = ?",

            [args.memory_limit]

        )

        con.execute(

            "SET threads = ?",

            [args.threads]

        )

        con.execute(

            "SET preserve_insertion_order = false"

        )

        print("\n--- CONFIGURATION ---")

        print(f"Version: {VERSION}")

        print(
            f"Memory limit: {args.memory_limit}"
        )

        print(
            f"Threads: {args.threads}"
        )

        print(
            f"Feeder batches: {args.batches}"
        )

        print(
            f"Temporary directory: {temp_dir}"
        )

        print(
            f"Intermediate directory: {work_dir}"
        )

        # ==================================
        # TRAIN ANALYSIS
        # ==================================

        train_overall, train_mf, train_feeders = (

            analyse_dataset(

                con,

                args.train,

                "train",

                work_dir,

                args.batches

            )

        )

        # Save train results immediately.
        # These remain available if validation fails.

        train_overall.to_csv(

            stats_dir / "mf_analysis_train.csv",

            index=False

        )

        train_mf.to_csv(

            stats_dir / "mf_group_statistics_train.csv",

            index=False

        )

        train_feeders.to_csv(

            stats_dir / "mf_feeder_analysis_train.csv",

            index=False

        )

        print("\nTraining results saved.")

        # ==================================
        # VALIDATION ANALYSIS
        # ==================================

        val_overall, val_mf, val_feeders = (

            analyse_dataset(

                con,

                args.val,

                "val",

                work_dir,

                args.batches

            )

        )

        # ==================================
        # COMBINE RESULTS
        # ==================================

        overall = pd.concat(

            [train_overall, val_overall],

            ignore_index=True

        )

        mf_summary = pd.concat(

            [train_mf, val_mf],

            ignore_index=True

        )

        feeder_summary = pd.concat(

            [train_feeders, val_feeders],

            ignore_index=True

        )

        # ==================================
        # CHECK MF CONSISTENCY
        # ==================================

        mf_counts = feeder_summary.groupby(

            [
                "dataset_split",
                "METER_CODE"
            ],

            dropna=False

        )["multiplying_factor"].nunique(
            dropna=False
        )

        changing_mf = int(

            (mf_counts > 1).sum()

        )

        print(

            "\nFeeder-split combinations with "
            "multiple MF values: "
            f"{changing_mf}"

        )

        # ==================================
        # SAVE FINAL RESULTS
        # ==================================

        save_results(

            overall,

            mf_summary,

            feeder_summary,

            stats_dir

        )

        # ==================================
        # DISPLAY OVERALL STATISTICS
        # ==================================

        print(
            "\n--- OVERALL SCALING ANALYSIS ---"
        )

        print(

            overall.set_index("dataset_split")

            .T.to_string()

        )

        # ==================================
        # DISPLAY MF DISTRIBUTION
        # ==================================

        print(
            "\n--- MF GROUP STATISTICS ---"
        )

        display_columns = [

            "dataset_split",

            "multiplying_factor",

            "distinct_feeders",

            "eligible_rows",

            "energy_ratio_median",

            "best_relationship"

        ]

        print(

            mf_summary[display_columns]

            .sort_values(

                [
                    "dataset_split",
                    "multiplying_factor"
                ]

            )

            .to_string(index=False)

        )

        # ==================================
        # DISPLAY FEEDER RELATIONSHIPS
        # ==================================

        print(
            "\n--- FEEDER SCALING RELATIONSHIPS ---"
        )

        print(

            feeder_summary.groupby(

                [
                    "dataset_split",
                    "best_relationship"
                ]

            ).size().to_string()

        )

        # ==================================
        # GENERATE FIGURES
        # ==================================

        print(
            "\n--- GENERATING FIGURES ---"
        )

        generate_figures(

            overall,

            mf_summary,

            figures_dir

        )

        # ==================================
        # FINAL DATA COVERAGE
        # ==================================

        print(
            "\n--- FINAL DATA COVERAGE ---"
        )

        print(

            overall[

                [

                    "dataset_split",

                    "total_rows",

                    "eligible_rows",

                    "eligible_pct"

                ]

            ].to_string(index=False)

        )

        # ==================================
        # OUTPUT FILES
        # ==================================

        print("\n--- OUTPUT FILES ---")

        print(
            stats_dir / "mf_analysis.csv"
        )

        print(
            stats_dir / "mf_group_statistics.csv"
        )

        print(
            stats_dir / "mf_feeder_analysis.csv"
        )

        print("\n--- FIGURES ---")

        for figure in sorted(

            figures_dir.glob("0[5-7]_*.png")

        ):

            print(figure)

        print(
            "\nOriginal target values preserved."
        )

        print(
            "Multiplying factor used only "
            "for hypothesis analysis."
        )

        print(
            "\nTask 3.3 completed successfully."
        )

    except duckdb.OutOfMemoryException:

        print("\n--- MEMORY ERROR ---")

        print(
            "DuckDB exceeded the configured "
            "memory limit."
        )

        print(
            "Check the last printed stage "
            "to identify the failing operation."
        )

        print(
            "If batch preparation or feeder analysis "
            "failed, try --batches 128."
        )

        print(
            "Completed training CSVs, if available, "
            "have been preserved."
        )

        raise

    finally:

        con.close()

        # Remove intermediate files even when
        # an error occurs. Original data is untouched.

        if work_dir.exists():

            shutil.rmtree(

                work_dir,

                ignore_errors=True

            )

        print(
            "\nTemporary intermediate cleanup attempted."
        )


if __name__ == "__main__":

    main()
