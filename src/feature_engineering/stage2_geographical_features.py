import argparse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

MASTER_PATH = (
    ROOT
    / "data/raw/extracted/dataset"
    / "statement_1/reference/feeder_master.parquet"
)

HISTORY_DIR = (
    ROOT
    / "data/processed/stage2/historical_profiles"
)

OUTPUT_DIR = (
    ROOT
    / "data/processed/stage2/geographical_features"
)

AUDIT_DIR = (
    ROOT
    / "outputs/stage2/technical/task_1_1"
)

TEMP_DIR = AUDIT_DIR / "_duckdb_temp"

for directory in [
    OUTPUT_DIR,
    AUDIT_DIR,
    TEMP_DIR
]:

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

MEMORY_LIMIT = "2GB"
THREADS = 1

EXPECTED_MASTER_ROWS = 1477

WINDOWS = [7, 14, 28]

MONTHS = [

    "2025-11",
    "2025-12",
    "2026-01",
    "2026-02",
    "2026-03",
    "2026-04",
    "2026-05",
    "2026-06",
    "2026-07",
    "2026-08",
    "2026-09",
    "2026-10",
]

HIERARCHY = {

    "substation": {

        "id": "substation_id",

        "registered_count":
            "substation_registered_meters",
    },

    "division": {

        "id": "division_id",

        "registered_count":
            "division_registered_meters",
    },

    "circle": {

        "id": "circle_id",

        "registered_count":
            "circle_registered_meters",
    },

    "system": {

        "id": "system_id",

        "registered_count":
            "system_registered_meters",
    },
}


# ============================================================
# UTILITIES
# ============================================================

def sql_path(path):

    return str(path).replace(
        "\\", "/"
    ).replace(
        "'", "''"
    )


def connect():

    con = duckdb.connect()

    con.execute(
        f"SET memory_limit = '{MEMORY_LIMIT}'"
    )

    con.execute(
        f"SET threads = {THREADS}"
    )

    con.execute(
        "SET preserve_insertion_order = false"
    )

    con.execute(
        f"""
        SET temp_directory = '{sql_path(TEMP_DIR)}'
        """
    )

    return con


def save_table(con, table, output_path):

    temporary = output_path.with_name(

        output_path.stem + ".tmp.parquet"
    )

    if temporary.exists():

        temporary.unlink()

    con.execute(f"""
        COPY {table}

        TO '{sql_path(temporary)}'

        (
            FORMAT PARQUET,

            COMPRESSION ZSTD
        )
    """)

    temporary.replace(
        output_path
    )

    print(
        f"Saved: {output_path.name}"
    )


# ============================================================
# MASTER DATA REGISTRATION
# ============================================================

def prepare_feeder_master(con):

    if not MASTER_PATH.exists():

        raise FileNotFoundError(
            MASTER_PATH
        )

    print(
        f"Feeder master: {MASTER_PATH.name}"
    )

    con.execute("""
        DROP TABLE IF EXISTS master_raw
    """)

    con.execute("""
        DROP TABLE IF EXISTS feeder_metadata
    """)

    con.execute(f"""
        CREATE TEMP TABLE master_raw AS

        SELECT

            TRIM(
                CAST(METER_CODE AS VARCHAR)
            ) AS METER_CODE,

            TRIM(
                CAST(circle AS VARCHAR)
            ) AS circle,

            TRIM(
                CAST(division AS VARCHAR)
            ) AS division,

            TRIM(
                CAST(substation AS VARCHAR)
            ) AS substation,

            TRIM(
                CAST(feeder_mask_id AS VARCHAR)
            ) AS feeder_mask_id,

            TRY_CAST(
                multiplying_factor AS DOUBLE
            ) AS multiplying_factor

        FROM read_parquet(
            '{sql_path(MASTER_PATH)}'
        )
    """)

    (
        rows,

        unique_meters,

        invalid_keys,

        invalid_hierarchy,

        invalid_mf
    ) = con.execute("""
        SELECT

            COUNT(*),

            COUNT(DISTINCT METER_CODE),

            COUNT(*) FILTER (

                WHERE METER_CODE IS NULL

                   OR METER_CODE = ''
            ),

            COUNT(*) FILTER (

                WHERE circle IS NULL

                   OR circle = ''

                   OR division IS NULL

                   OR division = ''

                   OR substation IS NULL

                   OR substation = ''
            ),

            COUNT(*) FILTER (

                WHERE multiplying_factor IS NULL

                   OR NOT isfinite(multiplying_factor)

                   OR multiplying_factor <= 0
            )

        FROM master_raw
    """).fetchone()

    assert rows == EXPECTED_MASTER_ROWS, (
        "Unexpected feeder master row count"
    )

    assert rows == unique_meters, (
        "Duplicate meter identifiers"
    )

    assert invalid_keys == 0, (
        "Invalid master meter identifiers"
    )

    assert invalid_hierarchy == 0, (
        "Missing geographical metadata"
    )

    print("\n--- MASTER VALIDATION ---")

    print(
        f"Registered meters      : {rows:,}"
    )

    print(
        f"Unique meters          : {unique_meters:,}"
    )

    print(
        f"Invalid meter keys     : {invalid_keys}"
    )

    print(
        f"Invalid hierarchy      : {invalid_hierarchy}"
    )

    print(
        f"Invalid MF values      : {invalid_mf}"
    )

    print(
        "Multiplying factor applied: NO"
    )

    # Geography codes are based on full hierarchy
    # paths rather than names alone.
    #
    # This prevents identical substation names
    # in different divisions from being merged.

    con.execute("""
        CREATE TEMP TABLE feeder_metadata AS

        WITH encoded AS (

            SELECT

                METER_CODE,

                feeder_mask_id,

                circle,

                division,

                substation,

                CAST(

                    DENSE_RANK() OVER (

                        ORDER BY METER_CODE

                    ) - 1

                    AS INTEGER

                ) AS meter_id,

                CAST(

                    DENSE_RANK() OVER (

                        ORDER BY circle

                    ) - 1

                    AS INTEGER

                ) AS circle_id,

                CAST(

                    DENSE_RANK() OVER (

                        ORDER BY

                            circle,

                            division

                    ) - 1

                    AS INTEGER

                ) AS division_id,

                CAST(

                    DENSE_RANK() OVER (

                        ORDER BY

                            circle,

                            division,

                            substation

                    ) - 1

                    AS INTEGER

                ) AS substation_id,

                CAST(
                    0 AS INTEGER
                ) AS system_id

            FROM master_raw
        )

        SELECT

            *,

            CAST(

                COUNT(*) OVER (

                    PARTITION BY substation_id
                )

                AS INTEGER

            ) AS substation_registered_meters,

            CAST(

                COUNT(*) OVER (

                    PARTITION BY division_id
                )

                AS INTEGER

            ) AS division_registered_meters,

            CAST(

                COUNT(*) OVER (

                    PARTITION BY circle_id
                )

                AS INTEGER

            ) AS circle_registered_meters,

            CAST(

                COUNT(*) OVER ()

                AS INTEGER

            ) AS system_registered_meters

        FROM encoded
    """)

    (
        meters,

        circles,

        divisions,

        substations
    ) = con.execute("""
        SELECT

            COUNT(DISTINCT meter_id),

            COUNT(DISTINCT circle_id),

            COUNT(DISTINCT division_id),

            COUNT(DISTINCT substation_id)

        FROM feeder_metadata
    """).fetchone()

    assert meters == EXPECTED_MASTER_ROWS

    print("\n--- DISTRIBUTION HIERARCHY ---")

    print(
        f"Unique meters: {meters:,}"
    )

    print(
        f"Circles     : {circles:,}"
    )

    print(
        f"Divisions   : {divisions:,}"
    )

    print(
        f"Substations : {substations:,}"
    )

    print("Systems     : 1")

    # Validate nested hierarchy counts.

    invalid_nested_counts = con.execute("""
        SELECT COUNT(*)

        FROM feeder_metadata

        WHERE

            substation_registered_meters
                > division_registered_meters

            OR division_registered_meters
                > circle_registered_meters

            OR circle_registered_meters
                > system_registered_meters

            OR substation_registered_meters <= 0
    """).fetchone()[0]

    assert invalid_nested_counts == 0, (
        "Invalid hierarchy population counts"
    )

    output_path = (
        OUTPUT_DIR / "feeder_metadata.parquet"
    )

    save_table(

        con,

        "feeder_metadata",

        output_path
    )

    master_audit = pd.DataFrame([{

        "master_rows": rows,

        "unique_meters": meters,

        "circles": circles,

        "divisions": divisions,

        "substations": substations,

        "invalid_keys": invalid_keys,

        "invalid_hierarchy": invalid_hierarchy,

        "invalid_mf": invalid_mf,

        "invalid_nested_counts":
            invalid_nested_counts,

        "mf_applied": False,

        "mf_exported_as_feature": False,

        "status": "PASS",
    }])

    master_audit.to_csv(

        AUDIT_DIR
        / "geographical_master_audit.csv",

        index=False
    )

    print(
        "Feeder metadata validation: PASS"
    )


# ============================================================
# HISTORICAL PROFILE LOADING
# ============================================================

def load_monthly_history(con, month):

    path = (

        HISTORY_DIR

        / f"{month}_historical_profiles.parquet"
    )

    if not path.exists():

        raise FileNotFoundError(path)

    con.execute("""
        DROP TABLE IF EXISTS historical_profiles
    """)

    con.execute("""
        DROP TABLE IF EXISTS regional_history
    """)

    con.execute(f"""
        CREATE TEMP TABLE historical_profiles AS

        SELECT *

        FROM read_parquet(
            '{sql_path(path)}'
        )
    """)

    origin = pd.Timestamp(
        f"{month}-01"
    )

    origin_sql = origin.strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    (
        rows,

        unique_keys,

        latest_history,

        wrong_origin,

        invalid_slots
    ) = con.execute(f"""
        SELECT

            COUNT(*),

            COUNT(
                DISTINCT (METER_CODE, slot)
            ),

            MAX(latest_history_end_28d),

            COUNT(*) FILTER (

                WHERE forecast_origin IS NULL

                   OR forecast_origin
                        != TIMESTAMP '{origin_sql}'
            ),

            COUNT(*) FILTER (

                WHERE slot < 0

                   OR slot > 95
            )

        FROM historical_profiles
    """).fetchone()

    assert rows == unique_keys, (
        "Historical profile duplicates"
    )

    assert latest_history <= origin, (
        "Historical cutoff violation"
    )

    assert wrong_origin == 0, (
        "Historical forecast origin mismatch"
    )

    assert invalid_slots == 0, (
        "Invalid historical slots"
    )

    missing_metadata = con.execute("""
        SELECT COUNT(*)

        FROM historical_profiles h

        ANTI JOIN feeder_metadata m

        ON h.METER_CODE = m.METER_CODE
    """).fetchone()[0]

    assert missing_metadata == 0, (
        "Historical meters missing master metadata"
    )

    con.execute("""
        CREATE TEMP TABLE regional_history AS

        SELECT

            h.*,

            m.meter_id,

            m.substation_id,

            m.division_id,

            m.circle_id,

            m.system_id,

            m.substation_registered_meters,

            m.division_registered_meters,

            m.circle_registered_meters,

            m.system_registered_meters

        FROM historical_profiles h

        JOIN feeder_metadata m

        ON h.METER_CODE = m.METER_CODE
    """)

    joined_rows = con.execute("""
        SELECT COUNT(*)

        FROM regional_history
    """).fetchone()[0]

    assert joined_rows == rows, (
        "Hierarchy join changed profile row count"
    )

    history_support = {}

    for days in WINDOWS:

        history_support[days] = con.execute(f"""
            SELECT SUM(count_{days}d)

            FROM regional_history
        """).fetchone()[0]

    print("\n--- HISTORICAL JOIN VALIDATION ---")

    print(
        f"Historical feeder-slot profiles: {rows:,}"
    )

    print(
        f"Unique profile keys           : {unique_keys:,}"
    )

    print(
        f"Missing metadata              : {missing_metadata}"
    )

    print(
        f"Joined profiles               : {joined_rows:,}"
    )

    print(
        f"Latest historical interval    : {latest_history}"
    )

    print(
        "Geographical metadata join: PASS"
    )

    return {
        "historical_profile_rows": rows,

        "missing_metadata": missing_metadata,

        "latest_history": latest_history,

        "history_support": history_support,
    }


# ============================================================
# REGIONAL FEATURE EXPRESSIONS
# ============================================================

def regional_expressions():

    expressions = []

    for days in WINDOWS:

        # Equal-weight mean:
        # every supporting feeder contributes equally.
        #
        # Weighted mean:
        # every observed historical reading
        # contributes equally.
        #
        # No observations means NULL demand statistics,
        # not a fabricated zero.

        total_demand = f"""
            SUM(

                mean_{days}d * count_{days}d

            ) FILTER (

                WHERE count_{days}d > 0
            )
        """

        expressions.extend([

            f"""
            AVG(mean_{days}d) FILTER (

                WHERE count_{days}d > 0

            ) AS geo_equal_mean_{days}d
            """,

            f"""
            ({total_demand})

                / NULLIF(

                    SUM(count_{days}d),

                    0
                )

                AS geo_weighted_mean_{days}d
            """,

            f"""
            {total_demand}

                AS geo_demand_sum_{days}d
            """,

            f"""
            COUNT(*) FILTER (

                WHERE count_{days}d > 0

            ) AS geo_supporting_feeders_{days}d
            """,

            f"""
            SUM(count_{days}d)

                AS geo_observations_{days}d
            """,

            f"""
            MAX(latest_history_end_{days}d)

                AS geo_latest_history_end_{days}d
            """,
        ])

    return expressions


# ============================================================
# GEOGRAPHICAL PROFILE GENERATION
# ============================================================

def generate_geographical_profiles(
    con,
    month,
    history_audit
):

    origin = pd.Timestamp(
        f"{month}-01"
    )

    origin_sql = origin.strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    con.execute("""
        DROP TABLE IF EXISTS geographical_profiles
    """)

    features = regional_expressions()

    queries = []

    for level, configuration in HIERARCHY.items():

        identifier = configuration["id"]

        registered_count = (

            configuration[
                "registered_count"
            ]
        )

        queries.append(f"""
            SELECT

                '{level}' AS hierarchy_level,

                {identifier} AS hierarchy_id,

                slot,

                MAX({registered_count})

                    AS registered_meters,

                {", ".join(features)}

            FROM regional_history

            GROUP BY

                {identifier},

                slot
        """)

    union_query = " UNION ALL ".join(
        queries
    )

    coverage_features = []

    for days in WINDOWS:

        coverage_features.extend([

            f"""
            CAST(

                geo_observations_{days}d

                AS DOUBLE

            ) / (

                registered_meters * {days}

            ) AS geo_registered_coverage_{days}d
            """,

            f"""
            CAST(

                geo_supporting_feeders_{days}d

                AS DOUBLE

            ) / registered_meters

                AS geo_feeder_support_pct_{days}d
            """,
        ])

    # Despite the suffix 'pct', feeder support is
    # stored as a fraction between 0 and 1, matching
    # the historical profile coverage convention.

    con.execute(f"""
        CREATE TEMP TABLE geographical_profiles AS

        WITH regional AS (

            {union_query}
        )

        SELECT

            *,

            {", ".join(coverage_features)},

            TIMESTAMP '{origin_sql}'

                AS forecast_origin

        FROM regional
    """)

    print(
        "\n--- REGIONAL PROFILE VALIDATION ---"
    )

    audits = []

    for level in HIERARCHY:

        (
            rows,

            unique_keys,

            groups,

            latest_history,

            mean_coverage
        ) = con.execute(f"""
            SELECT

                COUNT(*),

                COUNT(

                    DISTINCT (
                        hierarchy_id,
                        slot
                    )
                ),

                COUNT(DISTINCT hierarchy_id),

                MAX(geo_latest_history_end_28d),

                AVG(
                    geo_registered_coverage_28d
                )

            FROM geographical_profiles

            WHERE hierarchy_level = '{level}'
        """).fetchone()

        assert rows > 0, (
            f"No profiles for {level}"
        )

        assert rows == unique_keys, (
            f"Duplicate geography keys: {level}"
        )

        assert latest_history <= origin, (
            f"Cutoff violation: {level}"
        )

        invalid_features = 0

        for days in WINDOWS:

            total_support = con.execute(f"""
                SELECT

                    SUM(
                        geo_observations_{days}d
                    )

                FROM geographical_profiles

                WHERE hierarchy_level = '{level}'
            """).fetchone()[0]

            assert total_support == (

                history_audit[
                    "history_support"
                ][days]

            ), (
                f"Observation conservation failed "
                f"for {level}, {days} days"
            )

            invalid = con.execute(f"""
                SELECT COUNT(*)

                FROM geographical_profiles

                WHERE hierarchy_level = '{level}'

                AND (

                    geo_registered_coverage_{days}d < 0

                    OR geo_registered_coverage_{days}d > 1

                    OR geo_feeder_support_pct_{days}d < 0

                    OR geo_feeder_support_pct_{days}d > 1

                    OR geo_supporting_feeders_{days}d

                        > registered_meters

                    OR (

                        geo_observations_{days}d = 0

                        AND (

                            geo_equal_mean_{days}d
                                IS NOT NULL

                            OR geo_weighted_mean_{days}d
                                IS NOT NULL

                            OR geo_demand_sum_{days}d
                                IS NOT NULL

                            OR geo_latest_history_end_{days}d
                                IS NOT NULL
                        )
                    )

                    OR (

                        geo_observations_{days}d > 0

                        AND (

                            geo_equal_mean_{days}d
                                IS NULL

                            OR NOT isfinite(
                                geo_equal_mean_{days}d
                            )

                            OR geo_equal_mean_{days}d < 0

                            OR geo_weighted_mean_{days}d
                                IS NULL

                            OR NOT isfinite(
                                geo_weighted_mean_{days}d
                            )

                            OR geo_weighted_mean_{days}d < 0

                            OR geo_latest_history_end_{days}d
                                IS NULL

                            OR geo_latest_history_end_{days}d
                                > forecast_origin
                        )
                    )
                )
            """).fetchone()[0]

            invalid_features += invalid

        assert invalid_features == 0, (
            f"Invalid geographical features: {level}"
        )

        invalid_support_order = con.execute(f"""
            SELECT COUNT(*)

            FROM geographical_profiles

            WHERE hierarchy_level = '{level}'

            AND (

                geo_observations_7d
                    > geo_observations_14d

                OR geo_observations_14d
                    > geo_observations_28d

                OR geo_supporting_feeders_7d
                    > geo_supporting_feeders_14d

                OR geo_supporting_feeders_14d
                    > geo_supporting_feeders_28d
            )
        """).fetchone()[0]

        assert invalid_support_order == 0, (
            f"Invalid support order: {level}"
        )

        print(
            f"\n--- {level.upper()} ---"
        )

        print(
            f"Historical groups: {groups:,}"
        )

        print(
            f"Profile rows     : {rows:,}"
        )

        print(
            f"Unique keys      : {unique_keys:,}"
        )

        print(
            f"Mean registered coverage: "
            f"{mean_coverage * 100:.2f}%"
        )

        print(
            f"Invalid features : {invalid_features}"
        )

        print(
            "Historical support conservation: PASS"
        )

        print(
            "Forecast cutoff validation: PASS"
        )

        audits.append({

            "month": month,

            "forecast_origin": origin,

            "hierarchy_level": level,

            "hierarchy_groups": groups,

            "profile_rows": rows,

            "unique_profile_keys": unique_keys,

            "history_support_7d":

                history_audit[
                    "history_support"
                ][7],

            "history_support_14d":

                history_audit[
                    "history_support"
                ][14],

            "history_support_28d":

                history_audit[
                    "history_support"
                ][28],

            "mean_registered_coverage_28d":
                mean_coverage,

            "latest_history_end":
                latest_history,

            "invalid_features":
                invalid_features,

            "invalid_support_order":
                invalid_support_order,

            "status": "PASS",
        })

    output_path = (

        OUTPUT_DIR

        / f"{month}_geographical_slot_profiles.parquet"
    )

    save_table(

        con,

        "geographical_profiles",

        output_path
    )

    audit_path = (

        AUDIT_DIR

        / f"{month}_geographical_feature_audit.csv"
    )

    pd.DataFrame(
        audits
    ).to_csv(

        audit_path,

        index=False
    )

    print(
        f"\nSaved: {audit_path.name}"
    )

    print(
        "Monthly geographical validation: PASS"
    )

    con.execute("""
        DROP TABLE geographical_profiles
    """)

    con.execute("""
        DROP TABLE regional_history
    """)

    con.execute("""
        DROP TABLE historical_profiles
    """)


# ============================================================
# MONTHLY EXECUTION
# ============================================================

def run_month(con, month):

    print("\n" + "=" * 60)

    print(
        f"GENERATING GEOGRAPHICAL FEATURES: {month}"
    )

    print("=" * 60)

    history_audit = load_monthly_history(

        con,

        month
    )

    generate_geographical_profiles(

        con,

        month,

        history_audit
    )


# ============================================================
# CONSOLIDATED VALIDATION
# ============================================================

def consolidate():

    parts = []

    for month in MONTHS:

        audit_path = (

            AUDIT_DIR

            / f"{month}_geographical_feature_audit.csv"
        )

        profile_path = (

            OUTPUT_DIR

            / f"{month}_geographical_slot_profiles.parquet"
        )

        if not audit_path.exists():

            raise FileNotFoundError(
                audit_path
            )

        if not profile_path.exists():

            raise FileNotFoundError(
                profile_path
            )

        audit = pd.read_csv(

            audit_path
        )

        assert len(audit) == 4

        assert (

            audit["status"] == "PASS"

        ).all()

        parts.append(audit)

    consolidated = pd.concat(

        parts,

        ignore_index=True
    )

    assert len(consolidated) == 48

    assert (

        consolidated["invalid_features"] == 0

    ).all()

    assert (

        consolidated["invalid_support_order"] == 0

    ).all()

    assert (

        pd.to_datetime(
            consolidated["latest_history_end"]
        )

        <=

        pd.to_datetime(
            consolidated["forecast_origin"]
        )

    ).all()

    for days in WINDOWS:

        support_counts = (

            consolidated.groupby("month")[

                f"history_support_{days}d"
            ]

            .nunique()
        )

        assert (

            support_counts == 1

        ).all(), (
            "Historical support differs "
            "across hierarchy levels"
        )

    master_path = (

        OUTPUT_DIR

        / "feeder_metadata.parquet"
    )

    assert master_path.exists()

    output_path = (

        AUDIT_DIR

        / "geographical_features_consolidated_audit.csv"
    )

    consolidated.to_csv(

        output_path,

        index=False
    )

    print(
        "\n--- CONSOLIDATED GEOGRAPHICAL AUDIT ---"
    )

    print(

        consolidated[
            [
                "month",

                "hierarchy_level",

                "hierarchy_groups",

                "profile_rows",

                "mean_registered_coverage_28d",

                "status",
            ]
        ].to_string(index=False)
    )

    print(
        "\nMonths generated: 12"
    )

    print(
        "Geographical hierarchy levels: 4"
    )

    print(
        "Monthly hierarchy validations: 48"
    )

    print(
        f"Total regional profiles: "

        f"{consolidated['profile_rows'].sum():,}"
    )

    print(
        "Cutoff violations: 0"
    )

    print(
        "Static feeder metadata: PASS"
    )

    print(
        f"Consolidated audit: {output_path.name}"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--month",

        choices=MONTHS + ["all"],

        default=None
    )

    parser.add_argument(

        "--consolidate",

        action="store_true"
    )

    args = parser.parse_args()

    print(
        "--- STAGE 2 TECHNICAL TASK 1.1(C) ---"
    )

    print(
        "Feeder and geographical feature engineering"
    )

    print(
        f"Memory limit: {MEMORY_LIMIT}"
    )

    print(
        f"Threads: {THREADS}"
    )

    print(
        f"Historical windows: {WINDOWS}"
    )

    if args.consolidate and not args.month:

        consolidate()

        return

    if not args.month:

        parser.error(

            "Specify --month or --consolidate"
        )

    con = connect()

    try:

        prepare_feeder_master(con)

        if args.month == "all":

            for month in MONTHS:

                run_month(

                    con,

                    month
                )

            consolidate()

        else:

            run_month(

                con,

                args.month
            )

    finally:

        con.close()

    print(
        "\n--- GEOGRAPHICAL FEATURE GENERATION COMPLETE ---"
    )


if __name__ == "__main__":

    main()