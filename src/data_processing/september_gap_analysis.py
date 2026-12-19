import csv
from datetime import date, timedelta

from src.data_processing.data_loader import DataLoader, DATA_ROOT, ROOT


REPORTS_DIR = ROOT / "outputs" / "analysis_reports"
REPORTS_DIR.mkdir(exist_ok=True)

FILE = (
    DATA_ROOT
    / "val"
    / "feeder_load_survey"
    / "2026-09.parquet"
)

results = []

with DataLoader() as loader:

    active_feeders = loader.conn.execute(
        """
        SELECT COUNT(DISTINCT METER_CODE)
        FROM read_parquet(?)
        WHERE METER_CODE IS NOT NULL
          AND TRIM(METER_CODE) != ''
        """,
        [str(FILE)]
    ).fetchall()[0][0]

    expected_daily = active_feeders * 96

    query = """
        SELECT

            CAST(
                INTERVAL_END_TIME - INTERVAL '15 minutes'
                AS DATE
            ) AS observation_date,

            COUNT(DISTINCT METER_CODE)
                AS reporting_feeders,

            COUNT(
                DISTINCT (METER_CODE, INTERVAL_END_TIME)
            ) AS observed_intervals

        FROM read_parquet(?)

        WHERE METER_CODE IS NOT NULL
          AND TRIM(METER_CODE) != ''
          AND INTERVAL_END_TIME IS NOT NULL

        GROUP BY observation_date
        ORDER BY observation_date
    """

    rows = loader.conn.execute(
        query,
        [str(FILE)]
    ).fetchall()

    daily_data = {
        day: (feeders, observed)
        for day, feeders, observed in rows
    }

    print("\n--- SEPTEMBER 2026 DAILY COVERAGE ---")
    print(f"Monthly active feeders: {active_feeders:,}")
    print(f"Expected daily intervals: {expected_daily:,}\n")

    for offset in range(30):

        day = date(2026, 9, 1) + timedelta(days=offset)

        reporting_feeders, observed = daily_data.get(
            day,
            (0, 0)
        )

        missing = expected_daily - observed

        coverage = (
            observed / expected_daily * 100
            if expected_daily else 0
        )

        if coverage == 0:
            status = "NO DATA"
        elif coverage < 50:
            status = "SEVERE GAP"
        elif coverage < 90:
            status = "LOW COVERAGE"
        else:
            status = "GOOD COVERAGE"

        results.append({
            "date": day.isoformat(),
            "expected_feeders": active_feeders,
            "reporting_feeders": reporting_feeders,
            "expected_intervals": expected_daily,
            "observed_intervals": observed,
            "missing_intervals": missing,
            "coverage_pct": round(coverage, 4),
            "status": status
        })

        print(
            f"{day} | "
            f"Feeders: {reporting_feeders:4} | "
            f"Observed: {observed:7,} | "
            f"Missing: {missing:7,} | "
            f"{coverage:6.2f}% | {status}"
        )


output = REPORTS_DIR / "september_gap_analysis.csv"

with output.open(
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)


print("\n--- GAP SUMMARY ---")

for status in [
    "NO DATA",
    "SEVERE GAP",
    "LOW COVERAGE",
    "GOOD COVERAGE"
]:

    count = sum(
        row["status"] == status
        for row in results
    )

    print(f"{status}: {count} days")

print(
    "Total missing intervals:",
    f"{sum(r['missing_intervals'] for r in results):,}"
)

print(f"Report saved: {output}")