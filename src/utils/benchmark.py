import json
import time
import threading
import tempfile

import psutil

from src.data_processing.data_loader import DataLoader, DATA_ROOT, ROOT
from src.data_processing.preprocessing import process_file


# Representative large training partition
FILE = (
    DATA_ROOT
    / "train"
    / "feeder_load_survey"
    / "2026-05.parquet"
)

REPORTS_DIR = ROOT / "outputs" / "analysis_reports"
TEMP_DIR = ROOT / "data" / "temp"

REPORTS_DIR.mkdir(exist_ok=True)
TEMP_DIR.mkdir(exist_ok=True)

process = psutil.Process()

baseline_memory = process.memory_info().rss
peak_memory = baseline_memory

stop_event = threading.Event()


def monitor_memory():

    global peak_memory

    while not stop_event.is_set():

        current_memory = process.memory_info().rss

        peak_memory = max(
            peak_memory,
            current_memory
        )

        stop_event.wait(0.1)


monitor_thread = threading.Thread(
    target=monitor_memory,
    daemon=True
)

print("\n--- PERFORMANCE BENCHMARK ---")

print(f"Benchmark file: {FILE.name}")

print(
    f"System RAM: "
    f"{psutil.virtual_memory().total / (1024 ** 3):.2f} GB"
)

monitor_thread.start()

start = time.perf_counter()

try:

    # Temporary benchmark output is automatically
    # removed after completion.

    with tempfile.TemporaryDirectory(
        dir=TEMP_DIR
    ) as folder:

        from pathlib import Path

        output = Path(folder) / "benchmark.parquet"

        with DataLoader() as loader:

            result = process_file(
                loader.conn,
                FILE,
                output,
                "train"
            )

finally:

    stop_event.set()

    monitor_thread.join()


elapsed = time.perf_counter() - start

benchmark = {
    "file": FILE.name,
    "rows_processed": result["output_rows"],
    "execution_time_seconds": round(elapsed, 2),
    "baseline_memory_mb": round(
        baseline_memory / (1024 ** 2),
        2
    ),
    "sampled_peak_memory_mb": round(
        peak_memory / (1024 ** 2),
        2
    ),
    "additional_peak_memory_mb": round(
        (peak_memory - baseline_memory) / (1024 ** 2),
        2
    ),
    "system_ram_gb": round(
        psutil.virtual_memory().total / (1024 ** 3),
        2
    ),
    "rows_per_second": round(
        result["output_rows"] / elapsed,
        2
    ),
    "output_size_mb": result["output_size_mb"],
    "configured_duckdb_memory_limit": "2GB",
    "configured_duckdb_threads": 4,
    "memory_sampling_interval_seconds": 0.1
}

print("\n--- BENCHMARK RESULTS ---")

for key, value in benchmark.items():

    print(f"{key}: {value}")


report = REPORTS_DIR / "performance_benchmark.json"

with report.open("w", encoding="utf-8") as file:

    json.dump(
        benchmark,
        file,
        indent=4
    )

print(f"\nReport saved: {report}")