from pathlib import Path

import duckdb
import yaml


ROOT = Path(__file__).resolve().parents[2]

# Load configuration
with open(
    ROOT / "configs" / "config.yaml",
    encoding="utf-8"
) as file:
    CONFIG = yaml.safe_load(file)


DATA_ROOT = ROOT / CONFIG["paths"]["dataset_root"]


class DataLoader:

    def __init__(self):

        temp_dir = ROOT / CONFIG["paths"]["temp"]
        temp_dir.mkdir(parents=True, exist_ok=True)

        self.conn = duckdb.connect(
            database=":memory:",
            config={
                "memory_limit": CONFIG["duckdb"]["memory_limit"],
                "threads": str(CONFIG["duckdb"]["threads"]),
                "temp_directory": str(temp_dir)
            }
        )

    def load_split(self, split):

        if split not in ("train", "val", "test"):
            raise ValueError(
                "Split must be train, val or test."
            )

        folder = DATA_ROOT / split / "feeder_load_survey"

        files = sorted(folder.glob("*.parquet"))

        if not files:
            raise FileNotFoundError(
                f"No Parquet files found in {folder}"
            )

        return self.conn.read_parquet(
            [str(file) for file in files],
            union_by_name=True
        )

    def load_train(self):
        return self.load_split("train")

    def load_validation(self):
        return self.load_split("val")

    def load_test(self):
        return self.load_split("test")

    def load_feeder_master(self):

        path = (
            DATA_ROOT / "reference" / "feeder_master.parquet"
        )

        if not path.is_file():
            raise FileNotFoundError(path)

        return self.conn.read_parquet(str(path))

    def query(self, sql, parameters=None):

        return self.conn.execute(
            sql,
            parameters if parameters is not None else []
        )

    def close(self):
        self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()