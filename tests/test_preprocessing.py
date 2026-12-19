import sys
import unittest
import tempfile

from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

from src.data_processing import preprocessing


class TestPreprocessing(unittest.TestCase):

    def setUp(self):

        self.temp = tempfile.TemporaryDirectory()

        self.folder = Path(self.temp.name)

        self.conn = duckdb.connect(":memory:")

        self.master_path = (
            self.folder / "feeder_master.parquet"
        )

        # Completely fictional feeder metadata

        master = pa.table({
            "METER_CODE": ["SYN001", "SYN002"],
            "circle": ["C1", "C1"],
            "division": ["D1", "D2"],
            "substation": ["S1", "S2"],
            "feeder_mask_id": ["F1", "F2"],
            "multiplying_factor": [10, 20]
        })

        pq.write_table(master, self.master_path)

        self.master_patch = patch.object(
            preprocessing,
            "MASTER_PATH",
            self.master_path
        )

        self.master_patch.start()

    def tearDown(self):

        self.master_patch.stop()

        self.conn.close()

        self.temp.cleanup()

    def create_input(
        self,
        meters,
        timestamps,
        targets=None,
        voltages=None
    ):

        data = {
            "METER_CODE": pa.array(
                meters,
                type=pa.string()
            ),

            "INTERVAL_END_TIME": pa.array(
                timestamps,
                type=pa.timestamp("us")
            )
        }

        if targets is not None:

            data["Int-kWh-I"] = pa.array(
                targets,
                type=pa.float64()
            )

        if voltages is not None:

            data["VB"] = pa.array(
                voltages,
                type=pa.float64()
            )

        path = self.folder / "input.parquet"

        pq.write_table(pa.table(data), path)

        return path

    def test_valid_training_data(self):

        timestamps = [
            datetime(2026, 1, 1, 0, 15),
            datetime(2026, 1, 1, 0, 45)
        ]

        source = self.create_input(
            ["SYN001", "SYN001"],
            timestamps,
            targets=[12.5, 0.0],
            voltages=[230.0, None]
        )

        output = self.folder / "output.parquet"

        preprocessing.process_file(
            self.conn,
            source,
            output,
            "train"
        )

        rows = pq.read_table(output).to_pylist()

        rows.sort(
            key=lambda row: row["INTERVAL_END_TIME"]
        )

        self.assertEqual(len(rows), 2)

        # Original target values remain unchanged
        self.assertEqual(rows[0]["Int-kWh-I"], 12.5)
        self.assertEqual(rows[1]["Int-kWh-I"], 0.0)

        # Null voltage is preserved
        self.assertIsNone(rows[1]["VB"])

        # Missing 00:30 observation is not fabricated
        self.assertEqual(
            rows[0]["INTERVAL_END_TIME"],
            timestamps[0]
        )

        self.assertEqual(
            rows[1]["INTERVAL_END_TIME"],
            timestamps[1]
        )

        # Metadata is correctly attached
        self.assertEqual(rows[0]["circle"], "C1")
        self.assertEqual(
            rows[0]["multiplying_factor"],
            10
        )

        # Multiplying factor has not changed the target
        self.assertEqual(rows[0]["Int-kWh-I"], 12.5)

        # Interval start is calculated correctly
        self.assertEqual(
            rows[0]["INTERVAL_START_TIME"],
            timestamps[0] - timedelta(minutes=15)
        )

    def test_valid_test_data(self):

        source = self.create_input(
            ["SYN002"],
            [datetime(2026, 10, 1, 0, 15)]
        )

        output = self.folder / "test_output.parquet"

        preprocessing.process_file(
            self.conn,
            source,
            output,
            "test"
        )

        table = pq.read_table(output)

        self.assertEqual(table.num_rows, 1)

        self.assertEqual(table.num_columns, 8)

        self.assertNotIn(
            "Int-kWh-I",
            table.column_names
        )

    def test_duplicate_keys_rejected(self):

        timestamp = datetime(2026, 1, 1, 0, 15)

        source = self.create_input(
            ["SYN001", "SYN001"],
            [timestamp, timestamp],
            targets=[12.0, 15.0]
        )

        output = self.folder / "duplicate_output.parquet"

        with self.assertRaises(ValueError):

            preprocessing.process_file(
                self.conn,
                source,
                output,
                "train"
            )

        self.assertFalse(output.exists())

    def test_invalid_meter_rejected(self):

        source = self.create_input(
            [None],
            [datetime(2026, 1, 1, 0, 15)],
            targets=[10.0]
        )

        output = self.folder / "invalid_output.parquet"

        with self.assertRaises(ValueError):

            preprocessing.process_file(
                self.conn,
                source,
                output,
                "train"
            )

        self.assertFalse(output.exists())

    def test_unmatched_feeder_rejected(self):

        source = self.create_input(
            ["UNKNOWN"],
            [datetime(2026, 1, 1, 0, 15)],
            targets=[10.0]
        )

        output = self.folder / "unmatched_output.parquet"

        with self.assertRaises(ValueError):

            preprocessing.process_file(
                self.conn,
                source,
                output,
                "train"
            )

        self.assertFalse(output.exists())

    def test_target_leakage_rejected(self):

        source = self.create_input(
            ["SYN001"],
            [datetime(2026, 10, 1, 0, 15)],
            targets=[20.0]
        )

        output = self.folder / "leakage_output.parquet"

        with self.assertRaises(ValueError):

            preprocessing.process_file(
                self.conn,
                source,
                output,
                "test"
            )

        self.assertFalse(output.exists())

    def test_duplicate_master_rejected(self):

        duplicate_master = pa.table({
            "METER_CODE": ["SYN001", "SYN001"]
        })

        pq.write_table(
            duplicate_master,
            self.master_path
        )

        with self.assertRaises(ValueError):

            preprocessing.validate_master(self.conn)


if __name__ == "__main__":

    unittest.main()