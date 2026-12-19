from src.data_processing.data_loader import DataLoader

EXPECTED = {
    "Train": 34993825,
    "Validation": 6256488,
    "Test": 3771493,
    "Feeder Master": 1477
}

with DataLoader() as loader:

    datasets = {
        "Train": loader.load_train(),
        "Validation": loader.load_validation(),
        "Test": loader.load_test(),
        "Feeder Master": loader.load_feeder_master()
    }

    print("\n--- DATA LOADER VERIFICATION ---\n")

    failures = 0

    for name, relation in datasets.items():

        rows = relation.aggregate(
            "COUNT(*) AS total"
        ).fetchall()[0][0]

        columns = len(relation.columns)

        passed = rows == EXPECTED[name]

        if not passed:
            failures += 1

        status = "PASS" if passed else "FAIL"

        print(
            f"[{status}] {name}: "
            f"{rows:,} rows | {columns} columns"
        )

    print(f"\nFailed checks: {failures}")

    if failures:
        raise SystemExit(1)

    print("Data loader verified successfully.")