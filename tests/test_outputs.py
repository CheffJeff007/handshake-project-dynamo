import csv
import hashlib
import json
from pathlib import Path

APP = Path("/app")
OUT = APP / "output"

INPUT_HASHES = {
    "data/accounts.csv": "7b10df963191bf4537f494354fdf4e2de4a78ea86e89f7fcdb92b89a1d8f8079",
    "data/labels.csv": "972b61b20a0cc4f70eb982a57ef36cbc4621af321e9773c27705eb7505b06aba",
    "data/split_windows.csv": "b2dae3222d40eb1a2ac0df5e2b992f807de0935f47fb28b2b08db1d6167daabe",
    "data/events.jsonl": "527c66e828b44bd8340c5d8ae260d336e522aeb8aa492b37f4563ed2f14835de",
    "config/features.json": "45f10bb0aa25ab631fd12278ffc6e1926b0371d02c9180124318dc8f454e78ea",
}

HEADER = [
    "account_id",
    "as_of_timestamp",
    "split",
    "churned",
    "current_tier",
    "tier_code",
    "event_count_7d",
    "support_count_14d",
    "purchase_amount_30d",
]

EXPECTED_ROWS = {
    "train": [
        {
            "account_id": "A100",
            "as_of_timestamp": "2026-01-20T17:00:00.000Z",
            "split": "train",
            "churned": "0",
            "current_tier": "free",
            "tier_code": "1",
            "event_count_7d": "3",
            "support_count_14d": "1",
            "purchase_amount_30d": "25.00",
        },
        {
            "account_id": "A200",
            "as_of_timestamp": "2026-01-25T09:00:00.000Z",
            "split": "train",
            "churned": "1",
            "current_tier": "pro",
            "tier_code": "2",
            "event_count_7d": "2",
            "support_count_14d": "0",
            "purchase_amount_30d": "102.50",
        },
        {
            "account_id": "A300",
            "as_of_timestamp": "2026-01-31T23:00:00.000Z",
            "split": "train",
            "churned": "0",
            "current_tier": "free",
            "tier_code": "1",
            "event_count_7d": "2",
            "support_count_14d": "1",
            "purchase_amount_30d": "11.00",
        },
    ],
    "valid": [
        {
            "account_id": "A400",
            "as_of_timestamp": "2026-02-02T04:00:00.000Z",
            "split": "valid",
            "churned": "1",
            "current_tier": "basic",
            "tier_code": "0",
            "event_count_7d": "2",
            "support_count_14d": "0",
            "purchase_amount_30d": "30.00",
        },
        {
            "account_id": "A600",
            "as_of_timestamp": "2026-02-14T23:00:00.000Z",
            "split": "valid",
            "churned": "1",
            "current_tier": "pro",
            "tier_code": "2",
            "event_count_7d": "3",
            "support_count_14d": "1",
            "purchase_amount_30d": "40.00",
        },
    ],
    "test": [
        {
            "account_id": "A700",
            "as_of_timestamp": "2026-02-16T00:00:00.000Z",
            "split": "test",
            "churned": "0",
            "current_tier": "enterprise",
            "tier_code": "0",
            "event_count_7d": "2",
            "support_count_14d": "0",
            "purchase_amount_30d": "80.00",
        },
        {
            "account_id": "A800",
            "as_of_timestamp": "2026-02-20T12:00:00.000Z",
            "split": "test",
            "churned": "1",
            "current_tier": "trial",
            "tier_code": "0",
            "event_count_7d": "2",
            "support_count_14d": "0",
            "purchase_amount_30d": "15.25",
        },
    ],
}

EXPECTED_MANIFEST = {
    "schema_version": 1,
    "feature_columns": [
        "current_tier",
        "tier_code",
        "event_count_7d",
        "support_count_14d",
        "purchase_amount_30d",
    ],
    "categorical_vocab": {"current_tier": {"free": 1, "pro": 2}},
    "splits": {
        "train": {
            "rows": 3,
            "start": "2026-01-01T00:00:00.000Z",
            "end": "2026-02-01T00:00:00.000Z",
            "label_available_cutoff": "2026-02-15T00:00:00.000Z",
        },
        "valid": {
            "rows": 2,
            "start": "2026-02-01T00:00:00.000Z",
            "end": "2026-02-15T00:00:00.000Z",
            "label_available_cutoff": "2026-03-01T00:00:00.000Z",
        },
        "test": {
            "rows": 2,
            "start": "2026-02-15T00:00:00.000Z",
            "end": "2026-03-01T00:00:00.000Z",
            "label_available_cutoff": "2026-03-15T00:00:00.000Z",
        },
    },
    "leakage_checks": {
        "labels_after_cutoff_or_outside_window_excluded": [
            "A250@2026-01-28T12:00:00.000Z",
            "A500@2026-02-10T15:30:00.000Z",
            "A900@2026-03-01T00:00:00.000Z",
        ],
        "event_windows": "include_lower_exclude_as_of",
        "duplicate_event_ids_deduped_by": "earliest_ingested_at",
        "metadata_join": "valid_from_inclusive_valid_to_exclusive_as_of",
        "categorical_encoder_fit_on": "train_rows_after_label_availability_filter",
        "unknown_tier_code": 0,
    },
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(split: str):
    path = OUT / f"{split}_features.csv"
    assert path.exists(), f"missing output file {path}"
    header = path.read_text().splitlines()[0].split(",")
    assert header == HEADER, f"wrong header for {split}_features.csv"
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def test_input_files_were_not_modified():
    for rel, expected_hash in INPUT_HASHES.items():
        path = APP / rel
        assert path.exists(), f"missing input file {rel}"
        assert sha256(path) == expected_hash, f"input file was modified: {rel}"


def test_required_output_files_exist():
    for name in [
        "train_features.csv",
        "valid_features.csv",
        "test_features.csv",
        "dataset_manifest.json",
    ]:
        assert (OUT / name).exists(), f"missing /app/output/{name}"


def test_split_rows_match_expected_exactly():
    for split, expected in EXPECTED_ROWS.items():
        assert read_rows(split) == expected


def test_excluded_rows_do_not_leak_into_outputs():
    all_rows = []
    for split in ["train", "valid", "test"]:
        all_rows.extend(read_rows(split))
    keys = {f"{row['account_id']}@{row['as_of_timestamp']}" for row in all_rows}
    assert "A250@2026-01-28T12:00:00.000Z" not in keys
    assert "A500@2026-02-10T15:30:00.000Z" not in keys
    assert "A900@2026-03-01T00:00:00.000Z" not in keys


def test_manifest_matches_expected_exactly():
    path = OUT / "dataset_manifest.json"
    assert path.exists(), "missing dataset_manifest.json"
    actual = json.loads(path.read_text())
    assert actual == EXPECTED_MANIFEST
