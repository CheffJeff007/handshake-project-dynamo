import csv
import json
import os
from collections import defaultdict
from datetime import datetime, timezone, timedelta
from decimal import Decimal
from pathlib import Path

ROOT = Path(os.environ.get("APP_ROOT", "/app"))
DATA = ROOT / "data"
OUT = ROOT / "output"


def parse_ts(value: str) -> datetime:
    value = value.strip()
    if value.endswith("Z"):
        value = value[:-1] + "+00:00"
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        raise ValueError(f"timestamp has no timezone: {value}")
    return dt.astimezone(timezone.utc)


def fmt_ts(dt: datetime) -> str:
    dt = dt.astimezone(timezone.utc)
    millis = dt.strftime("%Y-%m-%dT%H:%M:%S.%f")[:23]
    return millis + "Z"


def read_csv(path: Path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def load_events():
    by_id = {}
    for line in (DATA / "events.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        row["event_dt"] = parse_ts(row["event_timestamp"])
        row["ingested_dt"] = parse_ts(row["ingested_at"])
        row["amount_dec"] = Decimal(row["amount"])
        existing = by_id.get(row["event_id"])
        if existing is None or row["ingested_dt"] < existing["ingested_dt"]:
            by_id[row["event_id"]] = row
    events = list(by_id.values())
    events.sort(key=lambda r: (r["account_id"], r["event_dt"], r["event_id"]))
    return events


def load_splits():
    splits = []
    for row in read_csv(DATA / "split_windows.csv"):
        splits.append({
            "split": row["split"],
            "start": parse_ts(row["start"]),
            "end": parse_ts(row["end"]),
            "label_available_cutoff": parse_ts(row["label_available_cutoff"]),
            "start_raw": fmt_ts(parse_ts(row["start"])),
            "end_raw": fmt_ts(parse_ts(row["end"])),
            "label_cutoff_raw": fmt_ts(parse_ts(row["label_available_cutoff"])),
        })
    return splits


def load_accounts():
    out = defaultdict(list)
    for row in read_csv(DATA / "accounts.csv"):
        record = dict(row)
        record["valid_from_dt"] = parse_ts(row["valid_from"])
        record["valid_to_dt"] = parse_ts(row["valid_to"]) if row["valid_to"].strip() else None
        out[row["account_id"]].append(record)
    for account_id in out:
        out[account_id].sort(key=lambda r: r["valid_from_dt"])
    return out


def split_for(as_of, label_available, splits):
    for split in splits:
        if split["start"] <= as_of < split["end"] and label_available <= split["label_available_cutoff"]:
            return split["split"]
    return None


def current_tier(account_rows, as_of):
    candidates = []
    for row in account_rows:
        valid_to = row["valid_to_dt"]
        if row["valid_from_dt"] <= as_of and (valid_to is None or as_of < valid_to):
            candidates.append(row)
    if not candidates:
        raise ValueError("no account metadata valid at as_of")
    return max(candidates, key=lambda r: r["valid_from_dt"])["tier"]


def in_window(event_dt, as_of, days):
    return as_of - timedelta(days=days) <= event_dt < as_of


def build_rows():
    events = load_events()
    events_by_account = defaultdict(list)
    for event in events:
        events_by_account[event["account_id"]].append(event)
    accounts = load_accounts()
    splits = load_splits()

    rows = []
    excluded_labels = []
    for label in read_csv(DATA / "labels.csv"):
        as_of = parse_ts(label["as_of_timestamp"])
        label_avail = parse_ts(label["label_available_at"])
        split = split_for(as_of, label_avail, splits)
        norm_key = f"{label['account_id']}@{fmt_ts(as_of)}"
        if split is None:
            excluded_labels.append(norm_key)
            continue
        account_events = events_by_account.get(label["account_id"], [])
        tier = current_tier(accounts[label["account_id"]], as_of)
        event_count_7d = sum(1 for e in account_events if in_window(e["event_dt"], as_of, 7))
        support_count_14d = sum(1 for e in account_events if e["event_type"] == "support" and in_window(e["event_dt"], as_of, 14))
        purchase_amount_30d = sum((e["amount_dec"] for e in account_events if e["event_type"] == "purchase" and in_window(e["event_dt"], as_of, 30)), Decimal("0"))
        rows.append({
            "account_id": label["account_id"],
            "as_of_timestamp": fmt_ts(as_of),
            "split": split,
            "churned": str(int(label["churned"])),
            "current_tier": tier,
            "tier_code": None,
            "event_count_7d": str(event_count_7d),
            "support_count_14d": str(support_count_14d),
            "purchase_amount_30d": f"{purchase_amount_30d:.2f}",
        })

    train_tiers = sorted({row["current_tier"] for row in rows if row["split"] == "train"})
    vocab = {tier: idx + 1 for idx, tier in enumerate(train_tiers)}
    for row in rows:
        row["tier_code"] = str(vocab.get(row["current_tier"], 0))

    rows.sort(key=lambda r: (r["split"], r["account_id"], r["as_of_timestamp"]))
    split_map = {split["split"]: split for split in splits}
    return rows, vocab, excluded_labels, split_map


def write_outputs():
    OUT.mkdir(exist_ok=True)
    rows, vocab, excluded_labels, split_map = build_rows()
    fieldnames = [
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
    counts = {}
    for split in ["train", "valid", "test"]:
        split_rows = [r for r in rows if r["split"] == split]
        split_rows.sort(key=lambda r: (r["account_id"], r["as_of_timestamp"]))
        counts[split] = len(split_rows)
        with (OUT / f"{split}_features.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
            writer.writeheader()
            writer.writerows(split_rows)

    manifest = {
        "schema_version": 1,
        "feature_columns": [
            "current_tier",
            "tier_code",
            "event_count_7d",
            "support_count_14d",
            "purchase_amount_30d",
        ],
        "categorical_vocab": {"current_tier": vocab},
        "splits": {
            split: {
                "rows": counts[split],
                "start": split_map[split]["start_raw"],
                "end": split_map[split]["end_raw"],
                "label_available_cutoff": split_map[split]["label_cutoff_raw"],
            }
            for split in ["train", "valid", "test"]
        },
        "leakage_checks": {
            "labels_after_cutoff_or_outside_window_excluded": sorted(excluded_labels),
            "event_windows": "include_lower_exclude_as_of",
            "duplicate_event_ids_deduped_by": "earliest_ingested_at",
            "metadata_join": "valid_from_inclusive_valid_to_exclusive_as_of",
            "categorical_encoder_fit_on": "train_rows_after_label_availability_filter",
            "unknown_tier_code": 0,
        },
    }
    (OUT / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    write_outputs()
