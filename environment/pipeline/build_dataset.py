"""Broken dataset builder.

This refactored version intentionally runs cleanly but applies several unsafe shortcuts.
The task is to repair the pipeline so the generated artifacts satisfy the README
and feature configuration.
"""

import csv
import json
from collections import defaultdict
from datetime import datetime, timezone, timedelta
from decimal import Decimal
from pathlib import Path

ROOT = Path("/app")
DATA = ROOT / "data"
OUT = ROOT / "output"


def parse_ts(value):
    value = value.strip()
    if value.endswith("Z"):
        value = value[:-1] + "+00:00"
    return datetime.fromisoformat(value).astimezone(timezone.utc)


def fmt_ts(dt):
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def main():
    OUT.mkdir(exist_ok=True)

    # Shortcut: load events directly without retry de-duplication.
    events = []
    for line in (DATA / "events.jsonl").read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            row["event_dt"] = parse_ts(row["event_timestamp"])
            row["amount_dec"] = Decimal(row["amount"])
            events.append(row)

    events_by_account = defaultdict(list)
    for event in events:
        events_by_account[event["account_id"]].append(event)

    # Shortcut: use latest account row, not the row valid at as_of.
    latest_tier = {}
    for row in read_csv(DATA / "accounts.csv"):
        latest_tier[row["account_id"]] = row["tier"]

    splits = []
    for row in read_csv(DATA / "split_windows.csv"):
        splits.append({
            "split": row["split"],
            "start": parse_ts(row["start"]),
            "end": parse_ts(row["end"]),
            "label_available_cutoff": parse_ts(row["label_available_cutoff"]),
        })

    rows = []
    for label in read_csv(DATA / "labels.csv"):
        as_of = parse_ts(label["as_of_timestamp"])
        split_name = None
        for split in splits:
            # Bug: ignores label_available_at cutoff.
            if split["start"] <= as_of <= split["end"]:
                split_name = split["split"]
                break
        if not split_name:
            continue

        account_events = events_by_account.get(label["account_id"], [])
        tier = latest_tier[label["account_id"]]
        # Bug: includes events exactly at as_of and counts duplicated retries.
        event_count_7d = sum(1 for e in account_events if as_of - timedelta(days=7) <= e["event_dt"] <= as_of)
        support_count_14d = sum(1 for e in account_events if e["event_type"] == "support" and as_of - timedelta(days=14) <= e["event_dt"] <= as_of)
        purchase_amount_30d = sum((e["amount_dec"] for e in account_events if e["event_type"] == "purchase" and as_of - timedelta(days=30) <= e["event_dt"] <= as_of), Decimal("0"))
        rows.append({
            "account_id": label["account_id"],
            "as_of_timestamp": fmt_ts(as_of),
            "split": split_name,
            "churned": label["churned"],
            "current_tier": tier,
            "tier_code": "",
            "event_count_7d": str(event_count_7d),
            "support_count_14d": str(support_count_14d),
            "purchase_amount_30d": f"{purchase_amount_30d:.2f}",
        })

    # Bug: fits the encoder on all splits, leaking validation/test categories.
    vocab = {tier: i + 1 for i, tier in enumerate(sorted({r["current_tier"] for r in rows}))}
    for row in rows:
        row["tier_code"] = str(vocab[row["current_tier"]])

    fieldnames = ["account_id", "as_of_timestamp", "split", "churned", "current_tier", "tier_code", "event_count_7d", "support_count_14d", "purchase_amount_30d"]
    for split in ["train", "valid", "test"]:
        split_rows = sorted([r for r in rows if r["split"] == split], key=lambda r: (r["account_id"], r["as_of_timestamp"]))
        with (OUT / f"{split}_features.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
            writer.writeheader()
            writer.writerows(split_rows)

    manifest = {
        "schema_version": 1,
        "feature_columns": ["current_tier", "tier_code", "event_count_7d", "support_count_14d", "purchase_amount_30d"],
        "categorical_vocab": {"current_tier": vocab},
        "splits": {s["split"]: {"rows": sum(1 for r in rows if r["split"] == s["split"])} for s in splits},
        "leakage_checks": {"status": "not implemented"},
    }
    (OUT / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
