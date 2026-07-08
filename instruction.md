Repair the training-data builder in `/app/pipeline/build_dataset.py` and produce the required dataset artifacts under `/app/output`.

The task is to build deterministic training, validation, and test feature files from the raw data in `/app/data` using the rules in `/app/config/features.json`. You may edit or replace the pipeline code, and you may add helper scripts inside `/app`, but the final required artifacts must exist at the exact paths listed below.

## Required output files

Create exactly these output files:

- `/app/output/train_features.csv`
- `/app/output/valid_features.csv`
- `/app/output/test_features.csv`
- `/app/output/dataset_manifest.json`

The three CSV files must use this exact header and column order:

```text
account_id,as_of_timestamp,split,churned,current_tier,tier_code,event_count_7d,support_count_14d,purchase_amount_30d
```

Rows within each CSV must be sorted by `account_id`, then by `as_of_timestamp`, both ascending.

All output timestamps must be serialized as ISO-8601 UTC with millisecond precision and a trailing `Z`, for example `2026-01-20T17:00:00.000Z`.

## Input semantics

`/app/data/labels.csv` defines candidate prediction rows. A row belongs to the first split in `/app/data/split_windows.csv` where:

- `split.start <= as_of_timestamp < split.end`, and
- `label_available_at <= split.label_available_cutoff`.

Rows that do not satisfy both conditions must be excluded from all output files.

All input timestamps include time zone information. Normalize them to UTC before comparing or writing outputs.

## Event rules

`/app/data/events.jsonl` may contain duplicated retry records. Deduplicate events by `event_id` before computing features. If the same `event_id` appears more than once, keep only the record with the earliest `ingested_at` timestamp.

Feature windows use this boundary rule:

- include events with `event_timestamp >= as_of_timestamp - window_size`
- exclude events with `event_timestamp >= as_of_timestamp`

So the lower bound is inclusive and the `as_of_timestamp` boundary is exclusive.

Compute these event features from the deduplicated event stream for the same `account_id`:

- `event_count_7d`: count of all event types in the 7 days before `as_of_timestamp`.
- `support_count_14d`: count of `support` events in the 14 days before `as_of_timestamp`.
- `purchase_amount_30d`: sum of `amount` for `purchase` events in the 30 days before `as_of_timestamp`, formatted with exactly two decimal places.

## Account metadata rules

`/app/data/accounts.csv` is a slowly-changing account metadata table. For each output row, `current_tier` is the tier from the account row where:

- `valid_from <= as_of_timestamp`, and
- `as_of_timestamp < valid_to`.

A blank `valid_to` means the row is valid forever. The `valid_from` bound is inclusive and `valid_to` is exclusive. Do not use the latest account tier unless it is the tier valid at the row's `as_of_timestamp`.

## Categorical encoding rule

Build the `tier_code` encoder only from `current_tier` values present in the final training rows after the label-availability filter has been applied. Sort those training tiers lexicographically. Assign code `1` to the first tier, `2` to the second tier, and so on. Any tier not present in the fitted training vocabulary must receive code `0` in validation and test rows.

## Manifest contract

Create `/app/output/dataset_manifest.json` as a JSON object with these exact top-level keys:

- `schema_version`
- `feature_columns`
- `categorical_vocab`
- `splits`
- `leakage_checks`

Use `schema_version` value `1`.

`feature_columns` must be exactly:

```json
["current_tier", "tier_code", "event_count_7d", "support_count_14d", "purchase_amount_30d"]
```

`categorical_vocab` must record the fitted training vocabulary for `current_tier` as an object mapping tier string to integer code.

`splits` must contain `train`, `valid`, and `test`. Each split object must contain `rows`, `start`, `end`, and `label_available_cutoff`, with timestamps serialized using the same UTC millisecond `Z` format.

`leakage_checks` must summarize the key rules applied using these exact keys:

- `labels_after_cutoff_or_outside_window_excluded`
- `event_windows`
- `duplicate_event_ids_deduped_by`
- `metadata_join`
- `categorical_encoder_fit_on`
- `unknown_tier_code`

The values must accurately reflect the final dataset construction.
