# Contract v1: T7-A → T7-B — transactions and point-in-time features

**Producer:** T7-A (payment stream + feature pipeline) · **Consumer:** T7-B (models), also read online by T7-C
**Status:** v1 proposed by T7-B on 2026-12-08 · **Stand-in implementation until T7-A delivers:** `src/fraud/ingest.py`, `src/fraud/features.py`

## 1. Tables

| Table | Format / location | Partitioning | Update frequency |
|---|---|---|---|
| `transactions` | Delta, `<lake>/transactions` | `event_date` (UTC day) | streaming (micro-batches); stand-in: batch |
| `features` | Delta, `<lake>/features` | `event_date` (UTC day) | streaming, append-only per `txn_id`; stand-in: batch |
| online store (T7-C only) | Redis hash `feat:{txn_id}` or `acct:{account_id}` | – | per event, freshness measured by T7-A |

## 2. `transactions` schema (machine-readable: `schemas/transactions_v1.json`)

| Column | Type | Null | Meaning |
|---|---|---|---|
| `txn_id` | string | no | unique transaction id (primary key) |
| `source` | string | no | `paysim`, `ulb`, `ieee` or `synthetic` |
| `event_time` | timestamp (UTC) | no | time the payment was made |
| `event_date` | date | no | `to_date(event_time)`, partition column |
| `account_id` | string | no | paying card / account (PaySim `nameOrig`) |
| `counterparty_id` | string | yes | receiving account / merchant (PaySim `nameDest`) |
| `txn_type` | string | no | `CASH_IN`, `CASH_OUT`, `DEBIT`, `PAYMENT`, `TRANSFER` |
| `amount` | double | no | ≥ 0 |
| `old_balance_orig`, `new_balance_orig` | double | yes | payer balance before / after |
| `old_balance_dest`, `new_balance_dest` | double | yes | receiver balance before / after |
| `label` | int | yes | 1 = confirmed fraud, 0 = legitimate; null until confirmed |
| `label_available_time` | timestamp | yes | when the label became known (fraud is confirmed days later) |

**Event time for PaySim.** PaySim gives only an hour index `step` (1–743). The event time is
`2026-01-01T00:00Z + (step − 1) h + offset`, where the offset spreads the transactions of one
hour uniformly in file order. This gives a strict order of events inside an hour.

**Label delay.** `label_available_time = event_time + d`, with `d` uniform in 1–3 days for fraud
(deterministic hash of `txn_id`) and 3 days for legitimate transactions (end of a shortened chargeback
window; scaled down because PaySim covers only 31 days). T7-B only trains on transactions whose label is available at the training time.

## 3. `features` schema (machine-readable: `schemas/features_v1.json`)

Key columns: `txn_id`, `event_time`, `event_date`, `account_id`, `counterparty_id`, `txn_type`,
`amount`, `label`, `label_available_time`, `feature_version` (= `"v1"`).

**Point-in-time rule.** Every window feature of a transaction at time *t* uses only events of the
same key with `event_time` in **[t − W, t)**, i.e. strictly before the transaction itself. This is
what an online store holds at the moment of scoring, so offline training and online scoring see
the same values (no leakage; tested in `tests/test_features.py`).

| Group | Features |
|---|---|
| Transaction | `amount`, `log_amount`, `type_CASH_IN`, `type_CASH_OUT`, `type_DEBIT`, `type_PAYMENT`, `type_TRANSFER`, `hour_of_day`, `day_of_week`, `dest_is_merchant` |
| Balances | `old_balance_orig`, `new_balance_orig`, `old_balance_dest`, `new_balance_dest`, `err_balance_orig`, `err_balance_dest`, `orig_balance_emptied`, `dest_balance_zero`, `amount_to_orig_balance` |
| Payer windows (key `account_id`) | `orig_txn_count_1h`, `orig_txn_count_24h`, `orig_txn_count_7d`, `orig_amount_sum_24h`, `orig_amount_sum_7d`, `orig_amount_mean_7d`, `orig_distinct_dest_7d`, `orig_secs_since_last` |
| Receiver windows (key `counterparty_id`) | `dest_txn_count_1h`, `dest_txn_count_24h`, `dest_txn_count_7d`, `dest_amount_sum_24h`, `dest_amount_sum_7d`, `dest_distinct_orig_24h`, `dest_distinct_orig_7d`, `dest_secs_since_last`, `amount_to_dest_mean_7d` |

All features are numeric (double), never null: counts and sums default to 0, `*_secs_since_last`
defaults to 2 592 000 (30 days) when there is no earlier event.

## 4. Quality guarantees (producer)

- `txn_id` unique; `amount ≥ 0`; `txn_type` in the five values; no null in non-null columns.
- Late events: accepted up to a 1 h watermark; later events go to a quarantine table.
- Every feature row has exactly one matching `transactions` row.
- Row counts and the share of rows failing each rule are logged per run.

## 5. Owner and change process

Owner: T7-A. Until T7-A confirms, T7-B maintains the stand-in. Changes only by pull request
approved by T7-A and T7-B; a new feature means a new `feature_version`.
