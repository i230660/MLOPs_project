# Decisions

This document explains the decision criteria the NVDA service uses: data quality, drift,
retraining and promotion. Every value is a default in [src/policy.py](src/policy.py).
Those defaults were fixed before the replay and come only from development data
(NVDA rows of `dataset/all_stocks_5yr.csv`, 2013-02-08 to 2018-02-07; 1,259 bars,
none rejected). The replay and the training CLI build `Policy()` directly, so runtime
environment variables cannot change these criteria. Nothing here was tuned on replay
data.

## 1. Data quality

| Criterion | Value | Reason |
|---|---|---|
| Row validity | date is `YYYY-MM-DD`; OHLCV present, numeric and finite; prices > 0; volume is a non-negative integer; `low ≤ min(open, close) ≤ max(open, close) ≤ high`; the date is not duplicated | These are the rows the features can be computed from without guessing. |
| Handling of a bad row | quarantined: kept as a dated gap of NaN values, never filled or interpolated | Filling would invent prices. Leaving the date in place stops rolling windows and next-session labels from silently bridging the gap. |
| Latest bar must be the event's `as_of` | else `INVALID_DATA` | A forecast for the wrong session cannot be valid. |
| Feature window (last 21 bars) fully valid | else `INVALID_DATA` | The longest feature lookback is 20 sessions plus one for returns. One gap makes the latest feature vector undefined. |
| `min_valid_share` | 0.9 of the 250-row monitoring window | Older bad rows only remove rows from the PSI window. Below 90% valid, the window no longer represents recent data. |
| Snapshot structure | a JSON list of 1–1500 bars | Anything else is malformed. The event abstains and the snapshot hash is `null` if it cannot be hashed. |

Bad history is therefore handled row by row. One corrupted bar from months earlier costs
a few rows of monitoring data. It does not stop forecasting.

## 2. Features and model

The features are causal, scale-free transforms of past bars: `ret_1d`, `ret_5d`,
`ret_10d`, `vol_5`, `vol_20`, `hl_range`, `close_pos`, `gap`, `volume_z` and `rsi_14`.
The target is whether the next session closes higher. Raw price levels and moving
averages were removed. NVDA's price trends strongly over this period, so any
level-based feature always looks drifted against an older reference. In an earlier
version, every replay event was flagged as severe drift and the model was retrained
277 times. Returns, volatility and range ratios are close to stationary, so PSI on them
measures a real change in the market rather than the passage of time.

The model is a Random Forest (300 trees, depth 3, at least 30 samples per leaf,
`random_state=42`, `n_jobs=1`). It was chosen over a logistic-regression baseline by
chronological walk-forward validation (`src/ml/training.py`). `n_jobs=1` keeps the
predicted probabilities bit-for-bit reproducible.

## 3. Feature drift: PSI

- **Setup.** There are 5 quantile bins. Their edges are frozen from the incumbent's
  750-row training reference. Counts get additive smoothing of 0.5, so an empty bin
  gives a large but finite PSI. The statistic is the **maximum PSI over the ten
  features**, measured on the latest 250 complete rows.
- **Why not the usual 0.1 / 0.25 rules of thumb.** Those assume large samples. With
  5 bins, 250 rows and ten features, the maximum PSI is often above 0.25 when nothing
  has changed at all. The thresholds below are therefore calibrated against what PSI
  looks like without drift.
- **How.** `python -m src.ml.calibration dataset/all_stocks_5yr.csv --before 2017-01-01`
  bootstraps both the reference and a 300-day run of daily monitoring windows from the
  same 2013–2016 feature rows. It uses 20-row blocks, which keep the autocorrelation of
  rolling features, 2,000 simulated runs and seed 0. Any PSI produced this way is pure
  sampling noise. The thresholds are percentiles of that null distribution:

| Level | Value | Null percentile | Share of drift-free 300-day runs that ever reach it | Action |
|---|---|---|---|---|
| warning | 0.532 | p95 | 25.2% | recorded and reported only |
| retrain | 0.862 | p99 | 7.0% | `PSI_RETRAIN`: queue retraining, keep forecasting |
| severe | 1.262 | p99.9 | 1.25% | `PSI_SEVERE`: abstain with `DRIFT_UNSAFE` and retrain |

The null median is 0.183.

Over a long replay with no drift at all, retraining from PSI is triggered about 7% of
the time, and the agent abstains on drift about 1% of the time. The cost of a false
retrain is small, because the promotion gate (section 6) keeps the incumbent unless
the candidate is actually better. Abstaining has a coverage cost, so it is reserved
for the far tail. The Prometheus PSI alerts use the same values: warning at 0.862 and
critical at 1.262.

**Sensitivity.** With 60-row blocks the same calibration gives 0.844 / 1.303 / 1.856
(retrain-level false-trigger rate 5.0%). Longer blocks assume more persistence and
produce wider noise bands. 20 rows was chosen because it equals the longest feature
window (`vol_20`), and beyond that window the rows share no inputs. Using 60-row
blocks would make the agent less sensitive. Both settings are reported here, and the
choice was made before seeing replay data.

**Consecutive breaches.** Policy has `drift_consecutive = 2`, but the agent does not
enforce it, and this is deliberate. The 250-row windows of consecutive days share 249
rows, so a breach today is almost always a breach tomorrow. In the calibration, the
false-trigger rate for two days in a row is the same as for one day: 6.95% vs 7.0%
for retrain, and 1.25% vs 1.25% for severe. Requiring two breaches would delay the
response by a day without removing any noise, so the field is unused.

## 4. Performance drift: rolling Brier

- **Measure.** The Brier score of the last 50 **matured** forecasts served by the
  current model version. It needs at least 50 forecasts, so it stays silent early in
  the replay. Forecasts from a previous model are not counted. A forecast counts only
  once its next-session close is visible in the bar store; future data is never used.
- **Scale.** A forecast that always says "up" with the base rate has a Brier score of
  `p(1 − p)`. NVDA closed higher on 54.1% of development sessions (53.5% before 2017),
  so that score is **0.248**. Small-edge daily-direction models score close to this
  line.

| Rule | Value | Action | Reason |
|---|---|---|---|
| `BRIER_RETRAIN` | ≥ 0.25 | queue retraining | No better than a constant base-rate forecast: the model has no skill left on recent data. |
| `BRIER_EXCESS` | > validation Brier + 0.05 | queue retraining | Measured against the model's own held-out score, so a model that was good and degrades is caught even while still under 0.25. |
| `BRIER_SEVERE` | ≥ 0.30 | abstain with `DRIFT_UNSAFE` and retrain | Clearly worse than a coin flip at 0.5 (0.25). The probabilities are actively misleading. |
| warning | 0.20 | reported only | Kept for the status field; the agent takes no action on it. |

**Known limitation.** 0.25 sits right at the base-rate score. A model with almost no
edge will hover around it and can trigger `BRIER_RETRAIN` repeatedly on noise. This
was accepted rather than tuned, for three reasons:
- the retrain cooldown limits how often it can fire
- the promotion gate stops a churn of equivalent models
- `BRIER_EXCESS` is the model-specific test that matters

The Prometheus Brier alerts (warning 0.25, critical 0.30) have the same caveat.

## 5. Retraining

| Criterion | Value | Reason |
|---|---|---|
| Minimum labelled rows | 100 | Fewer would leave nothing to train on once the 100-row holdout is set aside. |
| Cooldown | 20 newly matured labels since the last attempt; severe drift bypasses it | Retraining on almost the same data gives almost the same model. 20 new labels is about one trading month. Severe drift is urgent enough to skip the wait. |
| Training cutoff | never after the current event's `as_of` | Prevents look-ahead; a test checks this (`test_model_trained_after_as_of_is_never_used`). |
| Execution | a background job queue in SQLite | A retrain never blocks or delays a forecast, and interrupted jobs resume after a restart. |

## 6. Promotion gate

A candidate is promoted only if it passes every check on the **same** final 100
matured rows the incumbent is scored on. The candidate never trains on those rows.

| Check | Value | Reason |
|---|---|---|
| Data valid | finite features, labels in {0, 1}, strictly increasing dates | Never compare models on broken data. |
| Validation rows | ≥ 100 | Below this, Brier differences are mostly noise. |
| Artifact integrity | stored SHA-256 matches the serialized model | The model that is served is the model that was tested. |
| API contract | loads, `predict_proba` returns finite probabilities in [0, 1] of the right shape | It will not fail when it is used to serve. |
| Brier improvement | ≥ 2% relative to the incumbent | It must be better, not just different; ties keep the incumbent. |
| ROC-AUC | may drop by at most 0.01 | Lower Brier must not come from collapsing toward the base rate and losing ranking. |

Each run is logged to MLflow with:
- parameters, data and model SHA-256, the policy values
- candidate and incumbent metrics
- the gate outcome, the trigger, and how many holdout rows the incumbent had already
  trained on (`incumbent_seen_rows`)

## 7. Agent rule order

The agent is deterministic: the same inputs always give the same decision. It applies
its rules in this order and stops at the first one that matches:
1. `INVALID_DATA`
2. `INSUFFICIENT_DATA`
3. `MODEL_UNAVAILABLE`
4. `DRIFT_UNSAFE` (severe PSI or Brier)
5. Otherwise, a prediction from the incumbent.

A retrain-level trigger never changes the current forecast. It only queues a job.
Data problems come first because drift and performance numbers computed on bad data
are meaningless.

## 8. Reproduce

```sh
python -m src.ml.calibration dataset/all_stocks_5yr.csv --before 2017-01-01            # thresholds in section 3
python -m src.ml.calibration dataset/all_stocks_5yr.csv --before 2017-01-01 --block 60 # sensitivity check
python -m pytest -q
```
