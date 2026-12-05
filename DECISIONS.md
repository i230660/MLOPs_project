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

Malformed data is a data-quality problem, not evidence of drift. Quarantined rows are
excluded from PSI windows, so a burst of bad records cannot trigger a drift retrain.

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

**The first serving model has almost no edge, and that is stated plainly.** It was
trained on the full development data (`make train`, MLflow run
`c8ec633d4f7c49a1b4d3df2d9a39e013`). On its untouched 100-row holdout
(sessions 2017-09-14 to 2018-02-06) it scored:
- accuracy 0.54
- Brier 0.247, against 0.248 for always forecasting the base rate
- ROC-AUC 0.48

Daily direction is close to unpredictable from price history alone. The service
therefore treats "no better than the base rate" as normal rather than as drift
(section 4).

## 3. Feature drift: PSI

- **Setup.** There are 5 quantile bins. Their edges are frozen from the incumbent's
  750-row training reference. Counts get additive smoothing of 0.5, so an empty bin
  gives a large but finite PSI. The statistic is the **maximum PSI over the ten
  features**, measured on the latest 250 complete rows. Each bin then holds about 50
  rows, so the per-bin shares are stable.
- **Why not the usual 0.1 / 0.2 / 0.3 rules of thumb.** Those assume large samples and
  a single feature. With 5 bins, 250 rows and the maximum over ten features, PSI is
  often above 0.3 even when nothing has changed. The null median is 0.22. The
  thresholds are therefore calibrated against what PSI looks like without drift.
- **How.** `python -m src.ml.calibration dataset/all_stocks_5yr.csv --before 2017-01-01`
  simulates "nothing has changed". It draws both the reference window and a 300-day run
  of daily monitoring windows from the same 2013–2016 feature rows, using a
  moving-block bootstrap with 2,000 simulated runs and seed 0. Any PSI produced this
  way is pure sampling noise, and the thresholds are percentiles of it.
- **Block length is not a free parameter.** Rolling features are autocorrelated:
  `vol_20` still has autocorrelation 0.20 at lag 60. Blocks that are too short
  understate the noise and make the thresholds too tight. The block length is the
  Politis–White automatic length (2004; Patton–Politis–White 2009) of the most
  persistent feature. That feature is `vol_20` at 42.1 rows, so blocks are 43 rows. The
  per-feature lengths range from 1.0 (`close_pos`, `gap`) to 42.1, and the calibration
  output reports them all.

| Level | Value | Null percentile | Share of drift-free 300-day runs that ever reach it | Action |
|---|---|---|---|---|
| warning | 0.731 | p95 | 22.4% | recorded and reported only |
| retrain | **1.165** | p99 | 6.7% | `PSI_RETRAIN`: queue retraining, keep forecasting |
| severe | **1.537** | p99.9 | 1.1% | `PSI_SEVERE`: abstain with `DRIFT_UNSAFE` and retrain |

**What these rates mean.** Over a long replay with no drift at all, a false PSI retrain
happens in about 7% of runs. Its cost is small, because the promotion gate (section 6)
keeps the incumbent unless the candidate is actually better. A false abstention happens
in about 1% of runs. It is reserved for the far tail because an abstention scores Brier
loss 1 in the replay evaluation, much worse than any forecast.

**Stability.** Re-running the calibration with seeds 1 and 2 gives 0.700 / 1.149 / 1.545
and 0.720 / 1.167 / 1.564. Monte Carlo error is therefore about ±2%, well below the gap
between levels.

**Sensitivity to the block rule.** With a fixed 20-row block the thresholds would be
0.532 / 0.862 / 1.262, and with 60-row blocks 0.844 / 1.303 / 1.856. The automatic rule
lands between them. It was chosen before any replay data was seen, and it removes this
choice from the analyst.

**No consecutive-breach rule.** Requiring two breaches in a row was evaluated and
rejected. The 250-row windows of consecutive days share 249 rows, so a breach today is
almost always a breach tomorrow. In the calibration, the false-trigger rate for two
days in a row barely differs from one day:
- 22.1% vs 22.4% at warning
- 6.55% vs 6.7% at retrain
- 1.1% vs 1.1% at severe

Two breaches would only delay a real response by a day. The policy therefore has no such
field, and repeated alerts are controlled by drift episodes (section 5) instead.

The Prometheus PSI alerts use the same values: `NvdaPsiWarning` at 1.165 and
`NvdaPsiCritical` at 1.537. Slack therefore only hears about conditions the agent acts on.

## 4. Performance drift: rolling Brier

- **Measure.** The last 50 **matured** forecasts served by the current model version.
  A forecast counts only once its next-session close is visible in the bar store, so
  future data is never used. At least 50 are required, so the measure stays silent early
  in a replay. Forecasts from a previous model are not counted.
- **Scale.** Always forecasting the base rate `p` scores `p(1 − p)`. NVDA closed higher
  on 54.1% of development sessions, which gives **0.248**, and the first serving model
  scores 0.247 (section 2). An absolute "retrain at Brier ≥ 0.25" rule would sit right
  on top of a normal small-edge model and fire on noise again and again. It was
  therefore **replaced** by a test against the base rate.
- **The baseline is the one used to grade the replay.** For each matured session, the
  baseline forecast is the UP share of the latest 60 labels observable at that session,
  clipped to [0.05, 0.95]. The test compares the model with this baseline **on the same
  sessions**. Each session gives a paired difference:
  `d = (p_model − y)² − (p_baseline − y)²`.

| Rule | Condition | Action | Reason |
|---|---|---|---|
| `BRIER_SKILL` | mean(d) > 2.326 × sd(d) / √n (one-sided 1% test, n = 50) | queue retraining | The model is **significantly worse** than the causal base-rate forecast. This is exactly the loss that costs replay skill marks. A no-skill model that merely matches the baseline does not trigger it. |
| `BRIER_EXCESS` | rolling Brier ≥ the model's own validation Brier + 0.05 | queue retraining | A model that was good and degrades is caught even while it still beats the baseline. |
| `BRIER_SEVERE` | rolling Brier ≥ 0.30 | abstain with `DRIFT_UNSAFE` and retrain | Clearly worse than an uninformed 0.5 forecast (0.25). The probabilities are actively misleading. |

**Why a paired test.** Pairing removes the variance the model and baseline share. Daily
outcomes are close to independent (Politis–White block length 2.5 for `ret_1d`), so the
paired standard error is appropriate. Two tests check the rule in both directions:
- A forecast that is always 0.5 scores 0.25, the same as the baseline, and does not
  trigger.
- A forecast consistently 0.02 on the wrong side (Brier 0.2704) does trigger.
- A confident model right only half the time scores worse on average (≈ 0.29) but is
  not significant over 50 sessions, so it does not trigger.

The Prometheus `NvdaDriftDetected` alert fires on the agent's own decision
(`nvda_drift_detected == 1`). `NvdaBrierCritical` matches `BRIER_SEVERE` at 0.30.

## 5. Retraining and drift episodes

| Criterion | Value | Reason |
|---|---|---|
| New actionable alert | The first triggering drift check of an episode, and its first **severe** check, each queue retraining at once | The assignment requires every new actionable alert to start retraining. One alert, one response. |
| Drift episode | A run of consecutive triggering checks under one serving model. A clear check or a model change ends it; checks on invalid data neither extend nor end it | Without episodes, a persistent shift requests a retrain on every event. In an earlier version, severe drift retrained on every event while abstaining. |
| Retry within an episode | Only after 20 newly matured labels since the last attempt, and only if no job is queued | Retraining on almost the same data gives almost the same model. 20 labels is about one trading month. |
| Minimum labelled rows | 100. Below that the request is recorded `BLOCKED` and resumes automatically when enough labels exist | Fewer would leave nothing to train on once the 100-row holdout is set aside. |
| Training cutoff | Never after the current event's `as_of` | Prevents look-ahead; a test checks this (`test_model_trained_after_as_of_is_never_used`). |
| Execution | A background job queue in SQLite | A retrain never blocks or delays a forecast, and interrupted jobs resume after a restart. |

Each `DRIFT_CHECK` event records the episode's start event and whether this check was a
new alert. Each `RETRAIN_REQUESTED` records the episode start, the trigger evidence ID,
the data SHA-256 and the label cutoff, so the response can be traced to its alert.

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

With no incumbent (the first bootstrap model), there is nothing to compare against. The
two comparison checks are then recorded as `null`, and the integrity, contract and data
checks still apply.

Each run is logged to MLflow (experiment `nvda-direction`) with:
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
4. `DRIFT_UNSAFE` (PSI ≥ 1.537 or rolling Brier ≥ 0.30)
5. Otherwise, a prediction from the incumbent.

A retrain-level trigger (`PSI_RETRAIN`, `BRIER_SKILL`, `BRIER_EXCESS`) never changes the
current forecast. It only starts or continues a drift episode. Data problems come first
because drift and performance numbers computed on bad data are meaningless. Abstention
is reserved for unsafe conditions, never for ordinary uncertainty.

## 8. Reproduce

```sh
python -m src.ml.calibration dataset/all_stocks_5yr.csv --before 2017-01-01             # section 3 thresholds (automatic 43-row blocks)
python -m src.ml.calibration dataset/all_stocks_5yr.csv --before 2017-01-01 --block 20  # sensitivity: fixed block lengths
python -m src.ml.calibration dataset/all_stocks_5yr.csv --before 2017-01-01 --block 60
python -m pytest -q                                                                      # includes tests for each rule above
```
