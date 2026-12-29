# tw-reversal-risk

[![CI](https://github.com/Dan-Yi-Chen/tw-reversal-risk/actions/workflows/ci.yml/badge.svg)](https://github.com/Dan-Yi-Chen/tw-reversal-risk/actions/workflows/ci.yml)

English · [繁體中文](README.zh-TW.md)

**Short-Term Reversal Risk Classification after Uptrends in Taiwan Equities**

A three-person course project (fall 2026, team 3, group A). We built a Taiwan equity dataset from public exchange data, defined a reversal event and its label, and tested whether a gradient-boosted tree model can tell reversals from continuations. Validation is walk-forward. The model beats a no-feature baseline by a small margin, and this README reports the result as measured.

| In short | |
|---|---|
| Question | After a sharp rise, is the first down day a turning point or only a pause? |
| Data | 33,999 events from Taiwan common stocks, 2016-01-04 to 2026-11-16, delisted companies included |
| Design | Walk-forward validation on 2021–2023, test on 2024–2026 |
| Main model | XGBoost with 225 inputs, fixed settings, mean of three seeds |
| Result | Test AUROC (area under the receiver operating characteristic curve) 0.578 (95% interval 0.551–0.604) against 0.527 for a no-feature baseline |
| Dataset | [33,999 labelled events with all inputs and scores](docs/DATASET.md); retrains the main model without any price data |
| Code | Three Python packages, 22 test files, continuous integration on Python 3.11 and 3.13 |

## Problem

Let P be the closing price adjusted for dividends and other corporate actions. An **event** occurs when all three conditions hold:

1. Day t has the highest close from t−5 to t.
2. The stock rose 15% or more within 5 trading days: P(t) / P(t−5) − 1 ≥ 15%.
3. Day t+1 is the first down close: P(t+1) < P(t), by any amount.

The prediction is made after the close on t+1. Over the next 20 trading days, which barrier does the close hit first?

| Outcome | Label | Share in development |
|---|---|---:|
| Close falls to 0.90 × P(t+1) or below | 1, reversal | 36.7% |
| Close rises to 1.10 × P(t+1) or above | 0, continuation | 37.8% |
| Neither barrier is hit | 1 if the close on day t+21 ≤ P(t+1), otherwise 0 | 25.5% |

![Event and label](docs/figures/en/01_event_label.png)

Schematic, not real prices. Colours follow the Taiwan convention: red for up, green for down.

This is triple-barrier labelling (López de Prado 2018, *Advances in Financial Machine Learning*, chapter 3). The barriers start from P(t+1), not from the high P(t). By prediction time the price has already fallen from P(t), so barriers drawn from P(t) would leave the lower one closer, a random walk would hit it first more than 60% of the time, and the label would mostly encode the size of the first drop. The use case is risk control: whether to step aside after a sharp rise.

## Data

| Item | Value |
|---|---|
| Universe | Common stocks on the Taiwan Stock Exchange (TWSE), including its Taiwan Innovation Board, and over-the-counter (OTC) stocks on the Taipei Exchange (TPEx) |
| Period | 2016-01-04 to 2026-11-16, 2,647 trading days |
| Stocks | 2,128, of which 141 were delisted during the period and are kept to avoid survivorship bias |
| Stock-day rows | 4,603,965 |
| Events with complete labels | 33,999 from 1,960 stocks |
| Development, 2016–2023 | 21,498 events, 53.6% reversals |
| Test, 2024–2026 | 12,501 events, 54.0% reversals |
| External market data | 13 series: Taiwan, Korean and US stock indices, the US volatility index, gold, two oil prices, the US dollar to Taiwan dollar rate and the US 10-year Treasury yield |
| Data pack fingerprint | `e0d7b104ee98` |

Prices and margin trading data are public TWSE and TPEx data, fetched from the exchanges and through the open-source FinMind service. The daily market data are not published here, because the terms of the sources do not allow us to pass them on. The [event dataset](docs/DATASET.md) holds the values derived from them.

## Design

### Validation and test

| Round | Train | Evaluate |
|---|---|---|
| 1 | 2016–2020 | 2021 |
| 2 | 2016–2021 | 2022 |
| 3 | 2016–2022 | 2023 |
| Final test | 2016–2023 | January 2024 onward |

- **Development, 2016–2023.** Features, models and settings were compared on this period. Training events whose 20-day label window crosses into the evaluation period are purged (1.0–2.5% per round).
- **Test, 2024–2026.** Used only for evaluation, but not fully untouched. The first specification (LightGBM, 66 features) was frozen on 2026-10-27 before the test period was first run ([`docs/FINAL_TEST.md`](docs/FINAL_TEST.md)). The 159 added inputs and the change to XGBoost came later, after test results had been seen, so the test result of the main model is a historical comparison, not a fresh holdout.
- **Intervals** come from a bootstrap that resamples blocks of 20 trading days, because events on the same and on nearby days are correlated: 37% fall within 20 trading days of the previous event in the same stock.
- **Baselines.** The model must beat feature-free baselines: majority class, shuffled labels, a rule on the 5-day rise and a rule on the size of the first drop. The first-drop rule is the strongest and is "the baseline" below.

**Main model:** XGBoost with 225 inputs: 66 base features (56 technical indicators on daily and weekly bars, 10 margin trading features), their 5-day changes and the changes of those changes (132), and 27 inputs on the whole market. The settings were fixed in advance and not tuned, and probabilities are averaged over three seeds. All inputs and settings are in [`presentation_xgb225`](notebooks/brian/sota_review/presentation_xgb225/README.md).

### Data hazards

[`docs/DATA_HAZARDS.md`](docs/DATA_HAZARDS.md) documents 14 hazards in Taiwan market data that produce wrong numbers without raising errors, and how the code handles each one. Examples:

- Delisted companies are kept, so survivorship bias does not enter the sample.
- Prices are adjusted for dividends, capital reductions and par value changes.
- Volume units are part of the column names and checked automatically, which prevents a factor-of-1,000 error between sources.
- Suspended days are not forward-filled.
- Only prices from the period when a stock trades on TWSE or TPEx are used. Prices from the negotiated emerging stock market are excluded.
- On 2017-08-11 the source changed how it records margin limits for stocks with margin buying suspended. The build step unifies the two formats, otherwise those stocks would look marginable before that date.

External market series are joined on the Taiwan date from which each value is usable, so US closes, published early the next morning in Taiwan, enter with a one-day lag.

## Results

| Period | Events | Reversals | No-feature baseline, AUROC | Main model, AUROC |
|---|---:|---:|---:|---:|
| 2021 | 4,176 | 52.5% | 0.522 | 0.586 |
| 2022 | 2,319 | 58.4% | 0.496 | 0.568 |
| 2023 | 2,749 | 52.7% | 0.512 | 0.582 |
| 2024 | 3,570 | 55.7% | 0.533 | 0.544 |
| 2025 | 3,485 | 50.6% | 0.525 | 0.593 |
| 2026, to 15 October | 5,446 | 55.0% | 0.521 | 0.591 |
| **Test 2024–2026** | 12,501 | 54.0% | 0.527 | **0.578** (0.551–0.604) |

2021–2023 are validation years, each scored by a model trained on earlier years only. AUROC is the probability that the model scores a randomly chosen reversal above a randomly chosen continuation. 0.5 is chance and 1 is perfect.

- **The model learns something, but not much.** Over the test period it beats the baseline by 0.052 (95% interval 0.026 to 0.074). Of the 20% of test events with the highest scores, 62.9% reversed, against 54.0% of all events.
- **2024 is weaker.** The advantage in that year is 0.011 (−0.015 to +0.037). After the crash of August 2024 the model lowered its scores, probably because few surging stocks reversed in the rebound of 2020, but this time they reversed at the usual rate. This explains part of the gap ([`weaker_2024.py`](notebooks/report_checks/weaker_2024.py)).
- **The learner matters little.** With the same 225 inputs, LightGBM reaches 0.576, CatBoost and random forest 0.573 and logistic regression 0.567. None of the differences from XGBoost is established.
- **Margin trading data help in development.** Without them the mean AUROC of 2021–2023 falls by 0.007 (0.004 to 0.011). The gain from the 159 added inputs is not established in development (0.007, −0.010 to +0.023).
- **Accuracy and F1 are misleading here.** Predicting "reversal" for every test event gives F1 0.701, more than the 0.637 of the model. The project therefore reports AUROC, the Matthews correlation coefficient (0.113) and balanced accuracy (0.554).

The first frozen model (LightGBM, 66 features) scored 0.564 (0.546–0.585) on the same test events. The documents in `docs/` dated before the final report describe that model.

### Comparison with a state-of-the-art paper on Korean stocks

The state-of-the-art (SOTA) papers for this kind of task use Korean data, and Taiwan has no shared benchmark. We therefore ran our first frozen model (LightGBM, 66 features), with its Taiwan settings unchanged, on the data, labels and split of Kang (2025, [arXiv:2504.02249](https://arxiv.org/abs/2504.02249)): every stock-day on the two Korea Exchange boards (KOSPI and KOSDAQ), ±9% barriers over 29 trading days and three classes (barrier up, barrier down, time-out). The Korean test period, 2022-09-30 to 2024-12-31, was run once under a specification written in advance.

| Weighted AUROC, Korean test period | Label A, as written in the paper | Label B, closing prices over 20 days |
|---|---:|---:|
| Paper's long short-term memory (LSTM) network, as reported | 0.6249 | 0.6249 |
| Paper's XGBoost, as reported | 0.6247 | 0.6247 |
| A single volatility feature (average true range) | 0.6100 | 0.6690 |
| Our LightGBM model | 0.6713 | 0.7243 |

Splitting the three classes into two questions shows where the score comes from:

| AUROC of our LightGBM model | Label A | Label B |
|---|---:|---:|
| Is either barrier hit at all (a large move)? | 0.843 | 0.785 |
| Among barrier hits, down first or up first? | 0.537 | 0.558 |

**The high AUROC comes from predicting whether a large move happens, not its direction.** Predicting which way the price moves first stays at 0.54–0.59 in both Taiwan and Korea. The two tasks are not identical: the paper does not fully specify its label, and neither reading matches its class shares. Details are in [`docs/KR_SOTA_COMPARISON.md`](docs/KR_SOTA_COMPARISON.md), and a second paper (Chung & Kim 2026, crash risk) is covered in [`docs/KR_CHUNG_COMPARISON.md`](docs/KR_CHUNG_COMPARISON.md).

The transfers of both papers' methods to the Taiwan events, with XGBoost and 225 inputs, are in [`paper_comparison`](notebooks/brian/sota_review/presentation_xgb225/paper_comparison).

### Limitations

- There is one test period, and it had been seen before the main model was chosen. No unseen data are left to check later changes.
- 2026 covers January to mid-October, because later events do not yet have 20 days of outcome.
- Four data errors were found after training. They touch 130 of the 33,999 events, none in the test period, and are marked in the dataset ([`docs/DATASET.md`](docs/DATASET.md#known-errors)).
- The scores rank risk. They are not a trading strategy: transaction costs, short-sale availability and daily price limits are not modelled.

## Engineering

| Component | What it does |
|---|---|
| [`src/twdata`](src/twdata) | Data layer. Downloads public data into an append-only raw layer and rebuilds tidy Parquet tables from it. Covers corporate-action adjustment, the stock roster with listing dates and board, stocks under disposition (trading restrictions), margin trading and external market series. One schema module defines every table, [`docs/SCHEMA.md`](docs/SCHEMA.md) is generated from it, and `twdata doctor` runs the quality checks. |
| [`src/twrisk`](src/twrisk) | Modelling layer. Event detection, labels (the main label and the SOTA variants), walk-forward splits with purging, six feature families, evaluation with day-level bootstrap intervals and feature-free baselines, and input sequences for sequence models. |
| [`src/krdata`](src/krdata) | Korean market data (KOSPI and KOSDAQ, delisted stocks included) for the SOTA comparison, with its own data pack and cross-checks. |
| [`tests/`](tests) | 22 pytest files covering parsing, corporate actions, labels, features, evaluation, schema, data-pack sharing, documented imports and report figures. |
| [Continuous integration](.github/workflows/ci.yml) | GitHub Actions on Python 3.11 and 3.13. Runs the tests, fails if `docs/SCHEMA.md` is out of sync with the schema, and checks that every registered data source has a build function and a table. It never calls external data endpoints. |
| [`notebooks/report_checks`](notebooks/report_checks/README.md) | Recomputes the numbers of the final report that are not in the main result tables and compares them with the report. Builds the event dataset. |
| Data pack | The tidy market data are kept outside git and are not public. `twdata package` zips them with a content fingerprint, and `twdata import-data` checks the fingerprint before it replaces local data. Results state the data pack they were computed on. |
| [`run.ps1`](run.ps1), [`run.sh`](run.sh) | One command creates a virtual environment, installs the package, runs the tests, imports the data pack and checks data quality. |
| Report figures | [`make_report_figures.py`](notebooks/danny/make_report_figures.py) draws every figure from numbers that cite their source document, and a test fails if a number no longer appears in that document. |

### Quick start

**From the event dataset**, without any price data (about 20 seconds). Build the files listed in [`docs/DATASET.md`](docs/DATASET.md) once, then:

```bash
pip install pandas pyarrow scikit-learn xgboost==3.1.1
python train_from_dataset.py events_225.parquet      # test AUROC 0.5782
```

**From the daily data.** Team members have the data pack. On Windows:

```powershell
powershell -ExecutionPolicy Bypass -File .\run.ps1 -Import C:\path\to\twdata_tidy_2016-01-04_2026-11-16_e0d7b104ee98.zip
```

On macOS or Linux:

```bash
IMPORT=~/Downloads/twdata_tidy_2016-01-04_2026-11-16_e0d7b104ee98.zip bash run.sh
```

The fingerprint printed at the end should be `e0d7b104ee98`. Without the pack, `twdata all` rebuilds the data from the public sources, which takes several hours because requests are deliberately spaced out.

```python
from twdata import load_prices
from twrisk.labels import find_events, make_labels, MAIN
from twrisk.splits import walk_forward

px = load_prices(adjust=True)        # adjusted prices, delisted stocks included
ev = find_events(px)                 # first down close after a 15% rise in 5 days
lab = make_labels(px, MAIN, at=ev)   # y = 1 reversal, 0 continuation, 2024 onward masked

for name, train, valid in walk_forward(lab):   # validate on 2021, 2022, 2023
    ...
```

The main model and its result tables are reproduced as described in [`presentation_xgb225`](notebooks/brian/sota_review/presentation_xgb225/README.md). The first frozen model runs with `pip install -e ".[models]"` and `python notebooks/danny/final_test.py`.

## Team and roles

| Member | Contributions | In this repository |
|---|---|---|
| Dan-Yi Chen (Danny), [Dan-Yi-Chen](https://github.com/Dan-Yi-Chen) | Data collection and integration, event labelling, evaluation framework, reproducibility, model training, feature optimization, analysis of the weaker 2024 results | `src/`, `tests/`, `docs/`, `notebooks/danny/`, `notebooks/report_checks/` |
| Brian, [brian098091](https://github.com/brian098091) | Model development, baseline and model comparisons, literature review and method transfers, exploratory experiments | `notebooks/brian/`, with the final model and its result tables |
| Linda, [linda930701](https://github.com/linda930701) | Feature engineering, exploratory data analysis, SHAP (SHapley Additive exPlanations) and error analysis, manuscript preparation | `notebooks/linda/` |

Each member's exploratory work stays in their own folder under [`notebooks/`](notebooks/README.md).

## Documentation

The documents under `docs/` are in Traditional Chinese, except `DATASET.md`. Every figure is also available in English in [`docs/figures/en/`](docs/figures/en/).

| Topic | Document |
|---|---|
| Final model: settings, inputs, result tables | [`presentation_xgb225`](notebooks/brian/sota_review/presentation_xgb225/README.md) |
| Event dataset: how to build it, columns, known errors | [`DATASET.md`](docs/DATASET.md) |
| Report numbers recomputed | [`report_checks`](notebooks/report_checks/README.md) |
| Results of the first frozen model, with figures | [`REPORT_KIT.md`](docs/REPORT_KIT.md) |
| Events, labels and data splits | [`LABELS.md`](docs/LABELS.md) |
| Label sensitivity across 27 label variants | [`LABEL_SENSITIVITY.md`](docs/LABEL_SENSITIVITY.md) |
| Feature formulas and what each family adds | [`FEATURES.md`](docs/FEATURES.md), [`DYNAMICS_CHECK.md`](docs/DYNAMICS_CHECK.md) |
| Evaluation and feature-free baselines | [`EVALUATION.md`](docs/EVALUATION.md) |
| Five-model comparison | [`MODEL_COMPARISON.md`](docs/MODEL_COMPARISON.md) |
| First final test (LightGBM, 66 features) and its frozen specification | [`FINAL_TEST.md`](docs/FINAL_TEST.md) |
| Settings re-check (tuning, sample weights, thresholds, risk deciles) | [`SETTINGS_CHECK.md`](docs/SETTINGS_CHECK.md) |
| External market data and market-state analysis | [`MARKET_DATA.md`](docs/MARKET_DATA.md), [`MARKET_CHECK.md`](docs/MARKET_CHECK.md) |
| SOTA comparisons on Korean data | [`KR_SOTA_COMPARISON.md`](docs/KR_SOTA_COMPARISON.md), [`KR_CHUNG_COMPARISON.md`](docs/KR_CHUNG_COMPARISON.md), [`KR_DATA.md`](docs/KR_DATA.md) |
| Data layer, data hazards and table schema | [`DATA_LAYER.md`](docs/DATA_LAYER.md), [`DATA_HAZARDS.md`](docs/DATA_HAZARDS.md), [`SCHEMA.md`](docs/SCHEMA.md) |
| Setup and contribution rules | [`GETTING_STARTED.md`](docs/GETTING_STARTED.md), [`CONTRIBUTING.md`](CONTRIBUTING.md) |
