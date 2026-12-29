# Event dataset

One row for each of the 33,999 labelled events of the final report, with the 225 model inputs, the label and the score of the main model.
It is enough to retrain the main model and to recompute its test result without any price data.

The files are not stored in this repository. Build them with `build_event_dataset.py` ([How it is built](#how-it-is-built)); it writes them to `data/event_dataset/`.

| File | Content |
|---|---|
| `events_225.parquet` | The dataset, 33,999 rows and 238 columns (56 MB) |
| `events_225.csv.gz` | The same numbers as compressed CSV (56 MB). Read `code` as text |
| `columns.csv` | Every column: role, input group, definition and share of missing values |
| `train_from_dataset.py` | Retrains the main model from the dataset and compares the result with the report |
| `SHA256SUMS.txt` | Checksums |

## Try it

```bash
pip install pandas pyarrow scikit-learn xgboost==3.1.1
python train_from_dataset.py events_225.parquet
```

Expected output: test AUROC 0.5782, first-decline baseline 0.5266, reversal rate of the top 20% 62.9%. We ran the script with XGBoost 3.2.0, which
gives the published scores exactly, and with 3.4.1, which gives an AUROC of 0.5771 because the trees differ slightly.

## Columns

| Columns | Role |
|---|---|
| `code`, `date`, `peak_date`, `split` | Stock, prediction day, day of the high, and `train` (21,259), `purged` (239) or `test` (12,501) |
| `y` | 1 = reversal, 0 = continuation |
| `outcome`, `hit_day`, `label_end`, `end_return_20d` | How the label came about. **They look into the future: never use them as inputs** |
| `rise_5d`, `first_drop` | Gain before the high and size of the first decline; `-first_drop` is the baseline |
| `known_data_error` | Marks the 130 events touched by the data errors below |
| `score_xgb225` | Main-model score. 2019–2023: each year is scored by a model trained on earlier years. 2024–2026: the final model. Empty for 2016–2018 |
| the last 225 columns | Model inputs, computed from data up to the prediction day: 66 base inputs, their 5-day changes (`_d5`) and changes of those changes (`_a5`), and 27 market inputs (`mkt_`) |

Events are defined in [`LABELS.md`](LABELS.md). Missing input values are left empty on purpose; XGBoost handles them.
For a comparison with the report, train on `split == "train"` and use `test` for evaluation only.

## Known errors

They were found after the models had been trained. The reported results contain them, so the dataset keeps the rows and marks them. None is in the test period.

| `known_data_error` | Events | What is wrong |
|---|---:|---|
| `margin_incomplete` | 97 | Margin data of 21 stocks that were delisted by 2020 are missing or incomplete |
| `depositary_receipt` | 31 | 9106, 9157 and 9188 are depositary receipts, not common stocks |
| `capital_reduction_4415` | 1 | A capital reduction of 4415 in 2017 is missing from the adjustment, so the rally is not real |
| `label_rounding_8114` | 1 | The close of day 20 equals the starting price; the label should be 1 |

Retraining without the 32 events of the second and third row changes the test AUROC from 0.5782 to 0.5770
([`data_errors.py`](../notebooks/report_checks/data_errors.py)).

## Sources, and why the daily data are not here

The inputs were computed from public Taiwan Stock Exchange (TWSE) and Taipei Exchange (TPEx) data, collected through [FinMind](https://finmindtrade.com/)
and checked against the exchanges. The dataset holds only values we derived from them: ratios, indicators, returns and labels.

The daily prices, volumes and margin balances themselves are not published here, because the terms of the sources do not allow us to pass them on.
`twdata all` downloads them again from the public sources ([`DATA_LAYER.md`](DATA_LAYER.md)). The fingerprint of the data used in the report is `e0d7b104ee98`.

The dataset is for coursework and research. It is not investment advice, and we grant no rights to the underlying market data.

## How it is built

`python -B notebooks/report_checks/build_event_dataset.py`, with the data package in `TWDATA_HOME`. It stops unless the scores reproduce the published yearly results.
