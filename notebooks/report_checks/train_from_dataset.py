"""Retrain the main model from the event dataset alone and compare it with the report. No price data needed.

  pip install pandas pyarrow scikit-learn xgboost==3.1.1
  python train_from_dataset.py path/to/events_225.parquet

About 20 seconds. XGBoost 3.1.1 and 3.2.0 reproduce the report exactly; other versions differ in the third decimal.
"""
import sys

import numpy as np
import pandas as pd
import xgboost
from sklearn.metrics import roc_auc_score

data = pd.read_parquet(sys.argv[1])
inputs = list(data.columns[data.columns.get_loc("score_xgb225") + 1:])
# Row order changes the random subsamples of XGBoost, so restore the order of the published run (by stock, then day).
data = data.sort_values(["code", "date"], ignore_index=True)
train, test = data[data.split == "train"], data[data.split == "test"]
assert len(inputs) == 225 and len(train) == 21259 and len(test) == 12501
score = np.mean([xgboost.XGBClassifier(n_estimators=300, learning_rate=.03, max_depth=4, min_child_weight=50, subsample=.8, colsample_bytree=.7,
                                       reg_lambda=1, tree_method="hist", random_state=seed, n_jobs=2)
                 .fit(train[inputs], train.y).predict_proba(test[inputs])[:, 1] for seed in (0, 1, 2)], axis=0)
top = test.y.to_numpy()[np.argsort(-score, kind="stable")[:int(np.ceil(.2 * len(test)))]].mean()
print(f"XGBoost {xgboost.__version__}")
print(f"test AUROC                  {roc_auc_score(test.y, score):.4f}   report 0.5782")
print(f"  baseline, first decline   {roc_auc_score(test.y, -test.first_drop):.4f}   report 0.5266")
print(f"reversal rate, top 20%      {top:.1%}    report 62.9%")
print(f"largest score difference from the published scores: {np.abs(score - test.score_xgb225).max():.6f}")
