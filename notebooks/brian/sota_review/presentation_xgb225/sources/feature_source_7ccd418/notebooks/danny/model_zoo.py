"""五種模型的設定,一個地方定、台股與韓股的比較都從這裡拿(docs/MODEL_COMPARISON.md、docs/KR_CHUNG_COMPARISON.md)。

    from model_zoo import MODELS, fit_score
    for name, (make, seeds) in MODELS.items():
        score = fit_score(make, seeds, train, test, cols)     # 正類機率,種子平均

參數全部事先定好、不調;樹模型的容量跟 LightGBM 對齊(300 棵、學習率 0.03、深度約 4 / 15 葉)。
要加模型:寫一個 `def 名字(seed): return 模型物件`,在 MODELS 加一行。
要調參:只能用開發期(台股 `walk_forward` 三輪),調完把新設定另外登記,不要改這裡的名字。
"""
from __future__ import annotations

import numpy as np
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from margin_and_mars import SEEDS, lightgbm, logistic


def random_forest(seed):
    # sklearn >= 1.4 的森林自己處理空值,不補值
    return RandomForestClassifier(n_estimators=500, min_samples_leaf=20, max_features="sqrt", n_jobs=-1, random_state=seed)


def xgboost(seed):
    return XGBClassifier(n_estimators=300, learning_rate=0.03, max_depth=4, min_child_weight=50, subsample=0.8,
                         colsample_bytree=0.7, reg_lambda=1.0, tree_method="hist", random_state=seed, n_jobs=0)


def catboost(seed):
    return CatBoostClassifier(iterations=300, learning_rate=0.03, depth=4, l2_leaf_reg=3.0, rsm=0.7,
                              bootstrap_type="Bernoulli", subsample=0.8, random_seed=seed, verbose=0, allow_writing_files=False)


# 名稱 → (建模函數, 種子)。樹模型種子 0/1/2 機率平均;邏輯迴歸沒有隨機性。
MODELS = {"邏輯迴歸": (logistic, (0,)), "LightGBM": (lightgbm, SEEDS), "隨機森林": (random_forest, SEEDS),
          "XGBoost": (xgboost, SEEDS), "CatBoost": (catboost, SEEDS)}


def fit_score(make, seeds, train, test, cols, weight=None):
    """用 train 的 cols 與 y 訓練(每個種子一個),回傳 test 的正類機率平均。
    weight = 每一筆訓練資料的權重(可省略);樹模型都吃,邏輯迴歸(Pipeline)不吃。"""
    kw = {} if weight is None else {"sample_weight": weight}
    models = [make(s).fit(train[cols], train["y"].astype(int), **kw) for s in seeds]
    return np.mean([m.predict_proba(test[cols])[:, 1] for m in models], axis=0)
