# Danny 的工作區

(在這裡寫你目前在做什麼、試過哪些方向、結論是什麼)

- `feature_selection.py`:LightGBM + 特徵篩選(去重複、排列重要性,2021–2022 選、2023 確認)。結果寫在 `docs/FEATURES.md` 最後一段。
- `margin_and_mars.py`:融資融券特徵有沒有用、MARS 式分段直線模型 vs 邏輯迴歸 vs LightGBM。結果寫在 `docs/FEATURES.md` 最後一段。
- `paper_indicators.py`:SOTA 論文的指標(一目均衡表、Stochastic RSI、CMF、120 / 240 天 EMA)加進來有沒有用(只用開發期)。結果寫在 `docs/FEATURES.md` 最後一段。
- `candle_patterns.py`:K 線型態(陰陽線、前一根 K 棒、吞噬、烏雲罩頂、夜星等)加進來有沒有用(只用開發期)。結果寫在 `docs/FEATURES.md` 最後一段。
- `kr_paper_label_check.py`:韓股資料 × 論文的標籤,樣本數、三類比例跟論文 Table I 對不對得上。結果寫在 `docs/KR_DATA.md`。
- `final_test.py`:重現最終測試(2024–2026)的數字。結果寫在 `docs/FINAL_TEST.md`。🔴 測試期已經看過,不要拿來改模型。
- `sota_label_breakdown.py`:SOTA 標籤的三類平均 AUROC 拆成每一類(為什麼比主標籤高)。結果寫在 `docs/FINAL_TEST.md`。
- `label_sensitivity.py`:標籤敏感度(急漲門檻 10/15/20%、天數 10/20/30、上下線 ±7/10/13%,只用開發期)。結果寫在 `docs/LABEL_SENSITIVITY.md`。
