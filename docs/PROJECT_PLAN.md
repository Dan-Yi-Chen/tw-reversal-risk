# 專題計畫與分工

> 最後更新：2026-10-23（第 3.2 版）。這份是全組共用的正本，有變動就直接改這份、走 PR。
> 各章節、投影片和報告的寫法，都以這份的「題目定義」為準。

## 基本資訊

| 項目 | 內容 |
|---|---|
| 題目 | Short-Term Reversal Risk Classification after Uptrends in Taiwan Equities（台灣股票上漲趨勢後之短期反轉風險預測） |
| 組員 | Danny、Linda、Brian |
| 組別／Team index | **待確認（Danny）**。決定檔名 `group_{A/B}_team_{XX}_proposal.pptx`／`.mp4`，也決定 Q&A 日期：A 組 10/06（二）、B 組 10/13（二） |
| Proposal 上傳期限 | **2026-10-03（六）11:59 中午**，不是晚上 |
| 助教已確認 | 資料集來源規定（用證交所、櫃買公開行情自建的資料集）；應用領域（金融／財務） |

## 題目定義（已定案）

**事件**：在第 t+1 天收盤判定；P 是除權息還原收盤價。

1. 第 t 天是 t−5 到 t 之間的最高收盤：`P(t) = max P(t−5 … t)`
2. 5 個交易日內漲 15% 以上：`P(t) / P(t−5) − 1 ≥ 15%`
3. 隔天第一次收跌：`P(t+1) < P(t)`，跌多少都算

**標籤**：看之後 20 個交易日，從 `P(t+1)` 起算。

| 情況 | 標籤 |
|---|---|
| 收盤先跌到 `0.90 × P(t+1)` 以下 | Y = 1（反轉） |
| 收盤先漲到 `1.10 × P(t+1)` 以上 | Y = 0（延續） |
| 20 天內兩條線都沒碰到 | `P(t+21) ≤ P(t+1)` 記 1，否則記 0 |

- **依據**：三重障礙法（triple-barrier labeling），López de Prado (2018), *Advances in Financial Machine Learning*, Ch. 3。
- **為什麼從 t+1 起算、不從高點 t 起算**：預測時股價已經比 t 跌了一段。從 t 畫線的話，起跑點離下面那條線比較近：第一根跌 3%，下面那條只剩約 7%、上面那條要 13% 以上，就算股價完全隨機，也有六成多會先碰到下面。標籤會大半被「第一根跌了多少」決定。從 t+1 起算，股價隨機時大約一半一半。
- **為什麼上下都是 10%**：比較直觀。嚴格來說跌 10% 要漲 11.1% 才回得來，所以股價完全隨機時先碰到 +10% 的機率約 52.5%；我們用 −10% / +11.1% 對照過，反轉比例 54.9% 對 53.6%（十年資料包；舊資料包是 53.3% 對 52.0%），只差 1.3 個百分點，結論不變。
- **參數怎麼來**：5 天、15%、20 天、10% 都只用 2019–2023 年的資料決定。2024 年以後的標籤先不看，留給最後的測試。

**目前的數字**

| 項目 | 數字 |
|---|---|
| 事件總數 | 33,999 個，來自 1,960 檔股票（2016-01 到 2026-10） |
| 2016–2023（開發期） | 21,498 個；反轉 53.6%、延續 46.4% |
| 2024–2026（測試期） | 12,501 個（2026-10-27 已經看過） |
| 20 天內的結果（2016–2023） | 先跌 10%：36.7%；先漲 10%：37.8%；兩條都沒碰到：25.5% |
| 事件重疊 | 37% 的事件和同一檔股票的前一個事件相隔 20 個交易日以內 |

> **注意：類別接近平衡（54 比 46）。** 簡報、報告和 Q&A 都不要再寫「反轉是少數類別」或「類別不平衡」。

## Proposal 分工

每個人負責的章節，就是自己在影片裡講、在現場 Q&A 回答的那一段。

| 章節 | 負責 | 影片時段 | 狀態 |
|---|---|---|---|
| A Cover／Outline、B Introduction | Linda | 0:00–2:30 | |
| C Problem Setting、D Datasets（含 Checklist 與 EDA） | Danny | 2:30–5:45 | 投影片草稿完成（10 張含講稿），等模板 |
| E Related Works | Brian | 5:45–8:30 | |
| F Basic Work Plan | Linda | 8:30–9:15 | |

- **影片**：上限 10:00，超過整組只拿 5 折；目標 9:15，留 45 秒緩衝。每個人都要講到，聲音要清楚，不能後製加速，錄完先量總長。
- **Linda 另外負責**：簡報模板與統一格式、影片剪接、檢查長度與檔名、上傳。
- **Danny 另外負責**：確認組別與 Team index；合併 GitHub PR 後發資料包；最後整份簡報把關。
- **Brian 另外負責**：每篇論文記下它怎麼定義事件（標籤）、用了哪些特徵，實作階段會用到。

## 每一章要寫什麼

| 章節 | 規定要有 | 我們的寫法 | 負責 |
|---|---|---|---|
| A Cover | 組員、Team index、題目名稱 | 題目用固定的英文全名，副標加中文 | Linda |
| B Introduction | Background、Motivation、Research Aims、Challenges、Expected Contributions | **動機**：台股散戶比例高，漲多後的短線急跌很常見；「漲了之後會不會反轉」比「會不會漲」更能直接用在風險控管。**Challenges**：訊號雜訊比低；市場狀態會變（2020 疫情、2022 空頭、2024 年後的 AI 行情）；同一檔股票的事件常常重疊，樣本不是互相獨立；未來資訊洩漏與存活者偏誤；標籤不能自帶算術優勢。**貢獻**：一份含已下市公司、按時間點對齊的台股資料集；反轉事件的明確定義；在時間切分下公平比較多種模型；可解釋性分析 | Linda |
| C Problem Setting | Input–Process–Output、一句話問題敘述、主題必須是分類、評估指標 | **問題**：股票 5 天內漲超過 15% 後第一次收跌，這根下跌是真的轉折，還是上漲只是暫停？事件與標籤照上面的定義。**指標**：AUROC 為主；PR-AUC 標出它的無技能水準；Precision、Recall、F1、macro-F1、混淆矩陣。每個模型都要贏過三條基準 | Danny |
| D Datasets | 資料描述與特性、Checklist 六項、Basic EDA | 上市、上櫃、創新板普通股，2016-01-04 到 2026-11-16，2,647 個交易日，2,128 檔（含 141 檔已下市），4,603,965 筆個股日資料；事件 33,999 個。EDA：每年檔數與下市數、20 天內的結果分佈、事件參數怎麼選、每年反轉比例 | Danny |
| E Related Works | 至少 5 篇 2023–2026 的論文；文獻清單；Performance 表（標出 SOTA 與 baseline）；Insights；Conclusion | 沒有共用的標準資料集，Performance 表是跨資料集比較，表上要註明。每篇都記下事件（標籤）怎麼定義：很多「轉折點」論文是用事後的整段走勢標高低點，比較時要特別說明 | Brian |
| F Basic Work Plan | Environment、Analysis workflow（CRISP-DM）、甘特圖 | Python 3.11 以上、VS Code、GitHub 共用 repo、pandas、scikit-learn、XGBoost／LightGBM、PyTorch、matplotlib。甘特圖排到學期末，含 progress、literature survey report、final 三個里程碑，並對應下面的實作分工 | Linda |

## 時程

| 日期 | 事項 | 負責 |
|---|---|---|
| 9/29（二） | 文獻清單與 Performance 表初稿；Work Plan；Danny 章節投影片完成（已完成） | Brian・Linda・Danny |
| 9/30（三） | 各自完成自己章節的投影片，晚上合併成一份、統一格式 | 全體 |
| 10/01（四） | 全體預演一次、計時，互相出題挑錯，修改 | 全體 |
| 10/02（五） | 錄影、剪接；檢查長度 ≤ 10:00、聲音、檔名；晚上上傳 | 全體・Linda |
| 10/03（六）11:59 | 上傳期限：`.pptx` 與 `.mp4` | Linda |
| 10/06 或 10/13 | 現場 Q&A，每組約 5 分鐘；全員必須到場，無故缺席 0 分 | 全體 |

## Q&A 準備

每人準備自己那段，另外互相備援一段。

| 可能被問 | 誰答 |
|---|---|
| 資料集怎麼建的？怎麼確認資料正確？ | Danny |
| 「上漲」和「反轉」怎麼定義？為什麼不跟高點比？ | Danny |
| 怎麼避免用到未來的資料？下市公司有沒有處理？ | Danny |
| 類別接近平衡，為什麼還要看 PR-AUC？為什麼 AUROC 是主要指標？ | Danny |
| SOTA 是哪一篇？不同資料集的數字能直接比嗎？ | Brian |
| 為什麼選這些模型？ | Brian |
| 跟既有研究比，你們的貢獻在哪裡？ | Linda |
| 時程做得完嗎？每個人負責什麼？ | Linda |

## 實作分工（proposal 之後，暫定）

- 每個設計選擇（用哪些特徵、哪些模型與參數範圍）都要有公開出處，也就是論文或教科書，寫進報告的方法章節並引用。
- 程式放在 `src/twrisk/` 的對應模組，走 PR，由表中「審查」那位看過再合併。
- 期末的分工表照這張填，每個人負責的部分要分得清楚。

| 部分 | 負責 | 做什麼 | 審查 |
|---|---|---|---|
| 標籤（事件與反轉的定義） | Danny | 定義已定案（見上面）。實作成 `src/twrisk/labels/`，附定義文件；敏感度分析（例如 10 天、±7%） | Brian：獨立重算事件數與正負比例 |
| 特徵 | Linda | 教科書技術指標（例如 RSI、MACD、布林通道、均線乖離、量比）與融資融券特徵，每個特徵附公式與出處；只能用到第 t+1 天收盤為止的資料 | Danny：時間點有沒有對齊 |
| 模型 | Brian | 文獻 baseline（Logistic Regression、Random Forest、XGBoost／LightGBM、LSTM）與我們的方法；調參、門檻校準、消融實驗 | Linda |
| 評估框架 | Danny | 按時間切分訓練、驗證、測試，中間隔 20 個交易日；AUROC、PR-AUC、F1、macro-F1；三條基準（永遠猜多數類、單一特徵規則、打亂標籤的安慰劑）；逐年結果表。所有模型都走同一套 | Brian |
| 分析與報告 | Linda | EDA、可解釋性分析（SHAP）、圖表；報告與簡報主筆 | 全體 |
| 資料層與整合 | Danny | 資料層（`twdata`）維護與資料包發布；要用大盤指數就補官方加權指數；實驗紀錄與可重現性（固定亂數種子、資料指紋）；期末整合 | — |

## 文獻起點（給 Brian）

標「待確認」的只看過搜尋結果的標題與出處，年份、作者、指標數字都要點進去確認。只有報分類指標（AUC、F1、Accuracy）的才放進 Performance 表。

**2023–2026，可以算進「至少 5 篇」**

| 論文 | 出處 | 備註 |
|---|---|---|
| Enhancing stock market trend reversal prediction using feature-enriched neural networks | Heliyon, 2024 | 已確認；韓國 KOSDAQ，績效用每筆交易獲利，不是 AUC |
| Stock price crash prediction based on multimodal data machine learning models | Finance Research Letters, 2024 | 待確認；急跌風險分類，多數用 AUC |
| Fundamental characteristics, machine learning, and stock price crash risk | Journal of Financial Markets, 2024 | 待確認 |
| Multi-sentiment fusion for stock price crash risk prediction using an interpretable ensemble learning method | Engineering Applications of Artificial Intelligence, 2024 | 待確認 |
| Out-of-sample predictability of firm-specific stock price crashes: A machine learning approach | Journal of Business Finance & Accounting, 2025 | 待確認 |
| Machine learning approach to stock price crash risk | Annals of Operations Research, 2025 | 待確認 |
| An IPSO-FW-WSVM Method for Stock Trading Signal Forecasting | Entropy, 2023 | 已確認；用 PLR 事後標出買賣點做三分類，滬深 25 檔、2012–2014；上漲股平均準確率 52.85%（對照神經網路 46.61%） |
| Forecasting of Taiwan's weighted stock price index based on machine learning | Expert Systems, 2023 | 待確認；台股加權指數 |

**較早但常被引用，可以當背景或 baseline 的依據**

| 論文 | 出處 | 備註 |
|---|---|---|
| Fischer & Krauss, Deep learning with long short-term memory networks for financial market predictions | European Journal of Operational Research, 2018 | 已確認；S&P 500 成分股隔天會不會贏過中位數，23 期滾動測試；每天最有把握的前後 10 檔，LSTM 準確率 54.3%，隨機森林、深度網路、羅吉斯迴歸都比它低 |
| Kim, Financial time series forecasting using support vector machines | Neurocomputing, 2003 | 已確認；KOSPI 隔天漲跌，SVM 57.8%；參數是看測試集挑的，數字偏樂觀 |
| Chang, Fan & Liu, Integrating a piecewise linear representation method and a neural network model for stock trading points prediction | IEEE Trans. SMC Part C, 2009 | 已確認；PLR 轉折點方法的起點，主要報交易獲利 |
| López de Prado, Advances in Financial Machine Learning（Ch. 3 Labeling） | Wiley, 2018 | 我們標籤的依據（三重障礙法） |

## 變更紀錄

- **2026-11-18**：補做「調參、門檻校準」（只用開發期，[`SETTINGS_CHECK.md`](SETTINGS_CHECK.md)）：巢狀調參 40 組、樣本權重都沒有比較好，主模型不改；分類指標改看 MCC、平衡正確率；加了模型分數十等分的實際意義（圖 11）。
- **2026-11-17（第 3.3 版）**：資料往前補到 2016-01（十年資料包 `e0d7b104ee98`），開發期改成 2016–2023（驗證年不變）；修了「剛好等於門檻」的浮點誤差和 2017-08 以前的融資限額。數字換成新資料的：事件 33,999 個，開發期 21,498 個、反轉 53.6%。
- **2026-10-23（第 3.2 版）**：資料補上減資與面額變更的還原、現金增資不再當成除權（#11），數字換成新資料的：事件 26,836 個（原 27,051），開發期 15,040 個、反轉 52.0%。
- **2026-09-30（第 3.1 版）**：標籤的兩條線改成 ±10%（都從 t+1 收盤起算），數字跟著更新；寫明 t 是 t−5 到 t 之間的最高收盤；補上「為什麼不從高點畫線」「為什麼上下都是 10%」的說明。
- **2026-09-29（第 3 版）**：題目定義定案（事件、標籤、參數與樣本數）；標籤改由 Danny 負責，Brian 專心在模型；類別接近平衡，拿掉「類別不平衡」的描述和 Q&A 題目；新增「為什麼不跟高點比」的 Q&A；補充已核對的文獻。
- **2026-09-28（第 2 版）**：助教確認資料集來源規定與應用領域；加入實作分工。
- **2026-09-27（第 1 版）**：Proposal 分工與時程。
