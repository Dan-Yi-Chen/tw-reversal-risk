"""期末報告用的圖：16:9、字大、字少，中文、英文各一份。

    pip install matplotlib                                       # 只要 matplotlib，不用資料包
    python notebooks/danny/make_report_figures.py                # 約 20 秒
    python notebooks/danny/make_report_figures.py --from-data    # 另外印出由資料算的數字(要有資料包，約 1 分鐘)

輸出：docs/figures/zh/、docs/figures/en/（檔名一樣）、docs/figures/overview.png（全部中文圖的縮圖）。

- 圖上只放數字和圖，說明寫在 docs/REPORT_KIT.md。
- 分組的比例、AUROC 這類數字，圖上要寫每一組的事件數(用 n_row)，看的人才知道哪一組的樣本少。
- 數字全部在下面的 NUMBERS，每一組都註明出處：哪份文件，或哪支程式的輸出。
  tests/test_report_figures.py 會檢查每個數字都出現在 docs/REPORT_KIT.md；註明了文件的，也要出現在那份文件裡。
- 資料包換了、文件的數字更新了：改 NUMBERS，重跑這支，再更新 REPORT_KIT。
- 顏色照台股習慣：紅色是漲、綠色是跌。主模型用藍綠色，基準線和其他模型用灰色。
- 2024–2026 是測試期，只用來評估（模型只用 2016–2023 訓練，docs/FINAL_TEST.md）；圖上標「測試期」。
"""
from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "docs" / "figures"
plt = None          # main() 才載入 matplotlib：測試只讀 NUMBERS，不需要裝 matplotlib

# ============================================================================ 數字(全部從文件或程式輸出抄來)
# doc：數字出現在哪份文件(可以列好幾份)；run：文件沒有寫、由哪支程式印出來(資料包 e0d7b104ee98 / 韓股 993a8af415bf)。
NUMBERS = {
    # ---- 資料：每年的事件數與反轉比例(依預測日 t+1 的年份)
    "events_by_year": {
        "run": "python notebooks/danny/make_report_figures.py --from-data",
        "years": [2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026],
        "n": [1791, 2229, 2382, 1698, 4154, 4176, 2319, 2749, 3570, 3485, 5446],
        "reversal_pct": [56.7, 55.7, 59.7, 54.8, 46.1, 52.5, 58.4, 52.7, 55.7, 50.6, 55.0],
    },
    # ---- 開發期三年(驗證 2021、2022、2023)的 AUROC
    "dev_auroc": {
        "doc": "docs/MODEL_COMPARISON.md",            # 「開發期三輪」LightGBM 那一列
        "model": [0.580, 0.570, 0.572],
    },
    "dev_baseline": {
        "doc": "docs/EVALUATION.md",                  # 「主標籤」表的跌幅規則那一列
        "baseline": [0.522, 0.496, 0.512],
    },
    "dev_ci": {                                       # 整天重抽 1000 次的 95% 區間
        "run": "model_comparison.py(主模型)、make_report_figures.py --from-data(跌幅規則)",
        "model_lo": [0.557, 0.545, 0.551], "model_hi": [0.603, 0.596, 0.593],
        "baseline_lo": [0.496, 0.466, 0.488], "baseline_hi": [0.545, 0.522, 0.532],
    },
    # ---- 測試期 2024、2025、2026、合計
    "test_auroc": {
        "doc": "docs/FINAL_TEST.md",                  # 「每一年的 AUROC」表
        "model": [0.537, 0.583, 0.571, 0.564],
        "baseline": [0.533, 0.525, 0.521, 0.527],
    },
    "test_ci": {                                      # 合計那一格 FINAL_TEST 也有；各年的只在程式輸出
        "run": "python notebooks/danny/final_test.py",
        "model_lo": [0.518, 0.547, 0.541, 0.546], "model_hi": [0.557, 0.615, 0.600, 0.585],
        "baseline_lo": [0.511, 0.501, 0.500, 0.513], "baseline_hi": [0.555, 0.548, 0.541, 0.540],
    },
    "test_reversal": {
        "doc": "docs/FINAL_TEST.md",                  # 「反轉比例」那一列
        "all_pct": [55.7, 50.6, 55.0, 54.0],
    },
    "test_top20": {                                   # 合計的 63.3% 在 FINAL_TEST；各年的只在程式輸出
        "run": "python notebooks/danny/final_test.py",
        "top20_pct": [62.6, 59.5, 66.6, 63.3],
    },
    # ---- 五種模型
    "models": {
        "doc": ["docs/MODEL_COMPARISON.md", "docs/EVALUATION.md"],   # 開發期的跌幅規則 0.510 在 EVALUATION
        "names": ["LightGBM", "隨機森林", "XGBoost", "CatBoost", "邏輯迴歸"],
        "names_en": ["LightGBM", "Random forest", "XGBoost", "CatBoost", "Logistic regression"],
        "dev_mean": [0.574, 0.574, 0.570, 0.570, 0.552],
        "test": [0.564, 0.563, 0.564, 0.562, 0.552],
        "test_lo": [0.546, 0.543, 0.544, 0.541, 0.531],
        "test_hi": [0.585, 0.584, 0.583, 0.582, 0.572],
        "baseline_dev": 0.510, "baseline_test": 0.527, "baseline_test_lo": 0.513, "baseline_test_hi": 0.540,
    },
    # ---- 特徵：加進去之後 AUROC 多多少(同一批事件、整天重抽的 95% 區間)
    "gain_margin_dev": {                              # 56 個 → 56 + 融資融券 10 個；點估計也在 FEATURES.md
        "run": "python notebooks/danny/margin_and_mars.py(第 3 段，LightGBM，重抽 500 次)",
        "d": [0.011, 0.012, 0.014], "lo": [0.002, 0.002, 0.006], "hi": [0.019, 0.022, 0.023],
    },
    "gain_margin_test": {
        "doc": "docs/FINAL_TEST.md",                  # 「加融資融券」那一列的 2024–2026 合計
        "d": [0.009], "lo": [0.003], "hi": [0.014],
    },
    "gain_paper": {
        "doc": "docs/FEATURES.md",                    # 「SOTA 論文的指標有沒有用」
        "d": [-0.002, 0.002, 0.001], "lo": [-0.007, -0.005, -0.006], "hi": [0.003, 0.007, 0.007],
    },
    "gain_candle": {
        "doc": "docs/FEATURES.md",                    # 「K 線型態有沒有用」
        "d": [-0.003, 0.002, 0.005], "lo": [-0.008, -0.004, -0.001], "hi": [0.002, 0.008, 0.010],
    },
    "gain_placebo": {
        "doc": "docs/FEATURES.md",                    # 同一張表的對照組(15 欄在事件之間打亂)
        "d": [-0.001, -0.002, 0.004], "lo": [-0.005, -0.007, -0.003], "hi": [0.004, 0.004, 0.009],
    },
    # ---- 標籤敏感度：開發期三年平均 AUROC。列 = 天數 10/20/30 × 上下線 ±7/±10/±13%，欄 = 急漲 ≥ 10/15/20%
    "label_sensitivity": {
        "doc": "docs/LABEL_SENSITIVITY.md",
        "auroc": [[0.562, 0.561, 0.558], [0.567, 0.566, 0.560], [0.567, 0.563, 0.557],
                  [0.563, 0.567, 0.551], [0.564, 0.574, 0.556], [0.565, 0.568, 0.546],
                  [0.563, 0.562, 0.555], [0.565, 0.566, 0.554], [0.559, 0.561, 0.542]],
        "events_20d": [46224, 21498, 11387],
    },
    # ---- 韓股：Kang (2025) 的任務(每檔每天都標、三類)，測試期 2022-09-30～2024-12-31
    "kr_kang": {
        "doc": "docs/KR_SOTA_COMPARISON.md",          # A、B 兩張表的加權 AUC
        "paper_lstm": 0.6249, "paper_xgb": 0.6247,
        "atr": [0.6100, 0.6690], "ours": [0.6713, 0.7243],      # [標籤 A 照論文寫的, 標籤 B 收盤價 20 天]
    },
    "kr_two_questions": {
        "doc": "docs/KR_SOTA_COMPARISON.md",          # 「分數從哪裡來」
        "move_atr": [0.728, 0.718], "move_ours": [0.843, 0.785],
        "dir_atr": [0.504, 0.516], "dir_ours": [0.537, 0.558],
        "dir_ours_lo": [0.529, 0.551], "dir_ours_hi": [0.543, 0.566],
    },
    # ---- 韓股：Chung & Kim (2026) 的崩跌任務(每季末、60 天內跌超過 40%)
    "kr_chung": {
        "doc": "docs/KR_CHUNG_COMPARISON.md",
        "test_rvol": 0.791, "test_ours": 0.769, "test_all": 0.818,
        "paper_no_vkospi": [0.775, 0.788], "paper_catboost": 0.841,
        "val_rvol": 0.806, "val_raw": 0.782, "val_drop_covid": 0.829, "val_mkt_label": 0.832,
    },
    # ---- 開發期 2021–2023：模型分數十等分(切點只用前兩年的分數)之後 20 天的結果，1 = 最安全
    "risk_deciles": {
        "doc": "docs/SETTINGS_CHECK.md",              # 「4. 分數的實際意義(十等分)」
        "fell_pct": [29.2, 34.0, 38.3, 38.4, 39.2, 40.5, 39.6, 42.0, 46.0, 46.1],    # 先跌 10%
        "rose_pct": [53.4, 45.4, 41.5, 39.8, 36.2, 36.9, 34.4, 33.2, 27.2, 25.5],    # 先漲 10%
        "hold_pct": [4.8, 2.6, 0.7, -0.5, 0.3, 0.2, 0.8, -0.3, -2.2, -2.7],         # t+2 開盤買、抱 20 天平均(未扣成本)
        "all_pct": [38.9, 38.2, 0.5],                                                # 全部事件:先跌、先漲、抱 20 天
        "n": [695, 979, 1152, 1315, 1166, 1072, 937, 883, 613, 432],                 # 各組事件數(切點用過去的分數,所以不一樣多)
        "all_n": [9244],
    },
    # ---- 外部資料:9 個外部特徵加進主模型(開發期,try_features.py 整天重抽 500 次)
    "gain_market": {
        "doc": "docs/MARKET_CHECK.md",                # 「1. 加進模型」
        "d": [-0.000, -0.017, 0.006], "lo": [-0.020, -0.047, -0.018], "hi": [0.019, 0.010, 0.027],
    },
    # ---- 外部資料:大盤波動高 − 低三等分的反轉比例差(百分點;每 20 個交易日一塊重抽 1000 次)
    # 列:探索 2019–2023、確認 2016–2018、開發期股價本身、開發期扣掉大盤(加權/櫃買)、開發期扣掉等權報酬指數(附報)
    "market_vol_gap": {
        "doc": "docs/MARKET_CHECK.md",                # 「2. 大盤波動三等分」「3. 扣掉大盤」
        "d_pp": [-15.1, -3.2, -13.6, -7.2, -3.4],
        "lo_pp": [-24.9, -11.1, -21.1, -11.6, -6.4],
        "hi_pp": [-5.2, 5.0, -5.7, -2.9, -0.2],
        "n": [15096, 6334, 21430],                    # 三段期間的事件數(後三列是同一批事件)
    },
}

# 2026 年只有部分月份:標籤要湊滿 20 個交易日,資料包到 2026-11-16,最後一個事件是 2026-10-15
PARTIAL_2026 = ("2026\n1–10 月", "2026\nJan–Oct")

# ============================================================================ 樣式
INK, MUTED, GRID, AXIS, SOFT = "#0F1B2D", "#546375", "#E3E8EE", "#B8C2CC", "#EEF2F6"
ACCENT = "#00806F"      # 主模型(藍綠)
GRAY = "#8A97A6"        # 基準線、其他模型
NAVY = "#3B5878"        # 只有一組數字、不是模型的長條(事件數)
UP, DOWN = "#C4382B", "#1D7F46"     # 台股：紅漲綠跌
FIGSIZE = (2000 / 150, 1125 / 150)  # 16:9，150 dpi = 2000 × 1125 像素

ZH_FONTS = ["Microsoft JhengHei", "PingFang TC", "PingFang HK", "PingFang SC", "Heiti TC",
            "Noto Sans CJK TC", "Noto Sans TC", "Source Han Sans TC", "Arial Unicode MS"]
EN_FONTS = ["Segoe UI", "Helvetica Neue", "Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"]
MAC_FONT_FILES = ["/System/Library/Fonts/PingFang.ttc", "/System/Library/Fonts/STHeiti Medium.ttc",
                  "/System/Library/Fonts/STHeiti Light.ttc"]


def available_fonts(names):
    """Windows 用微軟正黑體；Mac 的蘋方、黑體不一定在 matplotlib 的清單裡，先登記再找。"""
    from matplotlib import font_manager
    files = MAC_FONT_FILES + glob.glob("/System/Library/AssetsV2/com_apple_MobileAsset_Font*/*/AssetData/PingFang.ttc")
    for f in files:
        if os.path.exists(f):
            try:
                font_manager.fontManager.addfont(f)
            except Exception:  # noqa: BLE001 —— 字型檔讀不了就跳過，後面會再找別的
                pass
    for n in names:                    # 只要第一個找得到的
        try:
            font_manager.findfont(n, fallback_to_default=False)
            return [n]
        except ValueError:
            pass
    return []


def setup(lang):
    fonts = available_fonts(ZH_FONTS if lang == "zh" else EN_FONTS)
    if lang == "zh" and not fonts:
        raise SystemExit("找不到中文字型(微軟正黑體、蘋方、黑體)，中文圖會變成方框。裝好其中一個再跑。")
    plt.rcParams.update({
        # 英文圖缺字時(不應該有)才退到中文字型
        "font.family": fonts + available_fonts(ZH_FONTS) + ["DejaVu Sans"],
        "font.size": 20, "axes.titlesize": 22, "axes.labelsize": 20,
        "xtick.labelsize": 19, "ytick.labelsize": 18, "legend.fontsize": 18, "legend.frameon": False,
        "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": INK, "ytick.color": MUTED,
        "axes.edgecolor": AXIS, "axes.linewidth": 1.0, "axes.spines.top": False, "axes.spines.right": False,
        "axes.unicode_minus": True, "figure.dpi": 150, "savefig.dpi": 150,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 8, "ytick.major.pad": 8,
    })
    return fonts[0] if fonts else "DejaVu Sans"


def num(v, digits=3, sign=False):
    s = f"{v:+.{digits}f}" if sign else f"{v:.{digits}f}"
    return s.replace("-", "−")


def pct(v):
    return f"{v:.1f}%"


def hgrid(ax):
    ax.yaxis.grid(True, color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)


def dot(ax, x, y, color, lo=None, hi=None, size=170, zorder=3):
    if lo is not None:
        ax.plot([x, x], [lo, hi], color=color, lw=3, solid_capstyle="round", zorder=zorder - 1)
    ax.scatter([x], [y], s=size, color=color, edgecolors="white", linewidths=2, zorder=zorder)


def new_fig(**kw):
    return plt.subplots(figsize=FIGSIZE, layout="constrained", **kw)


def n_row(ax, xs, ns, caption, x0):
    """每一組的樣本數:灰色小字排在圖框下緣,說明放在左邊上一行(y 用圖框的比例,不受刻度影響)。"""
    tr = ax.get_xaxis_transform()
    for x, k in zip(xs, ns):
        ax.text(x, 0.03, f"{k:,}", transform=tr, ha="center", va="bottom", fontsize=14, color=MUTED)
    ax.text(x0, 0.095, caption, transform=tr, ha="left", va="bottom", fontsize=14, color=MUTED)


def events_in(*years):
    """NUMBERS 裡每一年的事件數(依預測日 t+1 的年份);給好幾年就加起來。"""
    d = NUMBERS["events_by_year"]
    by = dict(zip(d["years"], d["n"]))
    return sum(by[y] for y in years)


# ============================================================================ 圖
def fig_event_label(t):
    """01 事件與標籤示意圖(不是真的股價)。"""
    fig, ax = new_fig()
    x = list(range(-3, 7))
    p = [100, 99, 100.5, 100, 103, 107.5, 111, 114.5, 118, 114]           # t−5 = 0、t = 5、t+1 = 6
    xs = [-3, -2, -1, 0, 1, 2, 3, 4, 5, 6]
    after_x = list(range(6, 21))
    after_p = [114, 116.5, 118.5, 120, 117.5, 115, 116, 112.5, 110, 111, 108, 106, 107.5, 104.5, 102.6]
    base = 114
    up, down = base * 1.10, base * 0.90
    ax.axvspan(6, 26, color=SOFT, zorder=0, lw=0)
    ax.plot([6, 26], [up, up], color=UP, lw=3, zorder=2)
    ax.plot([6, 26], [down, down], color=DOWN, lw=3, zorder=2)
    ax.plot(xs, p, color=INK, lw=3, solid_joinstyle="round", zorder=3)
    ax.plot(after_x, after_p, color=INK, lw=3, solid_joinstyle="round", zorder=3)
    ax.scatter([5], [118], s=200, color=INK, edgecolors="white", linewidths=2, zorder=4)
    ax.scatter([6], [114], s=260, color=ACCENT, edgecolors="white", linewidths=2, zorder=5)
    ax.scatter([20], [102.6], s=260, color=DOWN, edgecolors="white", linewidths=2, zorder=5)
    # 5 天漲 15% 的括號
    ax.annotate("", xy=(5, 121.5), xytext=(0, 121.5),
                arrowprops=dict(arrowstyle="<->", color=MUTED, lw=2, shrinkA=0, shrinkB=0))
    ax.text(2.5, 122.6, t("5 天內漲 ≥ 15%", "Up ≥ 15% in 5 days"), ha="center", va="bottom", color=INK)
    ax.text(25.6, up + 0.8, t("+10%：先碰到 → 延續（y = 0）", "+10% first → continuation (y = 0)"),
            ha="right", va="bottom", color=INK)
    ax.text(25.6, down - 0.8, t("−10%：先碰到 → 反轉（y = 1）", "−10% first → reversal (y = 1)"),
            ha="right", va="top", color=INK)
    ax.text(16, 98.2, t("看之後 20 個交易日的收盤價", "Next 20 trading days (closing prices)"),
            ha="center", va="top", color=MUTED)
    ax.set_xticks([0, 5, 6, 26])
    ax.set_xticklabels(["t−5", t("t\n最高收盤", "t\nhighest close"), t("t+1\n第一次收跌\n收盤後預測", "t+1\nfirst down close\npredict here"),
                        "t+21"], linespacing=1.3)
    ticks = ax.get_xticklabels()
    ticks[1].set_horizontalalignment("right")          # t、t+1 只差一天：標籤往兩邊排開
    ticks[2].set_horizontalalignment("left")
    ticks[2].set_color(ACCENT)
    ticks[2].set_fontweight("bold")
    ax.set_xlim(-3.5, 26.5)
    ax.set_ylim(93, 129)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    return fig


def fig_events_by_year(t):
    """02 每年的事件數、反轉比例。"""
    d = NUMBERS["events_by_year"]
    years = d["years"]
    labels = [str(y) if y != 2026 else t(*PARTIAL_2026) for y in years]
    fig, (a1, a2) = new_fig(ncols=2)
    xs = list(range(len(years)))
    first_test, right = years.index(2024), len(years) - 0.4      # 2024 以後是測試期
    many = len(years) > 9                                         # 年份多的時候字小一點,數字才不會擠在一起
    small, label = (12, 15) if many else (16, 17)
    for ax in (a1, a2):
        ax.axvspan(first_test - 0.5, right, color=SOFT, zorder=0, lw=0)
        hgrid(ax)
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, fontsize=small + 2)
        ax.set_xlim(-0.6, right)
    a1.bar(xs, d["n"], width=0.62, color=NAVY, zorder=2)
    for x, n in zip(xs, d["n"]):
        a1.text(x, n + 80, f"{n:,}", ha="center", va="bottom", fontsize=small, color=INK)
    top_n = 1000 * (max(d["n"]) // 1000 + 2)
    a1.set_ylim(0, top_n)
    a1.set_yticks(list(range(0, top_n, 1000)))
    a1.set_yticklabels([f"{v:,}" for v in range(0, top_n, 1000)])
    a1.set_title(t("事件數", "Events"), loc="left", color=INK, pad=14)
    a2.bar(xs, d["reversal_pct"], width=0.62, color=DOWN, zorder=2)
    for x, v in zip(xs, d["reversal_pct"]):
        a2.text(x, v + 1, pct(v), ha="center", va="bottom", fontsize=small, color=INK)
    a2.set_ylim(0, 70)
    a2.set_yticks([0, 25, 50])
    a2.set_yticklabels(["0%", "25%", "50%"])
    a2.axhline(50, color=AXIS, lw=1.5, zorder=1)
    a2.set_title(t("反轉比例", "Reversal rate"), loc="left", color=INK, pad=14)
    for ax, top in ((a1, top_n), (a2, 70)):
        ax.text((first_test - 1) / 2, top * 0.985, t("開發期", "Development"), ha="center", va="top",
                fontsize=label, color=MUTED)
        ax.text((first_test + len(years) - 1) / 2, top * 0.985, t("測試期", "Test period"),
                ha="center", va="top", fontsize=label, color=MUTED)
    return fig


def fig_auroc_by_year(t):
    """03 各年 AUROC：主模型 vs 不用特徵的基準(跌幅規則)，附 95% 區間。"""
    dv, db, dc = NUMBERS["dev_auroc"], NUMBERS["dev_baseline"], NUMBERS["dev_ci"]
    tv, tc = NUMBERS["test_auroc"], NUMBERS["test_ci"]
    model = dv["model"] + tv["model"]
    base = db["baseline"] + tv["baseline"]
    m_lo, m_hi = dc["model_lo"] + tc["model_lo"], dc["model_hi"] + tc["model_hi"]
    b_lo, b_hi = dc["baseline_lo"] + tc["baseline_lo"], dc["baseline_hi"] + tc["baseline_hi"]
    xs = [0, 1, 2, 3.6, 4.6, 5.6, 6.8]
    labels = ["2021", "2022", "2023", "2024", "2025", t(*PARTIAL_2026), t("2024–26\n合計", "2024–26\noverall")]
    fig, ax = new_fig()
    ax.axvspan(2.9, 7.4, color=SOFT, zorder=0, lw=0)
    ax.axvline(6.2, color="white", lw=4, zorder=0)
    hgrid(ax)
    ax.axhline(0.5, color=AXIS, lw=1.5, zorder=1)
    off = 0.16
    for x, m, lo, hi, b, blo, bhi in zip(xs, model, m_lo, m_hi, base, b_lo, b_hi):
        dot(ax, x - off, b, GRAY, blo, bhi)
        dot(ax, x + off, m, ACCENT, lo, hi)
        ax.text(x + off, hi + 0.004, num(m), ha="center", va="bottom", fontsize=17, color=INK, fontweight="bold")
        ax.text(x - off, blo - 0.004, num(b), ha="center", va="top", fontsize=15, color=MUTED)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=18)
    ax.set_xlim(-0.6, 7.4)
    ax.set_ylim(0.425, 0.665)
    n_row(ax, xs, [events_in(y) for y in (2021, 2022, 2023, 2024, 2025, 2026)] + [events_in(2024, 2025, 2026)],
          t("事件數", "Events"), -0.55)
    ax.set_yticks([0.45, 0.50, 0.55, 0.60, 0.65])
    ax.set_yticklabels(["0.45", "0.50", "0.55", "0.60", "0.65"])
    ax.set_ylabel("AUROC")
    ax.text(1, 0.66, t("開發期（驗證年）", "Development (validation years)"), ha="center", va="top", color=MUTED, fontsize=18)
    ax.text(5.15, 0.66, t("測試期", "Test period"), ha="center", va="top", color=MUTED, fontsize=18)
    ax.scatter([], [], s=170, color=ACCENT, label=t("主模型（LightGBM，66 個特徵）", "Main model (LightGBM, 66 features)"))
    ax.scatter([], [], s=170, color=GRAY, label=t("不用特徵的基準（跌幅規則）", "No-feature baseline (first-drop rule)"))
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=2, handletextpad=0.3, columnspacing=1.6, borderaxespad=0.2)
    return fig


def fig_top20(t):
    """04 測試期：模型分數最高的 20% 事件，實際反轉比例 vs 全部事件。"""
    a, m = NUMBERS["test_reversal"]["all_pct"], NUMBERS["test_top20"]["top20_pct"]
    xs = [0, 1, 2, 3.25]
    labels = ["2024", "2025", t(*PARTIAL_2026), t("2024–26\n合計", "2024–26\noverall")]
    fig, ax = new_fig()
    hgrid(ax)
    ax.axvline(2.62, color=GRID, lw=1.5, zorder=0)
    for x, v_all, v_top in zip(xs, a, m):
        ax.plot([x, x], [v_all, v_top], color=AXIS, lw=3, zorder=1, solid_capstyle="round")
        dot(ax, x, v_all, GRAY, size=260)
        dot(ax, x, v_top, ACCENT, size=260)
        ax.text(x + 0.09, v_all, pct(v_all), ha="left", va="center", fontsize=18, color=MUTED)
        ax.text(x + 0.09, v_top, pct(v_top), ha="left", va="center", fontsize=19, color=INK, fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_xlim(-0.5, 3.8)
    ax.set_ylim(46, 68)
    n_row(ax, xs, [events_in(2024), events_in(2025), events_in(2026), events_in(2024, 2025, 2026)],
          t("事件數（前 20% 約是其中五分之一）", "Events (the top 20% is about one fifth)"), -0.45)
    ax.set_yticks([50, 55, 60, 65])
    ax.set_yticklabels(["50%", "55%", "60%", "65%"])
    ax.set_ylabel(t("實際反轉比例", "Actual reversal rate"))
    ax.scatter([], [], s=260, color=ACCENT, label=t("模型分數最高的 20%", "Top 20% by model score"))
    ax.scatter([], [], s=260, color=GRAY, label=t("全部事件", "All events"))
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=2, handletextpad=0.3, columnspacing=1.6, borderaxespad=0.2)
    ax.text(1.0, 1.035, t("測試期 2024–2026", "Test period 2024–2026"), transform=ax.transAxes,
            ha="right", va="bottom", color=MUTED, fontsize=18)
    return fig


def fig_models(t):
    """05 五種模型：開發期平均、測試期合計(附 95% 區間)。"""
    d = NUMBERS["models"]
    names = d["names"] if t("zh", "en") == "zh" else d["names_en"]
    rows = names + [t("跌幅規則（不用特徵）", "First-drop rule (no features)")]
    ys = list(range(len(rows)))[::-1]
    fig, (a1, a2) = new_fig(ncols=2, sharey=True, gridspec_kw={"width_ratios": [1, 1.25]})
    dev = d["dev_mean"] + [d["baseline_dev"]]
    test = d["test"] + [d["baseline_test"]]
    lo = d["test_lo"] + [d["baseline_test_lo"]]
    hi = d["test_hi"] + [d["baseline_test_hi"]]
    colors = [ACCENT] + [GRAY] * (len(rows) - 1)
    for ax in (a1, a2):
        ax.xaxis.grid(True, color=GRID, lw=1)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        ax.set_xlim(0.495, 0.605)
        ax.set_xticks([0.50, 0.52, 0.54, 0.56, 0.58, 0.60])
        ax.set_xticklabels(["0.50", "0.52", "0.54", "0.56", "0.58", "0.60"], fontsize=16)
        ax.set_xlabel("AUROC", fontsize=18)
    for y, v, c in zip(ys, dev, colors):
        ax_dot_h(a1, v, y, c)
        a1.text(v + 0.004, y, num(v), va="center", ha="left", fontsize=17,
                color=INK if c == ACCENT else MUTED, fontweight="bold" if c == ACCENT else "normal")
    for y, v, l, h, c in zip(ys, test, lo, hi, colors):
        ax_dot_h(a2, v, y, c, l, h)
        a2.text(h + 0.004, y, num(v), va="center", ha="left", fontsize=17,
                color=INK if c == ACCENT else MUTED, fontweight="bold" if c == ACCENT else "normal")
    a1.set_yticks(ys)
    a1.set_yticklabels(rows, fontsize=19, color=INK)
    a1.get_yticklabels()[0].set_fontweight("bold")
    a1.set_ylim(-0.7, len(rows) - 0.4)
    a1.set_title(t("開發期（2021–2023 平均）", "Development\n2021–2023 mean"), loc="left", color=INK, pad=14)
    a2.set_title(t("測試期（2024–2026 合計）", "Test period\n2024–2026 overall"), loc="left", color=INK, pad=14)
    return fig


def ax_dot_h(ax, x, y, color, lo=None, hi=None, size=200):
    if lo is not None:
        ax.plot([lo, hi], [y, y], color=color, lw=3, solid_capstyle="round", zorder=2)
    ax.scatter([x], [y], s=size, color=color, edgecolors="white", linewidths=2, zorder=3)


def fig_feature_gains(t):
    """06 各種特徵加進去之後 AUROC 多多少(同一批事件，整天重抽的 95% 區間)。"""
    panels = [
        (t("融資融券 10 個", "Margin trading (10)"), "gain_margin_dev", ACCENT, True),
        (t("論文的指標 9 個", "Paper indic. (9)"), "gain_paper", GRAY, False),
        (t("K 線型態 15 個", "Candlesticks (15)"), "gain_candle", GRAY, False),
        (t("對照組：15 欄亂數", "Placebo (15 random)"), "gain_placebo", GRAY, False),
    ]
    fig, axes = new_fig(ncols=4, sharey=True, gridspec_kw={"width_ratios": [1.38, 1, 1, 1]})
    for ax, (title, key, color, with_test) in zip(axes, panels):
        d = NUMBERS[key]
        xs = [0, 1, 2]
        labels = ["2021", "2022", "2023"]
        hgrid(ax)
        ax.axhline(0, color=INK, lw=1.5, zorder=1)
        for x, v, lo, hi in zip(xs, d["d"], d["lo"], d["hi"]):
            dot(ax, x, v, color, lo, hi, size=150)
            ax.text(x, hi + 0.0015, num(v, sign=True), ha="center", va="bottom", fontsize=15,
                    color=INK if color == ACCENT else MUTED)
        if with_test:
            dt = NUMBERS["gain_margin_test"]
            ax.axvspan(2.55, 3.6, color=SOFT, zorder=0, lw=0)
            dot(ax, 3.1, dt["d"][0], color, dt["lo"][0], dt["hi"][0], size=150)
            ax.text(3.1, dt["hi"][0] + 0.0015, num(dt["d"][0], sign=True), ha="center", va="bottom", fontsize=15, color=INK)
            xs = xs + [3.1]
            labels = labels + [t("2024–26\n測試期", "2024–26\ntest")]
            ax.set_xlim(-0.5, 3.6)
        else:
            ax.set_xlim(-0.5, 2.5)
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, fontsize=16)
        ax.set_title(title, loc="left", color=INK, fontsize=19, pad=12)
    axes[0].set_ylim(-0.012, 0.032)
    axes[0].set_yticks([-0.01, 0, 0.01, 0.02, 0.03])
    axes[0].set_yticklabels(["−0.01", "0", "+0.01", "+0.02", "+0.03"], fontsize=16)
    axes[0].set_ylabel(t("AUROC 增加多少", "AUROC gain"))
    return fig


def fig_label_sensitivity(t):
    """07 標籤敏感度：27 種標籤的開發期 AUROC(三年平均)。粗框 = 主標籤。"""
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.patches import Rectangle
    d = NUMBERS["label_sensitivity"]
    cmap = LinearSegmentedColormap.from_list("teal", ["#EEF6F4", "#A9D6CD", "#3F9D8E", "#00594D"])
    # 色階刻意放寬到 0.50～0.60：格子之間差不到 0.03(每年本身的誤差約 ±0.025)，不要用顏色把雜訊放大
    norm = Normalize(vmin=0.50, vmax=0.60)
    fig, axes = new_fig(ncols=3, sharey=True)
    rises = ["10%", "15%", "20%"]
    for k, (ax, rise, n_ev) in enumerate(zip(axes, rises, d["events_20d"])):
        grid = [[d["auroc"][3 * i + j][k] for j in range(3)] for i in range(3)]      # 列 = 天數、欄 = 上下線
        ax.imshow(grid, cmap=cmap, norm=norm, aspect="auto")
        for i in range(3):
            for j in range(3):
                v = grid[i][j]
                ax.text(j, i, num(v), ha="center", va="center", fontsize=20,
                        color="white" if norm(v) > 0.62 else INK, fontweight="bold" if (k, i, j) == (1, 1, 1) else "normal")
        if k == 1:
            ax.add_patch(Rectangle((0.5, 0.5), 1, 1, fill=False, ec=INK, lw=4, zorder=3))
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(["±7%", "±10%", "±13%"], fontsize=18)
        ax.set_yticks([0, 1, 2])
        ax.set_yticklabels([t("10 天", "10 days"), t("20 天", "20 days"), t("30 天", "30 days")], fontsize=18, color=INK)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(t(f"急漲 ≥ {rise}\n{n_ev:,} 個事件", f"Rise ≥ {rise}\n{n_ev:,} events"), color=INK, fontsize=20, pad=12)
        ax.set_xlabel(t("上下線", "Barriers"), fontsize=18)
    axes[0].set_ylabel(t("看幾天", "Horizon"), fontsize=18)
    return fig


def fig_kr_kang(t):
    """08 韓股、Kang (2025) 的任務：加權 AUC 跟論文比(測試期)。"""
    d = NUMBERS["kr_kang"]
    groups = [t("標籤 A：照論文寫的\n（盤中高低、29 天）", "Label A: as written\n(intraday high/low, 29 days)"),
              t("標籤 B：收盤價、20 天", "Label B: close, 20 days")]
    fig, ax = new_fig()
    hgrid(ax)
    w = 0.3
    for i in range(2):
        for x, v, c in ((i - w / 2 - 0.02, d["atr"][i], GRAY), (i + w / 2 + 0.02, d["ours"][i], ACCENT)):
            ax.bar(x, v - 0.5, bottom=0.5, width=w, color=c, zorder=2)
            if abs(v - d["paper_lstm"]) < 0.02:            # 數字會壓到論文那條線：改寫在長條裡面
                ax.text(x, v - 0.004, num(v), ha="center", va="top", fontsize=20, color="white")
            else:
                ax.text(x, v + 0.004, num(v), ha="center", va="bottom", fontsize=20,
                        color=INK if c == ACCENT else MUTED, fontweight="bold" if c == ACCENT else "normal")
    ax.axhline(d["paper_lstm"], color=INK, lw=2, zorder=3)
    ax.text(-0.53, d["paper_lstm"] + 0.004, t(f"論文 LSTM {num(d['paper_lstm'], 4)}", f"Paper LSTM {num(d['paper_lstm'], 4)}"),
            ha="left", va="bottom", fontsize=18, color=INK)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(groups, fontsize=18)
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(0.5, 0.76)
    ax.set_yticks([0.50, 0.55, 0.60, 0.65, 0.70, 0.75])
    ax.set_yticklabels(["0.50", "0.55", "0.60", "0.65", "0.70", "0.75"])
    ax.set_ylabel(t("加權 AUC", "Weighted AUC"))
    ax.bar([0], [0], color=ACCENT, label=t("我們的模型（LightGBM，台股的設定不改）", "Our model (LightGBM, Taiwan settings unchanged)"))
    ax.bar([0], [0], color=GRAY, label=t("只用一個波動度特徵（ATR）", "One volatility feature only (ATR)"))
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=2, handletextpad=0.4, columnspacing=1.6, borderaxespad=0.2)
    ax.text(1.0, -0.2, t("韓股測試期 2022-09～2024-12", "Korea test period 2022-09 to 2024-12"),
            transform=ax.transAxes, ha="right", va="top", fontsize=16, color=MUTED)
    return fig


def fig_kr_two_questions(t):
    """09 韓股、Kang 的任務拆成兩個問題：會不會大波動 vs 先跌還是先漲。"""
    d = NUMBERS["kr_two_questions"]
    fig, axes = new_fig(ncols=2, sharey=True)
    qs = [t("會不會大波動\n（時間到 vs 碰到線）", "Big move or not\n(time limit vs barrier hit)"),
          t("先跌還是先漲\n（只看碰到線的）", "Down or up first\n(barrier hits only)")]
    titles = [t("標籤 A：照論文寫的", "Label A: as written"), t("標籤 B：收盤價、20 天", "Label B: close, 20 days")]
    w = 0.32
    for k, ax in enumerate(axes):
        hgrid(ax)
        vals = [(d["move_atr"][k], d["move_ours"][k], None), (d["dir_atr"][k], d["dir_ours"][k], (d["dir_ours_lo"][k], d["dir_ours_hi"][k]))]
        for i, (va, vo, ci) in enumerate(vals):
            for x, v, c in ((i - w / 2 - 0.02, va, GRAY), (i + w / 2 + 0.02, vo, ACCENT)):
                ax.bar(x, v - 0.5, bottom=0.5, width=w, color=c, zorder=2)
                ax.text(x, v + 0.006, num(v), ha="center", va="bottom", fontsize=19,
                        color=INK if c == ACCENT else MUTED, fontweight="bold" if c == ACCENT else "normal")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(qs, fontsize=17)
        ax.set_xlim(-0.6, 1.6)
        ax.set_title(titles[k], loc="left", color=INK, pad=12)
    axes[0].set_ylim(0.5, 0.88)
    axes[0].set_yticks([0.5, 0.6, 0.7, 0.8])
    axes[0].set_yticklabels(["0.5", "0.6", "0.7", "0.8"])
    axes[0].set_ylabel("AUC")
    axes[1].bar([0], [0], color=ACCENT, label=t("我們的模型", "Our model"))
    axes[1].bar([0], [0], color=GRAY, label=t("只用 ATR", "ATR only"))
    axes[1].legend(loc="upper right", handletextpad=0.4)
    return fig


def fig_kr_chung(t):
    """10 韓股、Chung & Kim (2026) 的崩跌任務：10 折平均 AUC。"""
    d = NUMBERS["kr_chung"]
    fig, (a1, a2) = new_fig(ncols=2, gridspec_kw={"width_ratios": [1.15, 1]})
    left = [
        (t("論文 CatBoost（含 VKOSPI）", "Paper CatBoost (with VKOSPI)"), d["paper_catboost"], INK, None),
        (t("論文，不含 VKOSPI", "Paper, without VKOSPI"), None, INK, d["paper_no_vkospi"]),
        (t("我們：技術指標＋市場波動", "Ours: technical + market vol."), d["test_all"], ACCENT, None),
        (t("我們：技術指標 56 個", "Ours: 56 technical features"), d["test_ours"], ACCENT, None),
        (t("只用一個波動度特徵", "One volatility feature only"), d["test_rvol"], GRAY, None),
    ]
    right = [
        (t("改用扣掉大盤的標籤", "Market-adjusted label"), d["val_mkt_label"], ACCENT),
        (t("訓練時拿掉 COVID 季", "Drop the COVID quarter"), d["val_drop_covid"], ACCENT),
        (t("照原樣訓練", "Trained as is"), d["val_raw"], ACCENT),
        (t("只用一個波動度特徵", "One volatility feature only"), d["val_rvol"], GRAY),
    ]
    for ax in (a1, a2):
        ax.xaxis.grid(True, color=GRID, lw=1)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        ax.set_xlim(0.74, 0.865)
        ax.set_xticks([0.75, 0.80, 0.85])
        ax.set_xticklabels(["0.75", "0.80", "0.85"], fontsize=16)
        ax.set_xlabel("AUC", fontsize=18)
    for y, (name, v, c, rng) in zip(range(len(left))[::-1], left):
        if rng is not None:
            a1.plot(rng, [y, y], color=c, lw=5, solid_capstyle="round", zorder=2)
            a1.text(rng[1] + 0.005, y, num(rng[0]) + t("～", "–") + num(rng[1]), va="center", fontsize=17, color=INK)
        else:
            ax_dot_h(a1, v, y, c)
            a1.text(v + 0.005, y, num(v), va="center", fontsize=17, color=INK if c != GRAY else MUTED,
                    fontweight="bold" if c == ACCENT else "normal")
    a1.set_yticks(range(len(left))[::-1])
    a1.set_yticklabels([r[0] for r in left], fontsize=18, color=INK)
    a1.set_ylim(-0.6, len(left) - 0.4)
    a1.set_title(t("測試季末", "Test quarter-ends"), loc="left", color=INK, pad=12)
    for y, (name, v, c) in zip(range(len(right))[::-1], right):
        ax_dot_h(a2, v, y, c)
        a2.text(v + 0.005, y, num(v), va="center", fontsize=17, color=INK if c != GRAY else MUTED,
                fontweight="bold" if c == ACCENT else "normal")
    a2.set_yticks(range(len(right))[::-1])
    a2.set_yticklabels([r[0] for r in right], fontsize=18, color=INK)
    a2.set_ylim(-0.6, len(right) - 0.4)
    a2.set_title(t("驗證季末（第 2–9 折）", "Validation (folds 2–9)"), loc="left", color=INK, pad=12)
    return fig


def fig_risk_deciles(t):
    """11 開發期：模型分數十等分(切點只用過去兩年的分數)，之後 20 天的結果。"""
    d = NUMBERS["risk_deciles"]
    xs = list(range(1, 11))
    labels = [t("1\n最安全", "1\nsafest")] + [str(x) for x in range(2, 10)] + [t("10\n最危險", "10\nriskiest")]
    fig, (a1, a2) = new_fig(ncols=2, gridspec_kw={"width_ratios": [1.15, 1]})
    for ax in (a1, a2):
        hgrid(ax)
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, fontsize=16)
        ax.set_xlim(0.4, 10.6)
    a1.set_xlabel(t("模型分數十等分（切點只用前兩年的分數）", "Model-score decile (cut points from the previous two years)"),
                  fontsize=17)
    # 兩邊是同樣的十組,事件數只寫在左圖(右圖比較窄,寫兩次會擠在一起)
    n_row(a1, xs, d["n"], t(f"各組事件數（共 {d['all_n'][0]:,} 個；右圖同一組）",
                             f"Events per group (total {d['all_n'][0]:,}; same groups on the right)"), 0.45)
    fell, rose = d["fell_pct"], d["rose_pct"]
    for v, other, color, name in ((fell, rose, DOWN, t("先跌 10%", "Fell 10% first")),
                                  (rose, fell, UP, t("先漲 10%", "Rose 10% first"))):
        a1.plot(xs, v, color=color, lw=3, zorder=2, solid_capstyle="round")
        a1.scatter(xs, v, s=130, color=color, edgecolors="white", linewidths=2, zorder=3, label=name)
        for i in (0, 9):                                  # 只標兩端，十組的數字在 SETTINGS_CHECK.md
            above = v[i] >= other[i]
            a1.text(xs[i], v[i] + (2.2 if above else -2.2), pct(v[i]), ha="center", va="bottom" if above else "top",
                    fontsize=17, color=INK, fontweight="bold")
    top = 10 * (int(max(fell + rose)) // 10 + 2)
    a1.set_ylim(0, top)
    a1.set_yticks(list(range(0, top, 20)))
    a1.set_yticklabels([f"{v}%" for v in range(0, top, 20)])
    a1.set_title(t("之後 20 天先碰到哪一條線", "Which line is hit first within 20 days"), loc="left", color=INK, pad=14)
    a1.legend(loc="upper center", ncols=2, handletextpad=0.3, columnspacing=1.6)
    hold, all_hold = d["hold_pct"], d["all_pct"][2]
    a2.bar(xs, hold, width=0.62, color=[UP if v >= 0 else DOWN for v in hold], zorder=2)
    for x, v in zip(xs, hold):              # 軸上已經有 %，長條上只寫數字，才不會擠在一起
        a2.text(x, v + (0.25 if v >= 0 else -0.25), num(v, 1, sign=True), ha="center",
                va="bottom" if v >= 0 else "top", fontsize=14, color=INK)
    a2.axhline(0, color=INK, lw=1.5, zorder=1)
    a2.axhline(all_hold, color=GRAY, lw=1.5, ls=(0, (4, 3)), zorder=1)
    a2.text(10.55, all_hold, t(f"全部 {num(all_hold, 1, sign=True)}%", f"All {num(all_hold, 1, sign=True)}%"),
            ha="right", va="bottom", fontsize=15, color=MUTED)
    lo, hi = min(hold + [0]), max(hold + [0])
    pad = (hi - lo) * 0.18 + 0.5
    a2.set_ylim(lo - pad, hi + pad)
    a2.yaxis.set_major_formatter(lambda v, _: num(v, 0, sign=v != 0) + "%")
    a2.set_title(t("抱 20 天的平均報酬", "Mean 20-day holding return"), loc="left", color=INK, pad=14)
    a2.set_xlabel(t("開發期 2021–2023；t+2 開盤買、t+21 收盤賣，未扣成本",
                    "Dev. 2021–23; buy t+2 open, sell t+21 close, no costs"),
                  fontsize=15, color=MUTED)
    return fig


def fig_market(t):
    """12 外部資料:加進主模型的增益(左);大盤波動高 − 低的反轉比例差,股價本身 vs 扣掉大盤(右)。"""
    g, v = NUMBERS["gain_market"], NUMBERS["market_vol_gap"]
    fig, (a1, a2) = new_fig(ncols=2, gridspec_kw={"width_ratios": [0.8, 1.45]})
    hgrid(a1)
    a1.axhline(0, color=INK, lw=1.5, zorder=1)
    for x, d_, lo, hi in zip([0, 1, 2], g["d"], g["lo"], g["hi"]):
        dot(a1, x, d_, GRAY, lo, hi, size=160)
        a1.text(x + 0.12, d_ + 0.0015, num(d_, sign=True), ha="left", va="bottom", fontsize=16, color=MUTED)
    a1.set_xticks([0, 1, 2])
    a1.set_xticklabels(["2021", "2022", "2023"], fontsize=17)
    a1.set_xlim(-0.5, 2.7)
    a1.set_ylim(-0.055, 0.035)
    a1.set_yticks([-0.04, -0.02, 0, 0.02])
    a1.set_yticklabels(["−0.04", "−0.02", "0", "+0.02"], fontsize=16)
    a1.set_ylabel(t("AUROC 增加多少", "AUROC gain"))
    a1.set_title(t("9 個外部特徵加進主模型", "9 external features added to the model"), loc="left", color=INK, pad=14,
                 fontsize=19)
    n = v["n"]
    rows = [
        (t(f"探索 2019–2023（{n[0]:,} 個）", f"Exploration 2019–23 (n={n[0]:,})"), ACCENT),
        (t(f"確認 2016–2018（{n[1]:,} 個）", f"Confirmation 2016–18 (n={n[1]:,})"), ACCENT),
        (t(f"開發期 2016–2023（{n[2]:,} 個）", f"Dev. 2016–23 (n={n[2]:,})"), ACCENT),
        (t("同上，扣掉大盤（加權／櫃買指數）", "Same, market-adjusted (TAIEX/TPEX)"), NAVY),
        (t("同上，扣掉等權報酬指數（附報）", "Same, adj. by equal-wt return index"), GRAY),
    ]
    ys = list(range(len(rows)))[::-1]
    a2.xaxis.grid(True, color=GRID, lw=1)
    a2.set_axisbelow(True)
    a2.spines["left"].set_visible(False)
    a2.axvline(0, color=INK, lw=1.5, zorder=1)
    for y, (label, color), d_, lo, hi in zip(ys, rows, v["d_pp"], v["lo_pp"], v["hi_pp"]):
        ax_dot_h(a2, d_, y, color, lo, hi, size=190)
        a2.text(d_, y + 0.17, num(d_, 1, sign=True), va="bottom", ha="center", fontsize=16,      # 標在點的上方,不壓到 0 那條線
                color=INK if color != GRAY else MUTED, fontweight="bold" if color == ACCENT else "normal")
    a2.set_yticks(ys)
    a2.set_yticklabels([r[0] for r in rows], fontsize=16, color=INK)
    a2.set_ylim(-0.6, len(rows) - 0.4)
    a2.set_xlim(-28, 10)
    a2.set_xticks([-25, -20, -15, -10, -5, 0, 5])
    a2.set_xticklabels(["−25", "−20", "−15", "−10", "−5", "0", "+5"], fontsize=15)
    a2.set_xlabel(t("大盤波動高 − 低：反轉比例差（百分點）", "High − low market volatility: reversal-rate gap (pp)"), fontsize=16)
    a2.set_title(t("大盤波動高的時候，急漲後比較少反轉", "Fewer reversals when market volatility is high"), loc="left",
                 color=INK, pad=14, fontsize=19)
    return fig


FIGURES = [
    ("01_event_label", fig_event_label),
    ("02_events_by_year", fig_events_by_year),
    ("03_auroc_by_year", fig_auroc_by_year),
    ("04_top20", fig_top20),
    ("05_models", fig_models),
    ("06_feature_gains", fig_feature_gains),
    ("07_label_sensitivity", fig_label_sensitivity),
    ("08_kr_kang", fig_kr_kang),
    ("09_kr_two_questions", fig_kr_two_questions),
    ("10_kr_chung", fig_kr_chung),
    ("11_risk_deciles", fig_risk_deciles),
    ("12_market", fig_market),
]


def overview(paths, out):
    """全部中文圖的縮圖(給 PR 說明和組員快速瀏覽)。"""
    import matplotlib.image as mpimg
    cols, rows = 3, -(-len(paths) // 3)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 6.4, rows * 3.9), layout="constrained")
    for ax in axes.flat:
        ax.axis("off")
    for ax, p in zip(axes.flat, paths):
        ax.imshow(mpimg.imread(p))
        ax.set_title(p.stem, fontsize=16, color=INK, loc="left")
    fig.savefig(out, dpi=100)
    plt.close(fig)


def from_data():
    """文件沒有逐年寫出、由資料算的數字：各年事件數與反轉比例、開發期跌幅規則的 95% 區間。"""
    from twdata import load_prices
    from twrisk.evaluate import feature_free_baselines
    from twrisk.labels import MAIN, find_events, make_labels

    px = load_prices(adjust=True)
    ev = find_events(px)
    # include_holdout=True：2024 以後的標籤在最終測試(FINAL_TEST)用過，這裡只算事件數和反轉比例，不挑任何東西
    lab = make_labels(px, MAIN, at=ev, include_holdout=True)
    ok = lab[lab["y"].notna()]
    print(f"有標籤的事件 {len(ok):,} 個，{ok['code'].nunique():,} 檔股票；最後一個預測日 {ok['date'].max().date()}")
    print("每年(預測日 t+1 的年份)：事件數、反轉比例")
    for yr, g in ok.groupby(ok["date"].dt.year):
        print(f"  {yr}  {len(g):6,d}  {g['y'].mean():.1%}")
    base = feature_free_baselines(ev, make_labels(px, MAIN, at=ev))
    print("開發期跌幅規則(不用特徵)的 AUROC 與 95% 區間(整天重抽 1000 次)：")
    for _, r in base[base["baseline"] == "first_drop"].iterrows():
        print(f"  {r['fold']}  {r['auroc']:.3f} [{r['auroc_lo']:.3f}, {r['auroc_hi']:.3f}]")


def main(argv=None):
    global plt
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--from-data", action="store_true", help="另外印出由資料算的數字(要有資料包)")
    ap.add_argument("--out", type=Path, default=OUT, help="輸出資料夾(預設 docs/figures)")
    args = ap.parse_args(argv)
    if args.from_data:
        from_data()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as _plt
    plt = _plt
    zh_paths = []
    for lang in ("zh", "en"):
        font = setup(lang)
        (args.out / lang).mkdir(parents=True, exist_ok=True)
        t = (lambda zh, en: zh) if lang == "zh" else (lambda zh, en: en)
        for name, make in FIGURES:
            fig = make(t)
            path = args.out / lang / f"{name}.png"
            fig.savefig(path)
            plt.close(fig)
            if lang == "zh":
                zh_paths.append(path)
        print(f"{lang}：{len(FIGURES)} 張 → {args.out / lang}(字型 {font})")
    setup("zh")
    overview(zh_paths, args.out / "overview.png")
    print(f"縮圖 → {args.out / 'overview.png'}")


if __name__ == "__main__":
    main()
