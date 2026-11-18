#!/usr/bin/env bash
# 一鍵執行(macOS / Linux)—— 從零到拿到資料。
#
#   🟢 組員用這個(匯入共用資料,10 分鐘搞定,不用抓好幾小時):
#   IMPORT=~/Downloads/twdata_tidy_2016-01-04_2026-11-16_e0d7b104ee98.zip bash run.sh
#   (群組雲端上目前那一份。跑完最後印出的指紋應該是 e0d7b104ee98)
#
#   負責抓資料的人:
#   bash run.sh                      # 預設抓 2021-09-01 起
#   bash run.sh 2019-01-01           # 指定起始日
#   SKIP_FETCH=1 bash run.sh         # 只重建與檢查,不連網
#
# 這支腳本可以**重複執行**。中斷了再跑一次就好,已抓到的會自動跳過。
set -uo pipefail
cd "$(dirname "$0")"

FROM="${1:-2021-09-01}"
TO="${2:-today}"

step() { printf '\n\033[36m[%s] %s\033[0m\n' "$1" "$2"; }
ok()   { printf '    \033[32mOK  %s\033[0m\n' "$1"; }
warn() { printf '    \033[33m!!  %s\033[0m\n' "$1"; }
die()  { printf '\n\033[31m[失敗] %s\033[0m\n\n' "$1"; exit 1; }

echo "==============================================================="
echo " tw-reversal-risk  台股資料下載"
echo " 期間 $FROM -> $TO"
echo "==============================================================="

step 1 "檢查 Python"
command -v python3 >/dev/null || die "找不到 python3。先安裝 Python 3.11 以上。"
PV=$(python3 --version)
python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3,11) else 1)' \
  || die "需要 Python 3.11 以上,目前是 $PV。"
ok "$PV"

step 2 "建立 / 啟用虛擬環境"
if [ ! -d .venv ]; then
  python3 -m venv .venv || die "建立虛擬環境失敗。"
  ok "已建立 .venv"
else
  ok "已存在 .venv"
fi
PY=./.venv/bin/python
[ -x "$PY" ] || die ".venv 看起來壞了。把 .venv 刪掉再跑一次這支腳本。"

step 3 "安裝套件"
"$PY" -m pip install -q --upgrade pip
"$PY" -m pip install -q -e ".[dev]" || die "安裝失敗。把上面的錯誤訊息貼到群組。"
ok "套件安裝完成"

step 4 "跑單元測試(確認程式本身沒壞)"
# 只跑程式測試:這一步在匯入新資料包「之前」,拿舊資料做資料檢查只會擋住匯入(資料由第 7 步的 doctor 檢查)
"$PY" -m pytest -q -m "not data" || die "測試沒過。先不要抓資料 —— 把錯誤訊息貼到群組。"
ok "測試全過"

step 5 "檢查 FinMind token"
if [ -n "${IMPORT:-}" ]; then
  ok "匯入模式不需要 token,略過"
elif [ -z "${FINMIND_TOKEN:-}" ]; then
  warn "沒有設 FINMIND_TOKEN —— 可以跑,但每小時只能抓 300 次(有 token 是 600 次),會慢一倍。"
  warn "設定方式:到 finmindtrade.com 免費註冊拿 token,然後"
  warn "    echo 'export FINMIND_TOKEN=\"你的token\"' >> ~/.zshrc && source ~/.zshrc"
  printf '    要現在就繼續(用匿名額度)嗎? 按 Enter 繼續,或 Ctrl+C 取消 '
  read -r _
else
  ok "token 已設定(長度 ${#FINMIND_TOKEN})"
fi

export PYTHONUTF8=1
if [ -n "${IMPORT:-}" ]; then
  step 6 "匯入共用資料"
  [ -f "$IMPORT" ] || die "找不到 $IMPORT。確認路徑有沒有打錯(可以把 zip 檔拖進終端機視窗)。"
  "$PY" -u -m twdata.cli import-data "$IMPORT" --force || die "匯入失敗 —— 原因和下一步寫在上面那段訊息裡(不需要把專案刪掉重來)。"
  ok "匯入完成"
elif [ -z "${SKIP_FETCH:-}" ]; then
  step 6 "抓資料(這一步要好幾個小時,可以放著去睡)"
  echo "    中途看到「撞到額度上限,等 61 分鐘」是正常的,它會自己等。"
  echo "    不小心關掉也沒關係,重跑這支腳本會從斷點繼續。"
  "$PY" -u -m twdata.cli all --from "$FROM" --to "$TO" --wait-quota
  rc=$?
  [ "$rc" -gt 1 ] && die "抓取中斷。重跑這支腳本會從斷點繼續。"
  ok "抓取完成"
else
  step 6 "略過抓取(SKIP_FETCH=1)"
fi

if [ -n "${IMPORT:-}" ]; then
  step 7 "檢查資料品質(匯入的資料已經整理好,不需要重建)"
else
  step 7 "整理成表格並檢查資料品質"
  "$PY" -u -m twdata.cli build || die "整理失敗。把錯誤訊息貼到群組。"
fi
if [ -z "${IMPORT:-}" ] && [ "$TO" != "today" ]; then
  "$PY" -u -m twdata.cli doctor --as-of "$TO"   # 固定截止日的研究資料:新鮮度跟截止日比,不跟今天比
else
  "$PY" -u -m twdata.cli doctor
fi
DOCTOR_RC=$?
"$PY" -u -m twdata.cli fingerprint

echo ""
echo "==============================================================="
if [ "$DOCTOR_RC" -eq 0 ]; then
  echo " 完成。資料可以用了。"
  echo ""
  echo " 在 Python 裡這樣讀:"
  echo "     from twdata import load_prices"
  echo "     px = load_prices(adjust=True, with_margin=True)"
  echo ""
  echo " 上面如果有 WARN,那不是錯誤,是「你該知道的限制」。"
  echo " 每一條的訊息都寫了它是什麼意思,開始分析前讀一下。"
  echo " 詳細說明:docs/DATA_HAZARDS.md"
else
  echo " 資料檢查有 FAIL —— 先不要拿去分析。"
  echo " 把上面 FAIL 那幾行貼到群組。"
fi
echo "==============================================================="
echo ""
exit "$DOCTOR_RC"
