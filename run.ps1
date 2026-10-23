<#
    一鍵執行(Windows)—— 從零到拿到資料。

    用法:在專案資料夾按右鍵「在終端中開啟」,然後貼這一行:

        powershell -ExecutionPolicy Bypass -File .\run.ps1

    🟢 **組員用這個**(匯入共用資料,10 分鐘搞定,不用抓好幾小時):

        powershell -ExecutionPolicy Bypass -File .\run.ps1 -Import C:\路徑\twdata_tidy_2019-01-02_2026-09-22_9a226b0775d6.zip

    (群組雲端上目前那一份。跑完最後印出的指紋應該是 9a226b0775d6)

    負責抓資料的人,想抓不同的期間:

        powershell -ExecutionPolicy Bypass -File .\run.ps1 -From 2019-01-01

    這支腳本可以**重複執行**。中斷了、電腦重開了,再跑一次就好 ——
    已經抓到的資料會自動跳過,不會重抓。
#>
param(
    [string]$From = "2021-09-01",
    [string]$To = "today",
    [switch]$SkipFetch,         # 只重建與檢查,不連網抓資料
    [string]$Import = ""        # 匯入組員分享的資料包(zip),不抓資料
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Step($n, $msg) { Write-Host "`n[$n] $msg" -ForegroundColor Cyan }
function Ok($msg)       { Write-Host "    OK  $msg" -ForegroundColor Green }
function Warn($msg)     { Write-Host "    !!  $msg" -ForegroundColor Yellow }
function Die($msg)      { Write-Host "`n[失敗] $msg`n" -ForegroundColor Red; exit 1 }

Write-Host "===============================================================" -ForegroundColor White
Write-Host " tw-reversal-risk  台股資料下載" -ForegroundColor White
Write-Host " 期間 $From -> $To" -ForegroundColor White
Write-Host "===============================================================" -ForegroundColor White

# ---------------------------------------------------------------- 1. Python
Step 1 "檢查 Python"
try { $pv = (python --version 2>&1) } catch { Die "找不到 Python。請到 python.org 安裝,安裝時記得勾「Add Python to PATH」。" }
if ($pv -notmatch "Python 3\.(1[1-9]|[2-9]\d)") {
    Die "需要 Python 3.11 以上,目前是 $pv。到 python.org 更新。"
}
Ok $pv

# ---------------------------------------------------------------- 2. venv
Step 2 "建立 / 啟用虛擬環境"
if (-not (Test-Path ".venv")) {
    python -m venv .venv
    if (-not $?) { Die "建立虛擬環境失敗。" }
    Ok "已建立 .venv"
} else {
    Ok "已存在 .venv"
}
$py = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $py)) { Die ".venv 看起來壞了。把 .venv 資料夾刪掉再跑一次這支腳本。" }

# ---------------------------------------------------------------- 3. 安裝
Step 3 "安裝套件"
$needInstall = $true
if ($Import) {
    # 匯入模式:套件已經能用(而且裝的是這個資料夾的程式)就不重裝。
    # VS Code / Jupyter 開著同一個 .venv 時,Windows 會鎖住裡面的檔案,重裝可能只做一半,反而把環境弄壞。
    $check = "import pathlib, sys, twdata, twdata.cli, twdata.share, twdata.quality, pyarrow, pytest; " +
             "sys.exit(pathlib.Path(twdata.__file__).resolve().parents[1] != pathlib.Path('src').resolve())"
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"     # 還沒裝好時 python 會寫 stderr,不能讓它變成中止腳本的錯誤
    & $py -c $check 2>$null | Out-Null
    $ready = ($LASTEXITCODE -eq 0)
    $ErrorActionPreference = $prevEap
    if ($ready) {
        $needInstall = $false
        Ok "套件已經裝好,略過(匯入模式不重裝)"
    }
}
if ($needInstall) {
    Warn "要安裝套件了。VS Code 或 Jupyter 開著這個專案的話,請先關掉 ——"
    Warn "它們會鎖住 .venv 裡的檔案,安裝只做一半就會壞掉(VS Code 會跳「重新整理套件時發生錯誤」)。"
    $busy = @()
    try {
        $venvPy = (Resolve-Path $py).Path
        $busy = @(Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" |
                  Where-Object { $_.ExecutablePath -eq $venvPy })
    } catch { }
    if ($busy.Count -gt 0) {
        Warn "偵測到 $($busy.Count) 個程式正在使用這個 .venv(多半是 Jupyter 的 kernel)。"
        Write-Host "    關掉之後按 Enter 繼續,或 Ctrl+C 取消" -ForegroundColor Yellow
        Read-Host | Out-Null
    }
    & $py -m pip install -q --upgrade pip
    & $py -m pip install -q -e ".[dev]"
    if ($LASTEXITCODE -ne 0) { Die "安裝失敗。先關掉 VS Code / Jupyter 再跑一次;還是失敗就把上面的錯誤訊息貼到群組。" }
    Ok "套件安裝完成"
}

# ---------------------------------------------------------------- 4. 測試
Step 4 "跑單元測試(確認程式本身沒壞)"
# 只跑程式測試:這一步在匯入新資料包「之前」,拿舊資料做資料檢查只會擋住匯入(資料由第 7 步的 doctor 檢查)
& $py -m pytest -q -m "not data"
if ($LASTEXITCODE -ne 0) { Die "測試沒過。先不要抓資料 —— 把錯誤訊息貼到群組。" }
Ok "測試全過"

# ---------------------------------------------------------------- 5. token
Step 5 "檢查 FinMind token"
$env:FINMIND_TOKEN = [Environment]::GetEnvironmentVariable('FINMIND_TOKEN', 'User')
if ($Import) {
    Ok "匯入模式不需要 token,略過"
} elseif ([string]::IsNullOrWhiteSpace($env:FINMIND_TOKEN)) {
    Warn "沒有設 FINMIND_TOKEN —— 可以跑,但每小時只能抓 300 次(有 token 是 600 次),會慢一倍。"
    Warn "設定方式:到 finmindtrade.com 免費註冊拿 token,然後在終端機跑"
    Warn '    setx FINMIND_TOKEN "你的token"'
    Warn "設完要關掉終端機重開,再跑一次這支腳本。"
    Write-Host "    要現在就繼續(用匿名額度)嗎? 按 Enter 繼續,或 Ctrl+C 取消" -ForegroundColor Yellow
    Read-Host | Out-Null
} else {
    Ok "token 已設定(長度 $($env:FINMIND_TOKEN.Length))"
}

# ---------------------------------------------------------------- 6. 抓資料
$env:PYTHONUTF8 = 1
if ($Import) {
    Step 6 "匯入共用資料"
    if (-not (Test-Path $Import)) { Die "找不到 $Import。確認路徑有沒有打錯(可以把 zip 檔直接拖進終端機視窗,路徑會自動貼上)。" }
    & $py -u -m twdata.cli import-data $Import --force
    if ($LASTEXITCODE -ne 0) { Die "匯入失敗 —— 原因和下一步寫在上面那段訊息裡(不需要把專案刪掉重來)。" }
    Ok "匯入完成"
} elseif (-not $SkipFetch) {
    Step 6 "抓資料(這一步要好幾個小時,可以放著去睡)"
    Write-Host "    中途看到「撞到額度上限,等 61 分鐘」是正常的,它會自己等。" -ForegroundColor DarkGray
    Write-Host "    不小心關掉也沒關係,重跑這支腳本會從斷點繼續。" -ForegroundColor DarkGray
    & $py -u -m twdata.cli all --from $From --to $To --wait-quota
    if ($LASTEXITCODE -gt 1) { Die "抓取中斷。重跑這支腳本會從斷點繼續。" }
    Ok "抓取完成"
} else {
    Step 6 "略過抓取(-SkipFetch)"
}

# ---------------------------------------------------------------- 7. 整理 + 檢查
if ($Import) {
    Step 7 "檢查資料品質(匯入的資料已經整理好,不需要重建)"
} else {
    Step 7 "整理成表格並檢查資料品質"
    & $py -u -m twdata.cli build
    if ($LASTEXITCODE -ne 0) { Die "整理失敗。把錯誤訊息貼到群組。" }
}
if ($Import -or $To -eq "today") {
    & $py -u -m twdata.cli doctor
} else {
    & $py -u -m twdata.cli doctor --as-of $To    # 固定截止日的研究資料:新鮮度跟截止日比,不跟今天比
}
$doctorRc = $LASTEXITCODE
& $py -u -m twdata.cli fingerprint

Write-Host "`n===============================================================" -ForegroundColor White
if ($doctorRc -eq 0) {
    Write-Host " 完成。資料可以用了。" -ForegroundColor Green
    Write-Host ""
    Write-Host " 在 Python 裡這樣讀:" -ForegroundColor White
    Write-Host "     from twdata import load_prices" -ForegroundColor Gray
    Write-Host "     px = load_prices(adjust=True, with_margin=True)" -ForegroundColor Gray
    Write-Host ""
    Write-Host " 上面如果有黃色的 WARN,那不是錯誤,是「你該知道的限制」。" -ForegroundColor DarkGray
    Write-Host " 每一條的訊息都寫了它是什麼意思,開始分析前讀一下。" -ForegroundColor DarkGray
    Write-Host " 詳細說明:docs\DATA_HAZARDS.md" -ForegroundColor DarkGray
} else {
    Write-Host " 資料檢查有 FAIL —— 先不要拿去分析。" -ForegroundColor Red
    Write-Host " 把上面紅色那幾行貼到群組。" -ForegroundColor Red
}
Write-Host "===============================================================`n" -ForegroundColor White
exit $doctorRc
