# 006208 漲跌預測與回測分析 — 一鍵環境建置與啟動腳本
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

# 檢查本機是否有可用的 Python（排除 Microsoft Store 佔位符）
$pythonCmd = $null
foreach ($candidate in @("py", "python", "python3")) {
    $cmd = Get-Command $candidate -ErrorAction SilentlyContinue
    if ($cmd) {
        try {
            $ver = & $candidate --version 2>&1
            if ($LASTEXITCODE -eq 0 -and $ver -match "Python 3\.") {
                $pythonCmd = $candidate
                break
            }
        } catch {}
    }
}

if (-not $pythonCmd) {
    Write-Host "找不到已安裝的 Python 3！" -ForegroundColor Red
    Write-Host "請先執行以下指令安裝 Python 3.12（安裝完成後重新開啟終端機）：" -ForegroundColor Yellow
    Write-Host "  winget install Python.Python.3.12" -ForegroundColor Cyan
    exit 1
}

Write-Host "偵測到 Python：$pythonCmd" -ForegroundColor Green

$venvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    Write-Host "正在建立虛擬環境 (.venv)..." -ForegroundColor Cyan
    & $pythonCmd -m venv .venv
}

Write-Host "正在安裝 / 確認必要套件 (requirements.txt)..." -ForegroundColor Cyan
& $venvPython -m pip install --upgrade pip
& $venvPython -m pip install -r requirements.txt

Write-Host "正在啟動「006208 漲跌預測與回測分析」本機網頁工具..." -ForegroundColor Green
& $venvPython -m streamlit run app.py
