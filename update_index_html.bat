@echo off
chcp 65001 >nul
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo 尚未建立虛擬環境，請先執行 run_app.ps1 初始化環境。
    pause
    exit /b 1
)

echo 正在抓取最新 006208.TW、TSM、^SOX 資料並更新 index.html 與每日預測存檔...
".venv\Scripts\python.exe" build_static_report.py
if %ERRORLEVEL% EQU 0 (
    echo.
    echo 更新完成！你現在可直接雙擊 index.html 或複製到其他電腦開啟瀏覽器。
)
pause
