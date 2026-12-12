@echo off
chcp 65001 >nul
cd /d "%~dp0"

if not exist ".venv\Scripts\streamlit.exe" (
    echo 尚未建立虛擬環境，正在執行 run_app.ps1 初始化...
    powershell -ExecutionPolicy Bypass -File "%~dp0run_app.ps1"
    exit /b %ERRORLEVEL%
)

echo 正在啟動「006208 漲跌預測與回測分析」本機網頁工具...
echo 網址：http://localhost:8501
".venv\Scripts\streamlit.exe" run app.py --server.port 8501
pause
