@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo 正在啟動本機靜態網頁伺服器（支援 Firebase Google 一鍵登入測試）...
echo 請在瀏覽器開啟：http://localhost:8080
start "" http://localhost:8080
".venv\Scripts\python.exe" -m http.server 8080
pause
