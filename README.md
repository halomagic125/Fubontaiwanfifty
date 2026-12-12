# 006208 漲跌預測與回測分析

使用 **Python + Streamlit + yfinance + scikit-learn + Plotly** 製作的本機端繁體中文 ETF 預測與回測網頁工具，針對 **富邦台50 (`006208.TW`)** 整合技術指標與美股前一日漲跌幅進行機器學習建模與嚴格時間序列回測。

## 功能特色

1. **資料抓取與特徵工程 (`data_loader.py`)**
   - 透過 `yfinance` 抓取過去 5 年還原權息日線資料：`006208.TW`、台積電 ADR (`TSM`)、費城半導體指數 (`^SOX`)，並整合 **FinMind 期交所台指期夜盤 (`TX`, `after_market`)** 過去 5 年日線資料（若 API 暫時無法連線則自動降級改以 `EWT` 作為備援）。
   - 計算技術指標：MA5 / MA20 / MA60 乖離率、RSI 14、MACD（DIF 與柱狀體，依股價比例標準化）、成交量變化（單日變化率與相對 20 日均量變化）、當日漲跌幅。
   - 嚴格無未來函數時間對齊：美股採用 `allow_exact_matches=False`（嚴格取早於台股日之最近美股交易日），台指期夜盤因期交所歸屬營業日 `T` 實際於 `T` 日清晨 `05:00` 即收盤（早於台股 `13:30` 收盤 8.5 小時），採 `allow_exact_matches=True` 對齊 `date <= T`。

2. **機器學習預測與回測 (`model_backtest.py`)**
   - 側邊欄即時切換預測天數：**隔日 (1 天)** / **未來 5 天** / **未來 20 天**。
   - 側邊欄即時切換模型：**隨機森林 (Random Forest)** / **邏輯斯回歸 (Logistic Regression)**。
   - 嚴格依時間先後切分 **80% 訓練集 / 20% 測試集**（絕不隨機打亂），並在預測天數 > 1 時於訓練集尾端自動保留隔離區（Embargo），避免邊界資料洩漏。

3. **互動式視覺化儀表板 (`app.py`)**
   - 頂部顯示「下一個交易日（或未來 N 日）預測方向與上漲機率卡片」及「測試集準確率卡片」。
   - 「模型策略累積報酬 vs. 單純買進持有 (Buy & Hold)」比較折線圖與完整績效對照表。
   - 「特徵重要性 (Feature Importance)」排序水平長條圖（邏輯斯回歸另以紅/綠色標示正向偏多與負向偏空影響方向）。
   - 內建最新特徵快照、混淆矩陣、股價進出點與最大回撤圖，並支援下載回測明細 CSV。

## 安裝與啟動方式（Windows）

若本機尚未安裝 Python，建議先安裝 Python 3.11 或 3.12（可於終端機執行 `winget install Python.Python.3.12` 或至 [python.org](https://www.python.org/downloads/) 下載並勾選 **Add python.exe to PATH**）。

```powershell
cd "c:\antigravity\Anitgravity files\stock-trade-estimate"

# 建立並啟用虛擬環境
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 安裝相依套件
pip install -r requirements.txt

# 啟動本機網頁工具
streamlit run app.py
```

啟動後瀏覽器會自動開啟 `http://localhost:8501`。

## 免安裝 Python 直接於任何電腦開啟（`index.html`）

專案根目錄已內建可獨立運作的互動式網頁 [index.html](index.html)（以及離線備援圖表庫 `assets/plotly.min.js`）：
- **跨電腦 / 網頁空間開啟**：直接複製整個資料夾（或單獨複製 `index.html`，連網時會自動載入 Plotly CDN）到任何電腦，**雙擊 `index.html`** 或部署至 GitHub Pages，不需安裝 Python 即可完整切換預測天數、模型、機率門檻、交易成本與下載 CSV。
- **更新最新盤後資料**：在已安裝 Python 的電腦雙擊 `update_index_html.bat`（或在 Streamlit 左側欄點擊「📦 更新獨立網頁 (index.html)」），即可重新抓取最新資料並覆寫 `index.html`。

> **免責聲明**：本工具僅供量化分析研究與歷史回測參考，不構成任何投資建議。
