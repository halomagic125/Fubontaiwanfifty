"""
將 006208 漲跌預測與回測結果（6 組模型 × 預測天數）匯出為可獨立開啟的
單頁互動式繁體中文網頁 `index.html`，換到任何電腦（免安裝 Python）皆可直接以瀏覽器開啟。
"""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import shutil
from typing import Any, Dict, List

import numpy as np

from data_loader import FEATURE_LABELS, MarketDataset, fetch_and_build_features
from model_backtest import (
    HORIZON_DISPLAY_NAMES,
    MODEL_DISPLAY_NAMES,
    ModelKey,
    run_prediction_and_backtest,
)


PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_HTML = PROJECT_DIR / "index.html"
ASSETS_DIR = PROJECT_DIR / "assets"


def _round_list(values, ndigits: int = 6) -> List[float]:
    return [round(float(v), ndigits) for v in values]


def _copy_offline_plotly() -> bool:
    """嘗試將本地 plotly.min.js 複製至 assets/，提供完全離線時的備援載入。"""
    try:
        import plotly

        src = Path(plotly.__file__).resolve().parent / "package_data" / "plotly.min.js"
        if src.exists():
            ASSETS_DIR.mkdir(parents=True, exist_ok=True)
            dst = ASSETS_DIR / "plotly.min.js"
            if not dst.exists() or dst.stat().st_size != src.stat().st_size:
                shutil.copy2(src, dst)
            return True
    except Exception:
        pass
    return False


def build_payload(dataset: MarketDataset) -> Dict[str, Any]:
    """預先運算全部 6 組（預測天數 × 模型）的訓練、測試與樣本外資料，供靜態網頁即時互動切換。"""
    snap = dataset.latest_tx_night_snapshot
    latest_row = dataset.df.iloc[-1]

    models_payload: Dict[str, Any] = {}
    horizons = [1, 5, 20]
    model_keys: List[ModelKey] = ["random_forest", "logistic_regression"]

    for h in horizons:
        for mk in model_keys:
            res = run_prediction_and_backtest(
                dataset=dataset,
                horizon=h,
                model_key=mk,
                threshold=0.50,
                cost_rate=0.001,
            )

            # 測試集有真實標籤之區間，供前端動態依門檻重算準確率與混淆矩陣
            labeled_oos = res.oos_df.loc[res.test_start : res.test_end]
            test_prob_up = labeled_oos["Prob_Up"].to_numpy()
            test_actual = labeled_oos["Target"].astype(int).to_numpy()

            imp_rows = []
            for r in res.feature_importance_df.itertuples():
                imp_rows.append(
                    {
                        "feature": r.Feature,
                        "label": r.Label,
                        "importance_pct": round(float(r.ImportancePct), 3),
                        "signed_coef": None
                        if np.isnan(r.SignedCoef)
                        else round(float(r.SignedCoef), 5),
                        "direction": r.Direction,
                    }
                )

            oos = res.oos_df
            models_payload[f"{h}_{mk}"] = {
                "horizon": h,
                "horizon_name": HORIZON_DISPLAY_NAMES[h],
                "model_key": mk,
                "model_name": MODEL_DISPLAY_NAMES[mk],
                "train_start": res.train_start.strftime("%Y-%m-%d"),
                "train_end": res.train_end.strftime("%Y-%m-%d"),
                "train_samples": int(res.train_samples),
                "embargo_samples": int(res.embargo_samples),
                "test_start": res.test_start.strftime("%Y-%m-%d"),
                "test_end": res.test_end.strftime("%Y-%m-%d"),
                "test_samples": int(res.test_samples),
                "next_prob_up": round(float(res.next_prob_up), 6),
                "roc_auc": None if res.roc_auc is None else round(float(res.roc_auc), 4),
                "baseline_up_rate": round(float(res.baseline_up_rate), 6),
                "feature_importance": imp_rows,
                "test_eval": {
                    "prob_up": _round_list(test_prob_up, 5),
                    "actual": [int(v) for v in test_actual],
                },
                "oos": {
                    "dates": oos.index.strftime("%Y-%m-%d").tolist(),
                    "close": _round_list(oos["Close"].to_numpy(), 2),
                    "ma5": _round_list(oos["MA5"].to_numpy(), 2),
                    "ma20": _round_list(oos["MA20"].to_numpy(), 2),
                    "ma60": _round_list(oos["MA60"].to_numpy(), 2),
                    "ret_1d": _round_list(oos["Ret_1D"].to_numpy(), 5),
                    "tsm_ret": _round_list(oos["TSM_Prev_Ret"].to_numpy(), 5),
                    "sox_ret": _round_list(oos["SOX_Prev_Ret"].to_numpy(), 5),
                    "tx_night_ret": _round_list(oos["TX_Night_Ret"].to_numpy(), 5),
                    "rsi14": _round_list(oos["RSI_14"].to_numpy(), 2),
                    "prob_up": _round_list(oos["Prob_Up"].to_numpy(), 5),
                },
            }

    return {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "meta": {
            "raw_start_date": dataset.raw_start_date.strftime("%Y-%m-%d"),
            "raw_end_date": dataset.raw_end_date.strftime("%Y-%m-%d"),
            "total_rows": int(len(dataset.df)),
            "latest_tw_date": dataset.latest_tw_date.strftime("%Y-%m-%d"),
            "latest_us_date": dataset.latest_us_date.strftime("%Y-%m-%d"),
            "latest_tx_night_aligned_date": dataset.latest_tx_night_aligned_date.strftime("%Y-%m-%d"),
            "latest_close": round(float(latest_row["Close"]), 2),
            "tx_night_source": dataset.tx_night_source,
            "night_snapshot": {
                "source": snap.source,
                "business_date": snap.business_date.strftime("%Y-%m-%d"),
                "contract_date": snap.contract_date,
                "close": round(float(snap.close), 2),
                "spread": round(float(snap.spread), 2),
                "ret": round(float(snap.ret), 6),
            },
            "feature_order": list(dataset.feature_cols),
            "feature_labels": FEATURE_LABELS,
            "latest_features": {
                col: round(float(latest_row[col]), 6) for col in dataset.feature_cols
            },
        },
        "models": models_payload,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>006208 漲跌預測與回測分析</title>
  <script
    src="https://cdn.plot.ly/plotly-2.35.2.min.js"
    onerror="var s=document.createElement('script');s.src='./assets/plotly.min.js';s.onload=function(){window.initDashboard&&window.initDashboard();};document.head.appendChild(s);"
  ></script>
  <style>
    :root {
      --bg: #f1f5f9;
      --surface: #ffffff;
      --surface-soft: #f8fafc;
      --border: #e2e8f0;
      --text: #0f172a;
      --text-muted: #64748b;
      --up: #dc2626;
      --up-bg: #fef2f2;
      --down: #16a34a;
      --down-bg: #f0fdf4;
      --accent: #2563eb;
      --accent-bg: #eff6ff;
      --indigo: #6366f1;
      --shadow: 0 2px 10px rgba(15, 23, 42, 0.06);
      --radius: 14px;
    }

    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft JhengHei", "PingFang TC", "Noto Sans TC", sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }

    .app-shell {
      display: grid;
      grid-template-columns: 300px 1fr;
      min-height: 100vh;
    }

    /* 側邊欄 */
    .sidebar {
      background: var(--surface);
      border-right: 1px solid var(--border);
      padding: 24px 20px;
      position: sticky;
      top: 0;
      height: 100vh;
      overflow-y: auto;
    }
    .sidebar h2 {
      margin: 0 0 4px 0;
      font-size: 1.2rem;
      font-weight: 800;
    }
    .sidebar .sub {
      font-size: 0.82rem;
      color: var(--text-muted);
      margin-bottom: 18px;
    }
    .control-group {
      margin-bottom: 18px;
    }
    .control-label {
      display: block;
      font-size: 0.86rem;
      font-weight: 700;
      color: #334155;
      margin-bottom: 8px;
    }
    .radio-stack {
      display: flex;
      flex-direction: column;
      gap: 7px;
    }
    .radio-btn {
      display: flex;
      align-items: center;
      gap: 9px;
      padding: 9px 12px;
      border: 1.5px solid var(--border);
      border-radius: 10px;
      cursor: pointer;
      font-size: 0.88rem;
      font-weight: 600;
      background: var(--surface);
      transition: all 0.15s ease;
    }
    .radio-btn:hover {
      border-color: #93c5fd;
      background: #f8fafc;
    }
    .radio-btn.active {
      border-color: var(--accent);
      background: var(--accent-bg);
      color: #1d4ed8;
    }
    .radio-btn input { margin: 0; accent-color: var(--accent); }

    .slider-header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 4px;
    }
    .slider-val {
      font-weight: 800;
      color: var(--accent);
      font-size: 0.9rem;
    }
    input[type="range"] {
      width: 100%;
      accent-color: var(--accent);
      cursor: pointer;
    }
    .hint {
      font-size: 0.77rem;
      color: var(--text-muted);
      margin-top: 4px;
    }
    .divider {
      border: none;
      border-top: 1px solid var(--border);
      margin: 18px 0;
    }
    .meta-box {
      background: var(--surface-soft);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px;
      font-size: 0.8rem;
      color: #475569;
    }
    .meta-box div { margin-bottom: 5px; }
    .meta-box div:last-child { margin-bottom: 0; }
    .meta-box code {
      background: #e2e8f0;
      padding: 1px 5px;
      border-radius: 5px;
      font-size: 0.78rem;
      color: #0f172a;
    }

    /* 主畫面 */
    .main {
      padding: 26px 30px 44px 30px;
      max-width: 1460px;
      width: 100%;
      margin: 0 auto;
    }
    .header-row {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: flex-start;
      gap: 10px;
      margin-bottom: 18px;
    }
    .header-row h1 {
      margin: 0 0 6px 0;
      font-size: 1.75rem;
      font-weight: 800;
    }
    .header-desc {
      margin: 0;
      color: #475569;
      font-size: 0.92rem;
    }
    .badge-stamp {
      background: #e0e7ff;
      color: #3730a3;
      padding: 6px 12px;
      border-radius: 999px;
      font-size: 0.8rem;
      font-weight: 700;
      white-space: nowrap;
    }

    /* KPI 卡片 */
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 16px;
      margin-bottom: 14px;
    }
    .kpi-card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 18px 20px;
      box-shadow: var(--shadow);
    }
    .kpi-card.up {
      border-top: 4px solid var(--up);
      background: linear-gradient(180deg, var(--up-bg) 0%, #ffffff 44%);
    }
    .kpi-card.down {
      border-top: 4px solid var(--down);
      background: linear-gradient(180deg, var(--down-bg) 0%, #ffffff 44%);
    }
    .kpi-card.neutral {
      border-top: 4px solid var(--accent);
      background: linear-gradient(180deg, var(--accent-bg) 0%, #ffffff 44%);
    }
    .kpi-label {
      font-size: 0.86rem;
      font-weight: 700;
      color: #475569;
      margin-bottom: 6px;
    }
    .kpi-value {
      font-size: 1.85rem;
      font-weight: 800;
      line-height: 1.2;
      margin-bottom: 6px;
    }
    .kpi-sub {
      font-size: 0.81rem;
      color: var(--text-muted);
      line-height: 1.45;
    }
    .text-up { color: var(--up); }
    .text-down { color: var(--down); }

    .prob-bar-bg {
      width: 100%;
      height: 8px;
      background: #e2e8f0;
      border-radius: 999px;
      overflow: hidden;
      margin: 8px 0 6px 0;
    }
    .prob-bar-fill {
      height: 100%;
      border-radius: 999px;
      transition: width 0.25s ease;
    }
    .prob-bar-fill.up { background: linear-gradient(90deg, #f87171, #dc2626); }
    .prob-bar-fill.down { background: linear-gradient(90deg, #4ade80, #16a34a); }

    /* 台指期夜盤橫幅 */
    .night-banner {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      background: var(--surface);
      border: 1px solid var(--border);
      border-left: 5px solid var(--indigo);
      border-radius: 12px;
      padding: 13px 18px;
      margin-bottom: 20px;
      box-shadow: var(--shadow);
    }
    .night-title { font-size: 0.92rem; font-weight: 700; color: #1e293b; }
    .night-metrics { font-size: 0.98rem; font-weight: 800; }
    .night-note { font-size: 0.8rem; color: var(--text-muted); width: 100%; }

    /* 圖表區 */
    .charts-grid {
      display: grid;
      grid-template-columns: 1.32fr 1fr;
      gap: 18px;
      margin-bottom: 20px;
    }
    .panel {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 18px 20px;
      box-shadow: var(--shadow);
      margin-bottom: 20px;
    }
    .charts-grid .panel { margin-bottom: 0; }
    .panel h3 {
      margin: 0 0 4px 0;
      font-size: 1.08rem;
      font-weight: 800;
    }
    .panel-note {
      font-size: 0.82rem;
      color: var(--text-muted);
      margin-bottom: 10px;
    }

    /* 表格 */
    .table-wrap {
      overflow-x: auto;
      max-height: 380px;
      border: 1px solid var(--border);
      border-radius: 10px;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 0.86rem;
    }
    th, td {
      padding: 10px 12px;
      text-align: left;
      border-bottom: 1px solid var(--border);
      white-space: nowrap;
    }
    th {
      background: var(--surface-soft);
      font-weight: 700;
      color: #334155;
      position: sticky;
      top: 0;
      z-index: 1;
    }
    tr:last-child td { border-bottom: none; }
    tr:hover td { background: #f8fafc; }

    /* 分頁 Tabs */
    .tabs-bar {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      border-bottom: 2px solid var(--border);
      margin-bottom: 16px;
    }
    .tab-btn {
      border: none;
      background: transparent;
      padding: 10px 16px;
      font-size: 0.9rem;
      font-weight: 700;
      color: var(--text-muted);
      cursor: pointer;
      border-bottom: 3px solid transparent;
      margin-bottom: -2px;
      transition: all 0.15s ease;
    }
    .tab-btn:hover { color: var(--text); }
    .tab-btn.active {
      color: var(--accent);
      border-bottom-color: var(--accent);
    }
    .tab-pane { display: none; }
    .tab-pane.active { display: block; }

    .eval-grid {
      display: grid;
      grid-template-columns: 1fr 1.15fr;
      gap: 20px;
      align-items: start;
    }

    .btn-download {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      margin-top: 12px;
      background: var(--accent);
      color: #ffffff;
      border: none;
      border-radius: 9px;
      padding: 9px 16px;
      font-size: 0.88rem;
      font-weight: 700;
      cursor: pointer;
    }
    .btn-download:hover { background: #1d4ed8; }

    .disclaimer {
      font-size: 0.8rem;
      color: var(--text-muted);
      border-top: 1px solid var(--border);
      padding-top: 14px;
      margin-top: 8px;
    }

    @media (max-width: 1120px) {
      .app-shell { grid-template-columns: 1fr; }
      .sidebar { position: static; height: auto; border-right: none; border-bottom: 1px solid var(--border); }
      .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .charts-grid, .eval-grid { grid-template-columns: 1fr; }
    }
    @media (max-width: 640px) {
      .main { padding: 16px 14px 32px 14px; }
      .kpi-grid { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <div class="app-shell">
    <!-- 左側控制側邊欄 -->
    <aside class="sidebar">
      <h2>⚙️ 模型與回測設定</h2>
      <div class="sub">富邦台50 (006208.TW)｜TSM、^SOX、台指期夜盤</div>

      <div class="control-group">
        <span class="control-label">1. 選擇預測天數</span>
        <div class="radio-stack" id="horizon-group">
          <label class="radio-btn active"><input type="radio" name="horizon" value="1" checked /> 隔日 (1 個交易日)</label>
          <label class="radio-btn"><input type="radio" name="horizon" value="5" /> 未來 5 天 (約 1 週)</label>
          <label class="radio-btn"><input type="radio" name="horizon" value="20" /> 未來 20 天 (約 1 個月)</label>
        </div>
      </div>

      <div class="control-group">
        <span class="control-label">2. 選擇機器學習模型</span>
        <div class="radio-stack" id="model-group">
          <label class="radio-btn active"><input type="radio" name="model" value="random_forest" checked /> 隨機森林 (Random Forest)</label>
          <label class="radio-btn"><input type="radio" name="model" value="logistic_regression" /> 邏輯斯回歸 (Logistic Regression)</label>
        </div>
      </div>

      <hr class="divider" />

      <div class="control-group">
        <div class="slider-header">
          <span class="control-label" style="margin:0;">看漲訊號機率門檻</span>
          <span class="slider-val" id="threshold-val">50%</span>
        </div>
        <input type="range" id="threshold-slider" min="40" max="70" step="1" value="50" />
        <div class="hint">上漲機率 ≥ 門檻時於次日滿倉持有 006208，否則空手持有現金。</div>
      </div>

      <div class="control-group">
        <div class="slider-header">
          <span class="control-label" style="margin:0;">單邊交易成本</span>
          <span class="slider-val" id="cost-val">0.10%</span>
        </div>
        <input type="range" id="cost-slider" min="0" max="0.50" step="0.02" value="0.10" />
        <div class="hint">台股 ETF 證交稅 0.1%＋手續費折讓，預設單邊 0.10%。</div>
      </div>

      <hr class="divider" />

      <div class="control-label">📅 資料與嚴格時間切分資訊</div>
      <div class="meta-box" id="sidebar-meta"></div>
    </aside>

    <!-- 右側主儀表板 -->
    <main class="main">
      <div class="header-row">
        <div>
          <h1>📈 006208 漲跌預測與回測分析</h1>
          <p class="header-desc">
            整合 <b>006208.TW（富邦台50）</b> 過去 5 年還原權息技術指標、前一日美股 <b>台積電 ADR (TSM)</b>、<b>費城半導體 (^SOX)</b> 與 <b>台股夜盤大盤（台指期夜盤 TX）</b>，採嚴格時間順序 80% 訓練 / 20% 測試回測。
          </p>
        </div>
        <div class="badge-stamp" id="generated-badge">資料更新：--</div>
      </div>

      <!-- 頂部 4 張 KPI 卡片 -->
      <section class="kpi-grid" id="kpi-grid"></section>

      <!-- 台股夜盤大盤參考橫幅 -->
      <section class="night-banner" id="night-banner"></section>

      <!-- 主視覺雙圖：累積報酬折線圖 + 特徵重要性長條圖 -->
      <section class="charts-grid">
        <div class="panel">
          <h3>📊 模型策略累積報酬 vs. 單純買進持有 (Buy &amp; Hold)</h3>
          <div class="panel-note">
            回測規則：每日收盤後依預測訊號決定次一交易日持倉（淺紅底影為持倉期間），嚴格無未來函數。
          </div>
          <div id="chart-equity" style="width:100%;height:420px;"></div>
        </div>
        <div class="panel">
          <h3>🧭 特徵重要性分析 (Feature Importance)</h3>
          <div class="panel-note" id="top3-note">影響力前三名指標：--</div>
          <div id="chart-importance" style="width:100%;height:420px;"></div>
        </div>
      </section>

      <!-- 績效指標比較表 -->
      <section class="panel" style="margin-top:20px;">
        <h3>📋 測試期績效指標比較</h3>
        <div class="table-wrap" style="max-height:none;">
          <table>
            <thead>
              <tr>
                <th>績效指標</th>
                <th id="perf-col-strat">模型策略</th>
                <th>單純買進持有 (Buy &amp; Hold)</th>
              </tr>
            </thead>
            <tbody id="perf-tbody"></tbody>
          </table>
        </div>
      </section>

      <!-- 深度分析分頁 -->
      <section class="panel">
        <div class="tabs-bar">
          <button class="tab-btn active" data-tab="tab-features">🔍 最新技術指標、美股與夜盤特徵快照</button>
          <button class="tab-btn" data-tab="tab-eval">🎯 模型分類評估與混淆矩陣</button>
          <button class="tab-btn" data-tab="tab-detail">📉 股價進出點、回撤走勢與回測明細</button>
        </div>

        <div class="tab-pane active" id="tab-features">
          <div class="panel-note" id="snapshot-note"></div>
          <div class="table-wrap" style="max-height:none;">
            <table>
              <thead>
                <tr>
                  <th>特徵名稱</th>
                  <th>最新數值</th>
                  <th>模型重要性佔比</th>
                </tr>
              </thead>
              <tbody id="snapshot-tbody"></tbody>
            </table>
          </div>
        </div>

        <div class="tab-pane" id="tab-eval">
          <div class="eval-grid">
            <div id="chart-cm" style="width:100%;height:340px;"></div>
            <div>
              <h4 style="margin:0 0 10px 0;">測試集詳細分類指標</h4>
              <div class="table-wrap" style="max-height:none;">
                <table>
                  <thead>
                    <tr>
                      <th>評估指標</th>
                      <th>數值</th>
                    </tr>
                  </thead>
                  <tbody id="eval-tbody"></tbody>
                </table>
              </div>
              <p class="hint" style="margin-top:10px;">
                說明：金融市場日線雜訊較高，若測試期正值單邊多頭，永遠看漲的基準準確率即等於實際上漲比例；建議同時比較準確率、ROC-AUC、夏普比率與最大回撤。
              </p>
            </div>
          </div>
        </div>

        <div class="tab-pane" id="tab-detail">
          <div id="chart-price" style="width:100%;height:380px;"></div>
          <div id="chart-drawdown" style="width:100%;height:280px;margin-top:14px;"></div>
          <h4 style="margin:18px 0 8px 0;">樣本外測試期逐日回測明細（最新日期優先）</h4>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>交易日期</th>
                  <th>006208 還原收盤</th>
                  <th>當日漲跌(%)</th>
                  <th>前日 TSM(%)</th>
                  <th>前日 ^SOX(%)</th>
                  <th>台指期夜盤(%)</th>
                  <th>RSI 14</th>
                  <th>上漲機率(%)</th>
                  <th>收盤訊號</th>
                  <th>當日部位</th>
                  <th>策略累積(%)</th>
                  <th>買進持有(%)</th>
                </tr>
              </thead>
              <tbody id="detail-tbody"></tbody>
            </table>
          </div>
          <button class="btn-download" id="btn-csv">⬇️ 下載目前回測明細 CSV</button>
        </div>
      </section>

      <div class="disclaimer">
        ⚠️ 免責聲明：本工具係基於公開歷史市場資料（Yahoo Finance 與 FinMind 期交所台指期夜盤資料）與機器學習演算法製作之量化研究與教學示範網頁，歷史回測績效不代表未來投資表現，亦不構成任何買賣建議。如需以最新盤後資料更新此頁面，請在安裝 Python 的電腦執行 <code>build_static_report.py</code> 或 <code>update_index_html.bat</code>。
      </div>
    </main>
  </div>

  <script>
    window.DASHBOARD_DATA = __DASHBOARD_JSON__;
  </script>
  <script>
    (function () {
      const DATA = window.DASHBOARD_DATA;
      const state = {
        horizon: 1,
        model: "random_forest",
        threshold: 0.50,
        costRate: 0.001,
        activeTab: "tab-features",
      };
      let latestExportRows = [];

      function fmtPct(v, signed = true, digits = 2) {
        const pct = v * 100;
        const prefix = signed && pct >= 0 ? "+" : "";
        return `${prefix}${pct.toFixed(digits)}%`;
      }

      function computeBacktest(m, threshold, costRate) {
        const oos = m.oos;
        const n = oos.dates.length;
        const etfRet = new Array(n).fill(0);
        const signal = new Array(n).fill(0);
        const position = new Array(n).fill(0);
        const turnover = new Array(n).fill(0);
        const stratDaily = new Array(n).fill(0);
        const bhDaily = new Array(n).fill(0);
        const stratEq = new Array(n).fill(1);
        const bhEq = new Array(n).fill(1);
        const stratDD = new Array(n).fill(0);
        const bhDD = new Array(n).fill(0);

        for (let i = 0; i < n; i++) {
          signal[i] = oos.prob_up[i] >= threshold ? 1 : 0;
          if (i > 0) {
            etfRet[i] = oos.close[i] / oos.close[i - 1] - 1.0;
            position[i] = signal[i - 1];
            turnover[i] = Math.abs(position[i] - position[i - 1]);
            stratDaily[i] = position[i] * etfRet[i] - turnover[i] * costRate;
            bhDaily[i] = etfRet[i] - (i === 1 ? costRate : 0);
            stratEq[i] = stratEq[i - 1] * (1 + stratDaily[i]);
            bhEq[i] = bhEq[i - 1] * (1 + bhDaily[i]);
          }
        }

        function calcStats(daily, eq, pos, trades) {
          const periods = Math.max(n - 1, 1);
          const totalRet = eq[n - 1] - 1.0;
          const annualRet = eq[n - 1] > 0 ? Math.pow(eq[n - 1], 252 / periods) - 1.0 : -1.0;
          const active = daily.slice(1);
          const mean = active.length ? active.reduce((a, b) => a + b, 0) / active.length : 0;
          let variance = 0;
          if (active.length > 1) {
            for (const x of active) variance += (x - mean) * (x - mean);
            variance /= (active.length - 1);
          }
          const std = Math.sqrt(variance);
          const annualVol = std * Math.sqrt(252);
          const sharpe = std > 1e-12 ? (mean / std) * Math.sqrt(252) : 0;

          let peak = -Infinity;
          let mdd = 0;
          const ddArr = new Array(n).fill(0);
          for (let i = 0; i < n; i++) {
            if (eq[i] > peak) peak = eq[i];
            ddArr[i] = eq[i] / peak - 1.0;
            if (ddArr[i] < mdd) mdd = ddArr[i];
          }
          const hold = pos.slice(1).reduce((a, b) => a + b, 0) / Math.max(n - 1, 1);
          return { totalRet, annualRet, annualVol, sharpe, mdd, hold, trades, ddArr };
        }

        const totalTrades = Math.round(turnover.reduce((a, b) => a + b, 0));
        const stratStats = calcStats(stratDaily, stratEq, position, totalTrades);
        const bhPos = new Array(n).fill(1);
        bhPos[0] = 0;
        const bhStats = calcStats(bhDaily, bhEq, bhPos, n > 1 ? 1 : 0);

        // 動態計算測試集分類指標與混淆矩陣
        let tn = 0, fp = 0, fn = 0, tp = 0;
        const te = m.test_eval;
        for (let i = 0; i < te.actual.length; i++) {
          const pred = te.prob_up[i] >= threshold ? 1 : 0;
          const act = te.actual[i];
          if (act === 0 && pred === 0) tn++;
          else if (act === 0 && pred === 1) fp++;
          else if (act === 1 && pred === 0) fn++;
          else tp++;
        }
        const totalEval = Math.max(tn + fp + fn + tp, 1);
        const accuracy = (tp + tn) / totalEval;
        const precision = (tp + fp) > 0 ? tp / (tp + fp) : 0;
        const recall = (tp + fn) > 0 ? tp / (tp + fn) : 0;
        const f1 = (precision + recall) > 0 ? (2 * precision * recall) / (precision + recall) : 0;

        return {
          signal,
          position,
          stratCum: stratEq.map((e) => (e - 1) * 100),
          bhCum: bhEq.map((e) => (e - 1) * 100),
          stratDD: stratStats.ddArr.map((d) => d * 100),
          bhDD: bhStats.ddArr.map((d) => d * 100),
          stratStats,
          bhStats,
          evalMetrics: { accuracy, precision, recall, f1, cm: [[tn, fp], [fn, tp]] },
        };
      }

      function renderAll() {
        const key = `${state.horizon}_${state.model}`;
        const m = DATA.models[key];
        const meta = DATA.meta;
        const bt = computeBacktest(m, state.threshold, state.costRate);

        document.getElementById("generated-badge").textContent = `靜態資料快照：${DATA.generated_at}`;

        // 側邊欄資訊
        document.getElementById("sidebar-meta").innerHTML = `
          <div><b>資料區間：</b><code>${meta.raw_start_date}</code> ~ <code>${meta.raw_end_date}</code></div>
          <div><b>夜盤來源：</b>${meta.tx_night_source}</div>
          <div><b>訓練集 (前 80%)：</b><code>${m.train_start}</code> ~ <code>${m.train_end}</code>（${m.train_samples} 筆）</div>
          <div><b>測試集 (後 20%)：</b><code>${m.test_start}</code> ~ <code>${m.test_end}</code>（${m.test_samples} 筆）</div>
          <div><b>最新台股日：</b><code>${meta.latest_tw_date}</code>（收盤 ${meta.latest_close.toFixed(2)}）</div>
          <div><b>對齊美股 / 夜盤：</b><code>${meta.latest_us_date}</code> / <code>${meta.latest_tx_night_aligned_date}</code></div>
          ${m.embargo_samples > 0 ? `<div class="hint" style="margin-top:6px;">註：多日預測已自動於訓練集尾端保留 ${m.embargo_samples} 筆隔離區（Embargo），避免跨期資料洩漏。</div>` : ""}
        `;

        // 頂部 KPI 卡片
        const isUp = m.next_prob_up >= state.threshold;
        const probPct = m.next_prob_up * 100;
        const dirText = isUp ? "▲ 看漲（偏多）" : "▼ 看跌（觀望）";
        const horizonTitle = state.horizon === 1 ? "下一個交易日預測方向" : `未來 ${state.horizon} 個交易日預測方向`;
        const stratPct = bt.stratStats.totalRet * 100;
        const bhPct = bt.bhStats.totalRet * 100;
        const alphaPct = stratPct - bhPct;
        const rocStr = m.roc_auc !== null ? m.roc_auc.toFixed(3) : "N/A";

        document.getElementById("kpi-grid").innerHTML = `
          <div class="kpi-card ${isUp ? "up" : "down"}">
            <div class="kpi-label">${horizonTitle}</div>
            <div class="kpi-value ${isUp ? "text-up" : "text-down"}">${dirText}</div>
            <div class="kpi-sub">
              基準日：<b>${meta.latest_tw_date}</b>（收盤 ${meta.latest_close.toFixed(2)}）<br>
              對齊美股 <b>${meta.latest_us_date}</b>｜夜盤 <b>${meta.latest_tx_night_aligned_date}</b>
            </div>
          </div>
          <div class="kpi-card ${isUp ? "up" : "down"}">
            <div class="kpi-label">模型預測上漲機率</div>
            <div class="kpi-value ${isUp ? "text-up" : "text-down"}">${probPct.toFixed(1)}%</div>
            <div class="prob-bar-bg">
              <div class="prob-bar-fill ${isUp ? "up" : "down"}" style="width:${Math.min(Math.max(probPct, 0), 100).toFixed(1)}%"></div>
            </div>
            <div class="kpi-sub">
              門檻設定：<b>${Math.round(state.threshold * 100)}%</b>｜下跌機率：${(100 - probPct).toFixed(1)}%
            </div>
          </div>
          <div class="kpi-card neutral">
            <div class="kpi-label">測試集準確率 (Accuracy)</div>
            <div class="kpi-value">${(bt.evalMetrics.accuracy * 100).toFixed(1)}%</div>
            <div class="kpi-sub">
              測試樣本：${m.test_samples} 筆｜ROC-AUC：<b>${rocStr}</b><br>
              測試期實際上漲比例：${(m.baseline_up_rate * 100).toFixed(1)}%
            </div>
          </div>
          <div class="kpi-card neutral">
            <div class="kpi-label">模型策略累積報酬（測試期）</div>
            <div class="kpi-value ${stratPct >= 0 ? "text-up" : "text-down"}">${stratPct >= 0 ? "+" : ""}${stratPct.toFixed(2)}%</div>
            <div class="kpi-sub">
              買進持有 (Buy &amp; Hold)：<b>${bhPct >= 0 ? "+" : ""}${bhPct.toFixed(2)}%</b><br>
              超額報酬：<b class="${alphaPct >= 0 ? "text-up" : "text-down"}">${alphaPct >= 0 ? "+" : ""}${alphaPct.toFixed(2)}%</b>（單邊成本 ${(state.costRate * 100).toFixed(2)}%）
            </div>
          </div>
        `;

        // 台股夜盤大盤參考橫幅
        const snap = meta.night_snapshot;
        const nightUp = snap.ret >= 0;
        const alignedNight = meta.latest_features["TX_Night_Ret"] * 100;
        const isNewer = snap.business_date > meta.latest_tx_night_aligned_date;
        const newerNote = isNewer
          ? `（最新一期夜盤歸屬營業日 ${snap.business_date} 較 006208 最新日線更新，同步呈現供次日開盤前參考；模型特徵輸入維持嚴格對齊 ${meta.latest_tx_night_aligned_date} 夜盤 ${alignedNight >= 0 ? "+" : ""}${alignedNight.toFixed(2)}% 以避免未來函數。）`
          : `（已直接作為模型最新一期輸入特徵，對應台股基準日 ${meta.latest_tw_date} 收盤前 05:00 結束之夜盤。）`;

        document.getElementById("night-banner").innerHTML = `
          <div class="night-title">🌙 台股夜盤大盤參考｜${snap.source}（合約 ${snap.contract_date}｜歸屬營業日 ${snap.business_date}）</div>
          <div class="night-metrics ${nightUp ? "text-up" : "text-down"}">
            夜盤收盤 ${snap.close.toLocaleString("zh-TW", { maximumFractionDigits: 0 })}｜${nightUp ? "▲" : "▼"} ${snap.spread >= 0 ? "+" : ""}${snap.spread.toLocaleString("zh-TW", { maximumFractionDigits: 0 })} 點 (${fmtPct(snap.ret)})
          </div>
          <div class="night-note">
            模型對齊基準夜盤（${meta.latest_tx_night_aligned_date}）：<b class="${alignedNight >= 0 ? "text-up" : "text-down"}">${alignedNight >= 0 ? "+" : ""}${alignedNight.toFixed(2)}%</b> ${newerNote}
          </div>
        `;

        // Top 3 特徵摘要
        const top3 = m.feature_importance.slice(0, 3).map((r) => r.label).join("、");
        document.getElementById("top3-note").innerHTML = `目前影響力前三名指標：<b>${top3}</b>`;

        // 績效表
        const shortModelName = m.model_name.split(" ")[0];
        document.getElementById("perf-col-strat").textContent = `模型策略 (${shortModelName})`;
        const s = bt.stratStats;
        const b = bt.bhStats;
        document.getElementById("perf-tbody").innerHTML = [
          ["累積總報酬率", fmtPct(s.totalRet), fmtPct(b.totalRet)],
          ["年化報酬率 (CAGR)", fmtPct(s.annualRet), fmtPct(b.annualRet)],
          ["年化波動率", fmtPct(s.annualVol, false), fmtPct(b.annualVol, false)],
          ["夏普比率 (無風險利率=0%)", s.sharpe.toFixed(2), b.sharpe.toFixed(2)],
          ["最大回撤 (Max Drawdown)", fmtPct(s.mdd, false), fmtPct(b.mdd, false)],
          ["市場持倉天數比例", `${(s.hold * 100).toFixed(1)}%`, `${(b.hold * 100).toFixed(1)}%`],
          ["總交易次數 (買進+賣出)", `${s.trades} 次`, `${b.trades} 次`],
        ].map((r) => `<tr><td><b>${r[0]}</b></td><td>${r[1]}</td><td>${r[2]}</td></tr>`).join("");

        // 分頁 1：最新特徵快照
        document.getElementById("snapshot-note").innerHTML =
          `以下為 <b>${meta.latest_tw_date}</b> 收盤後輸入至模型的完整特徵數值（美股對齊 <b>${meta.latest_us_date}</b>；台指期夜盤對齊歸屬營業日 <b>${meta.latest_tx_night_aligned_date}</b>）：`;
        const impMap = {};
        for (const r of m.feature_importance) impMap[r.feature] = r.importance_pct;
        document.getElementById("snapshot-tbody").innerHTML = meta.feature_order.map((col) => {
          const val = meta.latest_features[col];
          const fmtVal = col === "RSI_14" ? val.toFixed(2) : fmtPct(val);
          return `<tr><td>${meta.feature_labels[col]}</td><td><b>${fmtVal}</b></td><td>${(impMap[col] || 0).toFixed(1)}%</td></tr>`;
        }).join("");

        // 分頁 2：分類評估指標
        const ev = bt.evalMetrics;
        document.getElementById("eval-tbody").innerHTML = [
          ["準確率 (Accuracy)", `${(ev.accuracy * 100).toFixed(2)}%`],
          ["精確率 (Precision - 預測上漲命中率)", `${(ev.precision * 100).toFixed(2)}%`],
          ["召回率 (Recall - 實際上漲捕捉率)", `${(ev.recall * 100).toFixed(2)}%`],
          ["F1 分數 (F1-Score)", `${(ev.f1 * 100).toFixed(2)}%`],
          ["ROC-AUC", m.roc_auc !== null ? m.roc_auc.toFixed(4) : "N/A"],
          ["測試期實際上漲基準比例", `${(m.baseline_up_rate * 100).toFixed(2)}%`],
        ].map((r) => `<tr><td>${r[0]}</td><td><b>${r[1]}</b></td></tr>`).join("");

        // 分頁 3：逐日明細表與 CSV 資料準備
        const oos = m.oos;
        latestExportRows = [];
        const detailHtml = [];
        for (let i = oos.dates.length - 1; i >= 0; i--) {
          const row = {
            date: oos.dates[i],
            close: oos.close[i].toFixed(2),
            ret1d: (oos.ret_1d[i] * 100).toFixed(2),
            tsm: (oos.tsm_ret[i] * 100).toFixed(2),
            sox: (oos.sox_ret[i] * 100).toFixed(2),
            txNight: (oos.tx_night_ret[i] * 100).toFixed(2),
            rsi14: oos.rsi14[i].toFixed(2),
            prob: (oos.prob_up[i] * 100).toFixed(1),
            sig: bt.signal[i] === 1 ? "看漲" : "觀望",
            pos: bt.position[i] > 0.5 ? "持倉" : "空手",
            sCum: bt.stratCum[i].toFixed(2),
            bCum: bt.bhCum[i].toFixed(2),
          };
          latestExportRows.push(row);
          detailHtml.push(`<tr>
            <td>${row.date}</td><td>${row.close}</td><td>${row.ret1d}%</td>
            <td>${row.tsm}%</td><td>${row.sox}%</td><td>${row.txNight}%</td>
            <td>${row.rsi14}</td><td>${row.prob}%</td><td>${row.sig}</td>
            <td>${row.pos}</td><td><b>${row.sCum}%</b></td><td>${row.bCum}%</td>
          </tr>`);
        }
        document.getElementById("detail-tbody").innerHTML = detailHtml.join("");

        renderCharts(m, bt, shortModelName);
      }

      function renderCharts(m, bt, shortModelName) {
        if (typeof Plotly === "undefined") return;
        const oos = m.oos;
        const config = { responsive: true, displaylogo: false };

        // 1. 累積報酬比較折線圖（含持倉區間底影）
        const shapes = [];
        let startIdx = null;
        for (let i = 0; i < bt.position.length; i++) {
          const active = bt.position[i] > 0.5;
          if (active && startIdx === null) startIdx = i;
          else if (!active && startIdx !== null) {
            shapes.push({
              type: "rect", xref: "x", yref: "paper",
              x0: oos.dates[Math.max(startIdx - 1, 0)], x1: oos.dates[i - 1],
              y0: 0, y1: 1, fillcolor: "rgba(220,38,38,0.06)", line: { width: 0 }, layer: "below",
            });
            startIdx = null;
          }
        }
        if (startIdx !== null) {
          shapes.push({
            type: "rect", xref: "x", yref: "paper",
            x0: oos.dates[Math.max(startIdx - 1, 0)], x1: oos.dates[oos.dates.length - 1],
            y0: 0, y1: 1, fillcolor: "rgba(220,38,38,0.06)", line: { width: 0 }, layer: "below",
          });
        }

        const customStrat = oos.dates.map((_, i) => [
          bt.position[i] > 0.5 ? "持倉 (買進 006208)" : "空手 (持有現金)",
          (oos.prob_up[i] * 100).toFixed(1),
        ]);

        Plotly.react("chart-equity", [
          {
            x: oos.dates, y: bt.stratCum, mode: "lines",
            name: `模型策略 (${shortModelName})`,
            line: { color: "#dc2626", width: 2.8 },
            customdata: customStrat,
            hovertemplate: "<b>%{x}</b><br>模型策略累積報酬：<b>%{y:+.2f}%</b><br>當日部位：%{customdata[0]}<br>收盤上漲機率：%{customdata[1]}%<extra></extra>",
          },
          {
            x: oos.dates, y: bt.bhCum, mode: "lines",
            name: "單純買進持有 (Buy & Hold)",
            line: { color: "#2563eb", width: 2.3, dash: "dot" },
            hovertemplate: "<b>%{x}</b><br>買進持有累積報酬：<b>%{y:+.2f}%</b><extra></extra>",
          },
        ], {
          xaxis: { title: "交易日期" },
          yaxis: { title: "累積報酬率 (%)", ticksuffix: "%", zeroline: true, zerolinecolor: "#94a3b8" },
          hovermode: "x unified",
          shapes,
          legend: { orientation: "h", yanchor: "bottom", y: 1.02, xanchor: "right", x: 1 },
          margin: { l: 55, r: 20, t: 32, b: 42 },
          plot_bgcolor: "#ffffff",
          paper_bgcolor: "#ffffff",
        }, config);

        // 2. 特徵重要性水平長條圖
        const impAsc = [...m.feature_importance].reverse();
        const isLR = m.model_key === "logistic_regression";
        const colors = isLR
          ? impAsc.map((r) => (r.signed_coef >= 0 ? "#dc2626" : "#16a34a"))
          : impAsc.map((_, i) => `rgba(37, 99, 235, ${(0.38 + 0.62 * (i / Math.max(impAsc.length - 1, 1))).toFixed(2)})`);
        const maxImp = Math.max(...impAsc.map((r) => r.importance_pct), 20);

        Plotly.react("chart-importance", [{
          type: "bar",
          orientation: "h",
          x: impAsc.map((r) => r.importance_pct),
          y: impAsc.map((r) => r.label),
          marker: { color: colors },
          text: impAsc.map((r) => `${r.importance_pct.toFixed(1)}%`),
          textposition: "outside",
          customdata: impAsc.map((r) => [r.signed_coef === null ? "" : (r.signed_coef >= 0 ? "+" : "") + r.signed_coef.toFixed(4), r.direction]),
          hovertemplate: isLR
            ? "<b>%{y}</b><br>相對影響力佔比：<b>%{x:.1f}%</b><br>標準化係數：%{customdata[0]} (%{customdata[1]})<extra></extra>"
            : "<b>%{y}</b><br>特徵重要性佔比：<b>%{x:.1f}%</b><extra></extra>",
        }], {
          title: {
            text: isLR ? "邏輯斯回歸（紅＝正向偏多、綠＝負向偏空）" : "隨機森林 Gini 重要度佔比",
            font: { size: 13, color: "#475569" },
          },
          xaxis: { title: "重要性佔比 (%)", range: [0, maxImp * 1.24], ticksuffix: "%" },
          yaxis: { automargin: true },
          margin: { l: 10, r: 30, t: 36, b: 42 },
          plot_bgcolor: "#ffffff",
          paper_bgcolor: "#ffffff",
        }, config);

        // 3. 混淆矩陣
        const cm = bt.evalMetrics.cm;
        const tot = Math.max(cm[0][0] + cm[0][1] + cm[1][0] + cm[1][1], 1);
        const cmText = cm.map((row) => row.map((v) => `${v} 筆<br>(${(v / tot * 100).toFixed(1)}%)`));
        Plotly.react("chart-cm", [{
          type: "heatmap",
          z: cm,
          x: ["預測下跌/持平 (0)", "預測上漲 (1)"],
          y: ["實際下跌/持平 (0)", "實際上漲 (1)"],
          text: cmText,
          texttemplate: "%{text}",
          textfont: { size: 14 },
          colorscale: "Blues",
          showscale: false,
          hovertemplate: "%{y} / %{x}<br>樣本數：%{z} 筆<extra></extra>",
        }], {
          title: { text: "測試集混淆矩陣 (Confusion Matrix)", font: { size: 15 } },
          yaxis: { autorange: "reversed", automargin: true },
          margin: { l: 10, r: 20, t: 45, b: 40 },
          paper_bgcolor: "#ffffff",
        }, config);

        // 4. 股價、均線與買賣進出點
        const buyX = [], buyY = [], sellX = [], sellY = [];
        for (let i = 1; i < bt.position.length; i++) {
          const diff = bt.position[i] - bt.position[i - 1];
          if (diff > 0.5) { buyX.push(oos.dates[i]); buyY.push(oos.close[i]); }
          else if (diff < -0.5) { sellX.push(oos.dates[i]); sellY.push(oos.close[i]); }
        }
        const priceTraces = [
          { x: oos.dates, y: oos.close, mode: "lines", name: "006208 還原收盤價", line: { color: "#0f172a", width: 2.2 } },
          { x: oos.dates, y: oos.ma5, mode: "lines", name: "MA5", line: { color: "#f59e0b", width: 1.2 }, opacity: 0.8 },
          { x: oos.dates, y: oos.ma20, mode: "lines", name: "MA20", line: { color: "#2563eb", width: 1.3 }, opacity: 0.8 },
          { x: oos.dates, y: oos.ma60, mode: "lines", name: "MA60", line: { color: "#7c3aed", width: 1.4 }, opacity: 0.8 },
        ];
        if (buyX.length) priceTraces.push({ x: buyX, y: buyY, mode: "markers", name: "策略進場買進", marker: { symbol: "triangle-up", size: 11, color: "#dc2626" } });
        if (sellX.length) priceTraces.push({ x: sellX, y: sellY, mode: "markers", name: "策略退場空手", marker: { symbol: "triangle-down", size: 11, color: "#16a34a" } });

        Plotly.react("chart-price", priceTraces, {
          title: { text: "006208 測試期股價走勢、均線與策略進出點", font: { size: 15 } },
          xaxis: { title: "交易日期" },
          yaxis: { title: "還原權息價格 (TWD)" },
          hovermode: "x unified",
          legend: { orientation: "h", yanchor: "bottom", y: 1.02, xanchor: "right", x: 1 },
          margin: { l: 55, r: 20, t: 52, b: 40 },
          plot_bgcolor: "#ffffff",
          paper_bgcolor: "#ffffff",
        }, config);

        // 5. 最大回撤走勢圖
        Plotly.react("chart-drawdown", [
          { x: oos.dates, y: bt.stratDD, mode: "lines", name: "模型策略回撤", fill: "tozeroy", fillcolor: "rgba(220,38,38,0.14)", line: { color: "#dc2626", width: 1.8 } },
          { x: oos.dates, y: bt.bhDD, mode: "lines", name: "買進持有回撤", fill: "tozeroy", fillcolor: "rgba(37,99,235,0.10)", line: { color: "#2563eb", width: 1.6, dash: "dot" } },
        ], {
          title: { text: "最大回撤走勢 (Underwater Chart)", font: { size: 15 } },
          xaxis: { title: "交易日期" },
          yaxis: { title: "自高點回落 (%)", ticksuffix: "%" },
          hovermode: "x unified",
          legend: { orientation: "h", yanchor: "bottom", y: 1.02, xanchor: "right", x: 1 },
          margin: { l: 55, r: 20, t: 50, b: 40 },
          plot_bgcolor: "#ffffff",
          paper_bgcolor: "#ffffff",
        }, config);
      }

      function bindControls() {
        document.querySelectorAll('input[name="horizon"]').forEach((el) => {
          el.addEventListener("change", () => {
            state.horizon = Number(el.value);
            document.querySelectorAll("#horizon-group .radio-btn").forEach((lbl) => lbl.classList.remove("active"));
            el.closest(".radio-btn").classList.add("active");
            renderAll();
          });
        });

        document.querySelectorAll('input[name="model"]').forEach((el) => {
          el.addEventListener("change", () => {
            state.model = el.value;
            document.querySelectorAll("#model-group .radio-btn").forEach((lbl) => lbl.classList.remove("active"));
            el.closest(".radio-btn").classList.add("active");
            renderAll();
          });
        });

        const thSlider = document.getElementById("threshold-slider");
        thSlider.addEventListener("input", () => {
          state.threshold = Number(thSlider.value) / 100;
          document.getElementById("threshold-val").textContent = `${thSlider.value}%`;
          renderAll();
        });

        const costSlider = document.getElementById("cost-slider");
        costSlider.addEventListener("input", () => {
          state.costRate = Number(costSlider.value) / 100;
          document.getElementById("cost-val").textContent = `${Number(costSlider.value).toFixed(2)}%`;
          renderAll();
        });

        document.querySelectorAll(".tab-btn").forEach((btn) => {
          btn.addEventListener("click", () => {
            const target = btn.getAttribute("data-tab");
            state.activeTab = target;
            document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
            document.querySelectorAll(".tab-pane").forEach((p) => p.classList.remove("active"));
            btn.classList.add("active");
            document.getElementById(target).classList.add("active");
            if (typeof Plotly !== "undefined") {
              setTimeout(() => {
                ["chart-cm", "chart-price", "chart-drawdown"].forEach((id) => {
                  const el = document.getElementById(id);
                  if (el && el.data) Plotly.Plots.resize(el);
                });
              }, 30);
            }
          });
        });

        document.getElementById("btn-csv").addEventListener("click", () => {
          const header = ["交易日期","006208還原收盤價","當日漲跌幅(%)","前一日TSM(%)","前一日^SOX(%)","台指期夜盤(%)","RSI14","收盤預測上漲機率(%)","收盤預測訊號","當日持倉狀態","策略累積報酬(%)","買進持有累積報酬(%)"];
          const lines = [header.join(",")];
          for (const r of latestExportRows) {
            lines.push([r.date,r.close,r.ret1d,r.tsm,r.sox,r.txNight,r.rsi14,r.prob,r.sig,r.pos,r.sCum,r.bCum].join(","));
          }
          const blob = new Blob(["\uFEFF" + lines.join("\n")], { type: "text/csv;charset=utf-8;" });
          const url = URL.createObjectURL(blob);
          const a = document.createElement("a");
          a.href = url;
          a.download = `006208_backtest_${state.model}_h${state.horizon}.csv`;
          a.click();
          URL.revokeObjectURL(url);
        });
      }

      window.initDashboard = function () {
        renderAll();
      };

      bindControls();
      renderAll();
    })();
  </script>
</body>
</html>
"""


def generate_static_html(
    dataset: MarketDataset | None = None,
    output_path: Path = OUTPUT_HTML,
) -> Path:
    """抓取最新資料（或重用既有 dataset），計算 6 組模型並輸出獨立互動網頁 index.html。"""
    if dataset is None:
        dataset = fetch_and_build_features(period="5y")

    _copy_offline_plotly()
    payload = build_payload(dataset)
    json_str = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html_content = HTML_TEMPLATE.replace("__DASHBOARD_JSON__", json_str)
    output_path.write_text(html_content, encoding="utf-8")
    return output_path


if __name__ == "__main__":
    out = generate_static_html()
    size_kb = out.stat().st_size / 1024.0
    print(f"已成功產生獨立互動網頁：{out} ({size_kb:.1f} KB)")
