"""
將 006208 漲跌預測與回測結果（6 組模型 × 預測天數）匯出為可獨立開啟的
單頁互動式繁體中文網頁 `index.html`（整合 Firebase Google 一鍵登入 + Firestore 預測編輯與留言區），
可直接上傳至 GitHub Pages 使用。
"""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import re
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

DEFAULT_FIREBASE_CONFIG_BLOCK = """// =========================================================================
    // 【請在這裡貼上你自己的管理者 Gmail 與 Firebase Config 設定值】
    // 取得位置：Firebase Console -> 專案設定 (齒輪) -> 您的應用程式 (網頁 </>)
    // =========================================================================
    const ADMIN_EMAIL = "我的信箱@gmail.com"; // ← 請改成你的管理者 Gmail（只有此帳號登入看得到編輯面板與管理按鈕）

    const FIREBASE_CONFIG = {
      apiKey: "請貼上你的_apiKey",
      authDomain: "請貼上你的_authDomain",
      projectId: "請貼上你的_projectId",
      storageBucket: "請貼上你的_storageBucket",
      messagingSenderId: "請貼上你的_messagingSenderId",
      appId: "請貼上你的_appId"
    };
    // ========================================================================="""

CONFIG_START_MARKER = "<!-- FIREBASE_CONFIG_START -->"
CONFIG_END_MARKER = "<!-- FIREBASE_CONFIG_END -->"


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


def _extract_existing_firebase_config(output_path: Path) -> str | None:
    """若 index.html 已存在且使用者已填入自己的 Firebase 設定，重產報表時自動保留。"""
    if not output_path.exists():
        return None
    try:
        existing = output_path.read_text(encoding="utf-8")
        pattern = (
            re.escape(CONFIG_START_MARKER)
            + r"\s*<script>\s*(.*?)\s*</script>\s*"
            + re.escape(CONFIG_END_MARKER)
        )
        match = re.search(pattern, existing, re.S)
        if match:
            block = match.group(1).strip()
            if "請貼上你的_apiKey" not in block and "FIREBASE_CONFIG" in block:
                return block
    except Exception:
        pass
    return None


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

  <!-- FIREBASE_CONFIG_START -->
  <script>
    __FIREBASE_CONFIG_BLOCK__
  </script>
  <!-- FIREBASE_CONFIG_END -->

  <!-- Plotly 互動圖表庫（優先 CDN，離線自動降級本地 assets/plotly.min.js） -->
  <script
    src="https://cdn.plot.ly/plotly-2.35.2.min.js"
    onerror="var s=document.createElement('script');s.src='./assets/plotly.min.js';s.onload=function(){window.initDashboard&&window.initDashboard();};document.head.appendChild(s);"
  ></script>

  <!-- Google Firebase v10 SDK（Compat 版相容 GitHub Pages HTTPS 與靜態網頁環境） -->
  <script src="https://www.gstatic.com/firebasejs/10.14.1/firebase-app-compat.js"></script>
  <script src="https://www.gstatic.com/firebasejs/10.14.1/firebase-auth-compat.js"></script>
  <script src="https://www.gstatic.com/firebasejs/10.14.1/firebase-firestore-compat.js"></script>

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
      --flat: #2563eb;
      --flat-bg: #eff6ff;
      --accent: #2563eb;
      --accent-bg: #eff6ff;
      --indigo: #6366f1;
      --amber: #d97706;
      --amber-bg: #fffbeb;
      --shadow: 0 2px 10px rgba(15, 23, 42, 0.06);
      --radius: 14px;
    }

    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft JhengHei", "PingFang TC", "Noto Sans TC", sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.55;
    }

    /* 頂部固定導覽列 */
    .topbar {
      position: sticky;
      top: 0;
      z-index: 40;
      background: rgba(255, 255, 255, 0.95);
      backdrop-filter: blur(8px);
      border-bottom: 1px solid var(--border);
      padding: 10px 24px;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
    }
    .topbar-brand {
      display: flex;
      align-items: center;
      gap: 10px;
      font-weight: 800;
      font-size: 1.02rem;
      color: var(--text);
    }
    .topbar-nav {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 6px;
    }
    .nav-link {
      text-decoration: none;
      color: #475569;
      font-size: 0.85rem;
      font-weight: 700;
      padding: 6px 11px;
      border-radius: 8px;
      transition: background 0.15s ease, color 0.15s ease;
    }
    .nav-link:hover { background: #f1f5f9; color: var(--accent); }
    .auth-actions {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
    }

    /* 按鈕樣式 */
    .btn {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 7px;
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--text);
      border-radius: 9px;
      padding: 7px 14px;
      font-size: 0.84rem;
      font-weight: 700;
      cursor: pointer;
      transition: all 0.15s ease;
      font-family: inherit;
    }
    .btn:hover { background: #f8fafc; border-color: #cbd5e1; }
    .btn-primary {
      background: var(--accent);
      border-color: var(--accent);
      color: #ffffff;
    }
    .btn-primary:hover { background: #1d4ed8; border-color: #1d4ed8; }
    .btn-google {
      background: #ffffff;
      border: 1.5px solid #cbd5e1;
      color: #1e293b;
      box-shadow: 0 1px 3px rgba(15, 23, 42, 0.08);
      padding: 8px 15px;
    }
    .btn-google:hover {
      background: #f8fafc;
      border-color: #94a3b8;
      box-shadow: 0 2px 6px rgba(15, 23, 42, 0.12);
    }
    .btn-danger {
      background: #fee2e2;
      border-color: #fecaca;
      color: #b91c1c;
    }
    .btn-danger:hover { background: #fecaca; }
    .btn-sm { padding: 4px 10px; font-size: 0.78rem; border-radius: 7px; }
    .btn:disabled { opacity: 0.55; cursor: not-allowed; }

    /* 使用者頭像與狀態徽章 */
    .avatar {
      width: 28px;
      height: 28px;
      border-radius: 50%;
      object-fit: cover;
      border: 1.5px solid #e2e8f0;
      flex-shrink: 0;
      background: #e2e8f0;
    }
    .avatar-lg { width: 36px; height: 36px; }
    .avatar-fallback {
      width: 28px;
      height: 28px;
      border-radius: 50%;
      background: #2563eb;
      color: #ffffff;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      font-size: 0.78rem;
      font-weight: 800;
      flex-shrink: 0;
    }
    .avatar-fallback.lg { width: 36px; height: 36px; font-size: 0.92rem; }
    .user-chip {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 4px 12px 4px 5px;
      border-radius: 999px;
      font-size: 0.82rem;
      font-weight: 700;
      background: #eff6ff;
      color: #1e40af;
      border: 1px solid #bfdbfe;
    }
    .user-chip.admin {
      background: #fef3c7;
      color: #92400e;
      border-color: #fcd34d;
    }

    .app-shell {
      display: grid;
      grid-template-columns: 300px 1fr;
      min-height: calc(100vh - 56px);
    }

    /* 側邊欄 */
    .sidebar {
      background: var(--surface);
      border-right: 1px solid var(--border);
      padding: 22px 20px;
      position: sticky;
      top: 56px;
      height: calc(100vh - 56px);
      overflow-y: auto;
    }
    .sidebar h2 { margin: 0 0 4px 0; font-size: 1.15rem; font-weight: 800; }
    .sidebar .sub { font-size: 0.81rem; color: var(--text-muted); margin-bottom: 16px; }
    .control-group { margin-bottom: 16px; }
    .control-label {
      display: block;
      font-size: 0.85rem;
      font-weight: 700;
      color: #334155;
      margin-bottom: 7px;
    }
    .radio-stack { display: flex; flex-direction: column; gap: 6px; }
    .radio-btn {
      display: flex;
      align-items: center;
      gap: 9px;
      padding: 8px 11px;
      border: 1.5px solid var(--border);
      border-radius: 10px;
      cursor: pointer;
      font-size: 0.86rem;
      font-weight: 600;
      background: var(--surface);
      transition: all 0.15s ease;
    }
    .radio-btn:hover { border-color: #93c5fd; background: #f8fafc; }
    .radio-btn.active { border-color: var(--accent); background: var(--accent-bg); color: #1d4ed8; }
    .radio-btn input { margin: 0; accent-color: var(--accent); }

    .slider-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px; }
    .slider-val { font-weight: 800; color: var(--accent); font-size: 0.88rem; }
    input[type="range"] { width: 100%; accent-color: var(--accent); cursor: pointer; }
    .hint { font-size: 0.77rem; color: var(--text-muted); margin-top: 4px; }
    .divider { border: none; border-top: 1px solid var(--border); margin: 16px 0; }
    .meta-box {
      background: var(--surface-soft);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px;
      font-size: 0.79rem;
      color: #475569;
    }
    .meta-box div { margin-bottom: 5px; }
    .meta-box div:last-child { margin-bottom: 0; }
    .meta-box code {
      background: #e2e8f0;
      padding: 1px 5px;
      border-radius: 5px;
      font-size: 0.77rem;
      color: #0f172a;
    }

    /* 主畫面 */
    .main {
      padding: 24px 28px 48px 28px;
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
    .header-row h1 { margin: 0 0 6px 0; font-size: 1.7rem; font-weight: 800; }
    .header-desc { margin: 0; color: #475569; font-size: 0.91rem; }
    .badge-stamp {
      background: #e0e7ff;
      color: #3730a3;
      padding: 6px 12px;
      border-radius: 999px;
      font-size: 0.79rem;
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
    .kpi-card.up { border-top: 4px solid var(--up); background: linear-gradient(180deg, var(--up-bg) 0%, #ffffff 44%); }
    .kpi-card.down { border-top: 4px solid var(--down); background: linear-gradient(180deg, var(--down-bg) 0%, #ffffff 44%); }
    .kpi-card.neutral { border-top: 4px solid var(--accent); background: linear-gradient(180deg, var(--accent-bg) 0%, #ffffff 44%); }
    .kpi-label { font-size: 0.85rem; font-weight: 700; color: #475569; margin-bottom: 6px; }
    .kpi-value { font-size: 1.82rem; font-weight: 800; line-height: 1.2; margin-bottom: 6px; }
    .kpi-sub { font-size: 0.8rem; color: var(--text-muted); line-height: 1.45; }
    .text-up { color: var(--up); }
    .text-down { color: var(--down); }
    .text-flat { color: var(--flat); }

    .prob-bar-bg { width: 100%; height: 8px; background: #e2e8f0; border-radius: 999px; overflow: hidden; margin: 8px 0 6px 0; }
    .prob-bar-fill { height: 100%; border-radius: 999px; transition: width 0.25s ease; }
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
    .night-title { font-size: 0.91rem; font-weight: 700; color: #1e293b; }
    .night-metrics { font-size: 0.96rem; font-weight: 800; }
    .night-note { font-size: 0.79rem; color: var(--text-muted); width: 100%; }

    /* 圖表與通用面板 */
    .charts-grid { display: grid; grid-template-columns: 1.32fr 1fr; gap: 18px; margin-bottom: 20px; }
    .panel {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 20px 22px;
      box-shadow: var(--shadow);
      margin-bottom: 20px;
      scroll-margin-top: 72px;
    }
    .charts-grid .panel { margin-bottom: 0; }
    .panel-header {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      margin-bottom: 6px;
    }
    .panel h3 { margin: 0 0 4px 0; font-size: 1.1rem; font-weight: 800; }
    .panel-note { font-size: 0.82rem; color: var(--text-muted); margin-bottom: 12px; }

    /* 表格 */
    .table-wrap { overflow-x: auto; max-height: 380px; border: 1px solid var(--border); border-radius: 10px; }
    table { width: 100%; border-collapse: collapse; font-size: 0.85rem; }
    th, td { padding: 10px 12px; text-align: left; border-bottom: 1px solid var(--border); white-space: nowrap; }
    th { background: var(--surface-soft); font-weight: 700; color: #334155; position: sticky; top: 0; z-index: 1; }
    tr:last-child td { border-bottom: none; }
    tr:hover td { background: #f8fafc; }

    /* Tabs */
    .tabs-bar { display: flex; flex-wrap: wrap; gap: 8px; border-bottom: 2px solid var(--border); margin-bottom: 16px; }
    .tab-btn {
      border: none;
      background: transparent;
      padding: 9px 15px;
      font-size: 0.89rem;
      font-weight: 700;
      color: var(--text-muted);
      cursor: pointer;
      border-bottom: 3px solid transparent;
      margin-bottom: -2px;
      font-family: inherit;
    }
    .tab-btn:hover { color: var(--text); }
    .tab-btn.active { color: var(--accent); border-bottom-color: var(--accent); }
    .tab-pane { display: none; }
    .tab-pane.active { display: block; }
    .eval-grid { display: grid; grid-template-columns: 1fr 1.15fr; gap: 20px; align-items: start; }

    /* Firebase 尚未設定提示 */
    .fb-warning {
      background: var(--amber-bg);
      border: 1px solid #fde68a;
      border-left: 5px solid var(--amber);
      border-radius: 11px;
      padding: 12px 16px;
      font-size: 0.86rem;
      color: #78350f;
      margin-bottom: 16px;
      display: none;
    }

    /* =====================================================================
       功能 2：站長預測三週期前台展示 + 管理者編輯面板 + 歷史紀錄
       ===================================================================== */
    .prediction-cards-grid {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 16px;
      margin-bottom: 18px;
    }
    .pred-card {
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 16px 18px;
      background: var(--surface-soft);
      display: flex;
      flex-direction: column;
      gap: 8px;
    }
    .pred-card.dir-up { border-top: 4px solid var(--up); background: linear-gradient(180deg, #fff5f5 0%, #ffffff 35%); }
    .pred-card.dir-down { border-top: 4px solid var(--down); background: linear-gradient(180deg, #f0fdf4 0%, #ffffff 35%); }
    .pred-card.dir-flat { border-top: 4px solid var(--flat); background: linear-gradient(180deg, #eff6ff 0%, #ffffff 35%); }
    .pred-card.empty { border-top: 4px solid #cbd5e1; }

    .pred-card-top { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
    .period-tag {
      font-size: 0.78rem;
      font-weight: 800;
      padding: 3px 9px;
      border-radius: 999px;
      background: #e2e8f0;
      color: #334155;
    }
    .pred-date { font-size: 0.78rem; color: var(--text-muted); font-weight: 600; }
    .dir-badge {
      display: inline-flex;
      align-items: center;
      gap: 4px;
      font-size: 0.85rem;
      font-weight: 800;
      padding: 3px 10px;
      border-radius: 8px;
      width: fit-content;
    }
    .dir-badge.up { background: #fee2e2; color: #b91c1c; }
    .dir-badge.down { background: #dcfce7; color: #15803d; }
    .dir-badge.flat { background: #dbeafe; color: #1d4ed8; }
    .pred-headline { font-size: 1rem; font-weight: 800; color: var(--text); margin: 2px 0; }
    .pred-body {
      font-size: 0.86rem;
      color: #334155;
      white-space: pre-wrap;
      word-break: break-word;
      line-height: 1.6;
    }
    .pred-empty-text { font-size: 0.85rem; color: var(--text-muted); padding: 14px 0; }

    /* 管理者專屬編輯面板（預設隱藏，僅 ADMIN_EMAIL 登入後顯示） */
    .admin-panel {
      display: none;
      background: #fffbeb;
      border: 1.5px solid #fcd34d;
      border-radius: 13px;
      padding: 18px 20px;
      margin-bottom: 20px;
    }
    .admin-panel-title {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      margin-bottom: 14px;
    }
    .admin-panel-title h4 { margin: 0; font-size: 1rem; font-weight: 800; color: #92400e; }
    .form-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; }
    .form-field { display: flex; flex-direction: column; gap: 6px; }
    .form-field.full { grid-column: 1 / -1; }
    .form-field label { font-size: 0.83rem; font-weight: 700; color: #334155; }
    .input, .textarea {
      width: 100%;
      border: 1.5px solid #cbd5e1;
      border-radius: 9px;
      padding: 9px 12px;
      font-size: 0.89rem;
      font-family: inherit;
      background: #ffffff;
      color: var(--text);
      outline: none;
      transition: border-color 0.15s ease;
    }
    .input:focus, .textarea:focus { border-color: var(--accent); }
    .textarea { resize: vertical; min-height: 105px; }

    .pill-group { display: flex; flex-wrap: wrap; gap: 8px; }
    .pill-choice {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 7px 13px;
      border: 1.5px solid #cbd5e1;
      border-radius: 999px;
      background: #ffffff;
      cursor: pointer;
      font-size: 0.84rem;
      font-weight: 700;
    }
    .pill-choice input { margin: 0; accent-color: var(--accent); }
    .pill-choice.active { border-color: var(--accent); background: #eff6ff; color: #1d4ed8; }

    .history-toolbar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      margin-bottom: 12px;
    }
    .filter-pills { display: flex; flex-wrap: wrap; gap: 6px; }
    .filter-pill {
      border: 1px solid var(--border);
      background: var(--surface-soft);
      color: #475569;
      padding: 5px 12px;
      border-radius: 999px;
      font-size: 0.8rem;
      font-weight: 700;
      cursor: pointer;
      font-family: inherit;
    }
    .filter-pill.active { background: var(--accent); border-color: var(--accent); color: #ffffff; }

    .history-list { display: flex; flex-direction: column; gap: 10px; }
    .history-item {
      border: 1px solid var(--border);
      border-radius: 11px;
      padding: 13px 16px;
      background: var(--surface);
    }
    .history-item-head {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      margin-bottom: 6px;
    }
    .history-item-meta { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
    .history-item-actions { display: flex; gap: 6px; }

    /* =====================================================================
       功能 3：會員 Google 登入討論留言區
       ===================================================================== */
    .comment-compose {
      background: var(--surface-soft);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 16px 18px;
      margin-bottom: 18px;
    }
    .login-gate {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
    }
    .member-profile-row {
      display: flex;
      align-items: center;
      gap: 10px;
      margin-bottom: 12px;
    }
    .comment-list { display: flex; flex-direction: column; gap: 12px; }
    .comment-item {
      border: 1px solid var(--border);
      border-radius: 11px;
      padding: 14px 16px;
      background: var(--surface);
    }
    .comment-head {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      margin-bottom: 8px;
    }
    .comment-author { display: flex; align-items: center; gap: 9px; font-weight: 800; font-size: 0.9rem; }
    .admin-tag {
      font-size: 0.72rem;
      font-weight: 800;
      padding: 2px 7px;
      border-radius: 999px;
      background: #fef3c7;
      color: #92400e;
      border: 1px solid #fcd34d;
    }
    .self-tag {
      font-size: 0.72rem;
      font-weight: 700;
      padding: 2px 7px;
      border-radius: 999px;
      background: #eff6ff;
      color: #1d4ed8;
    }
    .comment-time { font-size: 0.77rem; color: var(--text-muted); font-weight: 500; }
    .comment-body {
      font-size: 0.89rem;
      color: #1e293b;
      white-space: pre-wrap;
      word-break: break-word;
      line-height: 1.6;
      padding-left: 37px;
    }

    .form-msg {
      font-size: 0.83rem;
      padding: 9px 11px;
      border-radius: 8px;
      margin-bottom: 12px;
      display: none;
    }
    .form-msg.error { display: block; background: #fef2f2; color: #b91c1c; border: 1px solid #fecaca; }
    .form-msg.success { display: block; background: #f0fdf4; color: #15803d; border: 1px solid #bbf7d0; }

    .toast {
      position: fixed;
      right: 22px;
      bottom: 22px;
      z-index: 120;
      background: #0f172a;
      color: #ffffff;
      padding: 11px 16px;
      border-radius: 10px;
      font-size: 0.86rem;
      font-weight: 700;
      box-shadow: 0 8px 24px rgba(15, 23, 42, 0.25);
      opacity: 0;
      transform: translateY(10px);
      pointer-events: none;
      transition: all 0.22s ease;
    }
    .toast.show { opacity: 1; transform: translateY(0); }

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
      .charts-grid, .eval-grid, .prediction-cards-grid { grid-template-columns: 1fr; }
    }
    @media (max-width: 640px) {
      .topbar { padding: 10px 14px; }
      .main { padding: 16px 14px 36px 14px; }
      .kpi-grid, .form-grid { grid-template-columns: 1fr; }
      .comment-body { padding-left: 0; }
    }
  </style>
</head>
<body>
  <!-- 頂部導覽列（含 Google 帳號一鍵登入與管理者狀態顯示） -->
  <header class="topbar">
    <div class="topbar-brand">
      <span>📈 006208 漲跌預測與回測分析</span>
    </div>
    <nav class="topbar-nav">
      <a class="nav-link" href="#section-ml">模型儀表板</a>
      <a class="nav-link" href="#section-predictions">站長預測專區</a>
      <a class="nav-link" href="#section-comments">討論留言區</a>
    </nav>
    <div class="auth-actions" id="topbar-auth"></div>
  </header>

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

    <!-- 右側主畫面 -->
    <main class="main">
      <!-- 區塊一：機器學習量化模型儀表板 -->
      <div id="section-ml">
        <div class="header-row">
          <div>
            <h1>📈 006208 漲跌預測與回測分析</h1>
            <p class="header-desc">
              整合 <b>006208.TW（富邦台50）</b> 過去 5 年還原權息技術指標、前一日美股 <b>台積電 ADR (TSM)</b>、<b>費城半導體 (^SOX)</b> 與 <b>台股夜盤大盤（台指期夜盤 TX）</b>，採嚴格時間順序 80% 訓練 / 20% 測試回測。
            </p>
          </div>
          <div class="badge-stamp" id="generated-badge">資料更新：--</div>
        </div>

        <section class="kpi-grid" id="kpi-grid"></section>
        <section class="night-banner" id="night-banner"></section>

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
            <button class="btn btn-primary" style="margin-top:12px;" id="btn-csv">⬇️ 下載目前回測明細 CSV</button>
          </div>
        </section>
      </div>

      <!-- =================================================================
           區塊二：站長預測發布與歷史紀錄（整合 Firebase Firestore）
           ================================================================= -->
      <section class="panel" id="section-predictions">
        <div class="panel-header">
          <div>
            <h3>📣 站長每日 / 每週 / 每月觀點與預測</h3>
            <div class="panel-note" style="margin-bottom:0;">
              即時同步 Firebase Firestore 雲端預測紀錄；所有人皆可瀏覽最新三週期結論與歷史紀錄，僅管理者 Google 帳號登入後顯示編輯面板。
            </div>
          </div>
        </div>

        <div class="fb-warning" id="fb-warning-pred">
          ⚠️ <b>尚未設定 Firebase 連線資訊</b>：請開啟 <code>index.html</code> 最上方的 <code>ADMIN_EMAIL</code> 與 <code>FIREBASE_CONFIG</code> 貼上你自己的設定值（詳見 <code>firebase-setup-guide.md</code>），貼上後即可啟用 Google 一鍵登入、雲端預測存檔與討論留言區。
        </div>

        <!-- 管理者專屬編輯面板（一般訪客與一般會員完全看不到） -->
        <div class="admin-panel" id="admin-panel">
          <div class="admin-panel-title">
            <h4 id="admin-form-title">🛠️ 管理者預測編輯面板（新增發布）</h4>
            <button type="button" class="btn btn-sm" id="btn-cancel-edit" style="display:none;">取消編輯模式</button>
          </div>
          <div class="form-msg" id="pred-form-msg"></div>
          <form id="prediction-form">
            <input type="hidden" id="pred-edit-id" value="" />
            <div class="form-grid">
              <div class="form-field">
                <label for="pred-date">1. 預測基準日期</label>
                <input type="date" id="pred-date" class="input" required />
              </div>

              <div class="form-field">
                <label>2. 預測週期分類</label>
                <div class="pill-group" id="pred-period-group">
                  <label class="pill-choice active"><input type="radio" name="pred-period" value="next_day" checked /> 隔日預測</label>
                  <label class="pill-choice"><input type="radio" name="pred-period" value="next_week" /> 下週預測</label>
                  <label class="pill-choice"><input type="radio" name="pred-period" value="next_month" /> 下個月預測</label>
                </div>
              </div>

              <div class="form-field">
                <label>3. 預測方向</label>
                <div class="pill-group" id="pred-dir-group">
                  <label class="pill-choice active"><input type="radio" name="pred-dir" value="看漲" checked /> 🔴 看漲</label>
                  <label class="pill-choice"><input type="radio" name="pred-dir" value="看跌" /> 🟢 看跌</label>
                  <label class="pill-choice"><input type="radio" name="pred-dir" value="盤整" /> 🔵 盤整</label>
                </div>
              </div>

              <div class="form-field">
                <label for="pred-headline">結論標題（可選填，留空將以方向為標題）</label>
                <input type="text" id="pred-headline" class="input" maxlength="80" placeholder="例：台積電 ADR 創高帶動，短線偏多看待" />
              </div>

              <div class="form-field full">
                <label for="pred-content">4. 詳細分析內容（支援多行文字）</label>
                <textarea id="pred-content" class="textarea" required maxlength="3000" placeholder="輸入技術面、美股費半/TSM、台指期夜盤觀察或操作策略重點..."></textarea>
              </div>
            </div>
            <div style="margin-top:14px;display:flex;flex-wrap:wrap;gap:10px;align-items:center;">
              <button type="submit" class="btn btn-primary" id="btn-save-prediction">💾 儲存並發布</button>
              <span class="hint" style="margin:0;">發布後前台對應區塊（隔日 / 下週 / 下個月）與歷史紀錄會即時自動更新。</span>
            </div>
          </form>
        </div>

        <!-- 前台三週期最新預測展示卡片 -->
        <div class="prediction-cards-grid" id="latest-prediction-cards">
          <div class="pred-card empty"><div class="pred-empty-text">載入中...</div></div>
          <div class="pred-card empty"><div class="pred-empty-text">載入中...</div></div>
          <div class="pred-card empty"><div class="pred-empty-text">載入中...</div></div>
        </div>

        <!-- 歷史預測紀錄（依基準日期排序檢視 / 管理者可修改或刪除） -->
        <hr class="divider" />
        <div class="history-toolbar">
          <h4 style="margin:0;font-size:0.96rem;">📜 歷史預測紀錄（依基準日期由新到舊）</h4>
          <div class="filter-pills" id="history-filter-pills">
            <button type="button" class="filter-pill active" data-filter="all">全部週期</button>
            <button type="button" class="filter-pill" data-filter="next_day">隔日預測</button>
            <button type="button" class="filter-pill" data-filter="next_week">下週預測</button>
            <button type="button" class="filter-pill" data-filter="next_month">下個月預測</button>
          </div>
        </div>
        <div class="history-list" id="prediction-history-list">
          <div class="hint">尚無歷史預測紀錄。</div>
        </div>
      </section>

      <!-- =================================================================
           區塊三：會員 Google 帳號一鍵登入討論留言區
           ================================================================= -->
      <section class="panel" id="section-comments">
        <div class="panel-header">
          <div>
            <h3>💬 討論留言區</h3>
            <div class="panel-note" style="margin-bottom:0;">
              所有訪客皆可自由瀏覽討論；使用 Google 帳號一鍵登入即可發表留言（自動帶入頭像與名稱，亦支援自訂暱稱）。
            </div>
          </div>
          <span class="hint" id="comment-count-badge" style="margin:0;font-weight:700;">共 0 則留言</span>
        </div>

        <div class="fb-warning" id="fb-warning-comment">
          ⚠️ 尚未填入 Firebase 設定值，完成設定後即可啟用 Google 一鍵登入與即時留言區。
        </div>

        <div class="comment-compose">
          <!-- 未登入訪客提示 -->
          <div id="comment-guest-gate" class="login-gate">
            <div>
              <b>想參與 006208 盤勢討論嗎？</b>
              <div class="hint" style="margin-top:2px;">一鍵使用 Google 帳號登入即可立即留言，無須另外記憶密碼。</div>
            </div>
            <button type="button" class="btn btn-google" id="btn-gate-google-login">
              <svg width="18" height="18" viewBox="0 0 48 48" aria-hidden="true">
                <path fill="#EA4335" d="M24 9.5c3.54 0 6.71 1.22 9.21 3.6l6.85-6.85C35.9 2.38 30.47 0 24 0 14.62 0 6.51 5.38 2.56 13.22l7.98 6.19C12.43 13.72 17.74 9.5 24 9.5z"/>
                <path fill="#4285F4" d="M46.98 24.55c0-1.57-.15-3.09-.38-4.55H24v9.02h12.94c-.58 2.96-2.26 5.48-4.78 7.18l7.73 6c4.51-4.18 7.09-10.36 7.09-17.65z"/>
                <path fill="#FBBC05" d="M10.53 28.59c-.48-1.45-.76-2.99-.76-4.59s.27-3.14.76-4.59l-7.98-6.19C.92 16.46 0 20.12 0 24c0 3.88.92 7.54 2.56 10.78l7.97-6.19z"/>
                <path fill="#34A853" d="M24 48c6.48 0 11.93-2.13 15.89-5.81l-7.73-6c-2.15 1.45-4.92 2.3-8.16 2.3-6.26 0-11.57-4.22-13.47-9.91l-7.98 6.19C6.51 42.62 14.62 48 24 48z"/>
              </svg>
              使用 Google 帳號登入
            </button>
          </div>

          <!-- 已登入會員留言表單 -->
          <div id="comment-member-box" style="display:none;">
            <div class="member-profile-row" id="comment-member-profile"></div>
            <div class="form-msg" id="comment-form-msg"></div>
            <form id="comment-form">
              <div class="form-grid" style="margin-bottom:10px;">
                <div class="form-field">
                  <label for="comment-nickname">顯示暱稱（預設帶入 Google 名稱，可自行修改）</label>
                  <input type="text" id="comment-nickname" class="input" maxlength="30" required placeholder="輸入顯示暱稱" />
                </div>
                <div class="form-field">
                  <label>Google 登入帳號</label>
                  <input type="text" id="comment-email-display" class="input" disabled style="background:#f1f5f9;" />
                </div>
                <div class="form-field full">
                  <label for="comment-content">留言內容</label>
                  <textarea id="comment-content" class="textarea" style="min-height:86px;" maxlength="1000" required placeholder="分享你對 006208、台積電 ADR、費半或台指期夜盤的看法..."></textarea>
                </div>
              </div>
              <button type="submit" class="btn btn-primary" id="btn-submit-comment">🚀 送出留言</button>
            </form>
          </div>
        </div>

        <!-- 即時留言列表 -->
        <div class="comment-list" id="comment-list">
          <div class="hint">載入留言中...</div>
        </div>
      </section>

      <div class="disclaimer">
        ⚠️ 免責聲明：本工具係基於公開歷史市場資料（Yahoo Finance 與 FinMind 期交所台指期夜盤資料）與機器學習演算法製作之量化研究與教學示範網頁，歷史回測績效與站長觀點均不代表未來投資表現，亦不構成任何買賣建議。
      </div>
    </main>
  </div>

  <!-- 底部浮動提示 Toast -->
  <div class="toast" id="toast"></div>

  <!-- 006208 預先計算之機器學習模型與回測資料 -->
  <script>
    window.DASHBOARD_DATA = __DASHBOARD_JSON__;
  </script>

  <!-- 1. 006208 機器學習預測與回測儀表板邏輯 -->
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

        document.getElementById("generated-badge").textContent = `模型快照：${DATA.generated_at}`;

        document.getElementById("sidebar-meta").innerHTML = `
          <div><b>資料區間：</b><code>${meta.raw_start_date}</code> ~ <code>${meta.raw_end_date}</code></div>
          <div><b>夜盤來源：</b>${meta.tx_night_source}</div>
          <div><b>訓練集 (前 80%)：</b><code>${m.train_start}</code> ~ <code>${m.train_end}</code>（${m.train_samples} 筆）</div>
          <div><b>測試集 (後 20%)：</b><code>${m.test_start}</code> ~ <code>${m.test_end}</code>（${m.test_samples} 筆）</div>
          <div><b>最新台股日：</b><code>${meta.latest_tw_date}</code>（收盤 ${meta.latest_close.toFixed(2)}）</div>
          <div><b>對齊美股 / 夜盤：</b><code>${meta.latest_us_date}</code> / <code>${meta.latest_tx_night_aligned_date}</code></div>
          ${m.embargo_samples > 0 ? `<div class="hint" style="margin-top:6px;">註：多日預測已自動於訓練集尾端保留 ${m.embargo_samples} 筆隔離區（Embargo），避免跨期資料洩漏。</div>` : ""}
        `;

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

        const top3 = m.feature_importance.slice(0, 3).map((r) => r.label).join("、");
        document.getElementById("top3-note").innerHTML = `目前影響力前三名指標：<b>${top3}</b>`;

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

        document.getElementById("snapshot-note").innerHTML =
          `以下為 <b>${meta.latest_tw_date}</b> 收盤後輸入至模型的完整特徵數值（美股對齊 <b>${meta.latest_us_date}</b>；台指期夜盤對齊歸屬營業日 <b>${meta.latest_tx_night_aligned_date}</b>）：`;
        const impMap = {};
        for (const r of m.feature_importance) impMap[r.feature] = r.importance_pct;
        document.getElementById("snapshot-tbody").innerHTML = meta.feature_order.map((col) => {
          const val = meta.latest_features[col];
          const fmtVal = col === "RSI_14" ? val.toFixed(2) : fmtPct(val);
          return `<tr><td>${meta.feature_labels[col]}</td><td><b>${fmtVal}</b></td><td>${(impMap[col] || 0).toFixed(1)}%</td></tr>`;
        }).join("");

        const ev = bt.evalMetrics;
        document.getElementById("eval-tbody").innerHTML = [
          ["準確率 (Accuracy)", `${(ev.accuracy * 100).toFixed(2)}%`],
          ["精確率 (Precision - 預測上漲命中率)", `${(ev.precision * 100).toFixed(2)}%`],
          ["召回率 (Recall - 實際上漲捕捉率)", `${(ev.recall * 100).toFixed(2)}%`],
          ["F1 分數 (F1-Score)", `${(ev.f1 * 100).toFixed(2)}%`],
          ["ROC-AUC", m.roc_auc !== null ? m.roc_auc.toFixed(4) : "N/A"],
          ["測試期實際上漲基準比例", `${(m.baseline_up_rate * 100).toFixed(2)}%`],
        ].map((r) => `<tr><td>${r[0]}</td><td><b>${r[1]}</b></td></tr>`).join("");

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

      window.initDashboard = function () { renderAll(); };
      bindControls();
      renderAll();
    })();
  </script>

  <!-- 2. Firebase Google 一鍵登入 + Firestore（管理者預測編輯 & 會員留言區） -->
  <script>
    (function () {
      const GOOGLE_ICON_SVG = `
        <svg width="17" height="17" viewBox="0 0 48 48" aria-hidden="true">
          <path fill="#EA4335" d="M24 9.5c3.54 0 6.71 1.22 9.21 3.6l6.85-6.85C35.9 2.38 30.47 0 24 0 14.62 0 6.51 5.38 2.56 13.22l7.98 6.19C12.43 13.72 17.74 9.5 24 9.5z"/>
          <path fill="#4285F4" d="M46.98 24.55c0-1.57-.15-3.09-.38-4.55H24v9.02h12.94c-.58 2.96-2.26 5.48-4.78 7.18l7.73 6c4.51-4.18 7.09-10.36 7.09-17.65z"/>
          <path fill="#FBBC05" d="M10.53 28.59c-.48-1.45-.76-2.99-.76-4.59s.27-3.14.76-4.59l-7.98-6.19C.92 16.46 0 20.12 0 24c0 3.88.92 7.54 2.56 10.78l7.97-6.19z"/>
          <path fill="#34A853" d="M24 48c6.48 0 11.93-2.13 15.89-5.81l-7.73-6c-2.15 1.45-4.92 2.3-8.16 2.3-6.26 0-11.57-4.22-13.47-9.91l-7.98 6.19C6.51 42.62 14.62 48 24 48z"/>
        </svg>
      `;

      const PERIOD_META = {
        next_day: { label: "隔日預測", icon: "📅" },
        next_week: { label: "下週預測", icon: "📆" },
        next_month: { label: "下個月預測", icon: "🗓️" },
      };

      const fbState = {
        ready: false,
        auth: null,
        db: null,
        provider: null,
        user: null,
        predictions: [],
        comments: [],
        historyFilter: "all",
      };

      // 工具函式
      function escapeHtml(str) {
        return String(str || "")
          .replace(/&/g, "&amp;")
          .replace(/</g, "&lt;")
          .replace(/>/g, "&gt;")
          .replace(/"/g, "&quot;")
          .replace(/'/g, "&#39;");
      }

      function safePhotoUrl(url) {
        if (!url || typeof url !== "string") return "";
        return /^https?:\/\//i.test(url) ? url : "";
      }

      function renderAvatarHtml(photoURL, name, large = false) {
        const safeUrl = safePhotoUrl(photoURL);
        const initial = escapeHtml((name || "G").trim().charAt(0).toUpperCase());
        if (safeUrl) {
          return `<img class="avatar ${large ? "avatar-lg" : ""}" src="${escapeHtml(safeUrl)}" alt="${escapeHtml(name)}" referrerpolicy="no-referrer" onerror="this.style.display='none'" />`;
        }
        return `<span class="avatar-fallback ${large ? "lg" : ""}">${initial}</span>`;
      }

      function todayISO() {
        const now = new Date();
        const y = now.getFullYear();
        const m = String(now.getMonth() + 1).padStart(2, "0");
        const d = String(now.getDate()).padStart(2, "0");
        return `${y}-${m}-${d}`;
      }

      function formatTimestamp(ts) {
        if (!ts) return "剛剛";
        const date = typeof ts.toDate === "function" ? ts.toDate() : new Date(ts);
        if (isNaN(date.getTime())) return "剛剛";
        const y = date.getFullYear();
        const m = String(date.getMonth() + 1).padStart(2, "0");
        const d = String(date.getDate()).padStart(2, "0");
        const hh = String(date.getHours()).padStart(2, "0");
        const mm = String(date.getMinutes()).padStart(2, "0");
        return `${y}-${m}-${d} ${hh}:${mm}`;
      }

      function showToast(msg) {
        const el = document.getElementById("toast");
        el.textContent = msg;
        el.classList.add("show");
        clearTimeout(el._timer);
        el._timer = setTimeout(() => el.classList.remove("show"), 3600);
      }

      function setFormMsg(elId, type, text) {
        const el = document.getElementById(elId);
        el.className = "form-msg" + (type ? ` ${type}` : "");
        el.textContent = text || "";
      }

      function isAdminUser(user) {
        if (!user || !user.email || typeof ADMIN_EMAIL !== "string") return false;
        const target = ADMIN_EMAIL.trim().toLowerCase();
        if (!target || target === "我的信箱@gmail.com") return false;
        return user.email.trim().toLowerCase() === target;
      }

      function translateFirebaseError(err) {
        const code = err && err.code ? err.code : "";
        const map = {
          "auth/popup-closed-by-user": "你已關閉 Google 登入視窗。",
          "auth/cancelled-popup-request": "登入視窗已取消，請再點一次。",
          "auth/popup-blocked": "瀏覽器封鎖了彈出視窗，請允許此網站開啟彈出視窗後重試。",
          "auth/unauthorized-domain": "目前網域尚未加入 Firebase 已授權網域，請至 Firebase Console → Authentication → Settings → Authorized domains 新增。",
          "auth/operation-not-allowed": "尚未在 Firebase Authentication 開啟 Google 登入方式。",
          "auth/operation-not-supported-in-this-environment": "無法在雙擊本機檔案 (file://) 下使用 Google 登入，請改由 GitHub Pages (https://) 或本機伺服器 (http://localhost:8080) 開啟！",
          "auth/network-request-failed": "網路連線失敗，請檢查網路環境。",
          "permission-denied": "權限不足：請確認 Firestore 安全規則與登入帳號權限。",
        };
        return map[code] || `操作失敗：${err && err.message ? err.message : "未知錯誤"}`;
      }

      function isFirebaseConfigured() {
        return (
          typeof firebase !== "undefined" &&
          typeof FIREBASE_CONFIG === "object" &&
          FIREBASE_CONFIG !== null &&
          FIREBASE_CONFIG.apiKey &&
          !String(FIREBASE_CONFIG.apiKey).includes("請貼上你的") &&
          FIREBASE_CONFIG.projectId &&
          !String(FIREBASE_CONFIG.projectId).includes("請貼上你的")
        );
      }

      // -------------------------------------------------------------------
      // Google 帳號一鍵登入（signInWithPopup + GoogleAuthProvider）與登出
      // -------------------------------------------------------------------
      async function handleGoogleLogin() {
        if (!fbState.ready) {
          showToast("⚠️ 請先在 index.html 最上方貼上你的 Firebase Config 設定值！");
          document.getElementById("section-predictions").scrollIntoView({ behavior: "smooth" });
          return;
        }
        try {
          const result = await fbState.auth.signInWithPopup(fbState.provider);
          const user = result.user;
          if (isAdminUser(user)) {
            showToast(`🛡️ 管理者 ${user.displayName || user.email} 登入成功！已解鎖編輯面板`);
          } else {
            showToast(`✅ 歡迎 ${user.displayName || user.email}！現在可以發表留言`);
          }
        } catch (err) {
          showToast(translateFirebaseError(err));
        }
      }

      async function handleLogout() {
        if (!fbState.auth) return;
        await fbState.auth.signOut();
        document.getElementById("comment-nickname").value = "";
        resetPredictionForm();
        showToast("👋 已登出 Google 帳號");
      }

      // -------------------------------------------------------------------
      // UI 渲染：頂部 Google 登入狀態 + 管理者編輯面板權限控制 + 留言輸入框
      // -------------------------------------------------------------------
      function renderAuthUI() {
        const user = fbState.user;
        const admin = isAdminUser(user);
        const topbar = document.getElementById("topbar-auth");

        if (!user) {
          topbar.innerHTML = `
            <button type="button" class="btn btn-google" id="btn-topbar-google-login">
              ${GOOGLE_ICON_SVG}
              使用 Google 帳號登入
            </button>
          `;
          document.getElementById("btn-topbar-google-login").addEventListener("click", handleGoogleLogin);
        } else {
          const displayName = user.displayName || (user.email || "會員").split("@")[0];
          const avatarHtml = renderAvatarHtml(user.photoURL, displayName, false);
          topbar.innerHTML = `
            <span class="user-chip ${admin ? "admin" : ""}">
              ${avatarHtml}
              <span>${admin ? "🛡️ 管理者：" : ""}${escapeHtml(displayName)}</span>
            </span>
            ${admin ? '<a class="btn btn-primary btn-sm" href="#section-predictions" style="text-decoration:none;">✏️ 編輯預測</a>' : ""}
            <button type="button" class="btn btn-sm" id="btn-logout">登出</button>
          `;
          document.getElementById("btn-logout").addEventListener("click", handleLogout);
        }

        // 嚴格權限控制：僅白名單管理者 Gmail 看得到編輯面板
        document.getElementById("admin-panel").style.display = admin ? "block" : "none";

        // 留言區狀態切換
        const guestGate = document.getElementById("comment-guest-gate");
        const memberBox = document.getElementById("comment-member-box");
        if (user) {
          guestGate.style.display = "none";
          memberBox.style.display = "block";
          const defaultName = user.displayName || (user.email || "會員").split("@")[0];
          const nickInput = document.getElementById("comment-nickname");
          if (!nickInput.value.trim()) {
            nickInput.value = defaultName;
          }
          document.getElementById("comment-email-display").value = user.email || "";
          document.getElementById("comment-member-profile").innerHTML = `
            ${renderAvatarHtml(user.photoURL, defaultName, true)}
            <div>
              <div style="font-weight:800;font-size:0.92rem;">
                ${escapeHtml(defaultName)}
                ${admin ? '<span class="admin-tag" style="margin-left:6px;">🛡️ 管理者</span>' : ""}
              </div>
              <div class="hint" style="margin:0;">已透過 Google 帳號登入（${escapeHtml(user.email || "")}）</div>
            </div>
          `;
        } else {
          guestGate.style.display = "flex";
          memberBox.style.display = "none";
        }

        renderPredictions();
        renderComments();
      }

      // -------------------------------------------------------------------
      // UI 渲染：前台三週期最新預測卡片 + 歷史預測紀錄
      // -------------------------------------------------------------------
      function dirClass(direction) {
        if (direction === "看漲") return "up";
        if (direction === "看跌") return "down";
        return "flat";
      }

      function dirArrow(direction) {
        if (direction === "看漲") return "▲";
        if (direction === "看跌") return "▼";
        return "◆";
      }

      function sortedPredictions() {
        return [...fbState.predictions].sort((a, b) => {
          const dateCmp = String(b.baseDate || "").localeCompare(String(a.baseDate || ""));
          if (dateCmp !== 0) return dateCmp;
          const ta = a.updatedAt && a.updatedAt.toMillis ? a.updatedAt.toMillis() : 0;
          const tb = b.updatedAt && b.updatedAt.toMillis ? b.updatedAt.toMillis() : 0;
          return tb - ta;
        });
      }

      function renderPredictions() {
        const list = sortedPredictions();
        const admin = isAdminUser(fbState.user);

        // 1. 三週期最新卡片
        const cardsContainer = document.getElementById("latest-prediction-cards");
        const periods = ["next_day", "next_week", "next_month"];
        cardsContainer.innerHTML = periods.map((pKey) => {
          const meta = PERIOD_META[pKey];
          const latest = list.find((item) => item.period === pKey);
          if (!latest) {
            return `
              <div class="pred-card empty">
                <div class="pred-card-top">
                  <span class="period-tag">${meta.icon} ${meta.label}</span>
                  <span class="pred-date">尚未發布</span>
                </div>
                <div class="pred-empty-text">目前尚無「${meta.label}」紀錄。</div>
              </div>
            `;
          }
          const dc = dirClass(latest.direction);
          const headline = latest.headline && latest.headline.trim() ? latest.headline : latest.direction;
          return `
            <div class="pred-card dir-${dc}">
              <div class="pred-card-top">
                <span class="period-tag">${meta.icon} ${meta.label}</span>
                <span class="pred-date">基準日：${escapeHtml(latest.baseDate)}</span>
              </div>
              <div class="dir-badge ${dc}">${dirArrow(latest.direction)} ${escapeHtml(latest.direction)}</div>
              <div class="pred-headline">${escapeHtml(headline)}</div>
              <div class="pred-body">${escapeHtml(latest.content)}</div>
            </div>
          `;
        }).join("");

        // 2. 歷史預測紀錄（依篩選條件）
        const filtered = fbState.historyFilter === "all"
          ? list
          : list.filter((item) => item.period === fbState.historyFilter);

        const histEl = document.getElementById("prediction-history-list");
        if (!filtered.length) {
          histEl.innerHTML = `<div class="hint">${fbState.ready ? "此分類目前尚無歷史預測紀錄。" : "完成 Firebase 設定後將自動顯示雲端歷史預測紀錄。"}</div>`;
          return;
        }

        histEl.innerHTML = filtered.map((item) => {
          const meta = PERIOD_META[item.period] || { label: item.period, icon: "📌" };
          const dc = dirClass(item.direction);
          const headline = item.headline && item.headline.trim() ? item.headline : item.direction;
          const adminBtns = admin ? `
            <div class="history-item-actions">
              <button type="button" class="btn btn-sm" data-edit-pred="${escapeHtml(item.id)}">✏️ 編輯</button>
              <button type="button" class="btn btn-danger btn-sm" data-del-pred="${escapeHtml(item.id)}">🗑️ 刪除</button>
            </div>
          ` : "";
          return `
            <div class="history-item">
              <div class="history-item-head">
                <div class="history-item-meta">
                  <span class="period-tag">${meta.icon} ${meta.label}</span>
                  <span class="dir-badge ${dc}" style="font-size:0.78rem;padding:2px 8px;">${dirArrow(item.direction)} ${escapeHtml(item.direction)}</span>
                  <b>${escapeHtml(headline)}</b>
                  <span class="pred-date">基準日：${escapeHtml(item.baseDate)}｜更新：${formatTimestamp(item.updatedAt || item.createdAt)}</span>
                </div>
                ${adminBtns}
              </div>
              <div class="pred-body">${escapeHtml(item.content)}</div>
            </div>
          `;
        }).join("");

        if (admin) {
          histEl.querySelectorAll("[data-edit-pred]").forEach((btn) => {
            btn.addEventListener("click", () => startEditPrediction(btn.getAttribute("data-edit-pred")));
          });
          histEl.querySelectorAll("[data-del-pred]").forEach((btn) => {
            btn.addEventListener("click", () => deletePrediction(btn.getAttribute("data-del-pred")));
          });
        }
      }

      // -------------------------------------------------------------------
      // UI 渲染：討論留言區（顯示 Google 頭像、名稱、時間；本人或管理者可刪除）
      // -------------------------------------------------------------------
      function renderComments() {
        const listEl = document.getElementById("comment-list");
        const countBadge = document.getElementById("comment-count-badge");
        const user = fbState.user;
        const admin = isAdminUser(user);

        countBadge.textContent = `共 ${fbState.comments.length} 則留言`;
        if (!fbState.comments.length) {
          listEl.innerHTML = `<div class="hint">${fbState.ready ? "目前還沒有人留言，歡迎搶頭香分享看法！" : "完成 Firebase 設定後將即時載入討論留言。"}</div>`;
          return;
        }

        listEl.innerHTML = fbState.comments.map((c) => {
          const isAuthorAdmin = c.isAdminAuthor || (
            typeof ADMIN_EMAIL === "string" &&
            c.email &&
            c.email.trim().toLowerCase() === ADMIN_EMAIL.trim().toLowerCase() &&
            ADMIN_EMAIL.trim().toLowerCase() !== "我的信箱@gmail.com"
          );
          const isOwner = Boolean(user && c.uid && user.uid === c.uid);
          const canDelete = admin || isOwner;
          const delBtn = canDelete
            ? `<button type="button" class="btn btn-danger btn-sm" data-del-comment="${escapeHtml(c.id)}">🗑️ 刪除</button>`
            : "";

          const avatarHtml = renderAvatarHtml(c.photoURL, c.nickname || "訪客", false);

          return `
            <div class="comment-item">
              <div class="comment-head">
                <div class="comment-author">
                  ${avatarHtml}
                  <span>${escapeHtml(c.nickname || "訪客")}</span>
                  ${isAuthorAdmin ? '<span class="admin-tag">🛡️ 管理者</span>' : ""}
                  ${isOwner && !isAuthorAdmin ? '<span class="self-tag">本人</span>' : ""}
                  <span class="comment-time">${formatTimestamp(c.createdAt)}</span>
                </div>
                ${delBtn}
              </div>
              <div class="comment-body">${escapeHtml(c.content)}</div>
            </div>
          `;
        }).join("");

        listEl.querySelectorAll("[data-del-comment]").forEach((btn) => {
          btn.addEventListener("click", () => deleteComment(btn.getAttribute("data-del-comment")));
        });
      }

      // -------------------------------------------------------------------
      // 管理者預測 CRUD 操作
      // -------------------------------------------------------------------
      function setRadioValue(name, value) {
        document.querySelectorAll(`input[name="${name}"]`).forEach((el) => {
          el.checked = el.value === value;
          const lbl = el.closest(".pill-choice");
          if (lbl) lbl.classList.toggle("active", el.checked);
        });
      }

      function resetPredictionForm() {
        document.getElementById("pred-edit-id").value = "";
        document.getElementById("pred-date").value = todayISO();
        setRadioValue("pred-period", "next_day");
        setRadioValue("pred-dir", "看漲");
        document.getElementById("pred-headline").value = "";
        document.getElementById("pred-content").value = "";
        document.getElementById("admin-form-title").textContent = "🛠️ 管理者預測編輯面板（新增發布）";
        document.getElementById("btn-save-prediction").textContent = "💾 儲存並發布";
        document.getElementById("btn-cancel-edit").style.display = "none";
        setFormMsg("pred-form-msg", "", "");
      }

      function startEditPrediction(id) {
        const item = fbState.predictions.find((p) => p.id === id);
        if (!item) return;
        document.getElementById("pred-edit-id").value = item.id;
        document.getElementById("pred-date").value = item.baseDate || todayISO();
        setRadioValue("pred-period", item.period || "next_day");
        setRadioValue("pred-dir", item.direction || "看漲");
        document.getElementById("pred-headline").value = item.headline || "";
        document.getElementById("pred-content").value = item.content || "";
        document.getElementById("admin-form-title").textContent = `✏️ 正在修改歷史預測（基準日：${item.baseDate}）`;
        document.getElementById("btn-save-prediction").textContent = "💾 儲存修改";
        document.getElementById("btn-cancel-edit").style.display = "inline-flex";
        setFormMsg("pred-form-msg", "", "");
        document.getElementById("admin-panel").scrollIntoView({ behavior: "smooth", block: "start" });
      }

      async function handleSavePrediction(e) {
        e.preventDefault();
        if (!fbState.ready || !isAdminUser(fbState.user)) {
          setFormMsg("pred-form-msg", "error", "僅限白名單管理者 Gmail 可儲存預測。");
          return;
        }
        const editId = document.getElementById("pred-edit-id").value.trim();
        const baseDate = document.getElementById("pred-date").value.trim();
        const periodEl = document.querySelector('input[name="pred-period"]:checked');
        const dirEl = document.querySelector('input[name="pred-dir"]:checked');
        const headline = document.getElementById("pred-headline").value.trim();
        const content = document.getElementById("pred-content").value.trim();

        if (!baseDate || !periodEl || !dirEl || !content) {
          setFormMsg("pred-form-msg", "error", "請完整填寫基準日期、週期、方向與分析內容。");
          return;
        }

        const btn = document.getElementById("btn-save-prediction");
        btn.disabled = true;
        try {
          const payload = {
            baseDate,
            period: periodEl.value,
            direction: dirEl.value,
            headline,
            content,
            authorEmail: fbState.user.email,
            updatedAt: firebase.firestore.FieldValue.serverTimestamp(),
          };
          if (editId) {
            await fbState.db.collection("predictions").doc(editId).update(payload);
            showToast("✅ 已更新歷史預測紀錄！");
          } else {
            payload.createdAt = firebase.firestore.FieldValue.serverTimestamp();
            await fbState.db.collection("predictions").add(payload);
            showToast("✅ 已儲存並發布最新預測！");
          }
          resetPredictionForm();
        } catch (err) {
          setFormMsg("pred-form-msg", "error", translateFirebaseError(err));
        } finally {
          btn.disabled = false;
        }
      }

      async function deletePrediction(id) {
        if (!fbState.ready || !isAdminUser(fbState.user)) return;
        if (!window.confirm("確定要永久刪除這筆歷史預測紀錄嗎？")) return;
        try {
          await fbState.db.collection("predictions").doc(id).delete();
          if (document.getElementById("pred-edit-id").value === id) resetPredictionForm();
          showToast("🗑️ 已刪除該筆預測紀錄");
        } catch (err) {
          showToast(translateFirebaseError(err));
        }
      }

      // -------------------------------------------------------------------
      // 留言新增與刪除（本人或管理者可刪除）
      // -------------------------------------------------------------------
      async function handleSubmitComment(e) {
        e.preventDefault();
        if (!fbState.ready || !fbState.user) {
          handleGoogleLogin();
          return;
        }
        const defaultName = fbState.user.displayName || (fbState.user.email || "會員").split("@")[0];
        const nickname = document.getElementById("comment-nickname").value.trim() || defaultName;
        const content = document.getElementById("comment-content").value.trim();
        if (!content) {
          setFormMsg("comment-form-msg", "error", "請輸入留言內容。");
          return;
        }

        const btn = document.getElementById("btn-submit-comment");
        btn.disabled = true;
        setFormMsg("comment-form-msg", "", "");
        try {
          await fbState.db.collection("comments").add({
            uid: fbState.user.uid,
            email: fbState.user.email || "",
            nickname,
            photoURL: fbState.user.photoURL || "",
            content,
            isAdminAuthor: isAdminUser(fbState.user),
            createdAt: firebase.firestore.FieldValue.serverTimestamp(),
          });
          document.getElementById("comment-content").value = "";
          showToast("💬 留言已發布！");
        } catch (err) {
          setFormMsg("comment-form-msg", "error", translateFirebaseError(err));
        } finally {
          btn.disabled = false;
        }
      }

      async function deleteComment(id) {
        if (!fbState.ready || !fbState.user) return;
        const target = fbState.comments.find((c) => c.id === id);
        const canDelete = isAdminUser(fbState.user) || (target && target.uid === fbState.user.uid);
        if (!canDelete) return;
        if (!window.confirm("確定要刪除此則留言嗎？")) return;
        try {
          await fbState.db.collection("comments").doc(id).delete();
          showToast("🗑️ 已刪除該則留言");
        } catch (err) {
          showToast(translateFirebaseError(err));
        }
      }

      // -------------------------------------------------------------------
      // 綁定事件與初始化 Firebase
      // -------------------------------------------------------------------
      function bindCommunityEvents() {
        document.getElementById("pred-date").value = todayISO();

        document.querySelectorAll('#pred-period-group input[type="radio"]').forEach((el) => {
          el.addEventListener("change", () => setRadioValue("pred-period", el.value));
        });
        document.querySelectorAll('#pred-dir-group input[type="radio"]').forEach((el) => {
          el.addEventListener("change", () => setRadioValue("pred-dir", el.value));
        });

        document.getElementById("prediction-form").addEventListener("submit", handleSavePrediction);
        document.getElementById("btn-cancel-edit").addEventListener("click", resetPredictionForm);

        document.querySelectorAll("#history-filter-pills .filter-pill").forEach((btn) => {
          btn.addEventListener("click", () => {
            fbState.historyFilter = btn.getAttribute("data-filter");
            document.querySelectorAll("#history-filter-pills .filter-pill").forEach((b) => b.classList.remove("active"));
            btn.classList.add("active");
            renderPredictions();
          });
        });

        document.getElementById("btn-gate-google-login").addEventListener("click", handleGoogleLogin);
        document.getElementById("comment-form").addEventListener("submit", handleSubmitComment);
      }

      function initFirebase() {
        bindCommunityEvents();
        renderAuthUI();

        if (!isFirebaseConfigured()) {
          document.getElementById("fb-warning-pred").style.display = "block";
          document.getElementById("fb-warning-comment").style.display = "block";
          renderPredictions();
          renderComments();
          return;
        }

        try {
          if (!firebase.apps.length) {
            firebase.initializeApp(FIREBASE_CONFIG);
          }
          fbState.auth = firebase.auth();
          fbState.db = firebase.firestore();
          fbState.provider = new firebase.auth.GoogleAuthProvider();
          fbState.provider.setCustomParameters({ prompt: "select_account" });
          fbState.ready = true;

          // 監聽 Google 登入狀態
          fbState.auth.onAuthStateChanged((user) => {
            fbState.user = user;
            renderAuthUI();
          });

          // 即時監聽管理者預測集合（predictions）
          fbState.db.collection("predictions").onSnapshot(
            (snapshot) => {
              fbState.predictions = snapshot.docs.map((doc) => ({ id: doc.id, ...doc.data() }));
              renderPredictions();
            },
            (err) => {
              document.getElementById("prediction-history-list").innerHTML =
                `<div class="hint" style="color:#b91c1c;">無法讀取預測資料：${escapeHtml(translateFirebaseError(err))}</div>`;
            }
          );

          // 即時監聽討論留言集合（comments，依建立時間由新到舊）
          fbState.db.collection("comments").orderBy("createdAt", "desc").onSnapshot(
            (snapshot) => {
              fbState.comments = snapshot.docs.map((doc) => ({ id: doc.id, ...doc.data() }));
              renderComments();
            },
            (err) => {
              document.getElementById("comment-list").innerHTML =
                `<div class="hint" style="color:#b91c1c;">無法讀取留言資料：${escapeHtml(translateFirebaseError(err))}</div>`;
            }
          );
        } catch (err) {
          document.getElementById("fb-warning-pred").style.display = "block";
          document.getElementById("fb-warning-pred").textContent =
            `⚠️ Firebase 初始化失敗：${err && err.message ? err.message : err}`;
        }
      }

      initFirebase();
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
    existing_cfg = _extract_existing_firebase_config(output_path)
    firebase_cfg_block = existing_cfg if existing_cfg else DEFAULT_FIREBASE_CONFIG_BLOCK

    payload = build_payload(dataset)
    json_str = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html_content = HTML_TEMPLATE.replace("__FIREBASE_CONFIG_BLOCK__", firebase_cfg_block)
    html_content = html_content.replace("__DASHBOARD_JSON__", json_str)
    output_path.write_text(html_content, encoding="utf-8")
    return output_path


if __name__ == "__main__":
    out = generate_static_html()
    size_kb = out.stat().st_size / 1024.0
    print(f"已成功產生獨立互動網頁：{out} ({size_kb:.1f} KB)")
