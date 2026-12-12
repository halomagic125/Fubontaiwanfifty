"""
006208 漲跌預測與回測分析 — Streamlit 本機網頁工具（繁體中文介面）
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from build_static_report import generate_static_html
from data_loader import FEATURE_LABELS, MarketDataset, fetch_and_build_features
from model_backtest import (
    HORIZON_DISPLAY_NAMES,
    MODEL_DISPLAY_NAMES,
    BacktestResult,
    ModelKey,
    run_prediction_and_backtest,
)

# ---------------------------------------------------------------------------
# 頁面設定與自訂樣式（遵循台股「紅漲綠跌」習慣）
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="006208 漲跌預測與回測分析",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .kpi-card {
        background: #ffffff;
        border: 1px solid #e5e7eb;
        border-radius: 14px;
        padding: 18px 20px;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
        height: 100%;
    }
    .kpi-card-up {
        border-top: 4px solid #dc2626;
        background: linear-gradient(180deg, #fef2f2 0%, #ffffff 42%);
    }
    .kpi-card-down {
        border-top: 4px solid #16a34a;
        background: linear-gradient(180deg, #f0fdf4 0%, #ffffff 42%);
    }
    .kpi-card-neutral {
        border-top: 4px solid #2563eb;
        background: linear-gradient(180deg, #eff6ff 0%, #ffffff 42%);
    }
    .kpi-label {
        font-size: 0.88rem;
        font-weight: 600;
        color: #475569;
        margin-bottom: 6px;
    }
    .kpi-value {
        font-size: 1.9rem;
        font-weight: 800;
        line-height: 1.2;
        margin-bottom: 6px;
        color: #0f172a;
    }
    .kpi-value-up { color: #dc2626; }
    .kpi-value-down { color: #16a34a; }
    .kpi-sub {
        font-size: 0.82rem;
        color: #64748b;
        line-height: 1.45;
    }
    .prob-bar-bg {
        width: 100%;
        height: 8px;
        background: #e2e8f0;
        border-radius: 999px;
        overflow: hidden;
        margin: 8px 0 6px 0;
    }
    .prob-bar-fill-up {
        height: 100%;
        background: linear-gradient(90deg, #f87171, #dc2626);
        border-radius: 999px;
    }
    .prob-bar-fill-down {
        height: 100%;
        background: linear-gradient(90deg, #4ade80, #16a34a);
        border-radius: 999px;
    }
    .night-banner {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 12px;
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-left: 5px solid #6366f1;
        border-radius: 12px;
        padding: 12px 18px;
        margin-top: 12px;
        margin-bottom: 6px;
    }
    .night-banner-title {
        font-size: 0.92rem;
        font-weight: 700;
        color: #1e293b;
    }
    .night-banner-metrics {
        font-size: 0.95rem;
        font-weight: 700;
    }
    .night-banner-note {
        font-size: 0.80rem;
        color: #64748b;
        width: 100%;
        margin-top: 2px;
    }
    .section-note {
        font-size: 0.86rem;
        color: #64748b;
        margin-top: -6px;
        margin-bottom: 12px;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 資料快取函式（每 1 小時自動失效，亦可在側邊欄手動刷新）
# ---------------------------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def load_market_dataset() -> MarketDataset:
    return fetch_and_build_features(period="5y")


# ---------------------------------------------------------------------------
# 圖表繪製函式
# ---------------------------------------------------------------------------
def build_equity_chart(result: BacktestResult) -> go.Figure:
    """繪製「模型策略累積報酬 vs. 單純買進持有 (Buy & Hold)」互動折線圖。"""
    oos = result.oos_df
    dates = oos.index
    strat_pct = oos["Strategy_Cum_Ret"] * 100.0
    bh_pct = oos["BuyHold_Cum_Ret"] * 100.0
    pos_label = np.where(oos["Position"] > 0.5, "持倉 (買進 006208)", "空手 (持有現金)")

    fig = go.Figure()

    # 策略累積報酬折線
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=strat_pct,
            mode="lines",
            name=f"模型策略 ({MODEL_DISPLAY_NAMES[result.model_key].split(' ')[0]})",
            line=dict(color="#dc2626", width=2.8),
            customdata=list(zip(pos_label.tolist(), (oos["Prob_Up"] * 100.0).tolist())),
            hovertemplate=(
                "<b>%{x|%Y-%m-%d}</b><br>"
                "模型策略累積報酬：<b>%{y:+.2f}%</b><br>"
                "當日部位：%{customdata[0]}<br>"
                "收盤預測上漲機率：%{customdata[1]:.1f}%<extra></extra>"
            ),
        )
    )

    # Buy & Hold 累積報酬折線
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=bh_pct,
            mode="lines",
            name="單純買進持有 (Buy & Hold)",
            line=dict(color="#2563eb", width=2.3, dash="dot"),
            hovertemplate=(
                "<b>%{x|%Y-%m-%d}</b><br>"
                "買進持有累積報酬：<b>%{y:+.2f}%</b><extra></extra>"
            ),
        )
    )

    # 零軸參考線
    fig.add_hline(y=0, line_width=1, line_dash="dash", line_color="#94a3b8")

    # 以淡色底影標記策略處於持倉的區間（由進場前一日收盤至退場日收盤）
    in_market = (oos["Position"] > 0.5).values
    start_idx = None
    for idx, active in enumerate(in_market):
        if active and start_idx is None:
            start_idx = idx
        elif not active and start_idx is not None:
            fig.add_vrect(
                x0=dates[max(start_idx - 1, 0)],
                x1=dates[idx - 1],
                fillcolor="rgba(220, 38, 38, 0.06)",
                layer="below",
                line_width=0,
            )
            start_idx = None
    if start_idx is not None:
        fig.add_vrect(
            x0=dates[max(start_idx - 1, 0)],
            x1=dates[-1],
            fillcolor="rgba(220, 38, 38, 0.06)",
            layer="below",
            line_width=0,
        )

    fig.update_layout(
        title=dict(
            text="樣本外測試期累積報酬率比較（淺紅底影為模型持倉區間）",
            font=dict(size=16),
        ),
        xaxis_title="交易日期",
        yaxis_title="累積報酬率 (%)",
        yaxis_ticksuffix="%",
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
        margin=dict(l=20, r=20, t=60, b=20),
        height=440,
        template="plotly_white",
    )
    return fig


def build_drawdown_chart(result: BacktestResult) -> go.Figure:
    """繪製策略與買進持有的歷史回撤 (Drawdown) 比較圖。"""
    oos = result.oos_df
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=oos.index,
            y=oos["Strategy_Drawdown"] * 100.0,
            mode="lines",
            name="模型策略回撤",
            fill="tozeroy",
            fillcolor="rgba(220, 38, 38, 0.14)",
            line=dict(color="#dc2626", width=1.8),
            hovertemplate="<b>%{x|%Y-%m-%d}</b><br>模型策略回撤：%{y:.2f}%<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=oos.index,
            y=oos["BuyHold_Drawdown"] * 100.0,
            mode="lines",
            name="買進持有回撤",
            fill="tozeroy",
            fillcolor="rgba(37, 99, 235, 0.10)",
            line=dict(color="#2563eb", width=1.6, dash="dot"),
            hovertemplate="<b>%{x|%Y-%m-%d}</b><br>買進持有回撤：%{y:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(
        title="最大回撤走勢 (Underwater Chart)",
        xaxis_title="交易日期",
        yaxis_title="自高點回落 (%)",
        yaxis_ticksuffix="%",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=50, b=20),
        height=300,
        template="plotly_white",
    )
    return fig


def build_feature_importance_chart(result: BacktestResult) -> go.Figure:
    """繪製特徵重要性水平長條圖（由高到低排列）。"""
    imp_df = result.feature_importance_df.sort_values("ImportancePct", ascending=True).copy()

    if result.model_key == "logistic_regression":
        colors = [
            "#dc2626" if val >= 0 else "#16a34a"
            for val in imp_df["SignedCoef"]
        ]
        hover_template = (
            "<b>%{y}</b><br>"
            "相對影響力佔比：<b>%{x:.1f}%</b><br>"
            "標準化回歸係數：%{customdata[0]:+.4f} (%{customdata[1]})<extra></extra>"
        )
        customdata = list(
            zip(imp_df["SignedCoef"].tolist(), imp_df["Direction"].tolist())
        )
        chart_title = "特徵重要性排序（邏輯斯回歸：紅＝正向偏多、綠＝負向偏空）"
    else:
        # 依重要性由淡到深呈現
        n = len(imp_df)
        colors = [
            f"rgba(37, 99, 235, {0.38 + 0.62 * (i / max(n - 1, 1)):.2f})"
            for i in range(n)
        ]
        hover_template = (
            "<b>%{y}</b><br>"
            "特徵重要性佔比：<b>%{x:.1f}%</b><extra></extra>"
        )
        customdata = None
        chart_title = "特徵重要性排序（隨機森林 Gini 重要度佔比）"

    fig = go.Figure(
        go.Bar(
            x=imp_df["ImportancePct"],
            y=imp_df["Label"],
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            text=[f"{v:.1f}%" for v in imp_df["ImportancePct"]],
            textposition="outside",
            customdata=customdata,
            hovertemplate=hover_template,
        )
    )

    max_val = float(imp_df["ImportancePct"].max()) if not imp_df.empty else 20.0
    fig.update_layout(
        title=dict(text=chart_title, font=dict(size=15)),
        xaxis_title="重要性佔比 (%)",
        xaxis=dict(range=[0, max_val * 1.22], ticksuffix="%"),
        yaxis_title="",
        margin=dict(l=10, r=30, t=55, b=20),
        height=440,
        template="plotly_white",
    )
    return fig


def build_confusion_matrix_chart(conf_mat: np.ndarray) -> go.Figure:
    """繪製繁體中文互動式混淆矩陣熱圖。"""
    labels = ["預測下跌/持平 (0)", "預測上漲 (1)"]
    y_labels = ["實際下跌/持平 (0)", "實際上漲 (1)"]

    total = int(conf_mat.sum())
    text_matrix = [
        [
            f"{conf_mat[r, c]} 筆<br>({conf_mat[r, c] / max(total, 1) * 100:.1f}%)"
            for c in range(2)
        ]
        for r in range(2)
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=conf_mat,
            x=labels,
            y=y_labels,
            text=text_matrix,
            texttemplate="%{text}",
            textfont=dict(size=14),
            colorscale="Blues",
            showscale=False,
            hovertemplate="%{y} / %{x}<br>樣本數：%{z} 筆<extra></extra>",
        )
    )
    fig.update_layout(
        title="測試集混淆矩陣 (Confusion Matrix)",
        xaxis=dict(side="bottom"),
        yaxis=dict(autorange="reversed"),
        margin=dict(l=20, r=20, t=50, b=20),
        height=340,
        template="plotly_white",
    )
    return fig


def build_price_signal_chart(result: BacktestResult) -> go.Figure:
    """繪製 006208 測試期收盤價、MA5/20/60 與策略買賣訊號點。"""
    oos = result.oos_df
    pos_diff = oos["Position"].diff().fillna(0.0)
    buy_points = oos[pos_diff > 0.5]
    sell_points = oos[pos_diff < -0.5]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=oos.index,
            y=oos["Close"],
            mode="lines",
            name="006208 還原收盤價",
            line=dict(color="#0f172a", width=2.2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=oos.index,
            y=oos["MA5"],
            mode="lines",
            name="MA5",
            line=dict(color="#f59e0b", width=1.2),
            opacity=0.8,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=oos.index,
            y=oos["MA20"],
            mode="lines",
            name="MA20",
            line=dict(color="#2563eb", width=1.3),
            opacity=0.8,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=oos.index,
            y=oos["MA60"],
            mode="lines",
            name="MA60",
            line=dict(color="#7c3aed", width=1.4),
            opacity=0.8,
        )
    )

    if not buy_points.empty:
        fig.add_trace(
            go.Scatter(
                x=buy_points.index,
                y=buy_points["Close"],
                mode="markers",
                name="策略進場買進",
                marker=dict(symbol="triangle-up", size=11, color="#dc2626"),
            )
        )
    if not sell_points.empty:
        fig.add_trace(
            go.Scatter(
                x=sell_points.index,
                y=sell_points["Close"],
                mode="markers",
                name="策略退場空手",
                marker=dict(symbol="triangle-down", size=11, color="#16a34a"),
            )
        )

    fig.update_layout(
        title="006208 測試期股價走勢、均線與策略進出點",
        xaxis_title="交易日期",
        yaxis_title="還原權息價格 (TWD)",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=55, b=20),
        height=400,
        template="plotly_white",
    )
    return fig


# ---------------------------------------------------------------------------
# 側邊欄設定
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("⚙️ 模型與回測設定")
    st.caption("標的：富邦台50 (006208.TW)｜因子：TSM、^SOX、台指期夜盤")

    horizon: int = st.radio(
        "1. 選擇預測天數",
        options=[1, 5, 20],
        format_func=lambda h: HORIZON_DISPLAY_NAMES[h],
        index=0,
        help="設定模型預測未來 1 個交易日、5 個交易日或 20 個交易日的收盤價漲跌方向。",
    )

    model_key: ModelKey = st.radio(
        "2. 選擇機器學習模型",
        options=["random_forest", "logistic_regression"],
        format_func=lambda m: MODEL_DISPLAY_NAMES[m],
        index=0,
        help="隨機森林擅長捕捉非線性交互關係；邏輯斯回歸提供具方向性的線性權重解釋。",
    )

    st.divider()
    st.subheader("進階回測參數")

    threshold_pct = st.slider(
        "看漲訊號機率門檻 (%)",
        min_value=40,
        max_value=70,
        value=50,
        step=1,
        help="當模型預測上漲機率高於或等於此門檻時，策略將於隔日持有 006208，否則空手持有現金。",
    )
    threshold = threshold_pct / 100.0

    cost_pct = st.slider(
        "單邊交易成本 (%)",
        min_value=0.00,
        max_value=0.50,
        value=0.10,
        step=0.02,
        format="%.2f%%",
        help="台股 ETF 賣出證交稅為 0.1%，加上券商手續費折讓，預設單邊 0.10% 貼近實務摩擦成本。",
    )
    cost_rate = cost_pct / 100.0

    st.divider()
    if st.button("🔄 重新抓取最新市場與夜盤資料", width="stretch"):
        load_market_dataset.clear()
        st.rerun()
    export_html_clicked = st.button("📦 更新獨立網頁 (index.html)", width="stretch")


# ---------------------------------------------------------------------------
# 主標題與資料載入
# ---------------------------------------------------------------------------
st.title("📈 006208 漲跌預測與回測分析")
st.markdown(
    "整合 **006208.TW（富邦台50）** 過去 5 年還原權息日線技術指標、前一日美股 **台積電 ADR (TSM)**、"
    "**費城半導體 (^SOX)** 與 **台股夜盤大盤（台指期夜盤 TX）** 漲跌幅，採用**嚴格時間序列 80% 訓練 / 20% 測試切分**進行漲跌預測與策略回測。"
)

try:
    with st.spinner("正在抓取 006208.TW、TSM、^SOX 與台指期夜盤過去 5 年日線資料並計算指標..."):
        dataset = load_market_dataset()
        result = run_prediction_and_backtest(
            dataset=dataset,
            horizon=horizon,
            model_key=model_key,
            threshold=threshold,
            cost_rate=cost_rate,
        )
except Exception as exc:
    st.error(f"資料載入或模型運算失敗：{exc}")
    st.info("請檢查本機網路連線是否可存取 Yahoo Finance，或點擊左側「重新抓取最新 Yahoo Finance 資料」重試。")
    st.stop()


# 若側邊欄點擊更新 index.html，使用已載入之 dataset 立即匯出
if export_html_clicked:
    with st.sidebar:
        with st.spinner("正在重新運算 6 組模型並產生 index.html..."):
            out_path = generate_static_html(dataset=dataset)
        st.success(f"已更新 `{out_path.name}`！換到其他電腦直接雙擊即可開啟。")

# 側邊欄補充顯示資料區間與切分明細
with st.sidebar:
    st.divider()
    st.subheader("📅 資料與嚴格時間切分資訊")
    st.markdown(
        f"""
        - **資料來源區間**：`{dataset.raw_start_date:%Y-%m-%d}` ~ `{dataset.raw_end_date:%Y-%m-%d}`
        - **夜盤資料來源**：{dataset.tx_night_source}
        - **訓練集 (前 80%)**：`{result.train_start:%Y-%m-%d}` ~ `{result.train_end:%Y-%m-%d}`（{result.train_samples} 筆）
        - **測試集 (後 20%)**：`{result.test_start:%Y-%m-%d}` ~ `{result.test_end:%Y-%m-%d}`（{result.test_samples} 筆）
        - **最新台股資料日**：`{result.latest_date:%Y-%m-%d}`
        - **對齊美股 / 夜盤日**：`{result.latest_us_date:%Y-%m-%d}` / `{dataset.latest_tx_night_aligned_date:%Y-%m-%d}`
        """
    )
    if result.embargo_samples > 0:
        st.caption(
            f"註：因預測天數為 {result.horizon} 天，已自動於訓練集尾端保留 {result.embargo_samples} 筆隔離區（Embargo），確保訓練標籤不跨越至測試期。"
        )


# ---------------------------------------------------------------------------
# 頂部核心指標卡片區
# ---------------------------------------------------------------------------
is_bullish = result.next_pred_up == 1
direction_text = "▲ 看漲（偏多）" if is_bullish else "▼ 看跌（觀望）"
card_cls = "kpi-card-up" if is_bullish else "kpi-card-down"
val_cls = "kpi-value-up" if is_bullish else "kpi-value-down"
bar_cls = "prob-bar-fill-up" if is_bullish else "prob-bar-fill-down"

horizon_card_title = (
    "下一個交易日預測方向"
    if result.horizon == 1
    else f"未來 {result.horizon} 個交易日預測方向"
)
prob_pct = result.next_prob_up * 100.0
acc_pct = result.accuracy * 100.0
base_up_pct = result.baseline_up_rate * 100.0

strat_ret_pct = result.strategy_stats.total_return * 100.0
bh_ret_pct = result.buy_hold_stats.total_return * 100.0
alpha_pct = strat_ret_pct - bh_ret_pct

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown(
        f"""
        <div class="kpi-card {card_cls}">
            <div class="kpi-label">{horizon_card_title}</div>
            <div class="kpi-value {val_cls}">{direction_text}</div>
            <div class="kpi-sub">
                基準日：<b>{result.latest_date:%Y-%m-%d}</b>（收盤 {result.latest_close:.2f}）<br>
                對齊美股 <b>{result.latest_us_date:%Y-%m-%d}</b>｜夜盤 <b>{dataset.latest_tx_night_aligned_date:%Y-%m-%d}</b>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col2:
    st.markdown(
        f"""
        <div class="kpi-card {card_cls}">
            <div class="kpi-label">模型預測上漲機率</div>
            <div class="kpi-value {val_cls}">{prob_pct:.1f}%</div>
            <div class="prob-bar-bg">
                <div class="{bar_cls}" style="width: {min(max(prob_pct, 0.0), 100.0):.1f}%;"></div>
            </div>
            <div class="kpi-sub">
                門檻設定：<b>{threshold_pct}%</b>｜下跌機率：{100.0 - prob_pct:.1f}%
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col3:
    roc_text = f"{result.roc_auc:.3f}" if result.roc_auc is not None else "N/A"
    st.markdown(
        f"""
        <div class="kpi-card kpi-card-neutral">
            <div class="kpi-label">測試集準確率 (Accuracy)</div>
            <div class="kpi-value">{acc_pct:.1f}%</div>
            <div class="kpi-sub">
                測試樣本：{result.test_samples} 筆｜ROC-AUC：<b>{roc_text}</b><br>
                測試期實際上漲比例：{base_up_pct:.1f}%
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col4:
    alpha_color = "#dc2626" if alpha_pct >= 0 else "#16a34a"
    st.markdown(
        f"""
        <div class="kpi-card kpi-card-neutral">
            <div class="kpi-label">模型策略累積報酬（測試期）</div>
            <div class="kpi-value" style="color: {'#dc2626' if strat_ret_pct >= 0 else '#16a34a'};">{strat_ret_pct:+.2f}%</div>
            <div class="kpi-sub">
                買進持有 (Buy &amp; Hold)：<b>{bh_ret_pct:+.2f}%</b><br>
                超額報酬：<b style="color: {alpha_color};">{alpha_pct:+.2f}%</b>（單邊成本 {cost_pct:.2f}%）
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# 台股夜盤大盤最新收盤行情參考列
night_snap = dataset.latest_tx_night_snapshot
night_color = "#dc2626" if night_snap.ret >= 0 else "#16a34a"
night_arrow = "▲" if night_snap.ret >= 0 else "▼"
aligned_night_ret = float(result.latest_features["TX_Night_Ret"]) * 100.0
aligned_night_color = "#dc2626" if aligned_night_ret >= 0 else "#16a34a"
is_newer_night = night_snap.business_date > dataset.latest_tx_night_aligned_date

newer_note = (
    f"（最新一期夜盤歸屬營業日 {night_snap.business_date:%Y-%m-%d} 較目前 006208 最新日線更新，同步呈現供次日開盤前參考；模型特徵輸入維持嚴格對齊 {dataset.latest_tx_night_aligned_date:%Y-%m-%d} 夜盤 {aligned_night_ret:+.2f}% 以避免未來函數。）"
    if is_newer_night
    else f"（已直接作為模型最新一期輸入特徵，對應台股基準日 {result.latest_date:%Y-%m-%d} 收盤前 05:00 結束之夜盤。）"
)

st.markdown(
    f"""
    <div class="night-banner">
        <div class="night-banner-title">
            🌙 台股夜盤大盤參考｜{night_snap.source}（合約 {night_snap.contract_date}｜歸屬營業日 {night_snap.business_date:%Y-%m-%d}）
        </div>
        <div class="night-banner-metrics" style="color: {night_color};">
            夜盤收盤 {night_snap.close:,.0f}｜{night_arrow} {night_snap.spread:+,.0f} 點 ({night_snap.ret * 100:+.2f}%)
        </div>
        <div class="night-banner-note">
            模型對齊基準夜盤（{dataset.latest_tx_night_aligned_date:%Y-%m-%d}）：<b style="color: {aligned_night_color};">{aligned_night_ret:+.2f}%</b> {newer_note}
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.write("")

# ---------------------------------------------------------------------------
# 核心視覺化區：策略累積報酬比較折線圖 + 特徵重要性長條圖
# ---------------------------------------------------------------------------
chart_left, chart_right = st.columns([1.35, 1.0], gap="large")

with chart_left:
    st.subheader("📊 模型策略累積報酬 vs. 單純買進持有 (Buy & Hold)")
    st.markdown(
        '<div class="section-note">'
        "回測規則：每日收盤後依模型預測訊號決定下一交易日是否持倉（上漲機率 ≥ 門檻則滿倉 006208，否則持有現金）；嚴格無未來函數。"
        "</div>",
        unsafe_allow_html=True,
    )
    st.plotly_chart(build_equity_chart(result), width="stretch")

with chart_right:
    st.subheader("🧭 特徵重要性分析 (Feature Importance)")
    top3 = result.feature_importance_df.head(3)["Label"].tolist()
    st.markdown(
        f'<div class="section-note">'
        f"目前影響力前三名指標：<b>{'、'.join(top3)}</b>"
        f"</div>",
        unsafe_allow_html=True,
    )
    st.plotly_chart(build_feature_importance_chart(result), width="stretch")

# 績效對照摘要表
st.subheader("📋 測試期績效指標比較")
perf_table = pd.DataFrame(
    {
        "績效指標": [
            "累積總報酬率",
            "年化報酬率 (CAGR)",
            "年化波動率",
            "夏普比率 (無風險利率=0%)",
            "最大回撤 (Max Drawdown)",
            "市場持倉天數比例",
            "總交易次數 (買進+賣出)",
        ],
        f"模型策略 ({MODEL_DISPLAY_NAMES[result.model_key].split(' ')[0]})": [
            f"{result.strategy_stats.total_return * 100:+.2f}%",
            f"{result.strategy_stats.annual_return * 100:+.2f}%",
            f"{result.strategy_stats.annual_volatility * 100:.2f}%",
            f"{result.strategy_stats.sharpe_ratio:.2f}",
            f"{result.strategy_stats.max_drawdown * 100:.2f}%",
            f"{result.strategy_stats.time_in_market * 100:.1f}%",
            f"{result.strategy_stats.trade_count} 次",
        ],
        "單純買進持有 (Buy & Hold)": [
            f"{result.buy_hold_stats.total_return * 100:+.2f}%",
            f"{result.buy_hold_stats.annual_return * 100:+.2f}%",
            f"{result.buy_hold_stats.annual_volatility * 100:.2f}%",
            f"{result.buy_hold_stats.sharpe_ratio:.2f}",
            f"{result.buy_hold_stats.max_drawdown * 100:.2f}%",
            f"{result.buy_hold_stats.time_in_market * 100:.1f}%",
            f"{result.buy_hold_stats.trade_count} 次",
        ],
    }
)
st.dataframe(perf_table, width="stretch", hide_index=True)

st.write("")

# ---------------------------------------------------------------------------
# 深度分析分頁
# ---------------------------------------------------------------------------
tab1, tab2, tab3 = st.tabs(
    [
        "🔍 最新技術指標、美股與夜盤特徵快照",
        "🎯 模型分類評估與混淆矩陣",
        "📉 股價進出點、回撤走勢與回測明細",
    ]
)

with tab1:
    st.markdown(
        f"以下為 **{result.latest_date:%Y-%m-%d}** 收盤後輸入至模型的完整特徵數值"
        f"（美股因子對齊 **{result.latest_us_date:%Y-%m-%d}** 收盤；台指期夜盤對齊歸屬營業日 **{dataset.latest_tx_night_aligned_date:%Y-%m-%d}** 05:00 收盤）："
    )
    lf = result.latest_features

    def _fmt_feature(key: str, val: float) -> str:
        if key == "RSI_14":
            return f"{val:.2f}"
        return f"{val * 100:+.2f}%"

    snapshot_rows = []
    imp_lookup = result.feature_importance_df.set_index("Feature")["ImportancePct"].to_dict()
    for col in dataset.feature_cols:
        snapshot_rows.append(
            {
                "特徵名稱": FEATURE_LABELS[col],
                "最新數值": _fmt_feature(col, float(lf[col])),
                "模型重要性佔比": f"{imp_lookup.get(col, 0.0):.1f}%",
            }
        )
    st.dataframe(pd.DataFrame(snapshot_rows), width="stretch", hide_index=True)

with tab2:
    eval_left, eval_right = st.columns([1.0, 1.1], gap="large")
    with eval_left:
        st.plotly_chart(
            build_confusion_matrix_chart(result.conf_matrix),
            width="stretch",
        )
    with eval_right:
        st.markdown("#### 測試集詳細分類指標")
        eval_metrics = pd.DataFrame(
            {
                "評估指標": [
                    "準確率 (Accuracy)",
                    "精確率 (Precision - 預測上漲的命中率)",
                    "召回率 (Recall - 實際上漲的捕捉率)",
                    "F1 分數 (F1-Score)",
                    "ROC-AUC",
                    "測試期實際上漲基準比例",
                ],
                "數值": [
                    f"{result.accuracy * 100:.2f}%",
                    f"{result.precision * 100:.2f}%",
                    f"{result.recall * 100:.2f}%",
                    f"{result.f1 * 100:.2f}%",
                    f"{result.roc_auc:.4f}" if result.roc_auc is not None else "N/A",
                    f"{result.baseline_up_rate * 100:.2f}%",
                ],
            }
        )
        st.dataframe(eval_metrics, width="stretch", hide_index=True)
        st.caption(
            "說明：金融市場日線雜訊較高，若測試期正值單邊多頭，單純「永遠看漲」的基準準確率即等於測試期實際上漲比例；"
            "因此建議同時觀察準確率、ROC-AUC、夏普比率與最大回撤來綜合判斷模型品質。"
        )

with tab3:
    st.plotly_chart(build_price_signal_chart(result), width="stretch")
    st.plotly_chart(build_drawdown_chart(result), width="stretch")

    st.markdown("#### 樣本外測試期逐日回測明細（由最新日期往下排序）")
    export_df = pd.DataFrame(
        {
            "交易日期": result.oos_df.index.strftime("%Y-%m-%d").to_numpy(),
            "006208還原收盤價": result.oos_df["Close"].round(2).to_numpy(),
            "當日漲跌幅(%)": (result.oos_df["Ret_1D"] * 100).round(2).to_numpy(),
            "前一日TSM(%)": (result.oos_df["TSM_Prev_Ret"] * 100).round(2).to_numpy(),
            "前一日^SOX(%)": (result.oos_df["SOX_Prev_Ret"] * 100).round(2).to_numpy(),
            "台指期夜盤(%)": (result.oos_df["TX_Night_Ret"] * 100).round(2).to_numpy(),
            "RSI14": result.oos_df["RSI_14"].round(2).to_numpy(),
            "收盤預測上漲機率(%)": (result.oos_df["Prob_Up"] * 100).round(1).to_numpy(),
            "收盤預測訊號": np.where(result.oos_df["Signal"] == 1, "看漲", "觀望"),
            "當日持倉狀態": np.where(result.oos_df["Position"] > 0.5, "持倉", "空手"),
            "策略累積報酬(%)": (result.oos_df["Strategy_Cum_Ret"] * 100).round(2).to_numpy(),
            "買進持有累積報酬(%)": (result.oos_df["BuyHold_Cum_Ret"] * 100).round(2).to_numpy(),
        }
    ).iloc[::-1]

    st.dataframe(export_df, width="stretch", hide_index=True, height=340)

    csv_bytes = export_df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label="⬇️ 下載回測明細 CSV",
        data=csv_bytes,
        file_name=f"006208_backtest_{result.model_key}_h{result.horizon}.csv",
        mime="text/csv",
    )

st.divider()
st.caption(
    "⚠️ 免責聲明：本工具係基於公開歷史市場資料（Yahoo Finance）與機器學習演算法所製作之量化研究與教學示範系統，"
    "歷史回測績效不代表未來投資表現，亦不構成任何買賣建議。投資前請自行審慎評估風險。"
)
