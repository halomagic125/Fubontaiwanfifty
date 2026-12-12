"""
006208 機器學習漲跌預測與時間序列回測模組。
"""

from __future__ import annotations

from dataclasses import dataclass
import inspect
from typing import Dict, List, Literal, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data_loader import FEATURE_LABELS, MarketDataset

ModelKey = Literal["random_forest", "logistic_regression"]

MODEL_DISPLAY_NAMES: Dict[ModelKey, str] = {
    "random_forest": "隨機森林 (Random Forest)",
    "logistic_regression": "邏輯斯回歸 (Logistic Regression)",
}

HORIZON_DISPLAY_NAMES: Dict[int, str] = {
    1: "隔日 (1 個交易日)",
    5: "未來 5 天 (約 1 週)",
    20: "未來 20 天 (約 1 個月)",
}


@dataclass
class PerformanceStats:
    """回測績效統計指標。"""

    total_return: float
    annual_return: float
    annual_volatility: float
    sharpe_ratio: float
    max_drawdown: float
    time_in_market: float
    trade_count: int


@dataclass
class BacktestResult:
    """完整模型訓練、測試評估、最新預測與回測結果。"""

    model_key: ModelKey
    horizon: int
    threshold: float
    cost_rate: float

    # 資料切分資訊
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    train_samples: int
    embargo_samples: int
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    test_samples: int

    # 最新一筆樣本的未來預測
    latest_date: pd.Timestamp
    latest_us_date: pd.Timestamp
    latest_close: float
    next_prob_up: float
    next_pred_up: int
    latest_features: pd.Series

    # 測試集分類評估指標
    accuracy: float
    baseline_up_rate: float
    precision: float
    recall: float
    f1: float
    roc_auc: Optional[float]
    conf_matrix: np.ndarray

    # 回測時間序列與統計
    oos_df: pd.DataFrame
    strategy_stats: PerformanceStats
    buy_hold_stats: PerformanceStats

    # 特徵重要性
    feature_importance_df: pd.DataFrame


def _build_model(model_key: ModelKey):
    """建立分類模型，邏輯斯回歸透過 Pipeline 僅以訓練集進行標準化避免資料洩漏。"""
    if model_key == "random_forest":
        return RandomForestClassifier(
            n_estimators=300,
            max_depth=6,
            min_samples_leaf=8,
            random_state=42,
            n_jobs=-1,
        )
    if model_key == "logistic_regression":
        lr_params = inspect.signature(LogisticRegression.__init__).parameters
        reg_kwargs = {"alpha": 2.0} if "alpha" in lr_params else {"C": 0.5}
        return Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000,
                        random_state=42,
                        **reg_kwargs,
                    ),
                ),
            ]
        )
    raise ValueError(f"不支援的模型類型：{model_key}")


def _extract_feature_importance(
    model,
    model_key: ModelKey,
    feature_cols: List[str],
) -> pd.DataFrame:
    """萃取特徵重要性並整理為排序後的 DataFrame。"""
    if model_key == "random_forest":
        raw_scores = np.asarray(model.feature_importances_, dtype=float)
        signed_coef = None
    else:
        clf: LogisticRegression = model.named_steps["clf"]
        signed_coef = np.asarray(clf.coef_[0], dtype=float)
        raw_scores = np.abs(signed_coef)

    total = float(raw_scores.sum())
    importance_pct = (raw_scores / total * 100.0) if total > 0 else np.zeros_like(raw_scores)

    rows = []
    for i, col in enumerate(feature_cols):
        direction = "重要度權重"
        coef_val = np.nan
        if signed_coef is not None:
            coef_val = float(signed_coef[i])
            direction = "正向偏多" if coef_val >= 0 else "負向偏空"
        rows.append(
            {
                "Feature": col,
                "Label": FEATURE_LABELS.get(col, col),
                "ImportancePct": float(importance_pct[i]),
                "RawScore": float(raw_scores[i]),
                "SignedCoef": coef_val,
                "Direction": direction,
            }
        )

    imp_df = pd.DataFrame(rows).sort_values("ImportancePct", ascending=False).reset_index(drop=True)
    return imp_df


def _calc_performance_stats(
    daily_ret: pd.Series,
    equity: pd.Series,
    position: pd.Series,
    trade_count: int,
) -> PerformanceStats:
    """計算累積報酬、年化報酬、波動率、夏普比率與最大回撤。"""
    n_periods = max(len(equity) - 1, 1)
    total_return = float(equity.iloc[-1] - 1.0)

    if equity.iloc[-1] > 0:
        annual_return = float(equity.iloc[-1] ** (252.0 / n_periods) - 1.0)
    else:
        annual_return = -1.0

    active_rets = daily_ret.iloc[1:]
    if len(active_rets) > 1:
        std_daily = float(active_rets.std(ddof=1))
        mean_daily = float(active_rets.mean())
    else:
        std_daily = 0.0
        mean_daily = 0.0

    annual_vol = std_daily * np.sqrt(252.0)
    sharpe = (mean_daily / std_daily * np.sqrt(252.0)) if std_daily > 1e-12 else 0.0

    drawdown = equity / equity.cummax() - 1.0
    max_drawdown = float(drawdown.min())

    time_in_market = float(position.iloc[1:].mean()) if len(position) > 1 else 0.0

    return PerformanceStats(
        total_return=total_return,
        annual_return=annual_return,
        annual_volatility=annual_vol,
        sharpe_ratio=sharpe,
        max_drawdown=max_drawdown,
        time_in_market=time_in_market,
        trade_count=trade_count,
    )


def run_prediction_and_backtest(
    dataset: MarketDataset,
    horizon: int = 1,
    model_key: ModelKey = "random_forest",
    threshold: float = 0.50,
    cost_rate: float = 0.001,
) -> BacktestResult:
    """
    嚴格依時間順序切分 80% 訓練集與 20% 測試集，訓練分類模型並執行樣本外回測。

    Parameters
    ----------
    dataset : MarketDataset
        由 data_loader.fetch_and_build_features 產出的資料集。
    horizon : int
        預測天數（1 / 5 / 20 個交易日）。
    model_key : ModelKey
        "random_forest" 或 "logistic_regression"。
    threshold : float
        看漲訊號的上漲機率門檻（預設 0.50）。
    cost_rate : float
        單邊交易成本比率（例如 0.001 代表 0.10%）。
    """
    if horizon not in (1, 5, 20):
        raise ValueError("預測天數僅支援 1、5 或 20 個交易日。")

    df = dataset.df.copy()
    feature_cols = dataset.feature_cols

    # 計算未來 horizon 個交易日的累積漲跌幅與二元標籤（1 = 上漲, 0 = 下跌或持平）
    df["Future_Return"] = df["Close"].shift(-horizon) / df["Close"] - 1.0
    df["Target"] = np.where(df["Future_Return"].notna(), (df["Future_Return"] > 0.0).astype(float), np.nan)

    # 保留最新一筆完整特徵（尚未有未來結果）作為「下一個交易日 / 未來 N 日」即時預測輸入
    latest_row = df.iloc[[-1]].copy()
    latest_date = pd.Timestamp(latest_row.index[0])
    latest_us_date = pd.Timestamp(latest_row["US_Aligned_Date"].iloc[0])
    latest_close = float(latest_row["Close"].iloc[0])

    # 僅使用有真實標籤的歷史資料進行切分
    labeled_df = df.dropna(subset=["Future_Return"]).copy()
    labeled_df["Target"] = labeled_df["Target"].astype(int)

    n_total = len(labeled_df)
    split_idx = int(n_total * 0.8)

    # 若 horizon > 1，於訓練集尾端保留 (horizon - 1) 筆隔離區（Embargo），
    # 避免訓練標籤的未來收盤價跨越進測試期間造成邊界資訊洩漏。
    embargo = max(0, horizon - 1)
    train_end_idx = split_idx - embargo
    if train_end_idx < 50 or (n_total - split_idx) < 20:
        raise ValueError("有效訓練或測試樣本數不足，無法進行可靠回測。")

    train_df = labeled_df.iloc[:train_end_idx].copy()
    test_df = labeled_df.iloc[split_idx:].copy()

    X_train = train_df[feature_cols]
    y_train = train_df["Target"]
    X_test = test_df[feature_cols]
    y_test = test_df["Target"]

    if y_train.nunique() < 2:
        raise ValueError("訓練集標籤只有單一類別，無法訓練分類模型。")

    model = _build_model(model_key)
    model.fit(X_train, y_train)

    # 測試集（有真實標籤）分類評估
    test_prob_up = model.predict_proba(X_test)[:, 1]
    test_pred = (test_prob_up >= threshold).astype(int)

    accuracy = float(accuracy_score(y_test, test_pred))
    baseline_up_rate = float(y_test.mean())
    precision = float(precision_score(y_test, test_pred, zero_division=0))
    recall = float(recall_score(y_test, test_pred, zero_division=0))
    f1 = float(f1_score(y_test, test_pred, zero_division=0))
    roc_auc = (
        float(roc_auc_score(y_test, test_prob_up))
        if y_test.nunique() == 2
        else None
    )
    conf_mat = confusion_matrix(y_test, test_pred, labels=[0, 1])

    # 最新一個交易日收盤後的即時預測
    next_prob_up = float(model.predict_proba(latest_row[feature_cols])[:, 1][0])
    next_pred_up = int(next_prob_up >= threshold)

    # 樣本外回測區間：從測試集起始日一路延伸至最新交易日（全程皆屬樣本外）
    oos_df = df.loc[test_df.index[0] :].copy()
    oos_df["Prob_Up"] = model.predict_proba(oos_df[feature_cols])[:, 1]
    oos_df["Signal"] = (oos_df["Prob_Up"] >= threshold).astype(int)

    # 日報酬與持倉對齊：t 日收盤產生的訊號決定 t -> t+1 的持倉，嚴格無未來函數
    oos_df["ETF_Daily_Ret"] = (oos_df["Close"] / oos_df["Close"].shift(1) - 1.0).fillna(0.0)
    oos_df.iloc[0, oos_df.columns.get_loc("ETF_Daily_Ret")] = 0.0

    oos_df["Position"] = oos_df["Signal"].shift(1).fillna(0.0)
    oos_df["Turnover"] = oos_df["Position"].diff().abs().fillna(0.0)

    oos_df["Strategy_Daily_Ret"] = (
        oos_df["Position"] * oos_df["ETF_Daily_Ret"]
        - oos_df["Turnover"] * cost_rate
    )

    # 買進持有 (Buy & Hold)：首日收盤買進並一路持有至期末
    bh_daily_ret = oos_df["ETF_Daily_Ret"].copy()
    if len(bh_daily_ret) > 1 and cost_rate > 0:
        bh_daily_ret.iloc[1] = bh_daily_ret.iloc[1] - cost_rate
    oos_df["BuyHold_Daily_Ret"] = bh_daily_ret

    oos_df["Strategy_Equity"] = (1.0 + oos_df["Strategy_Daily_Ret"]).cumprod()
    oos_df["BuyHold_Equity"] = (1.0 + oos_df["BuyHold_Daily_Ret"]).cumprod()

    oos_df["Strategy_Cum_Ret"] = oos_df["Strategy_Equity"] - 1.0
    oos_df["BuyHold_Cum_Ret"] = oos_df["BuyHold_Equity"] - 1.0

    oos_df["Strategy_Drawdown"] = oos_df["Strategy_Equity"] / oos_df["Strategy_Equity"].cummax() - 1.0
    oos_df["BuyHold_Drawdown"] = oos_df["BuyHold_Equity"] / oos_df["BuyHold_Equity"].cummax() - 1.0

    strategy_trade_count = int(round(oos_df["Turnover"].sum()))
    strategy_stats = _calc_performance_stats(
        daily_ret=oos_df["Strategy_Daily_Ret"],
        equity=oos_df["Strategy_Equity"],
        position=oos_df["Position"],
        trade_count=strategy_trade_count,
    )

    bh_position = pd.Series(1.0, index=oos_df.index)
    bh_position.iloc[0] = 0.0
    buy_hold_stats = _calc_performance_stats(
        daily_ret=oos_df["BuyHold_Daily_Ret"],
        equity=oos_df["BuyHold_Equity"],
        position=bh_position,
        trade_count=1 if len(oos_df) > 1 else 0,
    )

    feature_importance_df = _extract_feature_importance(model, model_key, feature_cols)

    return BacktestResult(
        model_key=model_key,
        horizon=horizon,
        threshold=threshold,
        cost_rate=cost_rate,
        train_start=pd.Timestamp(train_df.index.min()),
        train_end=pd.Timestamp(train_df.index.max()),
        train_samples=len(train_df),
        embargo_samples=embargo,
        test_start=pd.Timestamp(test_df.index.min()),
        test_end=pd.Timestamp(test_df.index.max()),
        test_samples=len(test_df),
        latest_date=latest_date,
        latest_us_date=latest_us_date,
        latest_close=latest_close,
        next_prob_up=next_prob_up,
        next_pred_up=next_pred_up,
        latest_features=latest_row[feature_cols].iloc[0],
        accuracy=accuracy,
        baseline_up_rate=baseline_up_rate,
        precision=precision,
        recall=recall,
        f1=f1,
        roc_auc=roc_auc,
        conf_matrix=conf_mat,
        oos_df=oos_df,
        strategy_stats=strategy_stats,
        buy_hold_stats=buy_hold_stats,
        feature_importance_df=feature_importance_df,
    )
