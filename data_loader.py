"""
006208.TW 與美股關聯標的 (TSM, ^SOX) 資料抓取與技術指標特徵工程模組。
"""

from __future__ import annotations

from dataclasses import dataclass
import socket
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf


TICKER_ETF = "006208.TW"
TICKER_TSM = "TSM"
TICKER_SOX = "^SOX"

FEATURE_LABELS: Dict[str, str] = {
    "MA5_Bias": "5日均線乖離率 (MA5 Bias)",
    "MA20_Bias": "20日均線乖離率 (MA20 Bias)",
    "MA60_Bias": "60日均線乖離率 (MA60 Bias)",
    "RSI_14": "相對強弱指標 (RSI 14)",
    "MACD_DIF_Pct": "MACD 差離值 (DIF / 收盤價)",
    "MACD_Hist_Pct": "MACD 柱狀體 (OSC / 收盤價)",
    "Vol_Change_1D": "單日成交量變化率",
    "Vol_Ratio_20D": "成交量相對20日均量變化",
    "Ret_1D": "006208 當日漲跌幅",
    "TSM_Prev_Ret": "前一日台積電 ADR (TSM) 漲跌幅",
    "SOX_Prev_Ret": "前一日費城半導體 (^SOX) 漲跌幅",
}

FEATURE_COLUMNS: List[str] = list(FEATURE_LABELS.keys())


@dataclass
class MarketDataset:
    """封裝特徵整理後的完整資料與摘要資訊。"""

    df: pd.DataFrame
    feature_cols: List[str]
    latest_tw_date: pd.Timestamp
    latest_us_date: pd.Timestamp
    raw_start_date: pd.Timestamp
    raw_end_date: pd.Timestamp


def _normalize_ohlcv(raw: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """將 yfinance 回傳的 DataFrame 標準化為單層欄位且不含時區資訊的日線資料。"""
    if raw is None or raw.empty:
        raise ValueError(f"無法從 Yahoo Finance 取得 {ticker} 的歷史資料，請確認網路連線或稍後再試。")

    df = raw.copy()

    # yfinance >= 0.2.40 即使只抓單一標的也可能回傳 MultiIndex 欄位
    if isinstance(df.columns, pd.MultiIndex):
        if ticker in df.columns.get_level_values(-1):
            df = df.xs(ticker, axis=1, level=-1)
        elif ticker in df.columns.get_level_values(0):
            df = df.xs(ticker, axis=1, level=0)
        else:
            df.columns = df.columns.get_level_values(0)

    df = df.loc[:, ~df.columns.duplicated()]

    required = ["Open", "High", "Low", "Close", "Volume"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{ticker} 資料缺少必要欄位：{missing}")

    df = df[required].copy()
    idx = pd.to_datetime(df.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    df.index = idx.normalize().astype("datetime64[ns]")
    df.index.name = "Date"

    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df.dropna(subset=["Close"])
    return df


def _build_yf_session():
    """
    建立相容 yfinance 的 curl_cffi Session，並以作業系統原生 DNS 預先解析
    Yahoo Finance 主機，避免 Windows 環境下 c-ares DNS 解析偶發 10 秒逾時。
    """
    try:
        from curl_cffi import CurlOpt, requests as creq
    except ImportError:
        return None

    hosts = [
        "query1.finance.yahoo.com",
        "query2.finance.yahoo.com",
        "fc.yahoo.com",
        "guce.yahoo.com",
    ]
    resolve_entries: List[str] = []
    for host in hosts:
        try:
            ip = socket.gethostbyname(host)
            resolve_entries.append(f"{host}:443:{ip}")
        except OSError:
            continue

    curl_opts = {CurlOpt.RESOLVE: resolve_entries} if resolve_entries else {}
    return creq.Session(impersonate="chrome", curl_options=curl_opts)


def download_ticker_history(
    ticker: str,
    period: str = "5y",
    max_retries: int = 3,
    timeout: int = 25,
    session=None,
) -> pd.DataFrame:
    """抓取單一標的過去指定期間的還原權息日線資料，含網路逾時自動重試機制。"""
    last_error: Optional[Exception] = None
    active_session = session if session is not None else _build_yf_session()

    for attempt in range(1, max_retries + 1):
        try:
            kwargs = dict(
                tickers=ticker,
                period=period,
                interval="1d",
                auto_adjust=True,
                progress=False,
                threads=False,
                timeout=timeout,
            )
            if active_session is not None:
                kwargs["session"] = active_session
            raw = yf.download(**kwargs)
            if raw is not None and not raw.empty:
                return _normalize_ohlcv(raw, ticker)
            last_error = ValueError(f"Yahoo Finance 回傳空的 {ticker} 資料。")
        except Exception as exc:
            last_error = exc
            active_session = _build_yf_session() if attempt == 1 else None

        if attempt < max_retries:
            time.sleep(1.5 * attempt)

    raise ValueError(
        f"無法從 Yahoo Finance 取得 {ticker} 的歷史資料（已重試 {max_retries} 次）：{last_error}"
    )


def compute_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """使用 Wilder 指數移動平均計算標準 RSI 指標。"""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)

    avg_gain = gain.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))

    both_zero = (avg_gain == 0.0) & (avg_loss == 0.0)
    only_gain = (avg_gain > 0.0) & (avg_loss == 0.0)
    rsi = rsi.mask(both_zero, 50.0)
    rsi = rsi.mask(only_gain, 100.0)
    return rsi


def compute_macd(
    close: pd.Series,
    fast_span: int = 12,
    slow_span: int = 26,
    signal_span: int = 9,
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """計算 MACD (DIF, Signal, Histogram)。"""
    ema_fast = close.ewm(span=fast_span, adjust=False).mean()
    ema_slow = close.ewm(span=slow_span, adjust=False).mean()
    dif = ema_fast - ema_slow
    signal = dif.ewm(span=signal_span, adjust=False).mean()
    hist = dif - signal
    return dif, signal, hist


def fetch_and_build_features(period: str = "5y") -> MarketDataset:
    """
    抓取 006208.TW、TSM、^SOX 過去 5 年日線資料並建立技術指標與美股特徵。

    時間對齊原則（嚴格避免未來函數 / Look-ahead Bias）：
    - 台股在台北時間 T 日 13:30 收盤時，美股 T-1 交易日已於當日清晨收盤，
      而美股 T 日尚未開盤。
    - 因此透過 merge_asof(direction="backward", allow_exact_matches=False)，
      將台股每個交易日 T 對齊至「嚴格早於 T 日」的最近一個美股收盤交易日漲跌幅，
      同時自動處理週末與台美休市日差異。
    """
    session = _build_yf_session()
    etf_df = download_ticker_history(TICKER_ETF, period=period, session=session)
    tsm_df = download_ticker_history(TICKER_TSM, period=period, session=session)
    sox_df = download_ticker_history(TICKER_SOX, period=period, session=session)

    raw_start_date = etf_df.index.min()
    raw_end_date = etf_df.index.max()

    # 1. 計算 006208 技術指標
    df = etf_df.copy()
    close = df["Close"]
    # 若 Yahoo Finance 偶發單日成交量為 0，向前沿用前一日成交量（無未來函數）
    volume = df["Volume"].replace(0.0, np.nan).ffill()

    df["MA5"] = close.rolling(window=5).mean()
    df["MA20"] = close.rolling(window=20).mean()
    df["MA60"] = close.rolling(window=60).mean()

    df["MA5_Bias"] = (close - df["MA5"]) / df["MA5"]
    df["MA20_Bias"] = (close - df["MA20"]) / df["MA20"]
    df["MA60_Bias"] = (close - df["MA60"]) / df["MA60"]

    df["RSI_14"] = compute_rsi(close, window=14)

    macd_dif, macd_signal, macd_hist = compute_macd(close)
    df["MACD_DIF"] = macd_dif
    df["MACD_Signal"] = macd_signal
    df["MACD_Hist"] = macd_hist
    # 以收盤價標準化 MACD，避免 5 年股價翻倍造成數值尺度偏移
    df["MACD_DIF_Pct"] = macd_dif / close
    df["MACD_Hist_Pct"] = macd_hist / close

    vol_ma20 = volume.rolling(window=20).mean()
    df["Vol_Change_1D"] = (volume / volume.shift(1) - 1.0).clip(-3.0, 5.0)
    df["Vol_Ratio_20D"] = (volume / vol_ma20 - 1.0).clip(-1.0, 5.0)

    df["Ret_1D"] = close / close.shift(1) - 1.0

    # 2. 計算美股日報酬並嚴格對齊至台股前一美股交易日
    us_tsm = pd.DataFrame(
        {
            "US_Date_TSM": tsm_df.index,
            "TSM_Close": tsm_df["Close"].values,
            "TSM_Prev_Ret": (tsm_df["Close"] / tsm_df["Close"].shift(1) - 1.0).values,
        },
        index=tsm_df.index,
    ).dropna(subset=["TSM_Prev_Ret"])

    us_sox = pd.DataFrame(
        {
            "US_Date_SOX": sox_df.index,
            "SOX_Close": sox_df["Close"].values,
            "SOX_Prev_Ret": (sox_df["Close"] / sox_df["Close"].shift(1) - 1.0).values,
        },
        index=sox_df.index,
    ).dropna(subset=["SOX_Prev_Ret"])

    tw_reset = df.reset_index()

    aligned = pd.merge_asof(
        tw_reset.sort_values("Date"),
        us_tsm.reset_index(drop=True).sort_values("US_Date_TSM"),
        left_on="Date",
        right_on="US_Date_TSM",
        direction="backward",
        allow_exact_matches=False,
    )
    aligned = pd.merge_asof(
        aligned.sort_values("Date"),
        us_sox.reset_index(drop=True).sort_values("US_Date_SOX"),
        left_on="Date",
        right_on="US_Date_SOX",
        direction="backward",
        allow_exact_matches=False,
    )

    aligned = aligned.set_index("Date").sort_index()
    aligned = aligned.dropna(
        subset=FEATURE_COLUMNS + ["US_Date_TSM", "US_Date_SOX"]
    ).copy()
    aligned["US_Aligned_Date"] = aligned["US_Date_TSM"].where(
        aligned["US_Date_TSM"] >= aligned["US_Date_SOX"],
        aligned["US_Date_SOX"],
    )

    if len(aligned) < 120:
        raise ValueError(
            f"有效特徵資料筆數不足（僅 {len(aligned)} 筆），無法進行 80/20 模型訓練與回測。"
        )

    latest_tw_date = aligned.index.max()
    latest_us_date = pd.Timestamp(aligned.loc[latest_tw_date, "US_Aligned_Date"])

    return MarketDataset(
        df=aligned,
        feature_cols=FEATURE_COLUMNS,
        latest_tw_date=latest_tw_date,
        latest_us_date=latest_us_date,
        raw_start_date=raw_start_date,
        raw_end_date=raw_end_date,
    )
