"""
006208.TW、美股關聯標的 (TSM, ^SOX) 與台股夜盤大盤 (TAIFEX 台指期夜盤 TX)
資料抓取與技術指標特徵工程模組。
"""

from __future__ import annotations

from dataclasses import dataclass
import socket
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import yfinance as yf


TICKER_ETF = "006208.TW"
TICKER_TSM = "TSM"
TICKER_SOX = "^SOX"
TICKER_EWT_FALLBACK = "EWT"  # 若期貨夜盤 API 暫時無法連線時之備援代理（iShares MSCI Taiwan ETF）
FINMIND_API_URL = "https://api.finmindtrade.com/api/v4/data"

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
    "TX_Night_Ret": "台股夜盤大盤漲跌幅 (台指期夜盤)",
}

FEATURE_COLUMNS: List[str] = list(FEATURE_LABELS.keys())


@dataclass
class NightSessionSnapshot:
    """最新一期台股夜盤大盤收盤快照（含最新盤後行情，供盤前參考）。"""

    source: str
    business_date: pd.Timestamp
    close: float
    spread: float
    ret: float
    contract_date: str


@dataclass
class MarketDataset:
    """封裝特徵整理後的完整資料與摘要資訊。"""

    df: pd.DataFrame
    feature_cols: List[str]
    latest_tw_date: pd.Timestamp
    latest_us_date: pd.Timestamp
    latest_tx_night_aligned_date: pd.Timestamp
    latest_tx_night_snapshot: NightSessionSnapshot
    tx_night_source: str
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

    # 移除重複欄位名稱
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

    # 移除重複日期並依時間遞增排序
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
            # 若自訂 session 失敗，重試時改回預設或重建 session
            active_session = _build_yf_session() if attempt == 1 else None

        if attempt < max_retries:
            time.sleep(1.5 * attempt)

    raise ValueError(
        f"無法從 Yahoo Finance 取得 {ticker} 的歷史資料（已重試 {max_retries} 次）：{last_error}"
    )


def download_taifex_night_session(
    start_date: pd.Timestamp,
    session=None,
    period: str = "5y",
) -> Tuple[pd.DataFrame, str, bool]:
    """
    抓取台股夜盤大盤（期交所台指期貨 TX 盤後交易時段 after_market）過去 5 年日線資料。

    回傳值：(tx_night_df, source_name, allow_exact_match)
    - 優先使用 FinMind 公開資料集 TaiwanFuturesDaily (data_id=TX, trading_session=after_market)：
      期交所規定盤後交易（T-1 15:00 ～ T 05:00）歸屬次一營業日 T，
      於台股 T 日 13:30 收盤前已完整收盤，因此對齊台股 T 日時 allow_exact_match=True 絕無未來函數。
    - 若 FinMind 暫時無法連線，自動降級改以 Yahoo Finance 的 EWT（美股時段交易之台灣大盤 ETF）
      作為夜盤代理指標（allow_exact_match=False，嚴格取美股日期 < 台股日期）。
    """
    query_start = (start_date - pd.Timedelta(days=14)).strftime("%Y-%m-%d")

    try:
        resp = requests.get(
            FINMIND_API_URL,
            params={
                "dataset": "TaiwanFuturesDaily",
                "data_id": "TX",
                "start_date": query_start,
            },
            timeout=25,
        )
        resp.raise_for_status()
        payload = resp.json()
        rows = payload.get("data", [])
        if payload.get("msg") == "success" and rows:
            raw_fut = pd.DataFrame(rows)
            # 僅取單月合約（排除跨月價差合約 '/'）與盤後夜盤時段
            mask_single = ~raw_fut["contract_date"].astype(str).str.contains("/", na=False)
            am = raw_fut[mask_single & (raw_fut["trading_session"] == "after_market")].copy()

            for col in ["open", "close", "spread", "spread_per", "volume"]:
                am[col] = pd.to_numeric(am[col], errors="coerce")

            am = am[(am["close"] > 0) & (am["open"] > 0)].copy()
            am["volume"] = am["volume"].fillna(0.0)

            # 每日取成交量最大之近月主力合約
            front = (
                am.sort_values(["date", "volume"], ascending=[True, False])
                .groupby("date", as_index=False)
                .first()
            )

            front["TX_Night_Date"] = pd.to_datetime(front["date"]).dt.normalize().astype("datetime64[ns]")
            # 優先採用期交所官方漲跌幅 (spread_per / 100)，若缺值則以夜盤開收漲跌幅補齊
            oc_ret = (front["close"] - front["open"]) / front["open"]
            front["TX_Night_Ret"] = np.where(
                front["spread_per"].notna(),
                front["spread_per"] / 100.0,
                oc_ret,
            )
            front["TX_Night_Close"] = front["close"]
            front["TX_Night_Spread"] = front["spread"].fillna(front["close"] - front["open"])
            front["TX_Night_Contract"] = front["contract_date"].astype(str)

            tx_df = (
                front[
                    [
                        "TX_Night_Date",
                        "TX_Night_Close",
                        "TX_Night_Spread",
                        "TX_Night_Ret",
                        "TX_Night_Contract",
                    ]
                ]
                .dropna(subset=["TX_Night_Ret"])
                .sort_values("TX_Night_Date")
                .reset_index(drop=True)
            )
            if len(tx_df) >= 120:
                return tx_df, "期交所台指期夜盤 TX (FinMind)", True
    except Exception:
        pass

    # 備援：以美股盤中交易之 iShares MSCI Taiwan ETF (EWT) 作為台灣夜間大盤代理
    ewt_df = download_ticker_history(TICKER_EWT_FALLBACK, period=period, session=session)
    ewt_ret = ewt_df["Close"] / ewt_df["Close"].shift(1) - 1.0
    ewt_spread = ewt_df["Close"] - ewt_df["Close"].shift(1)
    fallback_df = (
        pd.DataFrame(
            {
                "TX_Night_Date": ewt_df.index,
                "TX_Night_Close": ewt_df["Close"].values,
                "TX_Night_Spread": ewt_spread.values,
                "TX_Night_Ret": ewt_ret.values,
                "TX_Night_Contract": TICKER_EWT_FALLBACK,
            }
        )
        .dropna(subset=["TX_Night_Ret"])
        .sort_values("TX_Night_Date")
        .reset_index(drop=True)
    )
    return fallback_df, "MSCI 台灣夜盤代理 EWT (備援)", False


def compute_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """使用 Wilder 指數移動平均計算標準 RSI 指標。"""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)

    avg_gain = gain.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))

    # 處理極端連漲（avg_loss == 0）或無波動（gain 與 loss 皆為 0）的情況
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
    抓取 006208.TW、TSM、^SOX 與台指期夜盤 (TX after_market) 過去 5 年日線資料，
    建立技術指標、美股與台股夜盤特徵。

    時間對齊原則（嚴格避免未來函數 / Look-ahead Bias）：
    1. 美股 TSM / ^SOX：台股 T 日 13:30 收盤時，美股 T-1 交易日已於當日清晨收盤，
       而美股 T 日尚未開盤 -> merge_asof(..., allow_exact_matches=False)。
    2. 台指期夜盤 TX (after_market)：期交所規定 T-1 15:00 ～ T 05:00 之夜盤歸屬營業日 T，
       於台股 T 日 13:30 收盤前 8.5 小時已結束 -> merge_asof(..., allow_exact_matches=True)。
       兩者對應同一段「台股開盤前之隔夜行情」，完全無未來函數。
    """
    session = _build_yf_session()
    etf_df = download_ticker_history(TICKER_ETF, period=period, session=session)
    tsm_df = download_ticker_history(TICKER_TSM, period=period, session=session)
    sox_df = download_ticker_history(TICKER_SOX, period=period, session=session)

    raw_start_date = etf_df.index.min()
    raw_end_date = etf_df.index.max()

    tx_night_df, tx_night_source, tx_allow_exact = download_taifex_night_session(
        start_date=raw_start_date,
        session=session,
        period=period,
    )

    latest_tx_row = tx_night_df.iloc[-1]
    latest_tx_snapshot = NightSessionSnapshot(
        source=tx_night_source,
        business_date=pd.Timestamp(latest_tx_row["TX_Night_Date"]),
        close=float(latest_tx_row["TX_Night_Close"]),
        spread=float(latest_tx_row["TX_Night_Spread"]),
        ret=float(latest_tx_row["TX_Night_Ret"]),
        contract_date=str(latest_tx_row["TX_Night_Contract"]),
    )

    # 1. 計算 006208 技術指標
    df = etf_df.copy()
    close = df["Close"]
    # 若 Yahoo Finance 偶發單日成交量為 0，向前沿用前一日成交量（無未來函數），
    # 避免 20 日均量視窗連鎖造成連續 20 筆有效交易日被過濾。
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
    # 3. 對齊台股夜盤大盤漲跌幅（期交所歸屬 T 日之夜盤於 T 日 05:00 收盤，嚴格早於台股 T 日 13:30 收盤）
    aligned = pd.merge_asof(
        aligned.sort_values("Date"),
        tx_night_df.sort_values("TX_Night_Date"),
        left_on="Date",
        right_on="TX_Night_Date",
        direction="backward",
        allow_exact_matches=tx_allow_exact,
    )

    aligned = aligned.set_index("Date").sort_index()

    # 移除前期均線/指標尚未形成的缺值列
    aligned = aligned.dropna(
        subset=FEATURE_COLUMNS + ["US_Date_TSM", "US_Date_SOX", "TX_Night_Date"]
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
    latest_tx_aligned_date = pd.Timestamp(aligned.loc[latest_tw_date, "TX_Night_Date"])

    return MarketDataset(
        df=aligned,
        feature_cols=FEATURE_COLUMNS,
        latest_tw_date=latest_tw_date,
        latest_us_date=latest_us_date,
        latest_tx_night_aligned_date=latest_tx_aligned_date,
        latest_tx_night_snapshot=latest_tx_snapshot,
        tx_night_source=tx_night_source,
        raw_start_date=raw_start_date,
        raw_end_date=raw_end_date,
    )
