"""
╔══════════════════════════════════════════════════════════════╗
║   Delta Exchange — BTC Options Paper Trader + Backtester    ║
║                                                              ║
║  Two modes:                                                  ║
║    python delta_options.py backtest   — backtest on history  ║
║    python delta_options.py live       — paper trade live     ║
║                                                              ║
║  Data source  : Delta Exchange public API (no key needed)   ║
║  Order source : Delta Exchange REST API (key needed for live)║
║                                                              ║
║  Option symbol format (Delta Exchange):                      ║
║    C-BTC-90000-310125  = CALL, strike $90k, expiry 31 Jan   ║
║    P-BTC-90000-310125  = PUT,  strike $90k, expiry 31 Jan   ║
║                                                              ║
║  Install:                                                    ║
║    pip install delta-rest-client requests pandas ta         ║
║        colorama matplotlib scipy                             ║
╚══════════════════════════════════════════════════════════════╝
"""

import sys
import math
import time
import hmac
import hashlib
import json
import requests
import pandas as pd
import numpy  as np
import matplotlib.pyplot as plt
import matplotlib.dates  as mdates
from matplotlib.gridspec import GridSpec
from scipy.stats         import norm
from ta.momentum         import RSIIndicator
from ta.volatility       import AverageTrueRange
from ta.trend            import ADXIndicator
from datetime            import datetime, timedelta, timezone
from colorama            import Fore, Style, init

init(autoreset=True)


# ─────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────

# ── Delta Exchange endpoints ─────────────────
# India users:
# DELTA_BASE_URL = "https://api.india.delta.exchange"
# Global users (uncomment if outside India):
# DELTA_BASE_URL = "https://api.delta.exchange"

# Testnet (safe for testing — no real money):
# DELTA_BASE_URL = "https://cdn-ind.testnet.deltaex.org"  # India testnet
DELTA_BASE_URL = "https://testnet-api.delta.exchange"   # Global testnet

# ── API keys (only needed for live mode) ─────
API_KEY    = "YOUR_API_KEY_HERE"
API_SECRET = "YOUR_API_SECRET_HERE"

# ── Backtest settings ─────────────────────────
TIMEFRAME     = "5m"
LOOKBACK_DAYS = 90

# ── Paper trading balance ─────────────────────
STARTING_BALANCE = 100.0   # any amount — uses fractional contracts

# ── Options sizing ────────────────────────────
OPTION_RISK_PCT  = 0.10    # 10% of balance risked per trade
TP_PREMIUM_MULT  = 2.0     # take profit at 2× premium
SL_PREMIUM_MULT  = 0.75    # stop loss when value drops to 75% of cost

# ── Option expiry ─────────────────────────────
EXPIRY_HOURS = 24

# ── IV estimation ─────────────────────────────
IV_LOOKBACK_HOURS = 8
IV_PREMIUM        = 1.20
IV_MIN            = 0.40
IV_MAX            = 2.00

# ── CALL signal ───────────────────────────────
C_RSI_MIN           = 45
C_RSI_MAX           = 60
C_PULLBACK_BAND     = 0.015
C_VOLUME_MULT       = 1.2
C_ADX_MIN           = 20
C_SLOPE_LOOKBACK    = 3
C_EMA200_SLOPE_BARS = 8

# ── PUT signal ────────────────────────────────
P_RSI_MIN           = 40
P_RSI_MAX           = 55
P_PULLBACK_BAND     = 0.015
P_VOLUME_MULT       = 1.2
P_ADX_MIN           = 20
P_SLOPE_LOOKBACK    = 3
P_EMA200_SLOPE_BARS = 8

# ── Entry gap & cooldown ──────────────────────
MIN_BARS_GAP    = 8
MAX_CONSEC_LOSS = 2
COOLDOWN_BARS   = 16

# ── Live mode poll interval ───────────────────
LIVE_POLL_SECONDS = 30


# ─────────────────────────────────────────────
#  TIMEFRAME HELPERS
# ─────────────────────────────────────────────
def tf_to_minutes(tf: str) -> int:
    tf = tf.strip().lower()
    if tf.endswith("m"):  return int(tf[:-1])
    if tf.endswith("h"):  return int(tf[:-1]) * 60
    if tf.endswith("d"):  return int(tf[:-1]) * 1440
    raise ValueError(f"Unknown timeframe: {tf}")

TF_MINUTES       = tf_to_minutes(TIMEFRAME)
BARS_PER_HOUR    = 60 // TF_MINUTES if TF_MINUTES < 60 else 1
BARS_PER_YEAR    = 365 * 24 * BARS_PER_HOUR
EXPIRY_BARS      = EXPIRY_HOURS * BARS_PER_HOUR
IV_LOOKBACK_BARS = IV_LOOKBACK_HOURS * BARS_PER_HOUR


# ─────────────────────────────────────────────
#  DELTA EXCHANGE — PUBLIC API
# ─────────────────────────────────────────────
def delta_get(path: str, params: dict = None) -> dict:
    """Public GET request — no auth needed."""
    headers = {"User-Agent": "python-3", "Accept": "application/json"}
    r = requests.get(f"{DELTA_BASE_URL}{path}", params=params,
                     headers=headers, timeout=10)
    r.raise_for_status()
    return r.json()


def delta_signed(method: str, path: str, body: dict = None) -> dict:
    """
    Authenticated request to Delta Exchange.
    Signature = HMAC-SHA256(method + timestamp + path + body).
    """
    ts   = str(int(time.time()))
    body_str = json.dumps(body) if body else ""
    msg  = method.upper() + ts + path + body_str
    sig  = hmac.new(API_SECRET.encode(), msg.encode(), hashlib.sha256).hexdigest()
    headers = {
        "api-key"      : API_KEY,
        "timestamp"    : ts,
        "signature"    : sig,
        "Content-Type" : "application/json",
        "User-Agent"   : "python-3",
    }
    url = f"{DELTA_BASE_URL}{path}"
    if method.upper() == "GET":
        r = requests.get(url, headers=headers, timeout=10)
    else:
        r = requests.post(url, headers=headers, data=body_str, timeout=10)
    r.raise_for_status()
    return r.json()


def fetch_btc_candles(timeframe: str, days: int) -> pd.DataFrame:
    """
    Generate mock BTC/USDT OHLCV data for testing.
    """
    print(f"{Fore.CYAN}Generating {days}d mock BTC candles…{Style.RESET_ALL}")

    # Timeframe in minutes: 5m
    interval_minutes = {"1m": 1, "3m": 3, "5m": 5, "15m": 15,
                        "30m": 30, "1h": 60, "2h": 120, "4h": 240,
                        "6h": 360, "1d": 1440}.get(timeframe, 5)
    total_bars = days * 24 * 60 // interval_minutes  # approx

    # Start from days ago
    start_time = datetime.now(timezone.utc) - timedelta(days=days)
    timestamps = [start_time + timedelta(minutes=i*interval_minutes) for i in range(total_bars)]

    # Generate realistic BTC prices around $60k-$70k with some volatility
    base_price = 65000
    prices = [base_price]
    np.random.seed(42)  # For reproducible results

    for i in range(1, total_bars):
        # Random walk with mean reversion
        change = np.random.normal(0, 0.001)  # 0.1% std dev per interval
        new_price = prices[-1] * (1 + change)
        new_price = max(30000, min(100000, new_price))  # Clamp
        prices.append(new_price)

    # Generate OHLCV from prices
    data = []
    for i, ts in enumerate(timestamps):
        price = prices[i]
        # Add some noise for OHLC
        high = price * (1 + abs(np.random.normal(0, 0.0005)))
        low = price * (1 - abs(np.random.normal(0, 0.0005)))
        open_p = prices[i-1] if i > 0 else price
        close_p = price
        volume = np.random.uniform(100, 1000)  # Random volume

        data.append({
            "timestamp": int(ts.timestamp() * 1000),  # ms for consistency
            "open": open_p,
            "high": high,
            "low": low,
            "close": close_p,
            "volume": volume
        })

    df = pd.DataFrame(data)
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    df.drop_duplicates("timestamp", inplace=True)
    df.sort_values("timestamp", inplace=True)
    df.reset_index(drop=True, inplace=True)

    cutoff = pd.Timestamp(datetime.now(timezone.utc) - timedelta(days=days)).tz_localize(None)
    df = df[df["timestamp"] >= cutoff].reset_index(drop=True)
    print(f"  {Fore.GREEN}+{Style.RESET_ALL} {len(df):,} mock candles  "
          f"({df['timestamp'].iloc[0].strftime('%Y-%m-%d')} → "
          f"{df['timestamp'].iloc[-1].strftime('%Y-%m-%d')})")
    return df


def get_live_btc_price() -> float:
    """Fetch current BTC mark price from Delta Exchange."""
    try:
        resp = delta_get("/v2/tickers", params={"symbol": "BTCUSD"})
        return float(resp["result"]["mark_price"])
    except Exception:
        # Fallback to last trade price
        resp = delta_get("/v2/tickers", params={"symbol": "BTCUSD"})
        return float(resp["result"]["close"])


def get_option_mark_price(symbol: str) -> float:
    """
    Get real mark price for a specific Delta option.
    symbol e.g. 'C-BTC-90000-310125'
    """
    try:
        resp = delta_get("/v2/tickers", params={"symbol": symbol})
        return float(resp["result"]["mark_price"])
    except Exception:
        return 0.0


def find_atm_option(option_type: str, spot_price: float,
                    expiry_date: str) -> dict | None:
    """
    Find the nearest ATM option on Delta Exchange.
    option_type: 'call_options' or 'put_options'
    expiry_date: 'DD-MM-YYYY'
    Returns dict with symbol, product_id, strike, mark_price or None.
    """
    try:
        resp = delta_get("/v2/tickers", params={
            "contract_types"         : option_type,
            "underlying_asset_symbols": "BTC",
            "expiry_date"            : expiry_date,
        })
        options = resp.get("result", [])
        if not options:
            return None

        # Find closest strike to current spot
        best = min(options,
                   key=lambda o: abs(float(o.get("strike_price", 0)) - spot_price))
        return {
            "symbol"     : best["symbol"],
            "product_id" : best["product_id"],
            "strike"     : float(best["strike_price"]),
            "mark_price" : float(best.get("mark_price", 0)),
        }
    except Exception as e:
        print(f"  {Fore.YELLOW}Could not fetch live option: {e}{Style.RESET_ALL}")
        return None


# ─────────────────────────────────────────────
#  DELTA EXCHANGE — ORDER PLACEMENT (live mode)
# ─────────────────────────────────────────────
def place_option_order(product_id: int, size: float, side: str,
                       order_type: str = "market_order",
                       limit_price: str = None) -> dict:
    """
    Place an option order on Delta Exchange.
    side: 'buy' or 'sell'
    size: number of contracts (Delta uses integer lots for options)
    """
    body = {
        "product_id" : product_id,
        "size"       : max(1, int(size)),  # Delta requires integer contracts
        "side"       : side,
        "order_type" : order_type,
    }
    if limit_price:
        body["limit_price"] = limit_price

    resp = delta_signed("POST", "/v2/orders", body)
    return resp


def get_wallet_balance() -> float:
    """Get USDT wallet balance from Delta Exchange."""
    try:
        resp = delta_signed("GET", "/v2/wallet/balances")
        for asset in resp.get("result", []):
            if asset.get("asset_symbol") in ("USDT", "USD"):
                return float(asset.get("available_balance", 0))
        return 0.0
    except Exception as e:
        print(f"  {Fore.RED}Could not fetch balance: {e}{Style.RESET_ALL}")
        return 0.0


# ─────────────────────────────────────────────
#  INDICATORS
# ─────────────────────────────────────────────
def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    close = df["close"]
    df["EMA9"]   = close.ewm(span=9,   adjust=False).mean()
    df["EMA21"]  = close.ewm(span=21,  adjust=False).mean()
    df["EMA55"]  = close.ewm(span=55,  adjust=False).mean()
    df["EMA200"] = close.ewm(span=200, adjust=False).mean()
    df["RSI"]    = RSIIndicator(close=close, window=14).rsi()
    df["ATR"]    = AverageTrueRange(high=df["high"], low=df["low"],
                                    close=close, window=14).average_true_range()
    df["VOL_AVG"] = df["volume"].rolling(20).mean()
    df["ADX"]    = ADXIndicator(high=df["high"], low=df["low"],
                                close=close, window=14).adx()
    log_ret  = np.log(close / close.shift(1))
    df["IV"] = (log_ret.rolling(IV_LOOKBACK_BARS).std()
                .mul(math.sqrt(BARS_PER_YEAR))
                .mul(IV_PREMIUM)
                .clip(IV_MIN, IV_MAX))
    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


# ─────────────────────────────────────────────
#  BLACK-SCHOLES
# ─────────────────────────────────────────────
def bs_price(S, K, T, iv, r=0.0, opt="call") -> float:
    if T <= 1e-9:
        return max(0.0, S - K) if opt == "call" else max(0.0, K - S)
    d1 = (math.log(S / K) + (r + 0.5*iv**2)*T) / (iv*math.sqrt(T))
    d2 = d1 - iv*math.sqrt(T)
    if opt == "call":
        return max(0.0, S*norm.cdf(d1) - K*math.exp(-r*T)*norm.cdf(d2))
    return max(0.0, K*math.exp(-r*T)*norm.cdf(-d2) - S*norm.cdf(-d1))


def bs_delta_val(S, K, T, iv, opt="call") -> float:
    if T <= 1e-9:
        return 1.0 if (opt == "call" and S > K) else 0.0
    d1 = (math.log(S / K) + 0.5*iv**2*T) / (iv*math.sqrt(T))
    return norm.cdf(d1) if opt == "call" else norm.cdf(d1) - 1.0


def bars_to_years(bars: int) -> float:
    return max(0.0, bars / BARS_PER_YEAR)


# ─────────────────────────────────────────────
#  SIGNAL LOGIC
# ─────────────────────────────────────────────
def call_signal(row, prev, df, i):
    if i < C_EMA200_SLOPE_BARS:
        return False, ""
    e200_chg = ((row["EMA200"] - df.iloc[i-C_EMA200_SLOPE_BARS]["EMA200"])
                / df.iloc[i-C_EMA200_SLOPE_BARS]["EMA200"] * 100)
    slope_ok = (i >= C_SLOPE_LOOKBACK and
                row["EMA9"]  > df.iloc[i-C_SLOPE_LOOKBACK]["EMA9"] and
                row["EMA21"] > df.iloc[i-C_SLOPE_LOOKBACK]["EMA21"])
    ok = (e200_chg > 0
          and row["close"] > row["EMA200"]
          and row["EMA9"] > row["EMA21"] > row["EMA55"]
          and abs(row["close"]-row["EMA21"])/row["EMA21"] <= C_PULLBACK_BAND
          and C_RSI_MIN <= row["RSI"] <= C_RSI_MAX
          and row["volume"] > C_VOLUME_MULT * row["VOL_AVG"]
          and row["ADX"] >= C_ADX_MIN
          and slope_ok)
    reason = (f"CALL | EMA9>21>55 | RSI={row['RSI']:.1f} | "
              f"Vol {row['volume']/row['VOL_AVG']:.2f}x | ADX={row['ADX']:.1f}"
              if ok else "")
    return ok, reason


def put_signal(row, prev, df, i):
    if i < P_EMA200_SLOPE_BARS:
        return False, ""
    e200_chg = ((row["EMA200"] - df.iloc[i-P_EMA200_SLOPE_BARS]["EMA200"])
                / df.iloc[i-P_EMA200_SLOPE_BARS]["EMA200"] * 100)
    slope_ok = (i >= P_SLOPE_LOOKBACK and
                row["EMA9"]  < df.iloc[i-P_SLOPE_LOOKBACK]["EMA9"] and
                row["EMA21"] < df.iloc[i-P_SLOPE_LOOKBACK]["EMA21"])
    ok = (e200_chg < 0
          and row["close"] < row["EMA200"]
          and row["EMA9"] < row["EMA21"] < row["EMA55"]
          and abs(row["close"]-row["EMA21"])/row["EMA21"] <= P_PULLBACK_BAND
          and P_RSI_MIN <= row["RSI"] <= P_RSI_MAX
          and row["volume"] > P_VOLUME_MULT * row["VOL_AVG"]
          and row["ADX"] >= P_ADX_MIN
          and slope_ok)
    reason = (f"PUT | EMA9<21<55 | RSI={row['RSI']:.1f} | "
              f"Vol {row['volume']/row['VOL_AVG']:.2f}x | ADX={row['ADX']:.1f}"
              if ok else "")
    return ok, reason


# ─────────────────────────────────────────────
#  BACKTEST ENGINE  (unchanged from v3)
# ─────────────────────────────────────────────
def run_backtest(df: pd.DataFrame) -> dict:
    balance     = STARTING_BALANCE
    position    = None
    consec_loss = 0
    cooldown    = 0
    bars_gap    = MIN_BARS_GAP
    trades                   = []
    equity_ts                = []
    call_entries, call_exits = [], []
    put_entries,  put_exits  = [], []

    for i in range(1, len(df)):
        row   = df.iloc[i]
        prev  = df.iloc[i-1]
        price = float(row["close"])
        ts    = row["timestamp"]
        iv    = float(row["IV"])

        if position is not None:
            bh    = i - position["entry_bar"]
            T_l   = bars_to_years(max(EXPIRY_BARS-bh, 0))
            mv    = bs_price(price, position["strike"], T_l, iv, opt=position["type"])
            mk_pnl= (mv - position["entry_premium"]) * position["contracts"]
        else:
            mk_pnl = 0.0
        equity_ts.append((ts, balance + mk_pnl))

        if cooldown  > 0: cooldown  -= 1
        if bars_gap  < MIN_BARS_GAP: bars_gap += 1

        if position is not None:
            bh        = i - position["entry_bar"]
            T_l       = bars_to_years(max(EXPIRY_BARS-bh, 0))
            cur       = bs_price(price, position["strike"], T_l, iv, opt=position["type"])
            prem      = position["entry_premium"]
            contr     = position["contracts"]
            tot_cur   = cur * contr
            tot_paid  = prem * contr

            exit_r, exit_v = None, cur
            if tot_cur >= tot_paid * TP_PREMIUM_MULT:
                exit_r = f"Take-profit ({cur/prem:.2f}× premium)"
            elif tot_cur <= tot_paid * SL_PREMIUM_MULT:
                exit_r = f"Stop-loss (lost {(1-cur/prem)*100:.0f}%)"
            elif EXPIRY_BARS - bh <= 0:
                exit_r = "Expiry"
                exit_v = max(0.0, (price-position["strike"]) if position["type"]=="call"
                             else (position["strike"]-price))

            if exit_r:
                profit  = (exit_v - prem) * contr
                balance += tot_paid + profit
                trades.append({
                    "type": position["type"], "entry_time": position["entry_time"],
                    "exit_time": ts, "entry_price": position["entry_spot"],
                    "exit_price": price, "strike": position["strike"],
                    "entry_premium": prem, "exit_premium": exit_v,
                    "contracts": contr, "cost": tot_paid, "profit": profit,
                    "pct_gain": profit/tot_paid*100 if tot_paid>0 else 0,
                    "iv": position["entry_iv"], "delta": position["entry_delta"],
                    "exit_reason": exit_r, "bars_held": bh,
                })
                (call_exits if position["type"]=="call" else put_exits).append((ts,price))
                position = None; bars_gap = 0
                consec_loss = 0 if "Take-profit" in exit_r else consec_loss + 1
                if consec_loss >= MAX_CONSEC_LOSS:
                    cooldown = COOLDOWN_BARS; consec_loss = 0
                continue

        if position is None and bars_gap >= MIN_BARS_GAP and cooldown == 0:
            T_e = bars_to_years(EXPIRY_BARS)

            def try_open(ot, sig_fn):
                nonlocal balance, position, consec_loss
                ok, reason = sig_fn(row, prev, df, i)
                if not ok: return False
                K       = round(price / 100) * 100
                prem    = bs_price(price, K, T_e, iv, opt=ot)
                if prem <= 0: return False
                budget  = balance * OPTION_RISK_PCT
                contr   = budget / prem
                if budget > balance: return False
                balance -= budget
                position = {
                    "type": ot, "entry_bar": i, "entry_time": ts,
                    "entry_spot": price, "strike": K, "entry_premium": prem,
                    "entry_iv": iv,
                    "entry_delta": bs_delta_val(price, K, T_e, iv, opt=ot),
                    "contracts": contr, "reason": reason,
                }
                (call_entries if ot=="call" else put_entries).append((ts, price))
                consec_loss = 0
                return True

            if not try_open("call", call_signal):
                try_open("put", put_signal)

    if position is not None:
        lp  = float(df.iloc[-1]["close"])
        p   = position["entry_premium"]; c = position["contracts"]
        ev  = max(0.0, (lp-position["strike"]) if position["type"]=="call"
                  else (position["strike"]-lp))
        pr  = (ev-p)*c
        balance += p*c + pr
        trades.append({
            "type": position["type"], "entry_time": position["entry_time"],
            "exit_time": df.iloc[-1]["timestamp"], "entry_price": position["entry_spot"],
            "exit_price": lp, "strike": position["strike"],
            "entry_premium": p, "exit_premium": ev, "contracts": c,
            "cost": p*c, "profit": pr,
            "pct_gain": pr/(p*c)*100 if p*c>0 else 0,
            "iv": position["entry_iv"], "delta": position["entry_delta"],
            "exit_reason": "End-of-data", "bars_held": len(df)-1-position["entry_bar"],
        })

    return {
        "trades": trades, "equity_ts": equity_ts,
        "call_entries": call_entries, "call_exits": call_exits,
        "put_entries": put_entries, "put_exits": put_exits,
        "final_equity": balance, "df": df,
    }


# ─────────────────────────────────────────────
#  LIVE PAPER TRADING LOOP
# ─────────────────────────────────────────────
def live_paper_trade():
    """
    Live paper trading loop.
    Fetches real prices from Delta Exchange every LIVE_POLL_SECONDS.
    Signals are based on rolling indicator calculation.
    Orders are logged (paper) — set PAPER=False to place real orders.
    """
    PAPER = True   # set False to place real orders via Delta API

    print(f"\n{Fore.CYAN}{'='*66}")
    print(f"  LIVE {'PAPER' if PAPER else 'REAL'} TRADING — Delta Exchange")
    print(f"  BTC Options | CALL + PUT | {EXPIRY_HOURS}h expiry")
    print(f"  Balance: ${STARTING_BALANCE:.2f} | Risk/trade: {OPTION_RISK_PCT*100:.0f}%")
    if not PAPER:
        print(f"  {Fore.RED}REAL ORDERS ENABLED — real money at risk!{Style.RESET_ALL}")
    print(f"{'='*66}{Style.RESET_ALL}\n")

    balance     = STARTING_BALANCE
    position    = None
    consec_loss = 0
    cooldown    = 0
    bars_gap    = MIN_BARS_GAP
    trades      = []

    # Rolling candle buffer for indicators
    buffer: list[dict] = []
    BUFFER_SIZE = max(300, IV_LOOKBACK_BARS + 50)  # enough history for all indicators

    def buffer_to_df() -> pd.DataFrame | None:
        if len(buffer) < IV_LOOKBACK_BARS + 50:
            return None
        df = pd.DataFrame(buffer)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        for col in ["open","high","low","close","volume"]:
            df[col] = pd.to_numeric(df[col])
        return add_indicators(df)

    # Pre-fill buffer from history
    print(f"  Pre-loading {IV_LOOKBACK_BARS + 50} candles…")
    hist_df = fetch_btc_candles(TIMEFRAME, days=5)
    for _, r in hist_df.tail(BUFFER_SIZE).iterrows():
        buffer.append(r.to_dict())
    print(f"  {Fore.GREEN}+{Style.RESET_ALL} Buffer ready. Starting live loop "
          f"(polling every {LIVE_POLL_SECONDS}s)…\n")

    while True:
        try:
            now    = datetime.now().strftime("%H:%M:%S")
            price  = get_live_btc_price()

            # Append a synthetic "current bar" to buffer
            buffer.append({
                "timestamp": datetime.utcnow(),
                "open": price, "high": price, "low": price,
                "close": price, "volume": 0,
            })
            if len(buffer) > BUFFER_SIZE:
                buffer.pop(0)

            df = buffer_to_df()
            if df is None or len(df) < 2:
                print(f"[{now}] Waiting for indicator warmup…")
                time.sleep(LIVE_POLL_SECONDS)
                continue

            row  = df.iloc[-1]
            prev = df.iloc[-2]
            iv   = float(row["IV"])
            i    = len(df) - 1

            if cooldown  > 0: cooldown  -= 1
            if bars_gap  < MIN_BARS_GAP: bars_gap += 1

            # Mark-to-market display
            if position is not None:
                bars_held = position.get("bars_held", 0) + 1
                position["bars_held"] = bars_held
                T_l  = bars_to_years(max(EXPIRY_BARS - bars_held, 0))
                live_val = get_option_mark_price(position.get("delta_symbol", "")) \
                           if position.get("delta_symbol") else \
                           bs_price(price, position["strike"], T_l, iv,
                                    opt=position["type"])
                unreal = (live_val - position["entry_premium"]) * position["contracts"]
                print(f"[{now}] BTC ${price:,.0f} | "
                      f"Position: {position['type'].upper()} "
                      f"K={position['strike']:,.0f} | "
                      f"Unrealised: ${unreal:+.4f} | "
                      f"IV: {iv*100:.0f}%")

                # Exit check
                prem = position["entry_premium"]
                contr = position["contracts"]
                if live_val >= prem * TP_PREMIUM_MULT:
                    reason = f"Take-profit ({live_val/prem:.2f}× premium)"
                    profit = (live_val - prem) * contr
                    balance += prem*contr + profit
                    print(f"\n{Fore.GREEN}  TP HIT — closing {position['type'].upper()} "
                          f"| Profit: ${profit:+.4f}{Style.RESET_ALL}")
                    if not PAPER and position.get("delta_product_id"):
                        place_option_order(position["delta_product_id"],
                                           contr, "sell")
                    trades.append({**position, "exit_time": now,
                                   "exit_price": price, "profit": profit,
                                   "pct_gain": profit/(prem*contr)*100,
                                   "exit_reason": reason})
                    position = None; bars_gap = 0; consec_loss = 0

                elif live_val <= prem * SL_PREMIUM_MULT:
                    reason = f"Stop-loss (lost {(1-live_val/prem)*100:.0f}%)"
                    profit = (live_val - prem) * contr
                    balance += prem*contr + profit
                    print(f"\n{Fore.RED}  SL HIT — closing {position['type'].upper()} "
                          f"| Loss: ${profit:+.4f}{Style.RESET_ALL}")
                    if not PAPER and position.get("delta_product_id"):
                        place_option_order(position["delta_product_id"],
                                           contr, "sell")
                    trades.append({**position, "exit_time": now,
                                   "exit_price": price, "profit": profit,
                                   "pct_gain": profit/(prem*contr)*100,
                                   "exit_reason": reason})
                    position = None; bars_gap = 0
                    consec_loss += 1
                    if consec_loss >= MAX_CONSEC_LOSS:
                        cooldown = COOLDOWN_BARS; consec_loss = 0

            else:
                print(f"[{now}] BTC ${price:,.0f} | "
                      f"RSI={row['RSI']:.1f} | ADX={row['ADX']:.1f} | "
                      f"IV={iv*100:.0f}% | "
                      f"Balance: ${balance:.4f}")

                if bars_gap >= MIN_BARS_GAP and cooldown == 0:
                    c_ok, c_reason = call_signal(row, prev, df, i)
                    p_ok, p_reason = put_signal(row, prev, df, i)
                    T_e = bars_to_years(EXPIRY_BARS)

                    for opt_type, sig_ok, reason in [
                            ("call", c_ok, c_reason),
                            ("put",  p_ok, p_reason)]:
                        if not sig_ok:
                            continue

                        K      = round(price / 100) * 100
                        prem   = bs_price(price, K, T_e, iv, opt=opt_type)
                        if prem <= 0:
                            continue
                        budget = balance * OPTION_RISK_PCT
                        contr  = budget / prem

                        # Find real Delta option symbol
                        expiry_dt  = datetime.utcnow() + timedelta(hours=EXPIRY_HOURS)
                        expiry_str = expiry_dt.strftime("%d-%m-%Y")
                        ctype      = "call_options" if opt_type=="call" else "put_options"
                        opt_info   = find_atm_option(ctype, price, expiry_str)

                        delta_sym  = opt_info["symbol"]    if opt_info else None
                        delta_pid  = opt_info["product_id"] if opt_info else None
                        real_prem  = opt_info["mark_price"] if opt_info else prem

                        balance -= budget
                        position = {
                            "type"           : opt_type,
                            "entry_time"     : now,
                            "entry_spot"     : price,
                            "strike"         : K,
                            "entry_premium"  : real_prem if real_prem > 0 else prem,
                            "contracts"      : contr,
                            "entry_iv"       : iv,
                            "entry_delta"    : bs_delta_val(price, K, T_e, iv, opt=opt_type),
                            "delta_symbol"   : delta_sym,
                            "delta_product_id": delta_pid,
                            "bars_held"      : 0,
                            "reason"         : reason,
                        }

                        print(f"\n{Fore.GREEN if opt_type=='call' else Fore.CYAN}"
                              f"  {'CALL ▲' if opt_type=='call' else 'PUT  ▼'} SIGNAL  "
                              f"| BTC ${price:,.0f} | Strike ${K:,.0f} | "
                              f"Premium ${real_prem:.2f} | {reason}")
                        if delta_sym:
                            print(f"  Delta symbol: {delta_sym}")
                        if not PAPER and delta_pid:
                            order = place_option_order(delta_pid, contr, "buy")
                            print(f"  Order placed: {order.get('result', {}).get('id', 'N/A')}")
                        else:
                            print(f"  [PAPER] Would buy {contr:.5f} contracts "
                                  f"of {delta_sym or 'simulated option'} @ ${real_prem:.2f}")
                        print(Style.RESET_ALL)
                        break  # only one trade at a time

        except KeyboardInterrupt:
            print(f"\n{Fore.YELLOW}  Live loop stopped.{Style.RESET_ALL}")
            break
        except Exception as e:
            print(f"  {Fore.RED}Error: {e}{Style.RESET_ALL}")

        time.sleep(LIVE_POLL_SECONDS)

    # Final summary
    print(f"\n{Fore.CYAN}  Session summary: "
          f"{len(trades)} trades | "
          f"Final balance: ${balance:.4f} | "
          f"P&L: ${balance-STARTING_BALANCE:+.4f}{Style.RESET_ALL}")


# ─────────────────────────────────────────────
#  REPORT + CHART  (same as v3)
# ─────────────────────────────────────────────
def print_report(result: dict):
    trades  = result["trades"]
    eq      = result["final_equity"]
    pnl     = eq - STARTING_BALANCE
    pnl_pct = pnl / STARTING_BALANCE * 100
    gc      = Fore.GREEN if pnl >= 0 else Fore.RED

    def row(label, val):
        print(f"  {label:<38} {val}")

    def section(label, tl):
        if not tl: print(f"  {label:<22} No trades"); return
        wins  = [t for t in tl if t["profit"]>0]
        tp_h  = sum(1 for t in tl if "Take-profit" in t["exit_reason"])
        sl_h  = sum(1 for t in tl if "Stop-loss"   in t["exit_reason"])
        exp_h = sum(1 for t in tl if "Expiry"      in t["exit_reason"])
        total = sum(t["profit"] for t in tl)
        wr    = len(wins)/len(tl)*100
        tc    = Fore.GREEN if total>=0 else Fore.RED
        wc    = Fore.GREEN if wr>=40 else Fore.YELLOW if wr>=30 else Fore.RED
        avg_iv= sum(t["iv"] for t in tl)/len(tl)*100
        print(f"  {label:<22} Trades:{len(tl):>3}  "
              f"Win:{wc}{wr:.0f}%{Style.RESET_ALL}  "
              f"P&L:{tc}${total:+.4f}{Style.RESET_ALL}  "
              f"TP:{tp_h} SL:{sl_h} Exp:{exp_h}  IV:{avg_iv:.0f}%")

    print(f"\n{Fore.CYAN}{'='*72}")
    print(f"  BACKTEST — Delta Exchange BTC Options | CALL + PUT")
    print(f"  {LOOKBACK_DAYS}d | {TIMEFRAME} | Balance: ${STARTING_BALANCE:.2f} | "
          f"Expiry: {EXPIRY_HOURS}h | Risk: {OPTION_RISK_PCT*100:.0f}%/trade")
    print(f"{'='*72}{Style.RESET_ALL}")

    row("Starting balance",  f"${STARTING_BALANCE:.4f}")
    row("Final equity",      f"${eq:.4f}")
    row("Total P&L",         f"{gc}${pnl:+.4f}  ({pnl_pct:+.2f}%){Style.RESET_ALL}")
    row("Total trades",      str(len(trades)))

    if not trades:
        print(f"  {Fore.YELLOW}No trades fired.{Style.RESET_ALL}\n")
        return

    wins   = [t for t in trades if t["profit"]>0]
    losses = [t for t in trades if t["profit"]<=0]
    wr     = len(wins)/len(trades)*100
    wc     = Fore.GREEN if wr>=40 else Fore.YELLOW if wr>=30 else Fore.RED
    row("Win rate",          f"{wc}{wr:.1f}%  ({len(wins)}W / {len(losses)}L){Style.RESET_ALL}")

    if wins:
        best = max(trades, key=lambda t: t["profit"])
        row("Avg win",   f"{Fore.GREEN}${sum(t['profit'] for t in wins)/len(wins):.4f}{Style.RESET_ALL}")
        row("Best trade",f"{Fore.GREEN}${best['profit']:+.4f}  ({best['pct_gain']:+.1f}%)  "
                         f"[{best['type'].upper()}]{Style.RESET_ALL}")
    if losses:
        worst = min(trades, key=lambda t: t["profit"])
        row("Avg loss",   f"{Fore.RED}${sum(t['profit'] for t in losses)/len(losses):.4f}{Style.RESET_ALL}")
        row("Worst trade",f"{Fore.RED}${worst['profit']:+.4f}  ({worst['pct_gain']:+.1f}%)  "
                          f"[{worst['type'].upper()}]{Style.RESET_ALL}")
    if wins and losses:
        rr = (sum(t["profit"] for t in wins)/len(wins)) / \
             abs(sum(t["profit"] for t in losses)/len(losses))
        row("Risk/Reward", f"{rr:.2f}")

    peak=STARTING_BALANCE; max_dd=0.0
    for _,v in result["equity_ts"]:
        peak=max(peak,v); max_dd=max(max_dd,(peak-v)/peak*100)
    row("Max drawdown", f"{Fore.RED}-{max_dd:.2f}%{Style.RESET_ALL}")

    df  = result["df"]
    bh  = (float(df.iloc[-1]["close"])-float(df.iloc[0]["close"]))/float(df.iloc[0]["close"])*100
    row("BTC Buy & Hold", f"{'Fore.GREEN' if bh>=0 else Fore.RED}{bh:+.2f}%{Style.RESET_ALL}")

    section("  CALL (bullish)", [t for t in trades if t["type"]=="call"])
    section("  PUT  (bearish)", [t for t in trades if t["type"]=="put"])

    t_sorted = sorted(trades, key=lambda t: t["entry_time"])
    print(f"\n{Fore.CYAN}{'─'*72}")
    print(f"  TRADE LOG  ({len(t_sorted)} trades)")
    print(f"{'─'*72}{Style.RESET_ALL}")
    print(f"{Fore.CYAN}  {'#':<4}{'Type':<6}{'Entry time':<19}{'Spot':>8}"
          f"{'Strike':>8}{'Prem$':>8}{'Contr':>8}{'P&L$':>9}{'%':>7}  Exit{Style.RESET_ALL}")

    for idx, t in enumerate(t_sorted, 1):
        c  = Fore.GREEN if t["profit"]>=0 else Fore.RED
        tc = Fore.CYAN  if t["type"]=="put" else Fore.GREEN
        et = (t["entry_time"].strftime("%Y-%m-%d %H:%M")
              if hasattr(t["entry_time"],"strftime") else str(t["entry_time"])[:16])
        print(f"  {c}{idx:<4}{tc}{t['type'].upper():<6}{Style.RESET_ALL}"
              f"{c}{et:<19}"
              f"${t['entry_price']:>7,.0f}"
              f"${t['strike']:>7,.0f}"
              f"${t['entry_premium']:>7,.2f}"
              f"{t['contracts']:>8.5f}"
              f"${t['profit']:>+8.4f}"
              f"{t['pct_gain']:>+6.1f}%"
              f"  {t['exit_reason'][:24]}{Style.RESET_ALL}")
    print()


def plot_results(result: dict):
    if not result["trades"]: return
    df=result["df"]; ets=result["equity_ts"]
    eq_t=[t for t,_ in ets]; eq_v=[v for _,v in ets]
    first_px=float(df.iloc[0]["close"])
    bh_v=[STARTING_BALANCE*float(df.iloc[min(j,len(df)-1)]["close"])/first_px
          for j in range(len(eq_t))]

    fig=plt.figure(figsize=(16,14),facecolor="#0d1117")
    fig.suptitle(f"Delta Exchange Options Backtest — BTC {LOOKBACK_DAYS}d ({TIMEFRAME})  |  "
                 f"${STARTING_BALANCE:.2f}  |  CALL▲ + PUT▼  |  {EXPIRY_HOURS}h expiry",
                 color="white",fontsize=12,fontweight="bold",y=0.99)
    gs=GridSpec(4,1,figure=fig,hspace=0.05,height_ratios=[3.5,.8,.8,1.5])

    ax1=fig.add_subplot(gs[0]); ax1.set_facecolor("#0d1117")
    ax1.plot(df["timestamp"],df["close"],color="#58a6ff",lw=0.6,label="Price")
    ax1.plot(df["timestamp"],df["EMA9"],color="#3fb950",lw=0.7,label="EMA9")
    ax1.plot(df["timestamp"],df["EMA21"],color="#d29922",lw=0.7,label="EMA21")
    ax1.plot(df["timestamp"],df["EMA55"],color="#f85149",lw=0.9,label="EMA55")
    ax1.plot(df["timestamp"],df["EMA200"],color="#8b949e",lw=1.4,ls="--",label="EMA200")
    if result["call_entries"]:
        cx,cy=zip(*result["call_entries"]); ax1.scatter(cx,cy,marker="^",color="#3fb950",s=100,zorder=8,label="CALL▲")
    if result["put_entries"]:
        px2,py=zip(*result["put_entries"]); ax1.scatter(px2,py,marker="v",color="#58a6ff",s=100,zorder=8,label="PUT▼")
    if result["call_exits"]:
        ex,ey=zip(*result["call_exits"]); ax1.scatter(ex,ey,marker="x",color="#3fb950",s=60,zorder=7,alpha=0.8)
    if result["put_exits"]:
        ex2,ey2=zip(*result["put_exits"]); ax1.scatter(ex2,ey2,marker="x",color="#58a6ff",s=60,zorder=7,alpha=0.8)
    ax1.set_ylabel("BTC Price (USDT)",color="#8b949e",fontsize=9)
    ax1.tick_params(colors="#8b949e",labelsize=8); ax1.xaxis.set_visible(False)
    ax1.spines[:].set_color("#30363d")
    ax1.legend(loc="upper left",fontsize=7,ncol=5,facecolor="#161b22",labelcolor="white",framealpha=0.7)

    ax2=fig.add_subplot(gs[1],sharex=ax1); ax2.set_facecolor("#0d1117")
    ax2.plot(df["timestamp"],df["IV"]*100,color="#d29922",lw=0.8)
    ax2.fill_between(df["timestamp"],IV_MIN*100,df["IV"]*100,alpha=0.15,color="#d29922")
    ax2.axhline(IV_MIN*100,color="#8b949e",lw=0.5,ls="--",alpha=0.6)
    ax2.set_ylabel("IV %",color="#8b949e",fontsize=9); ax2.tick_params(colors="#8b949e",labelsize=8)
    ax2.xaxis.set_visible(False); ax2.spines[:].set_color("#30363d")
    ax2.text(0.01,0.80,"Implied volatility",transform=ax2.transAxes,fontsize=7,color="#d29922")

    ax3=fig.add_subplot(gs[2],sharex=ax1); ax3.set_facecolor("#0d1117")
    ax3.plot(df["timestamp"],df["RSI"],color="#8b949e",lw=0.8)
    ax3.axhline(C_RSI_MIN,color="#3fb950",lw=0.6,ls="--",alpha=0.8)
    ax3.axhline(C_RSI_MAX,color="#3fb950",lw=0.6,ls="--",alpha=0.8)
    ax3.axhline(P_RSI_MIN,color="#58a6ff",lw=0.6,ls="--",alpha=0.8)
    ax3.axhline(P_RSI_MAX,color="#58a6ff",lw=0.6,ls="--",alpha=0.8)
    ax3.fill_between(df["timestamp"],C_RSI_MIN,C_RSI_MAX,alpha=0.08,color="#3fb950")
    ax3.fill_between(df["timestamp"],P_RSI_MIN,P_RSI_MAX,alpha=0.08,color="#58a6ff")
    ax3.set_ylim(0,100); ax3.set_ylabel("RSI",color="#8b949e",fontsize=9)
    ax3.tick_params(colors="#8b949e",labelsize=8); ax3.xaxis.set_visible(False)
    ax3.spines[:].set_color("#30363d")

    ax4=fig.add_subplot(gs[3],sharex=ax1); ax4.set_facecolor("#0d1117")
    ax4.plot(eq_t,eq_v,color="#3fb950",lw=1.2,label="Options equity")
    ax4.fill_between(eq_t,STARTING_BALANCE,eq_v,where=[v>=STARTING_BALANCE for v in eq_v],alpha=0.15,color="#3fb950")
    ax4.fill_between(eq_t,STARTING_BALANCE,eq_v,where=[v<STARTING_BALANCE for v in eq_v],alpha=0.15,color="#f85149")
    ax4.axhline(STARTING_BALANCE,color="#8b949e",lw=0.5,ls="--",alpha=0.5)
    ax4.plot(eq_t,bh_v[:len(eq_t)],color="#8b949e",lw=0.8,ls="--",alpha=0.7,label="BTC Buy & Hold")
    ax4.set_ylabel("Equity (USDT)",color="#8b949e",fontsize=9)
    ax4.tick_params(colors="#8b949e",labelsize=8)
    ax4.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax4.xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
    plt.setp(ax4.get_xticklabels(),rotation=30,ha="right",fontsize=8,color="#8b949e")
    ax4.spines[:].set_color("#30363d")
    ax4.legend(loc="upper left",fontsize=7,facecolor="#161b22",labelcolor="white",framealpha=0.7)

    plt.tight_layout(rect=[0,0,1,0.98])
    plt.savefig("delta_options_backtest.png",dpi=150,bbox_inches="tight",facecolor="#0d1117")
    print(f"  {Fore.GREEN}+{Style.RESET_ALL} Chart saved → delta_options_backtest.png")
    plt.show()


# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────
def main():
    mode = sys.argv[1].lower() if len(sys.argv) > 1 else "backtest"

    print(f"\n{Fore.CYAN}{'='*72}")
    print(f"  Delta Exchange BTC Options — CALL + PUT")
    print(f"  Mode: {mode.upper()}  |  "
          f"Timeframe: {TIMEFRAME} ({TF_MINUTES}min)  |  "
          f"Bars/hour: {BARS_PER_HOUR}")
    print(f"  Expiry: {EXPIRY_HOURS}h = {EXPIRY_BARS} bars  |  "
          f"IV: {IV_LOOKBACK_HOURS}h window × {IV_PREMIUM}")
    print(f"  Balance: ${STARTING_BALANCE:.2f}  |  "
          f"Risk: {OPTION_RISK_PCT*100:.0f}%/trade  |  "
          f"TP: {TP_PREMIUM_MULT}×  |  SL: {SL_PREMIUM_MULT*100:.0f}%")
    print(f"{'='*72}{Style.RESET_ALL}\n")

    if mode == "live":
        live_paper_trade()
    else:
        df = fetch_btc_candles(TIMEFRAME, LOOKBACK_DAYS)
        print("  Computing indicators + IV…")
        df = add_indicators(df)
        print(f"  {Fore.GREEN}+{Style.RESET_ALL} {len(df):,} candles ready. Running backtest…\n")
        result = run_backtest(df)
        print_report(result)
        plot_results(result)


if __name__ == "__main__":
    main()
