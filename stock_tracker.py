import json
import os
import numpy as np
import pandas as pd
import math
import yfinance as yf
import matplotlib.pyplot as plt
from datetime import datetime, timedelta


STOCK_FILE = "stocks.json"

# --- New constants + helpers for Price Alerts ---
ALERTS_FILE = "alerts.json"

def load_alerts():
    """Load alerts safely; tolerate empty/corrupt files."""
    if not os.path.exists(ALERTS_FILE):
        return []
    try:
        with open(ALERTS_FILE, "r", encoding="utf-8") as f:
            content = f.read().strip()
            if not content:
                return []  # empty file -> no alerts
            return json.loads(content)
    except json.JSONDecodeError:
        # Backup the bad file and start fresh
        backup = f"{ALERTS_FILE}.bak_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        try:
            os.replace(ALERTS_FILE, backup)
            print(f"Warning: alerts file was invalid. Backed up to {backup}. Starting fresh.")
        except Exception:
            print("Warning: alerts file was invalid. Starting fresh.")
        return []

def save_alerts(alerts):
    """Write alerts atomically to avoid partial/corrupt files."""
    tmp = f"{ALERTS_FILE}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(alerts, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, ALERTS_FILE)

def _get_closes_1d(symbol: str, period_days: int) -> pd.Series | None:
    """
    Download and return a 1-D float Series of Close prices for a single symbol.
    Handles MultiIndex columns and coerces to numeric.
    """
    df = yf.download(
        symbol,
        period=f"{period_days}d",
        interval="1d",
        auto_adjust=False,
        progress=False,
        actions=False
    )
    if df is None or df.empty:
        return None

    # Some returns can have MultiIndex columns even for a single ticker
    if isinstance(df.columns, pd.MultiIndex):
        # Prefer the 'Close' level; if multiple, take the first column under 'Close'
        if ("Close" in df.columns.get_level_values(0)):
            close = df["Close"]
            # close may still be a DataFrame with one column—squeeze to Series
            if isinstance(close, pd.DataFrame):
                close = close.iloc[:, 0]
        else:
            return None
    else:
        if "Close" not in df.columns:
            return None
        close = df["Close"]

    # Force numeric, drop NaNs, ensure it's a simple Series
    close = pd.to_numeric(close, errors="coerce").dropna()
    if close.empty:
        return None

    # Normalize index to avoid odd types; we only need order
    close.index = pd.RangeIndex(len(close))
    return close

# ---- Holdings (symbols + shares) ----
def _load_raw_stocks_file():
    if os.path.exists(STOCK_FILE):
        with open(STOCK_FILE, "r", encoding="utf-8") as f:
            content = f.read().strip()
            if not content:
                return None
            try:
                return json.loads(content)
            except json.JSONDecodeError:
                print("Warning: stocks.json invalid. Starting fresh.")
                return None
    return None

def load_holdings():
    """
    Returns a dict:
      {
        "AAPL": {"shares": 12.0},
        "MSFT": {"shares": 5.5},
        ...
      }
    Back-compat:
      - If stocks.json is a list ["AAPL","MSFT"], return {"AAPL":{"shares":0}, "MSFT":{"shares":0}}
      - If value is a number, interpret as shares
    """
    raw = _load_raw_stocks_file()
    holdings = {}

    if raw is None:
        return holdings

    if isinstance(raw, list):
        # old format -> no shares yet
        for sym in raw:
            holdings[str(sym).upper()] = {"shares": 0.0}
        return holdings

    if isinstance(raw, dict):
        # accept {"AAPL": 3} or {"AAPL":{"shares":3}}
        for k, v in raw.items():
            sym = str(k).upper()
            if isinstance(v, dict):
                sh = float(v.get("shares", 0) or 0)
            else:
                # number-like -> shares
                try:
                    sh = float(v)
                except Exception:
                    sh = 0.0
            holdings[sym] = {"shares": sh}
        return holdings

    return holdings

def save_holdings(holdings: dict):
    # normalize + sort keys for nice diffs
    out = {sym.upper(): {"shares": float(data.get("shares", 0) or 0)} for sym, data in holdings.items()}
    tmp = f"{STOCK_FILE}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, STOCK_FILE)

def _compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """
    Wilder's RSI using EWM(alpha=1/period).
    Returns a Series aligned to the input series index.
    """
    s = pd.to_numeric(series, errors="coerce").dropna()
    if len(s) < period + 1:
        # Return an all-NaN series aligned to original for consistent downstream handling
        return pd.Series(index=series.index, dtype=float)

    delta = s.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)

    avg_gain = gain.ewm(alpha=1/period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1/period, adjust=False, min_periods=period).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    # Reindex back to original shape
    return rsi.reindex(series.index)

def get_price(symbol):
    """Fetch the latest price robustly, even on weekends/holidays."""
    try:
        t = yf.Ticker(symbol)

        # Fast path
        try:
            p = t.fast_info.get("last_price", None)
            if p is not None:
                return float(p)
        except Exception:
            pass

        # History fallback (last available close)
        hist = t.history(period="7d", interval="1d", auto_adjust=False)
        if not hist.empty and "Close" in hist:
            last_close = hist["Close"].dropna().iloc[-1]
            if pd.notna(last_close):
                return float(last_close)

        # Legacy fallback
        p = t.info.get("regularMarketPrice")
        return float(p) if p is not None else None

    except Exception as e:
        print(f"Error fetching price for {symbol}: {e}")
        return None

def _get_profile(symbol: str) -> dict:
    """
    Return a normalized profile for stocks & ETFs:
      {
        'sector': str|None,
        'industry': str|None,
        'is_etf': bool,
        'category': str|None,
        'asset_class': str|None,
        'top_sector': tuple(name, weight) | None
      }
    """
    t = yf.Ticker(symbol)
    info = None
    try:
        info = t.get_info()
    except Exception:
        try:
            info = t.info
        except Exception:
            info = None

    profile = {
        "sector": None,
        "industry": None,
        "is_etf": False,
        "category": None,
        "asset_class": None,
        "top_sector": None,
    }

    if isinstance(info, dict) and info:
        qt = info.get("quoteType") or info.get("quote_type")
        profile["is_etf"] = (str(qt).upper() in {"ETF", "FUND", "MUTUALFUND"})

        profile["sector"] = info.get("sector") or info.get("Sector")
        profile["industry"] = info.get("industry") or info.get("Industry") or info.get("industryDisp")
        profile["category"] = info.get("category") or info.get("fundCategory") or info.get("morningStarCategory")
        profile["asset_class"] = info.get("assetClass") or info.get("asset_class")

        # Try to recover sector weightings for ETFs
        # Yahoo returns a list like [{'technology': 0.29}, {'consumer_cyclical': 0.15}, ...]
        sector_wts = None
        try:
            sector_wts = info.get("sectorWeightings")
        except Exception:
            sector_wts = None

        if sector_wts and isinstance(sector_wts, list):
            flat = {}
            for item in sector_wts:
                if isinstance(item, dict):
                    flat.update(item)
            if flat:
                # Convert 'technology' -> 'Technology', keep highest weight
                name, wt = max(flat.items(), key=lambda kv: (kv[1] if kv[1] is not None else -1))
                nice = name.replace("_", " ").title()
                profile["top_sector"] = (nice, float(wt) if wt is not None else None)

    return profile

def get_symbols():
    """Return the list of all tickers currently in your portfolio"""
    # Example: if you save them in a JSON file
    try:
        with open("portfolio.json", "r") as f:
            data = json.load(f)
            return list(data.keys())   # assumes keys are ticker symbols
    except:
        return []


def show_daily_change():
    """Show % change from the most recent close vs the prior close, with colors."""
    stocks = load_stocks()
    if not stocks:
        print("No stocks to check. Add some first.")
        return

    print("\nDaily % Change for Tracked Stocks (last close vs prior close):")

    for symbol in stocks:
        try:
            hist = yf.download(
                symbol,
                period="10d", interval="1d",
                auto_adjust=False, progress=False, actions=False
            )
            closes = hist["Close"].dropna()
            if len(closes) < 2:
                print(f"{symbol}: Not enough data.")
                continue

            prev_close = float(closes.iloc[-2])
            last_close = float(closes.iloc[-1])
            if prev_close == 0:
                print(f"{symbol}: Data unavailable.")
                continue

            change_percent = ((last_close - prev_close) / prev_close) * 100.0
            color = "\033[92m" if change_percent > 0 else ("\033[91m" if change_percent < 0 else "\033[0m")
            reset = "\033[0m"
            print(f"{symbol}: {color}{change_percent:+.2f}%{reset}")

        except Exception as e:
            print(f"{symbol}: Error retrieving data. ({e})")
    
def load_stocks():
    """Return a list of tracked symbols (back-compat for old code)."""
    holdings = load_holdings()
    return sorted(holdings.keys())

def save_stocks(stocks):
    """(Deprecated) Kept for back-compat: upgrade list -> holdings with 0 shares."""
    holdings = load_holdings()
    for s in stocks:
        holdings.setdefault(s.upper(), {"shares": 0.0})
    save_holdings(holdings)

def add_stock(symbol):
    symbol = symbol.upper().strip()
    holdings = load_holdings()
    if symbol in holdings:
        print(f"⚠️ {symbol} is already in your list.")
    else:
        holdings[symbol] = {"shares": 0.0}
        save_holdings(holdings)
        print(f"✅ Added: {symbol}")

def remove_stock(symbol):
    symbol = symbol.upper().strip()
    holdings = load_holdings()
    if symbol in holdings:
        holdings.pop(symbol)
        save_holdings(holdings)
        print(f"❎ Removed: {symbol}")
    else:
        print(f"🚫 {symbol} is not in your list.")

def show_stocks():
    """Display currently tracked stock symbols."""
    stocks = load_stocks()
    if stocks:
        print("📊 Tracked Stocks:")
        for i, sym in enumerate(stocks, 1):
            print(f"{i}. {sym}")
    else:
        print("📭 No stocks tracked yet.")

def view_portfolio():
    """Display all tracked stock symbols with their latest prices."""
    stocks = load_stocks()
    if not stocks:
        print("No stocks in your portfolio.")
        return

    print("Current Portfolio:")
    for symbol in stocks:
        price = get_price(symbol)
        if price is not None:
            print(f"{symbol}: ${price:.2f}")
        else:
            print(f"{symbol}: Price unavailable.")

def simulate_allocation():
    """Simulate how much of each stock you can buy with a given investment."""
    stocks = load_stocks()
    if not stocks:
        print("No stocks to simulate. Add some first.")
        return

    try:
        total_investment = float(input("Enter the amount you'd like to invest (e.g., 100): $"))
    except ValueError:
        print("Invalid input. Please enter a number.")
        return

    prices = {}
    total_price = 0

    print("\nSimulated Allocation:")
    for symbol in stocks:
        price = get_price(symbol)
        if price is not None and price > 0:
            prices[symbol] = price
            total_price += price
        else:
            print(f"{symbol}: Skipped (invalid price)")

    if not prices:
        print("No valid prices to simulate.")
        return

    remaining = total_investment
    for symbol, price in prices.items():
        portion = total_investment / len(prices)  # Equal split per stock
        shares = portion / price
        used = shares * price
        remaining -= used
        print(f"{symbol}: ${price:.2f} | Buy ~{shares:.4f} shares | ${used:.2f} used")

    print(f"\nRemaining (unallocated) amount: ${remaining:.2f}")

def simulate_weighted_allocation():
    """Simulate investment allocation based on custom weight per stock."""
    stocks = load_stocks()
    if not stocks:
        print("No stocks to simulate. Add some first.")
        return

    try:
        total_investment = float(input("Enter total investment amount (e.g., 100): $"))
    except ValueError:
        print("Invalid input. Please enter a number.")
        return

    print("\nEnter allocation weight (%) for each stock (must total 100):")
    weights = {}
    total_weight = 0

    for symbol in stocks:
        try:
            weight = float(input(f"{symbol}: "))
            if weight < 0:
                print("Weight cannot be negative.")
                return
            weights[symbol] = weight
            total_weight += weight
        except ValueError:
            print("Invalid input. Please enter a number.")
            return

    if round(total_weight, 2) != 100.0:
        print(f"Total weight is {total_weight}%. Please make sure it adds up to 100%.")
        return

    print("\nWeighted Investment Allocation:")
    for symbol in stocks:
        price = get_price(symbol)
        if price is None or price <= 0:
            print(f"{symbol}: Skipped (invalid price)")
            continue

        weight = weights[symbol]
        allocated = (weight / 100) * total_investment
        shares = allocated / price
        print(f"{symbol}: ${price:.2f} | {weight}% | Buy ~{shares:.4f} shares | ${allocated:.2f} used")

def plot_historical_prices():
    """Plot the past 30 days of historical closing prices for each tracked stock."""
    stocks = load_stocks()
    if not stocks:
        print("No stocks to plot. Add some first.")
        return

    end_date = datetime.today()
    start_date = end_date - timedelta(days=30)

    for symbol in stocks:
        try:
            data = yf.download(
                symbol,
                start=start_date.strftime('%Y-%m-%d'),
                end=end_date.strftime('%Y-%m-%d'),
                interval="1d",
                auto_adjust=False,
                progress=False,
                actions=False
            )
            if data.empty:
                print(f"No data found for {symbol}.")
                continue

            plt.figure(figsize=(10, 4))
            plt.plot(data['Close'], label=f'{symbol} Close Price')
            plt.title(f"{symbol} - Last 30 Days")
            plt.xlabel("Date")
            plt.ylabel("Price (USD)")
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            plt.show()

        except Exception as e:
            print(f"Error fetching data for {symbol}: {e}")

def simulate_portfolio_value():
    """
    What would $X invested equally across tracked stocks X days ago be worth today?
    Uses close-to-close prices, handles weekends/holidays, and avoids Series truth-value pitfalls.
    """
    stocks = load_stocks()
    if not stocks:
        print("No stocks to simulate. Add some first.")
        return

    amt_text  = input("Enter total amount to simulate (default $20): $").strip()
    days_text = input("How many days ago? (e.g., 30): ").strip()

    try:
        total_invest = float(amt_text) if amt_text else 20.0
        days_ago = int(days_text)
        if total_invest <= 0 or days_ago <= 0:
            print("Amount and days must be positive.")
            return
    except ValueError:
        print("Invalid input. Please enter numeric values.")
        return

    # Helper: robust scalar extraction (avoids float(Series) FutureWarning)
    def to_scalar(x):
        # If we somehow got a 1-element Series, take its first element
        if isinstance(x, pd.Series):
            if x.empty:
                return float("nan")
            x = x.iloc[0]
        # Prefer .item() for numpy scalars
        if hasattr(x, "item"):
            return x.item()
        return float(x)

    # Pad a bit to get a trading day on/after target_date
    period_days = days_ago + 10
    target_ts   = pd.Timestamp((datetime.today() - timedelta(days=days_ago)).date())
    per_stock   = total_invest / len(stocks)

    print("\nTotal Portfolio Value Simulation")
    print(f"Amount: ${total_invest:.2f}, Days ago: {days_ago}")
    print("-" * 60)

    total_then = 0.0
    total_now  = 0.0
    used = 0

    for symbol in stocks:
        try:
            hist = yf.download(
                symbol,
                period=f"{period_days}d",
                interval="1d",
                auto_adjust=False,   # explicit -> no FutureWarning
                progress=False,
                actions=False
            )

            if hist is None or hist.empty or "Close" not in hist:
                print(f"{symbol}: No historical data; skipped.")
                continue

            closes = hist["Close"]

            # If Yahoo returns a DataFrame (MultiIndex/odd shape), squeeze to a single Series
            if isinstance(closes, pd.DataFrame):
                # If multiple columns, take the first; otherwise squeeze
                if closes.shape[1] >= 1:
                    closes = closes.iloc[:, 0]
                closes = closes.squeeze()

            closes = pd.to_numeric(closes, errors="coerce").dropna()
            if closes.empty:
                print(f"{symbol}: No valid close prices; skipped.")
                continue

            # pick first bar ON/AFTER target date
            idx = closes.index.searchsorted(target_ts, side="left")
            if idx >= len(closes):
                print(f"{symbol}: No trading data on/after {target_ts.date()}; skipped.")
                continue

            first_close = to_scalar(closes.iloc[idx])
            last_close  = to_scalar(closes.iloc[-1])

            if not (first_close > 0 and last_close > 0 and np.isfinite(first_close) and np.isfinite(last_close)):
                print(f"{symbol}: Invalid close prices; skipped.")
                continue

            shares = per_stock / first_close
            total_then += shares * first_close
            total_now  += shares * last_close
            used += 1

            change_pct = ((last_close - first_close) / first_close) * 100.0
            print(f"{symbol}: then ${first_close:.2f} → now ${last_close:.2f} | {change_pct:+.2f}%")

        except Exception as e:
            print(f"{symbol}: Error fetching data; skipped. ({e})")

    if used == 0:
        print("\nNo valid stocks to simulate.")
        return

    gain = total_now - total_then
    gain_pct = (gain / total_then) * 100.0 if total_then else 0.0

    print("-" * 60)
    print(f"Invested (then): ${total_then:.2f}")
    print(f"Value (now):     ${total_now:.2f}")
    print(f"Result: {gain:+.2f} ({gain_pct:+.2f}%)")

def check_volatility():
    """
    Calculate and rank stocks by recent price volatility.
    Uses std dev of daily returns over N days (default 30), plus annualized vol.
    """
    stocks = load_stocks()
    if not stocks:
        print("No stocks to analyze. Add some first.")
        return

    days_text = input("Lookback window in days (default 30): ").strip()
    try:
        lookback = int(days_text) if days_text else 30
        if lookback <= 5:
            print("Please choose a window > 5 days for a meaningful result.")
            return
    except ValueError:
        print("Invalid input. Please enter an integer.")
        return

    pad = 10  # cushion for weekends/holidays
    period_days = lookback + pad

    results = []
    for symbol in stocks:
        try:
            hist = yf.download(
                symbol,
                period=f"{period_days}d",
                interval="1d",
                auto_adjust=False,   # explicit to avoid FutureWarning, keep consistency
                progress=False,
                actions=False
            )

            if hist.empty or "Close" not in hist:
                print(f"{symbol}: No historical data; skipped.")
                continue

            closes = hist["Close"].dropna()
            if len(closes) < 2:
                print(f"{symbol}: Not enough data; skipped.")
                continue

            # Use the most recent `lookback` closes (if we have more due to padding)
            closes = closes.iloc[-lookback:]
            if len(closes) < 2:
                print(f"{symbol}: Not enough data in window; skipped.")
                continue

            returns = closes.pct_change().dropna()
            if returns.empty:
                print(f"{symbol}: No returns computed; skipped.")
                continue

            daily_vol = float(returns.std())                 # daily standard deviation
            ann_vol   = daily_vol * math.sqrt(252)           # annualized volatility

            results.append({
                "symbol": symbol,
                "daily_vol": daily_vol,
                "annualized_vol": ann_vol
            })

        except Exception as e:
            print(f"{symbol}: Error computing volatility; skipped. ({e})")

    if not results:
        print("\nNo valid volatility results.")
        return

    # Rank by annualized volatility, descending
    results.sort(key=lambda x: x["annualized_vol"], reverse=True)

    print("\nRecent Volatility Ranking (lookback: {} days)".format(lookback))
    print("-" * 60)
    print(f"{'Rank':>4}  {'Symbol':<8}  {'Daily Vol %':>12}  {'Annualized %':>14}")
    print("-" * 60)
    for i, row in enumerate(results, 1):
        dv = row["daily_vol"] * 100.0
        av = row["annualized_vol"] * 100.0
        print(f"{i:>4}  {row['symbol']:<8}  {dv:>12.2f}  {av:>14.2f}")

def set_price_alert():
    """Create or update a price alert for a given stock."""
    symbol = input("Enter stock symbol (e.g., AAPL): ").upper().strip()
    if not symbol:
        print("Symbol required.")
        return

    direction = input("Alert when price goes ABOVE or BELOW target? (above/below): ").strip().lower()
    if direction not in {"above", "below"}:
        print("Please type 'above' or 'below'.")
        return

    try:
        target = float(input("Target price (e.g., 150): ").strip())
        if target <= 0:
            print("Target must be positive.")
            return
    except ValueError:
        print("Invalid target price.")
        return

    alerts = load_alerts()

    # If an alert for this symbol+direction exists, update it; else add a new one
    updated = False
    for a in alerts:
        if a["symbol"] == symbol and a["direction"] == direction:
            a["target"] = target
            updated = True
            break
    if not updated:
        alerts.append({"symbol": symbol, "direction": direction, "target": target})

    save_alerts(alerts)
    print(f"Alert set: {symbol} {direction} {target}")

def check_price_alerts():
    """Check all saved alerts against current prices and report any triggers."""
    alerts = load_alerts()
    if not alerts:
        print("No alerts set.")
        return

    print("\nPrice Alerts Status:")
    triggered = []

    # Group by symbol to avoid fetching the same price repeatedly
    symbols = sorted(set(a["symbol"] for a in alerts))
    prices = {}
    for sym in symbols:
        prices[sym] = get_price(sym)

    for a in alerts:
        sym = a["symbol"]
        direction = a["direction"]
        target = a["target"]
        price = prices.get(sym)

        if price is None:
            print(f"{sym}: price unavailable.")
            continue

        hit = (price >= target) if direction == "above" else (price <= target)
        status = "TRIGGERED" if hit else "waiting"
        print(f"{sym}: now ${price:.2f} | target {direction} ${target:.2f} -> {status}")

        if hit:
            triggered.append(a)

    if triggered:
        print("\nTriggered alerts:")
        for a in triggered:
            print(f"- {a['symbol']} {a['direction']} {a['target']}")
        print("\nTip: if you no longer want a triggered alert, remove or update it using 'Manage alerts'.")    

def list_alerts():
    alerts = load_alerts()
    if not alerts:
        print("No alerts set.")
        return
    print("\nCurrent alerts:")
    for i, a in enumerate(alerts, 1):
        print(f"{i}. {a['symbol']} {a['direction']} {a['target']}")

def remove_alert():
    alerts = load_alerts()
    if not alerts:
        print("No alerts to remove.")
        return
    list_alerts()
    choice = input("Enter number to remove (or press Enter to cancel): ").strip()
    if not choice:
        return
    try:
        idx = int(choice) - 1
        if 0 <= idx < len(alerts):
            removed = alerts.pop(idx)
            save_alerts(alerts)
            print(f"Removed alert: {removed['symbol']} {removed['direction']} {removed['target']}")
        else:
            print("Invalid selection.")
    except ValueError:
        print("Please enter a valid number.")

import math  # if not already imported

def moving_average_tracker():
    """
    Calculate and display 7-day and 30-day simple moving averages (SMA)
    for each tracked stock, using recent daily closes.
    """
    stocks = load_stocks()
    if not stocks:
        print("No stocks to analyze. Add some first.")
        return

    lookback_text = input("Lookback window in days (default 60): ").strip()
    try:
        lookback = int(lookback_text) if lookback_text else 60
        if lookback < 30:
            print("Using at least 30 days so we can compute a 30-day average.")
            lookback = 30
    except ValueError:
        print("Invalid input. Using default 60 days.")
        lookback = 60

    pad = 10
    period_days = lookback + pad

    print("\nMoving Average Tracker (last close vs SMA-7 / SMA-30)")
    print("-" * 74)
    print(f"{'Symbol':<8} {'Last':>12} {'SMA-7':>12} {'SMA-30':>12} {'Last vs 30d':>12}")
    print("-" * 74)

    for symbol in stocks:
        try:
            hist = yf.download(
                symbol,
                period=f"{period_days}d",
                interval="1d",
                auto_adjust=False,
                progress=False,
                actions=False
            )
            if hist.empty or "Close" not in hist:
                raise ValueError("No historical close data returned")

            closes = hist["Close"].dropna()
            if len(closes) < 7:
                raise ValueError("Not enough data for 7-day average")

            # --- SAFE scalar extraction helpers ---
            def to_scalar(x):
                # Accept numpy scalar, pandas scalar, or 1-length Series -> Python float
                if isinstance(x, pd.Series):
                    if x.empty:
                        return float("nan")
                    x = x.iloc[-1]
                if hasattr(x, "item"):
                    return x.item()
                return float(x)

            last  = to_scalar(closes.iloc[-1])
            sma7  = to_scalar(closes.rolling(7).mean().iloc[-1]) if len(closes) >= 7  else float("nan")
            sma30 = to_scalar(closes.rolling(30).mean().iloc[-1]) if len(closes) >= 30 else float("nan")

            rel = "n/a"
            if not math.isnan(sma30):
                rel = "above" if last > sma30 else ("below" if last < sma30 else "equal")

            last_str  = "n/a" if math.isnan(last)  else f"{last:,.2f}"
            sma7_str  = "n/a" if math.isnan(sma7)  else f"{sma7:,.2f}"
            sma30_str = "n/a" if math.isnan(sma30) else f"{sma30:,.2f}"

            print(f"{symbol:<8} {last_str:>12} {sma7_str:>12} {sma30_str:>12} {rel:>12}")

        except Exception as e:
            # Show the reason so we can troubleshoot specific tickers
            msg = str(e).splitlines()[0]
            print(f"{symbol:<8} {'err':>12} {'err':>12} {'err':>12} {msg[:20]:>12}")

    print("-" * 74)

def show_rsi_status():
    """
    For each tracked stock, compute the latest 14-day RSI and flag
    overbought (>=70), oversold (<=30), or neutral.
    """
    def _fmt(x):
        try:
            x = float(x)
            if np.isfinite(x):
                return f"{x:,.2f}"
        except Exception:
            pass
        return "n/a"

    stocks = load_stocks()
    if not stocks:
        print("No stocks to analyze. Add some first.")
        return

    lookback_days = 90
    pad = 10
    period_days = lookback_days + pad
    period = 14

    print("\nRSI Scanner (period: 14)")
    print("-" * 58)
    print(f"{'Symbol':<8} {'Last Close':>12} {'RSI-14':>10} {'Status':>12}")
    print("-" * 58)

    for symbol in stocks:
        try:
            closes = _get_closes_1d(symbol, period_days)
            if closes is None or len(closes) < period + 1:
                print(f"{symbol:<8} {'n/a':>12} {'n/a':>10} {'no/short data':>12}")
                continue

            rsi_series = _compute_rsi(closes, period=period)
            rsi_series = pd.to_numeric(rsi_series, errors="coerce")

            # Get last valid values safely
            last_close = closes.iloc[-1] if len(closes) else np.nan
            last_rsi = rsi_series.dropna().iloc[-1] if rsi_series.notna().any() else np.nan

            if not np.isfinite(last_rsi):
                print(f"{symbol:<8} {_fmt(last_close):>12} {'n/a':>10} {'no rsi':>12}")
                continue

            status = "neutral"
            if last_rsi >= 70:
                status = "overbought"
            elif last_rsi <= 30:
                status = "oversold"

            print(f"{symbol:<8} {_fmt(last_close):>12} {_fmt(last_rsi):>10} {status:>12}")

        except Exception as e:
            msg = str(e).splitlines()[0][:40]
            print(f"{symbol:<8} {'err':>12} {'err':>10} {msg:>12}")

    print("-" * 58)
    print("Tip: Overbought/oversold are context signals, not trade advice.")

def show_momentum_score():
    """
    Momentum Score
    Show if the stock is gaining upward/downward momentum.

    Method:
      - Use last N closes (default 60) for each symbol
      - Linear regression (numpy.polyfit) on price vs time index
      - Convert slope to annualized % change: (slope / mean_price) * 252 * 100
      - Multiply by R^2 to weight by trend strength
      - Classify: up / down / flat
    """
    def _fmt(x):
        try:
            x = float(x)
            if np.isfinite(x):
                return f"{x:,.2f}"
        except Exception:
            pass
        return "n/a"

    stocks = load_stocks()
    if not stocks:
        print("No stocks to analyze. Add some first.")
        return

    # Ask user for lookback; default 60 trading days
    lookback_text = input("Lookback window in days (default 60): ").strip()
    try:
        lookback = int(lookback_text) if lookback_text else 60
        if lookback < 20:
            print("Using at least 20 days for a meaningful momentum read.")
            lookback = 20
    except ValueError:
        print("Invalid input. Using default 60 days.")
        lookback = 60

    pad = 10
    period_days = lookback + pad

    print(f"\nMomentum Score (lookback: {lookback} days)")
    print("-" * 78)
    print(f"{'Symbol':<8} {'Last':>12} {'Ann %':>10} {'R^2':>8} {'Score':>10} {'Direction':>12}")
    print("-" * 78)

    for symbol in stocks:
        try:
            closes = _get_closes_1d(symbol, period_days)
            if closes is None or len(closes) < lookback:
                print(f"{symbol:<8} {'n/a':>12} {'n/a':>10} {'n/a':>8} {'n/a':>10} {'short data':>12}")
                continue

            s = pd.to_numeric(closes.iloc[-lookback:], errors="coerce").dropna()
            if len(s) < 10:
                print(f"{symbol:<8} {'n/a':>12} {'n/a':>10} {'n/a':>8} {'n/a':>10} {'short data':>12}")
                continue

            y = s.values.astype(float)
            x = np.arange(len(y), dtype=float)

            # Linear regression: price ~ a*x + b
            slope, intercept = np.polyfit(x, y, 1)
            y_pred = intercept + slope * x

            # R^2
            ss_res = float(np.sum((y - y_pred) ** 2))
            ss_tot = float(np.sum((y - y.mean()) ** 2))
            r2 = 0.0 if ss_tot == 0 else max(0.0, 1.0 - ss_res / ss_tot)

            # Annualized % slope (normalize slope by average price)
            mean_price = float(np.mean(y)) if np.isfinite(np.mean(y)) else np.nan
            if not np.isfinite(mean_price) or mean_price <= 0:
                print(f"{symbol:<8} {'n/a':>12} {'n/a':>10} {'n/a':>8} {'n/a':>10} {'bad data':>12}")
                continue

            ann_pct = (slope / mean_price) * 252.0 * 100.0  # per‑day → annualized %
            score = ann_pct * r2

            # Direction labeling with a small dead-zone
            if score > 1.0:
                direction = "up"
            elif score < -1.0:
                direction = "down"
            else:
                direction = "flat"

            last_close = s.iloc[-1]
            print(f"{symbol:<8} {_fmt(last_close):>12} {_fmt(ann_pct):>10} {_fmt(r2):>8} {_fmt(score):>10} {direction:>12}")

        except Exception as e:
            msg = str(e).splitlines()[0][:40]
            print(f"{symbol:<8} {'err':>12} {'err':>10} {'err':>8} {'err':>10} {msg:>12}")

    print("-" * 78)
    print("Note: Score = Annualized % slope × R^2. Use as a *signal*, not advice.")

def show_sector_classification():
    """
    Sector Classification
    - Equities: use sector/industry
    - ETFs: mark Multi-sector (or show Top Sector) or Fixed Income if bond ETF
    """
    stocks = load_stocks()
    if not stocks:
        print("No stocks to classify. Add some first.")
        return

    rows = []
    for sym in stocks:
        s = sym.upper().strip()
        p = _get_profile(s)

        if p["is_etf"]:
            cat = (p["category"] or "").lower()
            asset = (p["asset_class"] or "").lower()

            # Bond ETFs
            if "bond" in cat or "fixed" in asset:
                sector = "Fixed Income (Bond ETF)"
                # Keep the category for detail (e.g., 'Long-Term Bond', 'Corporate Bond')
                industry = p["category"] or "Bond ETF"
            else:
                # Equity/multi-sector ETF
                if p["top_sector"]:
                    name, wt = p["top_sector"]
                    if wt is not None:
                        sector = f"ETF – Top sector: {name} ({wt*100:.1f}%)"
                    else:
                        sector = f"ETF – Top sector: {name}"
                else:
                    sector = "ETF – Multi-sector"
                # Use the fund category as the 'industry-ish' label
                industry = p["category"] or "Exchange Traded Fund"
        else:
            # Regular operating company
            sector = p["sector"] or "Unknown"
            industry = p["industry"] or "Unknown"

        rows.append({"symbol": s, "sector": sector, "industry": industry})

    # Pretty print
    print("\nSector / Industry Classification")
    print("-" * 76)
    print(f"{'Symbol':<8} {'Sector':<40} {'Industry/Category':<26}")
    print("-" * 76)
    for r in rows:
        print(f"{r['symbol']:<8} {r['sector']:<40} {r['industry']:<26}")

    # Summary (group ETFs separately)
    from collections import Counter
    def normalize_group(x):
        if x.startswith("ETF –"):
            return "ETF (Multi/Sector-Weighted)"
        if x.startswith("Fixed Income"):
            return "Fixed Income (Bond ETF)"
        return x
    counts = Counter(normalize_group(r["sector"]) for r in rows)

    print("\nHoldings by Group:")
    for sec, cnt in counts.most_common():
        print(f"  - {sec}: {cnt}")

    # Optional export
    choice = input("\nExport classification to CSV? (y/N): ").strip().lower()
    if choice == "y":
        df = pd.DataFrame(rows)
        out = "sector_classification.csv"
        try:
            df.to_csv(out, index=False)
            print(f"Saved → {out}")
        except Exception as e:
            print(f"Could not save CSV: {e}")

def show_diversification_warning(threshold=0.35):
    """
    Diversification Warning (actual dollars)
    - Uses Market Value = Shares × Current Price
    - Treat multi-sector ETFs and bond ETFs as diversified groups
    """
    holdings = load_holdings()
    symbols = sorted(holdings.keys())
    if not symbols:
        print("No stocks to check. Add some first.")
        return

    rows = []
    total_value = 0.0

    for sym in symbols:
        shares = float(holdings[sym].get("shares", 0) or 0)
        if shares <= 0:
            continue  # skip zero-share tickers

        price = get_price(sym)
        if price is None or price <= 0:
            print(f"{sym}: price unavailable; skipped.")
            continue

        prof = _get_profile(sym)
        if prof["is_etf"]:
            cat = (prof["category"] or "").lower()
            asset = (prof["asset_class"] or "").lower()
            if "bond" in cat or "fixed" in asset:
                sector = "Fixed Income (Bond ETF)"
            else:
                sector = "ETF (Multi/Sector-Weighted)"
        else:
            sector = prof["sector"] or "Unknown"

        mv = shares * price
        rows.append({"symbol": sym, "sector": sector, "shares": shares, "price": price, "market_value": mv})
        total_value += mv

    if not rows or total_value <= 0:
        print("No valid holdings with shares > 0 to check.")
        return

    df = pd.DataFrame(rows)
    weights = df.groupby("sector")["market_value"].sum().sort_values(ascending=False) / total_value
    offenders = weights[weights >= threshold]

    print("\nDiversification Check (actual $; threshold {:.0%})".format(threshold))
    print("-" * 78)
    print(f"{'Symbol':<8} {'Shares':>10} {'Price':>10} {'Mkt Value':>14} {'Sector':<32}")
    print("-" * 78)
    for r in rows:
        print(f"{r['symbol']:<8} {r['shares']:>10.4f} {r['price']:>10.2f} {r['market_value']:>14.2f} {r['sector']:<32}")

    print("\nBy Sector (weight of total):")
    for sec, w in weights.items():
        print(f"  - {sec:<32} {w:>6.1%}")

    if offenders.empty:
        print("\n✅ Diversified: no sector above threshold.")
    else:
        print("\n⚠️ Warning: These sectors exceed the threshold:")
        for sec, w in offenders.items():
            print(f"  - {sec}: {w:.1%} of portfolio")

def set_shares():
    """Set or update shares for tracked symbols (press Enter to leave unchanged)."""
    holdings = load_holdings()
    syms = sorted(holdings.keys())
    if not syms:
        print("No stocks tracked. Add some first.")
        return

    print("\nUpdate your share counts (Enter to keep current):")
    for s in syms:
        current = holdings[s].get("shares", 0) or 0
        txt = input(f"{s} shares [current {current}]: ").strip()
        if txt == "":
            continue
        try:
            val = float(txt)
            if val < 0:
                print("  Shares cannot be negative; skipped.")
                continue
            holdings[s]["shares"] = val
        except ValueError:
            print("  Not a number; skipped.")

    save_holdings(holdings)
    print("✅ Shares updated.")

def list_holdings():
    holdings = load_holdings()
    if not holdings:
        print("No holdings yet.")
        return
    print("\nYour Holdings")
    print("-" * 50)
    print(f"{'Symbol':<8} {'Shares':>12}")
    print("-" * 50)
    for s in sorted(holdings.keys()):
        sh = holdings[s].get("shares", 0) or 0
        print(f"{s:<8} {sh:>12.4f}")

def best_performer_last_x_days(symbols, days=7):
    """
    Identify the top gainer in `symbols` over the last `days` days.
    - symbols: iterable of ticker strings
    - days: one of {7, 14, 30}
    Returns: (winner_dict_or_None, results_list)
      winner_dict_or_None = {"symbol": str, "pct": float, "start": float, "end": float}
      results_list = sorted list of the same dicts (desc by pct)
    """
    if days not in (7, 14, 30):
        raise ValueError("days must be one of 7, 14, or 30")

    results = []
    pad = 5  # cushion for weekends/holidays

    for sym in symbols:
        try:
            # Need days + 1 closes so we can compare today's (or latest) to the close X days ago
            closes = _get_closes_1d(sym, period_days=days + 5)  # +5 pad for weekends/holidays
            if closes is None or len(closes) < days + 1:
                continue
            if closes.size < (days + 1):
                # Not enough history; skip quietly
                continue

            start = float(closes.iloc[-(days + 1)])
            end   = float(closes.iloc[-1])
            if start <= 0:
                continue

            pct = (end - start) / start * 100.0

            results.append({
                "symbol": sym,
                "pct": pct,
                "start": start,
                "end": end
            })

        except Exception:
            # If any one ticker fetch fails, just skip it
            continue

    if not results:
        return None, []

    # Sort by percent change, best first
    results.sort(key=lambda r: r["pct"], reverse=True)
    winner = results[0]
    return winner, results

def print_best_performer(symbols, days=7, top_n=10):
    winner, results = best_performer_last_x_days(symbols, days=days)
    if not results:
        print(f"No results (missing data for the last {days} days).")
        return

    print(f"\nBest performer over the last {days} days: {winner['symbol']} "
          f"({winner['pct']:.2f}%)  [{winner['start']:.2f} → {winner['end']:.2f}]")

    print(f"\nTop {min(top_n, len(results))} movers ({days} days):")
    for row in results[:top_n]:
        print(f"  {row['symbol']:>6}  {row['pct']:>7.2f}%   "
              f"{row['start']:>10.2f} → {row['end']:>10.2f}")

def worst_performer_last_x_days(symbols, days=7):
    """
    Identify the biggest decliner in `symbols` over the last `days` days.
    - symbols: iterable of ticker strings
    - days: one of {7, 14, 30}
    Returns: (loser_dict_or_None, results_list)
      loser_dict_or_None = {"symbol": str, "pct": float, "start": float, "end": float}
      results_list = sorted list of the same dicts (ASC by pct: worst first)
    """
    if days not in (7, 14, 30):
        raise ValueError("days must be one of 7, 14, or 30")

    results = []

    for sym in symbols:
        try:
            closes = _get_closes_1d(sym, period_days=days + 5)  # cushion for weekends/holidays
            if closes is None or len(closes) < days + 1:
                continue

            start = float(closes.iloc[-(days + 1)])
            end   = float(closes.iloc[-1])
            if start <= 0:
                continue

            pct = (end - start) / start * 100.0
            results.append({"symbol": sym, "pct": pct, "start": start, "end": end})
        except Exception:
            # Skip tickers that error out
            continue

    if not results:
        return None, []

    # Sort ascending (most negative = worst at index 0)
    results.sort(key=lambda r: r["pct"])
    loser = results[0]
    return loser, results


def print_worst_performer(symbols, days=7, bottom_n=10):
    loser, results = worst_performer_last_x_days(symbols, days=days)
    if not results:
        print(f"No results (missing data for the last {days} days).")
        return

    print(f"\nWorst performer over the last {days} days: {loser['symbol']} "
          f"({loser['pct']:.2f}%)  [{loser['start']:.2f} → {loser['end']:.2f}]")

    print(f"\nBottom {min(bottom_n, len(results))} movers ({days} days):")
    for row in results[:bottom_n]:
        print(f"  {row['symbol']:>6}  {row['pct']:>7.2f}%   "
              f"{row['start']:>10.2f} → {row['end']:>10.2f}")

def simulate_portfolio_value_from_date():
    """
    What would $X invested equally across tracked stocks on a chosen DATE be worth today?
    Uses the first trading day ON/AFTER the given date and close-to-close prices.
    """
    stocks = load_stocks()
    if not stocks:
        print("No stocks to simulate. Add some first.")
        return

    date_text = input("Start date (YYYY-MM-DD): ").strip()
    if not date_text:
        print("Date required (e.g., 2024-01-15).")
        return

    try:
        start_date = datetime.strptime(date_text, "%Y-%m-%d").date()
        today = datetime.today().date()
        if start_date > today:
            print("Start date cannot be in the future.")
            return
    except ValueError:
        print("Invalid date format. Please use YYYY-MM-DD.")
        return

    amt_text = input("Enter total amount to simulate (default $20): $").strip()
    try:
        total_invest = float(amt_text) if amt_text else 20.0
        if total_invest <= 0:
            print("Amount must be positive.")
            return
    except ValueError:
        print("Invalid amount. Please enter a number.")
        return

    # pad a bit so we always capture the first trading session on/after the date
    period_days = (datetime.today().date() - start_date).days + 10
    if period_days < 10:
        period_days = 10

    per_stock = total_invest / len(stocks)

    print("\nTotal Portfolio Value Simulation (from date)")
    print(f"Amount: ${total_invest:.2f}, Start date: {start_date.isoformat()}")
    print("-" * 60)

    total_then = 0.0
    total_now  = 0.0
    used = 0

    for symbol in stocks:
        try:
            hist = yf.download(
                symbol,
                period=f"{period_days}d",
                interval="1d",
                auto_adjust=False,
                progress=False,
                actions=False
            )

            if hist is None or hist.empty:
                print(f"{symbol}: No historical data; skipped.")
                continue

            # --- Normalize 'Close' to a 1-D Series (handles MultiIndex/DataFrame cases) ---
            closes = None
            if isinstance(hist.columns, pd.MultiIndex):
                # Prefer top-level 'Close'
                if "Close" in hist.columns.get_level_values(0):
                    c = hist["Close"]
                    # If still a DataFrame (e.g., multiple columns under Close), take the first column
                    closes = c.iloc[:, 0] if isinstance(c, pd.DataFrame) else c
                else:
                    print(f"{symbol}: No 'Close' field; skipped.")
                    continue
            else:
                if "Close" not in hist.columns:
                    print(f"{symbol}: No 'Close' field; skipped.")
                    continue
                c = hist["Close"]
                closes = c.iloc[:, 0] if isinstance(c, pd.DataFrame) else c

            closes = pd.to_numeric(closes, errors="coerce").dropna()
            if closes.empty:
                print(f"{symbol}: No valid close prices; skipped.")
                continue

            # first bar ON/AFTER the chosen calendar date (now we *do* have a DatetimeIndex)
            idx = closes.index.searchsorted(pd.Timestamp(start_date))
            if idx >= len(closes):
                print(f"{symbol}: No trading data on/after {start_date}; skipped.")
                continue

            # --- SAFE scalar extraction (avoid float(Series) warnings) ---
            def to_scalar(val):
                # val should already be a numpy scalar if closes is a Series; this is just belt-and-suspenders
                if isinstance(val, pd.Series):
                    if val.empty:
                        return float("nan")
                    val = val.iloc[0]
                # Convert numpy/pandas scalar to Python float
                return float(np.asarray(val).item()) if hasattr(np.asarray(val), "item") else float(val)

            first_close = to_scalar(closes.iloc[idx])
            last_close  = to_scalar(closes.iloc[-1])

            if not (np.isfinite(first_close) and np.isfinite(last_close) and first_close > 0 and last_close > 0):
                print(f"{symbol}: Invalid close prices; skipped.")
                continue

            shares = per_stock / first_close
            total_then += shares * first_close
            total_now  += shares * last_close
            used += 1

            change_pct = ((last_close - first_close) / first_close) * 100.0
            print(f"{symbol}: then ${first_close:.2f} → now ${last_close:.2f} | {change_pct:+.2f}%")

        except Exception as e:
            # Common culprit previously: passing a row-Series into float(...)
            print(f"{symbol}: Error fetching data; skipped. ({e})")

    if used == 0:
        print("\nNo valid stocks to simulate.")
        return

    gain = total_now - total_then
    gain_pct = (gain / total_then) * 100.0 if total_then else 0.0

    print("-" * 60)
    print(f"Invested (then): ${total_then:.2f}")
    print(f"Value (now):     ${total_now:.2f}")
    print(f"Result: {gain:+.2f} ({gain_pct:+.2f}%)")

def buy_suggestions():
    """
    "Buy Suggestion" Engine (beta) — more flexible
    Flags candidates when:
      - RSI(14) <= rsi_max
      - MA rule:
          * below: last < SMA * (1 - buffer%)
          * near:  abs(last - SMA)/SMA <= band%
          * off:   ignore MA rule
      - Momentum score (60d) >= min_mom  (leave blank to disable)
    """
    def _fmt(x):
        try:
            x = float(x)
            return f"{x:,.2f}" if np.isfinite(x) else "n/a"
        except Exception:
            return "n/a"

    stocks = load_stocks()
    if not stocks:
        print("No stocks to analyze. Add some first.")
        return

    # ---- inputs
    try:
        rsi_txt = input("Max RSI to consider (default 45): ").strip()
        rsi_max = float(rsi_txt) if rsi_txt else 45.0
    except ValueError:
        rsi_max = 45.0

    ma_mode = input("MA rule: below / near / off (default near): ").strip().lower() or "near"
    try:
        ma_len_txt = input("SMA length (20/30/50; default 30): ").strip()
        ma_len = int(ma_len_txt) if ma_len_txt else 30
        if ma_len not in (20, 30, 50): ma_len = 30
    except ValueError:
        ma_len = 30

    ma_param = 0.0
    if ma_mode == "below":
        try:
            buf_txt = input("Require price below SMA by at least X% (default 0): ").strip()
            ma_param = float(buf_txt) if buf_txt else 0.0
        except ValueError:
            ma_param = 0.0
    elif ma_mode == "near":
        try:
            band_txt = input("Within ±X% of SMA (default 3): ").strip()
            ma_param = float(band_txt) if band_txt else 3.0
        except ValueError:
            ma_param = 3.0

    mom_txt = input("Min momentum score (blank=disable, default -30): ").strip()
    min_mom_score = None
    if mom_txt != "":
        try:
            min_mom_score = float(mom_txt)
        except ValueError:
            min_mom_score = -30.0

    debug = (input("Debug each symbol? (y/N): ").strip().lower() == "y")

    # ---- compute
    lookback_price = max(90, ma_len + 40)  # enough for RSI & chosen SMA
    lookback_mom = 60
    pad = 10
    period_days = max(lookback_price, lookback_mom) + pad

    suggestions = []
    checked = 0

    print("\nScanning…\n")
    for symbol in stocks:
        try:
            closes = _get_closes_1d(symbol, period_days)
            if closes is None or len(closes) < max(ma_len, 35):
                if debug: print(f"{symbol}: short data")
                continue

            last = float(pd.to_numeric(closes.iloc[-1], errors="coerce"))
            sma_series = pd.to_numeric(closes.rolling(ma_len).mean(), errors="coerce")
            sma = float(sma_series.iloc[-1]) if np.isfinite(sma_series.iloc[-1]) else np.nan
            if not (np.isfinite(last) and np.isfinite(sma)):
                if debug: print(f"{symbol}: bad last/SMA")
                continue

            # MA rule
            ma_ok = True
            if ma_mode == "below":
                ma_ok = last < sma * (1 - ma_param / 100.0)
            elif ma_mode == "near":
                diff_pct = abs(last - sma) / sma * 100.0 if sma > 0 else np.inf
                ma_ok = diff_pct <= ma_param

            # RSI
            rsi_series = _compute_rsi(closes, period=14)
            rsi_series = pd.to_numeric(rsi_series, errors="coerce").dropna()
            if not len(rsi_series):
                if debug: print(f"{symbol}: no RSI")
                continue
            last_rsi = float(rsi_series.iloc[-1])
            rsi_ok = last_rsi <= rsi_max

            # Momentum score
            s = pd.to_numeric(closes.iloc[-lookback_mom:], errors="coerce").dropna()
            mom_score = np.nan
            if len(s) >= 10:
                y = s.values.astype(float)
                x = np.arange(len(y), dtype=float)
                slope, intercept = np.polyfit(x, y, 1)
                y_pred = intercept + slope * x
                ss_res = float(np.sum((y - y_pred) ** 2))
                ss_tot = float(np.sum((y - y.mean()) ** 2))
                r2 = 0.0 if ss_tot == 0 else max(0.0, 1.0 - ss_res / ss_tot)
                mean_price = float(np.mean(y))
                ann_pct = (slope / mean_price) * 252.0 * 100.0 if (np.isfinite(mean_price) and mean_price > 0) else np.nan
                mom_score = ann_pct * r2 if (np.isfinite(ann_pct)) else np.nan

            mom_ok = True if (min_mom_score is None or not np.isfinite(mom_score)) else (mom_score >= min_mom_score)

            checked += 1

            if debug:
                why = []
                if not ma_ok:  why.append(f"MA({ma_mode} {ma_param})")
                if not rsi_ok: why.append(f"RSI>{rsi_max:.0f} ({_fmt(last_rsi)})")
                if not mom_ok: why.append(f"Mom<{min_mom_score} ({_fmt(mom_score)})")
                print(f"{symbol}: last {_fmt(last)}, SMA{ma_len} {_fmt(sma)} | RSI {_fmt(last_rsi)} | Mom {_fmt(mom_score)}"
                      + ("" if not why else f"  -> filtered: {', '.join(why)}"))

            if ma_ok and rsi_ok and mom_ok:
                disc_pct = (sma - last) / sma * 100.0 if sma > 0 else np.nan
                suggestions.append({
                    "symbol": symbol,
                    "last": last,
                    "sma": sma,
                    "disc_pct": disc_pct,
                    "rsi": last_rsi,
                    "mom": mom_score
                })

        except Exception as e:
            if debug: print(f"{symbol}: error {str(e).splitlines()[0][:80]}")

    if not suggestions:
        print(f"\nNo candidates under current thresholds. (Checked {checked} tickers.)")
        print("Tip: try RSI≤50, MA mode=near (±3%), and disable/relax momentum.")
        return

    # Sort by (closest to/below SMA) then lowest RSI
    suggestions.sort(key=lambda r: (
        abs((r["last"] - r["sma"]) / r["sma"]) if (np.isfinite(r["last"]) and np.isfinite(r["sma"]) and r["sma"] > 0) else 1e9,
        r["rsi"] if np.isfinite(r["rsi"]) else 1e9
    ))

    print("\nBuy Suggestion Candidates (beta)")
    print("-" * 92)
    print(f"{'Symbol':<8} {'Last':>10} {'SMA':>10} {'ΔvsSMA%':>10} {'RSI14':>8} {'MomScore':>10}")
    print("-" * 92)
    for r in suggestions:
        delta = ((r['last'] - r['sma']) / r['sma'] * 100.0) if r['sma'] > 0 else np.nan
        print(f"{r['symbol']:<8} {_fmt(r['last']):>10} {_fmt(r['sma']):>10} "
              f"{_fmt(delta):>10} {_fmt(r['rsi']):>8} {_fmt(r['mom']):>10}")
    print("-" * 92)
    print(f"Heuristics: RSI <= {rsi_max:g} + MA({ma_mode}) + momentum floor "
          f"{'OFF' if min_mom_score is None else f'>= {min_mom_score:g}'} — informational only.")

def _load_universe_symbols():
    """
    Try to load a market universe from 'universe_symbols.txt' (one symbol per line).
    If not found, prompt the user for a comma-separated list.
    """
    path = "universe_symbols.txt"
    syms = []
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    s = line.strip().upper()
                    if s and not s.startswith("#"):
                        syms.append(s)
        except Exception:
            pass
    if not syms:
        raw = input("Paste symbols (comma-separated), or Enter to use tracked list: ").strip()
        if raw:
            syms = [s.strip().upper() for s in raw.split(",") if s.strip()]
        else:
            syms = load_stocks()
    return sorted(set(syms))


def market_scan_rsi():
    """
    Market Scanner: find tickers with RSI in a target range (default 40–45).
    Optional: require price to be NEAR SMA-30 (±band%), optional momentum floor.

    Input universe:
      - 'universe_symbols.txt' (one symbol per line), or
      - Comma-separated list pasted at prompt, or
      - Falls back to your tracked list if blank.
    """
    def _fmt(x):
        try:
            x = float(x)
            return f"{x:,.2f}" if np.isfinite(x) else "n/a"
        except Exception:
            return "n/a"

    universe = _load_universe_symbols()
    if not universe:
        print("No symbols to scan.")
        return

    # --- parameters
    try:
        lo_txt = input("RSI low bound (default 40): ").strip()
        rsi_lo = float(lo_txt) if lo_txt else 40.0
    except ValueError:
        rsi_lo = 40.0

    try:
        hi_txt = input("RSI high bound (default 45): ").strip()
        rsi_hi = float(hi_txt) if hi_txt else 45.0
    except ValueError:
        rsi_hi = 45.0

    ma_near = (input("Require NEAR SMA-30 within ±X%? (blank=off, default 3): ").strip())
    ma_band = None
    if ma_near != "":
        try:
            ma_band = float(ma_near) if ma_near else 3.0
        except ValueError:
            ma_band = 3.0

    mom_txt = input("Min momentum score (blank=disable, e.g., -50 to allow more): ").strip()
    min_mom = None
    if mom_txt != "":
        try:
            min_mom = float(mom_txt)
        except ValueError:
            min_mom = None

    debug = (input("Debug each symbol? (y/N): ").strip().lower() == "y")

    lookback_price = 100  # enough for RSI + SMA30
    lookback_mom = 60
    pad = 10
    period_days = max(lookback_price, lookback_mom) + pad

    rows = []
    checked = 0

    print("\nScanning universe…\n")
    for sym in universe:
        try:
            closes = _get_closes_1d(sym, period_days)
            if closes is None or len(closes) < 35:
                if debug: print(f"{sym}: short data")
                continue

            # Last & SMA30
            last = float(pd.to_numeric(closes.iloc[-1], errors="coerce"))
            sma30_series = pd.to_numeric(closes.rolling(30).mean(), errors="coerce")
            sma30 = float(sma30_series.iloc[-1]) if np.isfinite(sma30_series.iloc[-1]) else np.nan
            if not (np.isfinite(last) and np.isfinite(sma30) and sma30 > 0):
                if debug: print(f"{sym}: bad last/SMA30")
                continue

            # RSI
            rsi_series = _compute_rsi(closes, period=14)
            rsi_series = pd.to_numeric(rsi_series, errors="coerce").dropna()
            if not len(rsi_series):
                if debug: print(f"{sym}: no RSI")
                continue
            rsi = float(rsi_series.iloc[-1])

            rsi_ok = (rsi_lo <= rsi <= rsi_hi)

            # MA near rule (optional)
            ma_ok = True
            delta_pct = ((last - sma30) / sma30 * 100.0) if sma30 > 0 else np.nan
            if ma_band is not None and np.isfinite(delta_pct):
                ma_ok = abs(delta_pct) <= ma_band

            # Momentum (optional)
            mom_ok = True
            mom_score = np.nan
            s = pd.to_numeric(closes.iloc[-lookback_mom:], errors="coerce").dropna()
            if len(s) >= 10:
                y = s.values.astype(float)
                x = np.arange(len(y), dtype=float)
                slope, intercept = np.polyfit(x, y, 1)
                y_pred = intercept + slope * x
                ss_res = float(np.sum((y - y_pred) ** 2))
                ss_tot = float(np.sum((y - y.mean()) ** 2))
                r2 = 0.0 if ss_tot == 0 else max(0.0, 1.0 - ss_res / ss_tot)
                mean_price = float(np.mean(y))
                ann_pct = (slope / mean_price) * 252.0 * 100.0 if (np.isfinite(mean_price) and mean_price > 0) else np.nan
                mom_score = ann_pct * r2 if np.isfinite(ann_pct) else np.nan
            if (min_mom is not None) and np.isfinite(mom_score):
                mom_ok = mom_score >= min_mom

            checked += 1

            if debug and (not (rsi_ok and ma_ok and mom_ok)):
                why = []
                if not rsi_ok: why.append(f"RSI not in [{rsi_lo},{rsi_hi}] ({_fmt(rsi)})")
                if not ma_ok:  why.append(f"not near SMA30 ±{ma_band}% (Δ={_fmt(delta_pct)}%)")
                if not mom_ok: why.append(f"mom<{min_mom} ({_fmt(mom_score)})")
                if why:
                    print(f"{sym}: last {_fmt(last)}, SMA30 {_fmt(sma30)}, RSI {_fmt(rsi)}, "
                          f"ΔvsSMA% {_fmt(delta_pct)}, Mom {_fmt(mom_score)} -> filtered: {', '.join(why)}")

            if rsi_ok and ma_ok and mom_ok:
                rows.append({
                    "symbol": sym,
                    "last": last,
                    "sma30": sma30,
                    "delta_vs_sma_pct": delta_pct,
                    "rsi14": rsi,
                    "mom_score": mom_score
                })

        except Exception as e:
            if debug:
                print(f"{sym}: error {str(e).splitlines()[0][:80]}")

    if not rows:
        print(f"\nNo matches under current settings. (Checked {checked} tickers.)")
        print("Try widening RSI band (e.g., 38–48), disabling momentum, or turning off the SMA-near rule.")
        return

    # Sort by RSI ascending, then by |Δ vs SMA| ascending
    rows.sort(key=lambda r: (r["rsi14"], abs(r["delta_vs_sma_pct"]) if np.isfinite(r["delta_vs_sma_pct"]) else 9999))

    print("\nMarket RSI Scanner — Matches")
    print("-" * 96)
    print(f"{'Symbol':<8} {'Last':>10} {'SMA30':>10} {'ΔvsSMA%':>10} {'RSI14':>8} {'MomScore':>10}")
    print("-" * 96)
    for r in rows:
        print(f"{r['symbol']:<8} {_fmt(r['last']):>10} {_fmt(r['sma30']):>10} "
              f"{_fmt(r['delta_vs_sma_pct']):>10} {_fmt(r['rsi14']):>8} {_fmt(r['mom_score']):>10}")
    print("-" * 96)

    # Export?
    exp = input("Export results to CSV? (y/N): ").strip().lower()
    if exp == "y":
        out = "market_rsi_scan.csv"
        try:
            pd.DataFrame(rows).to_csv(out, index=False)
            print(f"Saved → {out}")
        except Exception as e:
            print(f"Could not save CSV: {e}")

def _align_close_df(symbols: list[str], start_date: datetime.date, pad_days: int = 10) -> pd.DataFrame:
    """
    Download daily Close for multiple symbols starting at the first trading day
    ON/AFTER start_date, with a bit of padding for weekends/holidays.
    Returns a DataFrame with DatetimeIndex and one column per symbol.
    """
    if not symbols:
        return pd.DataFrame()

    # Compute period by days between start and today + pad
    days = max(1, (datetime.today().date() - start_date).days) + pad_days
    # Use yfinance multi-ticker download
    df = yf.download(
        symbols,
        period=f"{days}d",
        interval="1d",
        auto_adjust=False,
        progress=False,
        actions=False
    )
    if df is None or df.empty:
        return pd.DataFrame()

    # Extract Close columns cleanly for multi/single
    if isinstance(df.columns, pd.MultiIndex):
        if "Close" not in df.columns.get_level_values(0):
            return pd.DataFrame()
        close = df["Close"].copy()
    else:
        # Single symbol case -> make it a DataFrame
        if "Close" not in df.columns:
            return pd.DataFrame()
        close = df[["Close"]].copy()
        close.columns = [symbols[0]]

    # Keep only numeric and drop all-NaN rows
    close = close.apply(pd.to_numeric, errors="coerce").dropna(how="all")

    # Slice to first trading day ON/AFTER start_date
    if not isinstance(close.index, pd.DatetimeIndex):
        close.index = pd.to_datetime(close.index)
    start_idx = close.index.searchsorted(pd.Timestamp(start_date))
    if start_idx >= len(close.index):
        return pd.DataFrame()
    close = close.iloc[start_idx:].copy()
    return close


def _cumulative_return(series: pd.Series) -> pd.Series:
    """Turn a price series into cumulative return starting at 0% (first value as baseline)."""
    s = pd.to_numeric(series, errors="coerce").dropna()
    if s.empty:
        return pd.Series(dtype=float)
    return s / float(s.iloc[0]) - 1.0


def _max_drawdown(return_series: pd.Series) -> float:
    """
    Max drawdown from a cumulative return series (starting at 0).
    Returns a negative fraction (e.g., -0.23 for -23%).
    """
    if return_series.empty:
        return float("nan")
    running_max = (1 + return_series).cummax()
    dd = (1 + return_series) / running_max - 1.0
    return float(dd.min())


def compare_portfolio_to_benchmark(default_benchmark="^GSPC"):
    """
    Compare your saved-share portfolio performance vs a benchmark (default S&P 500).
    - Prompts for start date (YYYY-MM-DD)
    - Uses first trading day ON/AFTER that date
    - Prints total return, CAGR (approx), and max drawdown
    - Plots both cumulative return curves
    """
    holdings = load_holdings()
    if not holdings:
        print("No holdings found. Add symbols and shares first (menu 20).")
        return

    # Keep only tickers with shares > 0
    symbols = sorted([s for s, d in holdings.items() if float(d.get("shares", 0) or 0) > 0])
    if not symbols:
        print("All holdings have 0 shares. Set shares (menu 20) first.")
        return

    date_text = input("Start date for comparison (YYYY-MM-DD): ").strip()
    if not date_text:
        print("Date required.")
        return
    try:
        start_date = datetime.strptime(date_text, "%Y-%m-%d").date()
        if start_date > datetime.today().date():
            print("Start date cannot be in the future.")
            return
    except ValueError:
        print("Invalid date format. Use YYYY-MM-DD.")
        return

    # Download closes for portfolio and benchmark
    close_port = _align_close_df(symbols, start_date=start_date)
    if close_port.empty:
        print("No price data found for your symbols on/after the start date.")
        return

    bench = input(f"Benchmark symbol (Enter for {default_benchmark}): ").strip().upper() or default_benchmark
    close_bench = _align_close_df([bench], start_date=start_date)
    if close_bench.empty or bench not in close_bench.columns:
        print(f"No benchmark data for {bench}. Try another symbol (e.g., SPY).")
        return

    # Align dates (inner join on available trading days)
    df = close_port.join(close_bench[[bench]], how="inner")
    if df.empty:
        print("No overlapping trading days between portfolio and benchmark after alignment.")
        return

    # Compute portfolio daily market value from your shares
    shares_vec = pd.Series({s: float(holdings[s].get("shares", 0) or 0) for s in symbols})
    # Keep only columns we have shares for (should already match)
    valid_syms = [s for s in shares_vec.index if s in df.columns]
    if not valid_syms:
        print("No valid symbols with both shares and data.")
        return

    port_values = (df[valid_syms] * shares_vec[valid_syms]).sum(axis=1)

    # Convert to cumulative return (start at 0)
    port_ret = _cumulative_return(port_values)
    bench_ret = _cumulative_return(df[bench])

    if port_ret.empty or bench_ret.empty:
        print("Could not compute cumulative returns.")
        return

    # Stats
    total_days = (port_ret.index[-1].date() - port_ret.index[0].date()).days
    years = max(1e-9, total_days / 365.25)
    port_total = float(port_ret.iloc[-1])
    bench_total = float(bench_ret.iloc[-1])
    # Simple CAGR approximation from cumulative return
    port_cagr = (1 + port_total) ** (1 / years) - 1 if years > 0 else float("nan")
    bench_cagr = (1 + bench_total) ** (1 / years) - 1 if years > 0 else float("nan")
    port_mdd = _max_drawdown(port_ret)
    bench_mdd = _max_drawdown(bench_ret)

    # Print
    print("\nPortfolio vs Benchmark")
    print("-" * 60)
    print(f"Period: {port_ret.index[0].date()} → {port_ret.index[-1].date()}  ({total_days} days)")
    print(f"Benchmark: {bench}")
    print("-" * 60)
    print(f"{'':<16} {'Total %':>10} {'CAGR %':>10} {'Max DD %':>10}")
    print(f"{'Portfolio':<16} {port_total*100:>10.2f} {port_cagr*100:>10.2f} {port_mdd*100:>10.2f}")
    print(f"{bench:<16} {bench_total*100:>10.2f} {bench_cagr*100:>10.2f} {bench_mdd*100:>10.2f}")

    # Plot
    plt.figure(figsize=(10, 5))
    plt.plot(port_ret.index, (1 + port_ret) * 100, label="Portfolio (start=100)")
    plt.plot(bench_ret.index, (1 + bench_ret) * 100, label=f"{bench} (start=100)")
    plt.title("Portfolio vs Benchmark (Cumulative Return, start=100)")
    plt.xlabel("Date")
    plt.ylabel("Index Level")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    while True:
        print("\n=== Daily Stock Tracker ===")
        print("1. Add a stock")
        print("2. Remove a stock")
        print("3. Show tracked stock symbols")
        print("4. View portfolio with current prices")
        print("5. Check price of a specific stock")
        print("6. Simulate investment allocation")
        print("7. Simulate weighted investment allocation")
        print("8. Plot 30-day historical price trends")
        print("9. Show daily percent change for each stock")
        print("10. Simulate total portfolio value from X days ago")
        print("11. Check and rank volatility (std dev of daily returns)")
        print("12. Set a price alert")
        print("13. Check price alerts now")
        print("14. List alerts")
        print("15. Remove an alert")
        print("16. Moving Average Tracker (7-day & 30-day)")
        print("17. RSI (14-day): flag overbought/oversold")
        print("18. Momentum Score (trend direction & strength)")
        print("19. Classify tracked stocks by sector/industry")
        print("20. Set / Update shares for holdings")
        print("21. List holdings (shares)")
        print("22. Diversification Warning (actual $)")
        print("23. Set / Update shares for holdings")
        print("24. Best Performer (last X days)")
        print("25. Worst Performer (last X days)")
        print("26. Profit/Loss if you invested on a chosen date")
        print("27. \"Buy Suggestion\" Engine (beta)")
        print("28. Market Scan — RSI range (e.g., 40–45)")
        print("29. Compare portfolio vs S&P 500 benchmark")
        print("99. Quit")
        choice = input("Choose an option: ")

        if choice == "1":
            symbol = input("Enter stock symbol to add (e.g., AAPL): ")
            add_stock(symbol)
        elif choice == "2":
            symbol = input("Enter stock symbol to remove (e.g., TSLA): ")
            remove_stock(symbol)
        elif choice == "3":
            show_stocks()
        elif choice == "4":
            view_portfolio()
        elif choice == "5":
            symbol = input("Enter stock symbol (e.g., MSFT): ").upper()
            price = get_price(symbol)
            if price is not None:
                print(f"{symbol} is currently ${price:.2f}")
            else:
                print(f"Could not retrieve price for {symbol}")
        elif choice == "6":
            simulate_allocation()
        elif choice == "7":
            simulate_weighted_allocation()
        elif choice == "8":
            plot_historical_prices()
        elif choice == "9":
            show_daily_change()
        elif choice == "10":
            simulate_portfolio_value()
        elif choice == "11":
            check_volatility()
        elif choice == "12":
            set_price_alert()
        elif choice == "13":
            check_price_alerts()
        elif choice == "14":
            list_alerts()
        elif choice == "15":
            remove_alert()
        elif choice == "16":
             moving_average_tracker()
        elif choice == "17":
            show_rsi_status()
        elif choice == "18":
            show_momentum_score()
        elif choice == "19":
            show_sector_classification()
        elif choice == "20":
            set_shares()
        elif choice == "21":
            list_holdings()
        elif choice == "22":
            show_diversification_warning()
        elif choice == "23":
            set_shares()
        elif choice == "24":
            days = input("Enter days (7 / 14 / 30): ").strip()
            try:
                days = int(days) if days else 7
            except ValueError:
                days = 7
            if days not in (7, 14, 30):
                print("Invalid choice, defaulting to 7.")
                days = 7
            
            symbols = load_stocks()   # using stocks.json
            if not symbols:
                print("No tracked stocks found. Add some first (menu 1).")
            else:
                print_best_performer(symbols, days=days)
        elif choice == "25":
            days = input("Enter days (7 / 14 / 30): ").strip()
            try:
                days = int(days) if days else 7
            except ValueError:
                days = 7
            if days not in (7, 14, 30):
                print("Invalid choice, defaulting to 7.")
                days = 7

            symbols = load_stocks()
            if not symbols:
                print("No tracked stocks found. Add some first (menu 1).")
            else:
                print_worst_performer(symbols, days=days)
        elif choice == "26":
            simulate_portfolio_value_from_date()
        elif choice == "27":
            buy_suggestions()
        elif choice == "28":
            market_scan_rsi()
        elif choice == "29":
            compare_portfolio_to_benchmark() 
        elif choice == "99":
            print("Exiting... Stay bullish.")
            break
        else:
            print("Invalid option. Try again.")  
