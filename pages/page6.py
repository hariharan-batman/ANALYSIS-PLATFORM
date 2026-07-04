import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import yfinance as yf
from datetime import datetime, timedelta
import numpy as np
from ta.trend import EMAIndicator, MACD
from ta.momentum import RSIIndicator
from ta.volatility import AverageTrueRange
import pytz

st.set_page_config(page_title="Indian Intraday Trading Engine", page_icon="📊", layout="wide")

# Custom CSS
st.markdown("""
    <style>
    .stMetric { background-color: rgba(128, 128, 128, 0.1); padding: 15px; border-radius: 10px; }
    h1 { color: #4CAF50; }
    .buy-signal { background-color: rgba(76, 175, 80, 0.15); padding: 15px; border-radius: 10px; border-left: 5px solid #4CAF50; }
    .sell-signal { background-color: rgba(244, 67, 54, 0.15); padding: 15px; border-radius: 10px; border-left: 5px solid #f44336; }
    .neutral-signal { background-color: rgba(255, 193, 7, 0.15); padding: 15px; border-radius: 10px; border-left: 5px solid #FFC107; }
    .trade-card { background-color: rgba(128, 128, 128, 0.1); padding: 20px; border-radius: 10px; margin: 10px 0; border-left: 4px solid #2196F3; }
    .session-badge { padding: 5px 10px; border-radius: 5px; font-weight: bold; display: inline-block; }
    .opening-session { background-color: #ff9800; color: white; }
    .best-session { background-color: #4CAF50; color: white; }
    .midday-session { background-color: #FFC107; color: black; }
    .closing-session { background-color: #f44336; color: white; }
    </style>
""", unsafe_allow_html=True)

# Helper Functions
IST = pytz.timezone('Asia/Kolkata')

def convert_to_ist(df):
    """Convert dataframe index to IST timezone"""
    if df.index.tz is None:
        df.index = df.index.tz_localize('UTC')
    df.index = df.index.tz_convert(IST)
    return df

def detect_candle_interval(df):
    """Automatically detect candle interval in minutes"""
    if len(df) < 2:
        return 15
    time_diff = (df.index[-1] - df.index[-2]).total_seconds() / 60
    return int(time_diff)

def get_market_session(current_time):
    """Classify market session and return confidence multiplier"""
    if not isinstance(current_time, datetime):
        current_time = pd.Timestamp(current_time)
    
    hour = current_time.hour
    minute = current_time.minute
    time_val = hour + minute / 60
    
    # 09:15-10:00 → Opening volatility (high risk)
    if 9.25 <= time_val < 10:
        return "Opening Volatility", 0.7, "⚠️", "opening-session"
    # 10:00-11:30 → Best intraday window
    elif 10 <= time_val < 11.5:
        return "Best Trading Window", 1.2, "✅", "best-session"
    # 11:30-13:30 → Low-volume / chop (avoid)
    elif 11.5 <= time_val < 13.5:
        return "Midday Consolidation", 0.5, "⚠️", "midday-session"
    # 13:30-14:45 → Trend continuation
    elif 13.5 <= time_val < 14.75:
        return "Trend Continuation", 1.0, "✓", "best-session"
    # 14:45-15:30 → Closing volatility (risk)
    elif 14.75 <= time_val <= 15.5:
        return "Closing Volatility", 0.6, "⚠️", "closing-session"
    else:
        return "Out of Market Hours", 0.0, "❌", "neutral-signal"

def calculate_target_windows(entry_time, candle_interval):
    """Calculate time windows for each target based on candle interval"""
    if not isinstance(entry_time, datetime):
        entry_time = pd.Timestamp(entry_time).to_pydatetime()
    
    # Target 1: 1 candle
    target1_candles = 1
    target1_time = entry_time + timedelta(minutes=candle_interval * target1_candles)
    
    # Target 2: 3 candles
    target2_candles = 3
    target2_time = entry_time + timedelta(minutes=candle_interval * target2_candles)
    
    # Target 3: 6 candles
    target3_candles = 6
    target3_time = entry_time + timedelta(minutes=candle_interval * target3_candles)
    
    # Market close time
    market_close = entry_time.replace(hour=15, minute=30, second=0)
    
    targets = {
        'target1': {
            'candles': target1_candles,
            'time': target1_time,
            'valid': target1_time <= market_close
        },
        'target2': {
            'candles': target2_candles,
            'time': target2_time,
            'valid': target2_time <= market_close
        },
        'target3': {
            'candles': target3_candles,
            'time': target3_time,
            'valid': target3_time <= market_close
        }
    }
    
    return targets, market_close

def calculate_signal_expiry(entry_time, candle_interval):
    """Calculate signal expiry time"""
    if not isinstance(entry_time, datetime):
        entry_time = pd.Timestamp(entry_time).to_pydatetime()
    
    # 5m chart → expire after 3 candles
    # 15m chart → expire after 2 candles
    if candle_interval <= 5:
        expiry_candles = 3
    else:
        expiry_candles = 2
    
    expiry_time = entry_time + timedelta(minutes=candle_interval * expiry_candles)
    return expiry_time, expiry_candles

@st.cache_data(ttl=300)
def fetch_intraday_data(ticker, period="5d", interval="15m"):
    """Fetch intraday data and convert to IST"""
    try:
        if not ticker.endswith(('.NS', '.BO')):
            ticker = ticker.upper()
        
        stock = yf.Ticker(ticker)
        df = stock.history(period=period, interval=interval)
        
        if df.empty:
            return None, None
        
        # Convert to IST
        df = convert_to_ist(df)
        
        info = stock.info
        return df, info
    except Exception as e:
        st.error(f"Error fetching data: {str(e)}")
        return None, None

def calculate_vwap(df):
    """Calculate VWAP"""
    typical_price = (df['High'] + df['Low'] + df['Close']) / 3
    vwap = (typical_price * df['Volume']).cumsum() / df['Volume'].cumsum()
    return vwap

def detect_no_trade_zone(df):
    """Detect if market is consolidating (no-trade zone)"""
    close = df['Close']
    ema_9 = EMAIndicator(close, window=9).ema_indicator()
    ema_21 = EMAIndicator(close, window=21).ema_indicator()
    rsi = RSIIndicator(close, window=14).rsi()
    vwap = calculate_vwap(df)
    
    current_price = close.iloc[-1]
    current_ema9 = ema_9.iloc[-1]
    current_ema21 = ema_21.iloc[-1]
    current_rsi = rsi.iloc[-1]
    current_vwap = vwap.iloc[-1]
    
    # Check consolidation conditions
    price_between_emas = min(current_ema9, current_ema21) < current_price < max(current_ema9, current_ema21)
    rsi_neutral = 45 < current_rsi < 55
    avg_volume = df['Volume'].tail(20).mean()
    volume_low = df['Volume'].iloc[-1] < avg_volume * 0.8
    
    # VWAP flat check (price hovering around VWAP)
    vwap_flat = abs(current_price - current_vwap) / current_vwap < 0.005
    
    is_no_trade = price_between_emas and rsi_neutral and (volume_low or vwap_flat)
    
    return is_no_trade

def fetch_index_data(interval="15m"):
    """Fetch NIFTY and BANKNIFTY data for index filter"""
    try:
        nifty = yf.Ticker("^NSEI")
        banknifty = yf.Ticker("^NSEBANK")
        
        nifty_df = nifty.history(period="1d", interval=interval)
        banknifty_df = banknifty.history(period="1d", interval=interval)
        
        if nifty_df.empty or banknifty_df.empty:
            return None, None
        
        nifty_df = convert_to_ist(nifty_df)
        banknifty_df = convert_to_ist(banknifty_df)
        
        return nifty_df, banknifty_df
    except:
        return None, None

def check_index_alignment(nifty_df, banknifty_df, signal_type):
    """Check if index confirms the trade signal"""
    if nifty_df is None or banknifty_df is None:
        return True, "Index data unavailable"
    
    nifty_price = nifty_df['Close'].iloc[-1]
    nifty_vwap = calculate_vwap(nifty_df).iloc[-1]
    
    banknifty_price = banknifty_df['Close'].iloc[-1]
    banknifty_vwap = calculate_vwap(banknifty_df).iloc[-1]
    
    nifty_bullish = nifty_price > nifty_vwap
    banknifty_bullish = banknifty_price > banknifty_vwap
    
    if signal_type == "BUY":
        if nifty_bullish and banknifty_bullish:
            return True, "Both indices bullish ✓"
        elif not nifty_bullish and not banknifty_bullish:
            return False, "Both indices bearish ✗"
        else:
            return False, "Mixed index signals ⚠️"
    
    elif signal_type == "SELL":
        if not nifty_bullish and not banknifty_bullish:
            return True, "Both indices bearish ✓"
        elif nifty_bullish and banknifty_bullish:
            return False, "Both indices bullish ✗"
        else:
            return False, "Mixed index signals ⚠️"
    
    return True, "Neutral"

def check_gap_day(df):
    """Check if today is a gap day"""
    if len(df) < 2:
        return False, 0
    
    # Compare today's open with yesterday's close
    today_open = df['Open'].iloc[-1]
    yesterday_close = df['Close'].iloc[-2]
    
    gap_pct = abs((today_open - yesterday_close) / yesterday_close) * 100
    
    is_gap_day = gap_pct > 1.0
    
    return is_gap_day, gap_pct

def calculate_support_resistance(df, window=50):
    """Calculate support and resistance using price action"""
    recent_data = df.tail(window)
    support = recent_data['Low'].quantile(0.20)
    resistance = recent_data['High'].quantile(0.80)
    return support, resistance

def detect_trend(df, window=5):
    """Detect trend with EMA confirmation"""
    close = df['Close']
    ema_9 = EMAIndicator(close, window=9).ema_indicator()
    ema_21 = EMAIndicator(close, window=21).ema_indicator()
    ema_50 = EMAIndicator(close, window=50).ema_indicator()
    
    current_price = close.iloc[-1]
    recent_ema_9 = ema_9.tail(window)
    recent_ema_21 = ema_21.tail(window)
    
    uptrend_count = (recent_ema_9 > recent_ema_21).sum()
    downtrend_count = (recent_ema_9 < recent_ema_21).sum()
    
    if uptrend_count >= 4:
        if current_price > ema_9.iloc[-1] > ema_21.iloc[-1] > ema_50.iloc[-1]:
            return "STRONG UPTREND", "🟢", 1.3
        else:
            return "UPTREND", "🟢", 1.1
    elif downtrend_count >= 4:
        if current_price < ema_9.iloc[-1] < ema_21.iloc[-1] < ema_50.iloc[-1]:
            return "STRONG DOWNTREND", "🔴", 1.3
        else:
            return "DOWNTREND", "🔴", 1.1
    else:
        return "SIDEWAYS", "🟡", 0.8

def detect_price_action_signals(df):
    """Detect wick rejections, VWAP bounces, and S/R reactions"""
    signals = []
    
    last = df.iloc[-1]
    vwap = calculate_vwap(df).iloc[-1]
    support, resistance = calculate_support_resistance(df)
    
    open_p = last['Open']
    close_p = last['Close']
    high_p = last['High']
    low_p = last['Low']
    
    body = abs(close_p - open_p)
    range_p = high_p - low_p
    
    if range_p == 0:
        return signals
    
    upper_wick = high_p - max(open_p, close_p)
    lower_wick = min(open_p, close_p) - low_p
    
    # Wick rejection at resistance (bearish)
    if upper_wick > body * 2 and abs(high_p - resistance) / resistance < 0.01:
        signals.append(("Wick Rejection at Resistance", "🔴", 20))
    
    # Wick rejection at support (bullish)
    if lower_wick > body * 2 and abs(low_p - support) / support < 0.01:
        signals.append(("Wick Rejection at Support", "🟢", 20))
    
    # VWAP bounce (bullish if bouncing from below)
    if close_p > vwap and open_p < vwap:
        signals.append(("VWAP Bounce (Bullish)", "🟢", 15))
    
    # VWAP rejection (bearish if rejecting from above)
    if close_p < vwap and open_p > vwap:
        signals.append(("VWAP Rejection (Bearish)", "🔴", 15))
    
    return signals

def calculate_confidence_score(df, trend, signals, support, resistance, session_multiplier, nifty_df, banknifty_df):
    """Calculate comprehensive confidence score"""
    score = 0
    reasons = []
    
    current_price = df['Close'].iloc[-1]
    trend_strength = trend[2]
    
    # 1. Trend strength (25 points)
    if "UPTREND" in trend[0] and signals['signal'] == "BUY":
        score += 25 * trend_strength
        reasons.append(f"✓ {trend[0]} aligned ({int(25 * trend_strength)})")
    elif "DOWNTREND" in trend[0] and signals['signal'] == "SELL":
        score += 25 * trend_strength
        reasons.append(f"✓ {trend[0]} aligned ({int(25 * trend_strength)})")
    else:
        reasons.append("✗ Trend not aligned (0)")
    
    # 2. Volume confirmation (20 points)
    avg_volume = df['Volume'].tail(20).mean()
    current_volume = df['Volume'].iloc[-1]
    volume_ratio = current_volume / avg_volume if avg_volume > 0 else 0
    
    if volume_ratio > 1.5:
        score += 20
        reasons.append(f"✓ High volume ({volume_ratio:.1f}x) (20)")
    elif volume_ratio > 1.0:
        score += 10
        reasons.append(f"✓ Above avg volume ({volume_ratio:.1f}x) (10)")
    else:
        reasons.append(f"✗ Low volume ({volume_ratio:.1f}x) (0)")
    
    # 3. Session quality (20 points)
    session_score = int(20 * session_multiplier)
    score += session_score
    reasons.append(f"{'✓' if session_multiplier >= 1.0 else '⚠️'} Session quality ({session_score})")
    
    # 4. Index alignment (20 points)
    index_aligned, index_msg = check_index_alignment(nifty_df, banknifty_df, signals['signal'])
    if index_aligned:
        score += 20
        reasons.append(f"✓ {index_msg} (20)")
    else:
        reasons.append(f"✗ {index_msg} (0)")
    
    # 5. Price action confirmation (15 points)
    price_signals = detect_price_action_signals(df)
    price_score = sum([s[2] for s in price_signals if (s[1] == "🟢" and signals['signal'] == "BUY") or (s[1] == "🔴" and signals['signal'] == "SELL")])
    price_score = min(price_score, 15)
    score += price_score
    if price_score > 0:
        reasons.append(f"✓ Price action confirms ({price_score})")
    else:
        reasons.append("✗ No price action signals (0)")
    
    score = min(score, 100)
    
    # Determine confidence level and position size
    if score >= 80:
        confidence = "HIGH CONFIDENCE"
        color = "🟢"
        position_size = "FULL POSITION"
    elif score >= 60:
        confidence = "MEDIUM CONFIDENCE"
        color = "🟡"
        position_size = "HALF POSITION"
    else:
        confidence = "LOW CONFIDENCE - AVOID"
        color = "🔴"
        position_size = "NO TRADE"
    
    return score, confidence, color, reasons, position_size

def calculate_entry_exit_advanced(df, support, resistance, trend, candle_interval):
    """Advanced entry/exit with Indian market specifics"""
    current_price = df['Close'].iloc[-1]
    current_time = df.index[-1]
    
    atr_indicator = AverageTrueRange(df['High'], df['Low'], df['Close'], window=14)
    atr = atr_indicator.average_true_range().iloc[-1]
    
    vwap = calculate_vwap(df).iloc[-1]
    macd_indicator = MACD(df['Close'])
    macd_line = macd_indicator.macd().iloc[-1]
    signal_line = macd_indicator.macd_signal().iloc[-1]
    
    # Calculate target windows
    target_windows, market_close = calculate_target_windows(current_time, candle_interval)
    
    # Calculate signal expiry
    expiry_time, expiry_candles = calculate_signal_expiry(current_time, candle_interval)
    
    signals = {}
    
    # Check if sufficient time left
    time_to_close = (market_close - current_time.to_pydatetime()).total_seconds() / 60
    if time_to_close < candle_interval * 6:
        return {
            "signal": "AVOID",
            "reason": "⚠️ Insufficient time left in session",
            "time_left": f"{int(time_to_close)}m till close"
        }
    
    # BUY SIGNAL
    if "UPTREND" in trend[0] and current_price > vwap and macd_line > signal_line:
        entry = current_price
        stop_loss = support - (atr * 0.5)
        
        # Calculate targets with guaranteed profit
        target1 = entry + (atr * 1.5)
        target2 = entry + (atr * 2.5)
        target3 = entry + (atr * 3.5)
        
        # Ensure minimum profit guarantees
        target1 = max(target1, entry * 1.005)  # 0.5% minimum
        target2 = max(target2, entry * 1.01)   # 1% minimum
        target3 = max(target3, entry * 1.015)  # 1.5% minimum
        
        # Calculate rupee profits
        profit1_rs = target1 - entry
        profit2_rs = target2 - entry
        profit3_rs = target3 - entry
        loss_rs = entry - stop_loss
        
        # Calculate percentages
        profit1_pct = (profit1_rs / entry) * 100
        profit2_pct = (profit2_rs / entry) * 100
        profit3_pct = (profit3_rs / entry) * 100
        loss_pct = (loss_rs / entry) * 100
        
        signals = {
            "signal": "BUY",
            "entry": round(entry, 2),
            "stop_loss": round(stop_loss, 2),
            "target1": round(target1, 2),
            "target2": round(target2, 2),
            "target3": round(target3, 2),
            "profit1_rs": round(profit1_rs, 2),
            "profit2_rs": round(profit2_rs, 2),
            "profit3_rs": round(profit3_rs, 2),
            "loss_rs": round(loss_rs, 2),
            "profit1_pct": round(profit1_pct, 2),
            "profit2_pct": round(profit2_pct, 2),
            "profit3_pct": round(profit3_pct, 2),
            "loss_pct": round(loss_pct, 2),
            "target_windows": target_windows,
            "expiry_time": expiry_time,
            "expiry_candles": expiry_candles,
            "trade_type": "MOMENTUM" if trend[0] == "STRONG UPTREND" else "TREND CONTINUATION"
        }
    
    # SELL SIGNAL
    elif "DOWNTREND" in trend[0] and current_price < vwap and macd_line < signal_line:
        entry = current_price
        stop_loss = resistance + (atr * 0.5)
        
        target1 = entry - (atr * 1.5)
        target2 = entry - (atr * 2.5)
        target3 = entry - (atr * 3.5)
        
        target1 = min(target1, entry * 0.995)
        target2 = min(target2, entry * 0.99)
        target3 = min(target3, entry * 0.985)
        
        profit1_rs = entry - target1
        profit2_rs = entry - target2
        profit3_rs = entry - target3
        loss_rs = stop_loss - entry
        
        profit1_pct = (profit1_rs / entry) * 100
        profit2_pct = (profit2_rs / entry) * 100
        profit3_pct = (profit3_rs / entry) * 100
        loss_pct = (loss_rs / entry) * 100
        
        signals = {
            "signal": "SELL",
            "entry": round(entry, 2),
            "stop_loss": round(stop_loss, 2),
            "target1": round(target1, 2),
            "target2": round(target2, 2),
            "target3": round(target3, 2),
            "profit1_rs": round(profit1_rs, 2),
            "profit2_rs": round(profit2_rs, 2),
            "profit3_rs": round(profit3_rs, 2),
            "loss_rs": round(loss_rs, 2),
            "profit1_pct": round(profit1_pct, 2),
            "profit2_pct": round(profit2_pct, 2),
            "profit3_pct": round(profit3_pct, 2),
            "loss_pct": round(loss_pct, 2),
            "target_windows": target_windows,
            "expiry_time": expiry_time,
            "expiry_candles": expiry_candles,
            "trade_type": "MOMENTUM" if trend[0] == "STRONG DOWNTREND" else "TREND CONTINUATION"
        }
    
    else:
        signals = {
            "signal": "WAIT",
            "reason": "No clear setup"
        }
    
    return signals

def calculate_position_sizing(capital, risk_pct, entry, stop_loss):
    """Calculate suggested quantity based on risk"""
    risk_per_trade = capital * (risk_pct / 100)
    risk_per_share = abs(entry - stop_loss)
    
    if risk_per_share == 0:
        return 0, 0
    
    quantity = int(risk_per_trade / risk_per_share)
    capital_used = quantity * entry
    
    return quantity, capital_used

# Main App
st.title("🇮🇳 Indian Intraday Trading Engine")
st.markdown("### Professional Time-Aware Trading System for NSE")
st.markdown("---")

# Sidebar for settings
with st.sidebar:
    st.header("⚙️ Trading Settings")
    capital = st.number_input("💰 Trading Capital (₹)", min_value=10000, value=100000, step=10000)
    risk_pct = st.slider("📊 Risk Per Trade (%)", min_value=0.5, max_value=5.0, value=1.0, step=0.5)
    st.markdown("---")
    st.info("**Market Hours:** 09:15 AM - 03:30 PM IST")

# Search functionality
if 'selected_ticker' not in st.session_state:
    st.session_state.selected_ticker = ""

@st.cache_data(ttl=3600)
def search_stocks_online(query):
    if not query or len(query) < 2:
        return []
    
    try:
        import requests
        from urllib.parse import quote
        
        url = f"https://query2.finance.yahoo.com/v1/finance/search?q={quote(query)}&quotesCount=10&newsCount=0"
        headers = {'User-Agent': 'Mozilla/5.0'}
        
        response = requests.get(url, headers=headers, timeout=5)
        data = response.json()
        
        results = []
        if 'quotes' in data:
            for quote_data in data['quotes']:
                symbol = quote_data.get('symbol', '')
                name = quote_data.get('longname') or quote_data.get('shortname', '')
                exchange = quote_data.get('exchDisp', '')
                quote_type = quote_data.get('quoteType', '')
                
                if quote_type in ['EQUITY', 'ETF'] and symbol and name:
                    results.append({
                        'symbol': symbol,
                        'name': name,
                        'exchange': exchange,
                        'display': f"{symbol} - {name} ({exchange})"
                    })
        
        return results[:10]
    except:
        return []

col1, col2 = st.columns([3, 1])

with col1:
    search_query = st.text_input("🔍 Search Stock", 
                                 placeholder="e.g., Reliance, TCS, HDFC...",
                                 key="ticker_search")
    
    if search_query and len(search_query) >= 2:
        search_results = search_stocks_online(search_query)
        
        if search_results:
            result_options = ["Select a stock..."] + [r['display'] for r in search_results]
            selected_result = st.selectbox("Choose:", result_options, label_visibility="collapsed")
            
            if selected_result != "Select a stock...":
                st.session_state.selected_ticker = selected_result.split(" - ")[0]
                st.success(f"✅ Selected: {selected_result}")

with col2:
    st.markdown("<br>", unsafe_allow_html=True)
    interval = st.selectbox("⏱️ Interval", ["5m", "15m", "30m"], index=1)

if st.session_state.selected_ticker:
    st.info(f"📊 Ready: **{st.session_state.selected_ticker}**")

col1, col2 = st.columns([1, 3])
with col1:
    analyze_btn = st.button("🚀 Analyze", type="primary", use_container_width=True)
with col2:
    if st.button("🔄 Clear", use_container_width=True):
        st.session_state.selected_ticker = ""
        st.rerun()

ticker = st.session_state.selected_ticker if st.session_state.selected_ticker else search_query

if analyze_btn and ticker:
    with st.spinner("🔄 Analyzing market data..."):
        df, info = fetch_intraday_data(ticker, period="5d", interval=interval)
        
        if df is not None and not df.empty:
            # Detect candle interval
            candle_interval = detect_candle_interval(df)
            
            # Get current time and session
            current_time = df.index[-1]
            session_name, session_mult, session_icon, session_class = get_market_session(current_time)
            
            # Fetch index data
            nifty_df, banknifty_df = fetch_index_data(interval)
            
            # Check gap day
            is_gap, gap_pct = check_gap_day(df)
            
            # Check no-trade zone
            is_no_trade = detect_no_trade_zone(df)
            
            # Calculate indicators
            support, resistance = calculate_support_resistance(df)
            trend = detect_trend(df)
            signals = calculate_entry_exit_advanced(df, support, resistance, trend, candle_interval)
            
            # Display header
            st.markdown("### 📊 Market Overview")
            
            # Current time and session
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Current Time (IST)", current_time.strftime("%I:%M %p"))
            with col2:
                st.markdown(f'<div class="session-badge {session_class}">{session_icon} {session_name}</div>', unsafe_allow_html=True)
            with col3:
                st.metric("Candle Interval", f"{candle_interval} min")
            with col4:
                if is_gap:
                    st.warning(f"⚠️ Gap Day: {gap_pct:.2f}%")
                else:
                    st.success("✓ Normal Day")
            
            st.markdown("---")
            
            # No-trade zone check
            if is_no_trade:
                st.error("### 🚫 NO TRADE ZONE - MARKET CONSOLIDATING")
                st.warning("""
                **Conditions Detected:**
                - Price between EMA 9 and EMA 21
                - RSI between 45-55 (neutral)
                - Volume below average
                - VWAP flat
                
                **Recommendation:** Wait for breakout or breakdown before entering.
                """)
                st.stop()
            
            # Check if signal is AVOID (insufficient time)
            if signals.get('signal') == 'AVOID':
                st.error(f"### ⚠️ {signals['reason']}")
                st.warning(f"Only {signals['time_left']} remaining. Avoid new trades after 14:45 PM.")
                st.stop()
            
            # Market metrics
            current_price = df['Close'].iloc[-1]
            price_change = df['Close'].iloc[-1] - df['Close'].iloc[-2]
            price_change_pct = (price_change / df['Close'].iloc[-2]) * 100
            vwap_current = calculate_vwap(df).iloc[-1]
            rsi_current = RSIIndicator(df['Close'], window=14).rsi().iloc[-1]
            
            col1, col2, col3, col4, col5, col6 = st.columns(6)
            with col1:
                st.metric("Price", f"₹{current_price:.2f}", f"{price_change_pct:+.2f}%")
            with col2:
                st.metric("Trend", trend[0], trend[1])
            with col3:
                st.metric("Support", f"₹{support:.2f}")
            with col4:
                st.metric("Resistance", f"₹{resistance:.2f}")
            with col5:
                st.metric("RSI", f"{rsi_current:.1f}")
            with col6:
                st.metric("VWAP", f"₹{vwap_current:.2f}")
            
            st.markdown("---")
            
            # Calculate confidence only if valid signal
            if signals.get('signal') in ['BUY', 'SELL']:
                score, confidence, color, reasons, position_size = calculate_confidence_score(
                    df, trend, signals, support, resistance, session_mult, nifty_df, banknifty_df
                )
                
                # Confidence display
                st.markdown("### 🎯 Signal Confidence & Position Sizing")
                col1, col2 = st.columns([1, 2])
                
                with col1:
                    st.markdown(f"""
                    <div style="background-color: rgba(128, 128, 128, 0.1); padding: 25px; border-radius: 10px; text-align: center;">
                        <h1 style="color: {'#4CAF50' if score >= 80 else '#FFC107' if score >= 60 else '#f44336'}; margin: 0; font-size: 48px;">{score}/100</h1>
                        <h3 style="margin: 10px 0; color: white;">{color} {confidence}</h3>
                        <h4 style="color: {'#4CAF50' if score >= 80 else '#FFC107' if score >= 60 else '#f44336'}; margin: 10px 0;">{position_size}</h4>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col2:
                    st.markdown("**📊 Score Breakdown:**")
                    for reason in reasons:
                        st.markdown(f"- {reason}")
                
                st.markdown("---")
                
                # Trading signal card
                signal_type = signals['signal']
                signal_class = "buy-signal" if signal_type == "BUY" else "sell-signal"
                
                st.markdown(f"""
                <div class="{signal_class}">
                    <h2>{'🟢 BUY' if signal_type == 'BUY' else '🔴 SELL'} SIGNAL - {signals['trade_type']}</h2>
                    <p style="margin: 5px 0;"><strong>Session:</strong> {session_icon} {session_name}</p>
                    <p style="margin: 5px 0;"><strong>Signal Valid Till:</strong> {signals['expiry_time'].strftime('%I:%M %p IST')} ({signals['expiry_candles']} candles)</p>
                </div>
                """, unsafe_allow_html=True)
                
                st.markdown("---")
                
                # Entry & Risk Management
                st.markdown("### 📍 Entry & Risk Management")
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.markdown("#### Entry Details")
                    st.metric("Entry Price", f"₹{signals['entry']:.2f}")
                    st.metric("Stop Loss", f"₹{signals['stop_loss']:.2f}")
                    risk_reward = abs((signals['target1'] - signals['entry']) / (signals['entry'] - signals['stop_loss']))
                    st.metric("Risk:Reward (T1)", f"1:{risk_reward:.2f}")
                
                with col2:
                    st.markdown("#### Risk in ₹")
                    st.metric("Expected Loss", f"₹{signals['loss_rs']:.2f}", f"-{signals['loss_pct']:.2f}%", delta_color="inverse")
                    
                    # Position sizing
                    qty, cap_used = calculate_position_sizing(capital, risk_pct, signals['entry'], signals['stop_loss'])
                    st.metric("Suggested Quantity", f"{qty} shares")
                    st.metric("Capital Used", f"₹{cap_used:,.0f}")
                
                with col3:
                    st.markdown("#### Max Profit Potential")
                    st.metric("Target 3 Profit", f"₹{signals['profit3_rs']:.2f}", f"+{signals['profit3_pct']:.2f}%")
                    max_profit = signals['profit3_rs'] * qty
                    st.metric("Total Profit (T3)", f"₹{max_profit:,.2f}")
                    max_loss = signals['loss_rs'] * qty
                    st.metric("Total Risk", f"₹{max_loss:,.2f}", delta_color="inverse")
                
                st.markdown("---")
                
                # Targets with time windows
                st.markdown("### 🎯 Targets & Time Windows")
                
                for i, target_key in enumerate(['target1', 'target2', 'target3'], 1):
                    target_price = signals[target_key]
                    profit_rs = signals[f'profit{i}_rs']
                    profit_pct = signals[f'profit{i}_pct']
                    target_window = signals['target_windows'][target_key]
                    
                    if target_window['valid']:
                        target_time_str = target_window['time'].strftime('%I:%M %p IST')
                        time_range_start = (current_time + timedelta(minutes=candle_interval * (target_window['candles'] - 1))).strftime('%I:%M %p')
                        time_range_end = target_window['time'].strftime('%I:%M %p')
                        
                        st.markdown(f"""
                        <div class="trade-card">
                            <h4>Target {i}: ₹{target_price:.2f}</h4>
                            <p><strong>Profit:</strong> +₹{profit_rs:.2f} (+{profit_pct:.2f}%)</p>
                            <p><strong>Time Window:</strong> {time_range_start} to {time_range_end} IST ({target_window['candles']} candles)</p>
                            <p><strong>Booking Strategy:</strong> {'Book 1/3 position' if i == 1 else 'Book 1/3 position' if i == 2 else 'Book remaining position'}</p>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.error(f"**Target {i}:** ⚠️ Avoid trade – insufficient time left in session (target at {target_window['time'].strftime('%I:%M %p')} exceeds market close at 03:30 PM)")
                
                st.markdown("---")
                
                # Trailing stop loss strategy
                st.markdown("### 🛡️ Candle-Based Trailing Stop Loss")
                st.info("""
                **Dynamic SL Management:**
                - **After Target 1 hit:** Move SL to Entry (Breakeven)
                - **After Target 2 hit:** Trail SL below EMA 9 (for BUY) or above EMA 9 (for SELL)
                - **Strong momentum candle:** Move SL to recent candle low/high
                
                **Note:** No tick-based trailing. Use candle structure only.
                """)
                
                st.markdown("---")
                
                # Trading plan
                st.markdown("### 📋 Complete Trading Plan")
                
                if score >= 80:
                    st.success(f"""
                    **✅ HIGH PROBABILITY SETUP ({score}/100) - {position_size}**
                    
                    **📍 Entry Strategy:**
                    - Signal Type: **{signals['trade_type']}**
                    - Entry: **₹{signals['entry']:.2f}**
                    - Session: **{session_name}** {session_icon}
                    - Valid Till: **{signals['expiry_time'].strftime('%I:%M %p IST')}**
                    
                    **🛡️ Risk Parameters:**
                    - Stop Loss: **₹{signals['stop_loss']:.2f}** (Risk: ₹{signals['loss_rs']:.2f})
                    - Position Size: **{qty} shares** (₹{cap_used:,.0f})
                    - Max Loss: **₹{max_loss:,.2f}** ({risk_pct}% of capital)
                    
                    **🎯 Profit Targets:**
                    - T1: ₹{signals['target1']:.2f} (+{signals['profit1_pct']:.2f}%) - Book 1/3 by {signals['target_windows']['target1']['time'].strftime('%I:%M %p')}
                    - T2: ₹{signals['target2']:.2f} (+{signals['profit2_pct']:.2f}%) - Book 1/3 by {signals['target_windows']['target2']['time'].strftime('%I:%M %p')}
                    - T3: ₹{signals['target3']:.2f} (+{signals['profit3_pct']:.2f}%) - Book remaining by {signals['target_windows']['target3']['time'].strftime('%I:%M %p')}
                    
                    **💰 Profit Potential:**
                    - Per Share: ₹{signals['profit1_rs']:.2f} to ₹{signals['profit3_rs']:.2f}
                    - Total: ₹{signals['profit1_rs'] * qty:,.2f} to ₹{max_profit:,.2f}
                    
                    **✓ Confirmations Present:**
                    {chr(10).join(['- ' + r for r in reasons if '✓' in r])}
                    """)
                
                elif score >= 60:
                    st.warning(f"""
                    **⚠️ MEDIUM CONFIDENCE SETUP ({score}/100) - {position_size}**
                    
                    **Entry:** ₹{signals['entry']:.2f} | **SL:** ₹{signals['stop_loss']:.2f}
                    **Suggested Quantity:** {qty // 2} shares (HALF POSITION)
                    **Target 1 Only:** ₹{signals['target1']:.2f} (+{signals['profit1_pct']:.2f}%)
                    
                    **⚠️ Cautions:**
                    - Reduce position size to 50%
                    - Focus on Target 1 only
                    - Exit quickly if momentum weakens
                    - Watch for signal expiry at {signals['expiry_time'].strftime('%I:%M %p')}
                    
                    **Missing Confirmations:**
                    {chr(10).join(['- ' + r for r in reasons if '✗' in r or '⚠️' in r])}
                    """)
                
                else:
                    st.error(f"""
                    **🚫 LOW CONFIDENCE - AVOID TRADE ({score}/100)**
                    
                    **Why Avoid:**
                    - Confidence score below 60
                    - Multiple confirmations missing
                    - High risk of false signal
                    
                    **What's Missing:**
                    {chr(10).join(['- ' + r for r in reasons if '✗' in r])}
                    
                    **Recommendation:** Wait for better setup with higher confidence.
                    """)
            
            else:
                st.warning(f"""
                ### ⏸️ WAIT FOR CLEAR SIGNAL
                
                **Reason:** {signals.get('reason', 'Market conditions not favorable')}
                
                **Current Status:**
                - Trend: {trend[0]} {trend[1]}
                - Session: {session_name} {session_icon}
                - No clear entry setup
                
                **What to Watch:**
                - Wait for price to break above resistance (₹{resistance:.2f}) for BUY
                - Wait for price to break below support (₹{support:.2f}) for SELL
                - Ensure VWAP and MACD alignment
                - Look for volume increase
                """)
            
            st.markdown("---")
            st.info("⚠️ **Disclaimer:** This is for educational purposes only. Always manage risk and consult a financial advisor.")
            
        else:
            st.error("❌ Could not fetch data. Check ticker symbol.")

elif not ticker:
    st.info("👆 Search and select a stock to begin analysis")
    
    st.markdown("---")
    st.markdown("### 💡 Key Features")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        **⏰ Time-Aware Targets:**
        - Candle-based time windows
        - IST timezone (09:15-15:30)
        - Session classification
        - Signal expiry tracking
        """)
    
    with col2:
        st.markdown("""
        **💰 Risk Management:**
        - ₹-based profit/loss
        - Position sizing calculator
        - Candle-based trailing SL
        - Risk:Reward ratios
        """)
    
    with col3:
        st.markdown("""
        **🎯 Smart Signals:**
        - Gap day detection
        - Index confirmation (Nifty/BankNifty)
        - No-trade zone detection
        - 0-100 confidence scorinsg
        """)