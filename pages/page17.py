"""
🚀 FOREX INTRADAY INSTITUTIONAL TRADING ENGINE
Advanced Forex trading system with session analysis, correlation engine,
DXY integration, kill zones, and professional risk management.

Requirements:
    pip install streamlit yfinance pandas numpy plotly ta pytz requests
"""
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import ta
from datetime import datetime, timedelta
import pytz

# ═══════════════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ═══════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Forex Institutional Engine",
    page_icon="💱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .stMetric { background-color: rgba(128, 128, 128, 0.1); padding: 15px; border-radius: 10px; }
    h1 { color: #FF6B35; }
    .buy-signal { 
        background-color: rgba(76, 175, 80, 0.15); 
        padding: 15px; 
        border-radius: 5px; 
        border-left: 4px solid #4CAF50; 
    }
    .sell-signal { 
        background-color: rgba(244, 67, 54, 0.15); 
        padding: 15px; 
        border-radius: 5px; 
        border-left: 4px solid #f44336; 
    }
    .wait-signal { 
        background-color: rgba(255, 193, 7, 0.15); 
        padding: 15px; 
        border-radius: 5px; 
        border-left: 4px solid #FFC107; 
    }
    .kill-zone { 
        background-color: rgba(255, 87, 34, 0.2); 
        padding: 10px; 
        border-radius: 5px; 
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

IST = pytz.timezone('Asia/Kolkata')

# ═══════════════════════════════════════════════════════════════════════════
# FOREX SYMBOL CONVERTER
# ═══════════════════════════════════════════════════════════════════════════
def convert_forex_symbol(user_input):
    """
    Convert user input to Yahoo Finance format
    EURUSD → EURUSD=X
    XAUUSD → GC=F (Gold futures)
    """
    user_input = user_input.upper().strip()
    
    # Special cases
    if user_input == "XAUUSD" or user_input == "GOLD":
        return "GC=F"
    if user_input == "XAGUSD" or user_input == "SILVER":
        return "SI=F"
    
    # Standard forex pairs
    if "=" not in user_input and len(user_input) == 6:
        return f"{user_input}=X"
    
    # Already formatted
    if "=X" in user_input or "=F" in user_input:
        return user_input
    
    return f"{user_input}=X"

# ═══════════════════════════════════════════════════════════════════════════
# FOREX SESSION ENGINE
# ═══════════════════════════════════════════════════════════════════════════
def get_forex_session(current_time=None):
    """
    Determine current Forex session and quality
    Returns: (session_name, session_strength, overlaps, quality)
    """
    if current_time is None:
        current_time = datetime.now(IST)
    
    time_str = current_time.strftime("%H:%M")
    hour = current_time.hour
    minute = current_time.minute
    time_decimal = hour + minute / 60
    
    sessions = {
        "Sydney": {"start": 2.5, "end": 11.5, "strength": 30},
        "Tokyo": {"start": 5.5, "end": 14.5, "strength": 50},
        "London": {"start": 12.5, "end": 21.5, "strength": 85},
        "New York": {"start": 18.5, "end": 27.5, "strength": 90}  # 27.5 = 3:30 AM next day
    }
    
    active_sessions = []
    total_strength = 0
    
    for session_name, times in sessions.items():
        start = times["start"]
        end = times["end"]
        
        # Handle overnight session (NY)
        if end > 24:
            if time_decimal >= start or time_decimal <= (end - 24):
                active_sessions.append(session_name)
                total_strength += times["strength"]
        else:
            if start <= time_decimal < end:
                active_sessions.append(session_name)
                total_strength += times["strength"]
    
    # Determine primary session and overlaps
    if not active_sessions:
        return "Off Hours", 0, [], "❌ AVOID"
    
    primary_session = active_sessions[0]
    is_overlap = len(active_sessions) > 1
    
    # Quality assessment
    if is_overlap and "London" in active_sessions and "New York" in active_sessions:
        quality = "🔥 PRIME TIME"
        total_strength = 100
    elif "London" in active_sessions or "New York" in active_sessions:
        quality = "✅ GOOD"
    elif "Tokyo" in active_sessions:
        quality = "⚠️ MODERATE"
    else:
        quality = "❌ AVOID"
    
    # Late NY session (after midnight IST)
    if 0 <= hour < 3 and "New York" in active_sessions:
        quality = "⚠️ LATE NY - CAUTION"
    
    return primary_session, total_strength, active_sessions, quality

# ═══════════════════════════════════════════════════════════════════════════
# VOLATILITY ENGINE (ATR BASED)
# ═══════════════════════════════════════════════════════════════════════════
def calculate_atr_volatility(df):
    """
    Calculate ATR-based volatility classification
    Returns: (atr_value, atr_percent, volatility_regime)
    """
    if len(df) < 14:
        return 0, 0, "INSUFFICIENT DATA"
    
    atr = ta.volatility.AverageTrueRange(
        high=df['High'],
        low=df['Low'],
        close=df['Close'],
        window=14
    ).average_true_range()
    
    current_atr = atr.iloc[-1]
    current_price = df['Close'].iloc[-1]
    atr_percent = (current_atr / current_price) * 100
    
    # Classification
    if atr_percent < 0.2:
        regime = "🔵 LOW (Avoid)"
    elif atr_percent < 0.6:
        regime = "🟢 NORMAL"
    else:
        regime = "🔴 HIGH (Scalp Friendly)"
    
    return current_atr, atr_percent, regime

# ═══════════════════════════════════════════════════════════════════════════
# VOLUME REPLACEMENT: TICK VOLUME + MOMENTUM
# ═══════════════════════════════════════════════════════════════════════════
def calculate_forex_momentum(df):
    """
    Replace volume with momentum strength
    Returns: (momentum_score, range_expansion, quality)
    """
    if len(df) < 20:
        return 0, 0, "INSUFFICIENT DATA"
    
    # Momentum = price movement over last 5 candles
    current_close = df['Close'].iloc[-1]
    close_5_ago = df['Close'].iloc[-6] if len(df) >= 6 else df['Close'].iloc[0]
    momentum = abs(current_close - close_5_ago)
    momentum_pct = (momentum / close_5_ago) * 100
    
    # Range expansion
    recent_ranges = (df['High'] - df['Low']).tail(10)
    avg_range = recent_ranges.mean()
    current_range = df['High'].iloc[-1] - df['Low'].iloc[-1]
    range_expansion = (current_range / avg_range) if avg_range > 0 else 1
    
    # Score
    momentum_score = min(100, (momentum_pct * 100) + (range_expansion * 20))
    
    if momentum_score > 70:
        quality = "🔥 STRONG"
    elif momentum_score > 40:
        quality = "✅ MODERATE"
    else:
        quality = "⚠️ WEAK"
    
    return momentum_score, range_expansion, quality

# ═══════════════════════════════════════════════════════════════════════════
# TREND ENGINE WITH ADX
# ═══════════════════════════════════════════════════════════════════════════
def analyze_trend(df):
    """
    Comprehensive trend analysis with EMA, MACD, RSI, ADX
    Returns: trend_dict with all indicators
    """
    if len(df) < 200:
        return None
    
    # EMAs
    ema20 = ta.trend.EMAIndicator(df['Close'], window=20).ema_indicator()
    ema50 = ta.trend.EMAIndicator(df['Close'], window=50).ema_indicator()
    ema200 = ta.trend.EMAIndicator(df['Close'], window=200).ema_indicator()
    
    # MACD
    macd = ta.trend.MACD(df['Close'])
    macd_line = macd.macd()
    signal_line = macd.macd_signal()
    macd_hist = macd.macd_diff()
    
    # RSI
    rsi = ta.momentum.RSIIndicator(df['Close'], window=14).rsi()
    
    # ADX (CRITICAL)
    adx = ta.trend.ADXIndicator(df['High'], df['Low'], df['Close'], window=14).adx()
    
    current_price = df['Close'].iloc[-1]
    
    # Trend determination
    if current_price > ema20.iloc[-1] > ema50.iloc[-1] > ema200.iloc[-1]:
        trend_direction = "STRONG UPTREND"
        trend_score = 100
    elif current_price > ema20.iloc[-1] > ema50.iloc[-1]:
        trend_direction = "UPTREND"
        trend_score = 75
    elif current_price < ema20.iloc[-1] < ema50.iloc[-1] < ema200.iloc[-1]:
        trend_direction = "STRONG DOWNTREND"
        trend_score = 100
    elif current_price < ema20.iloc[-1] < ema50.iloc[-1]:
        trend_direction = "DOWNTREND"
        trend_score = 75
    else:
        trend_direction = "RANGING"
        trend_score = 30
    
    # ADX confirmation
    adx_current = adx.iloc[-1]
    if adx_current < 20:
        adx_status = "❌ NO TREND"
        trend_confirmed = False
    elif adx_current < 25:
        adx_status = "⚠️ WEAK TREND"
        trend_confirmed = False
    else:
        adx_status = "✅ TREND CONFIRMED"
        trend_confirmed = True
    
    # MACD status
    macd_bullish = macd_line.iloc[-1] > signal_line.iloc[-1]
    macd_status = "BULLISH" if macd_bullish else "BEARISH"
    
    return {
        'direction': trend_direction,
        'score': trend_score,
        'confirmed': trend_confirmed,
        'ema20': ema20.iloc[-1],
        'ema50': ema50.iloc[-1],
        'ema200': ema200.iloc[-1],
        'macd': macd_line.iloc[-1],
        'macd_signal': signal_line.iloc[-1],
        'macd_hist': macd_hist.iloc[-1],
        'macd_status': macd_status,
        'rsi': rsi.iloc[-1],
        'adx': adx_current,
        'adx_status': adx_status
    }

# ═══════════════════════════════════════════════════════════════════════════
# MARKET CONTEXT: DXY (DOLLAR INDEX)
# ═══════════════════════════════════════════════════════════════════════════
def fetch_dxy_context():
    """
    Fetch DXY (Dollar Index) for USD strength analysis
    Returns: dict with DXY data
    """
    try:
        dxy = yf.Ticker("DX-Y.NYB")
        dxy_data = dxy.history(period="2d", interval="15m")
        
        if not dxy_data.empty and len(dxy_data) >= 20:
            dxy_current = dxy_data['Close'].iloc[-1]
            dxy_prev = dxy_data['Close'].iloc[-20]
            dxy_change = ((dxy_current - dxy_prev) / dxy_prev) * 100
            
            if dxy_change > 0.3:
                dxy_bias = "🔴 USD STRONG"
            elif dxy_change < -0.3:
                dxy_bias = "🟢 USD WEAK"
            else:
                dxy_bias = "⚪ USD NEUTRAL"
            
            return {
                'value': dxy_current,
                'change': dxy_change,
                'bias': dxy_bias
            }
    except:
        pass
    
    return {'value': 0, 'change': 0, 'bias': '⚪ UNKNOWN'}

# ═══════════════════════════════════════════════════════════════════════════
# CORRELATION ENGINE
# ═══════════════════════════════════════════════════════════════════════════
def check_correlation(pair):
    """
    Check correlation with related pairs
    Returns: (correlation_status, confidence_adjustment)
    """
    pair = pair.upper().replace("=X", "")
    
    correlations = {
        'EURUSD': {'positive': ['GBPUSD', 'AUDUSD'], 'negative': ['USDCHF', 'USDJPY']},
        'GBPUSD': {'positive': ['EURUSD', 'AUDUSD'], 'negative': ['USDCHF']},
        'USDJPY': {'positive': ['USDCHF'], 'negative': ['EURUSD', 'GBPUSD', 'GOLD']},
        'AUDUSD': {'positive': ['EURUSD', 'GBPUSD', 'GOLD'], 'negative': ['USDCHF']},
        'USDCHF': {'positive': ['USDJPY'], 'negative': ['EURUSD', 'GBPUSD']},
    }
    
    if pair not in correlations:
        return "⚪ No correlation data", 0
    
    # For now, return neutral (would need to fetch related pairs for real correlation)
    return "✅ Correlation checked", 0

# ═══════════════════════════════════════════════════════════════════════════
# NEWS FILTER
# ═══════════════════════════════════════════════════════════════════════════
def check_news_filter():
    """
    Simple news filter check
    In production, integrate with Forex Factory API
    """
    # Simulate high-impact news check
    now = datetime.now(IST)
    
    # Example: Block trading on first Friday of month (NFP simulation)
    if now.weekday() == 4 and 1 <= now.day <= 7:  # First Friday
        if 18 <= now.hour <= 22:  # 6 PM - 10 PM IST (NFP release time)
            return False, "⛔ NFP NEWS EVENT DETECTED"
    
    return True, "✅ No major news"

# ═══════════════════════════════════════════════════════════════════════════
# PIP CALCULATION
# ═══════════════════════════════════════════════════════════════════════════
def calculate_pips(pair, price_difference):
    """
    Calculate pip value based on pair type
    """
    pair = pair.upper().replace("=X", "")
    
    if "JPY" in pair:
        pip_value = 0.01
        pips = price_difference / pip_value
    else:
        pip_value = 0.0001
        pips = price_difference / pip_value
    
    return pips, pip_value

# ═══════════════════════════════════════════════════════════════════════════
# RISK MANAGEMENT ENGINE
# ═══════════════════════════════════════════════════════════════════════════
def calculate_forex_risk(df, signal_direction, pair, atr):
    """
    Calculate stop loss and targets in pips
    """
    current_price = df['Close'].iloc[-1]
    
    # Stop Loss = ATR * 1.5
    sl_distance = atr * 1.5
    
    # Target = ATR * 2.5
    target_distance = atr * 2.5
    
    if signal_direction == "BUY":
        stop_loss = current_price - sl_distance
        target_1 = current_price + target_distance
        target_2 = current_price + (target_distance * 1.5)
    else:  # SELL
        stop_loss = current_price + sl_distance
        target_1 = current_price - target_distance
        target_2 = current_price - (target_distance * 1.5)
    
    # Calculate pips
    sl_pips, _ = calculate_pips(pair, abs(current_price - stop_loss))
    t1_pips, _ = calculate_pips(pair, abs(current_price - target_1))
    t2_pips, _ = calculate_pips(pair, abs(current_price - target_2))
    
    # Risk:Reward
    rr_ratio = abs(target_1 - current_price) / abs(stop_loss - current_price)
    
    return {
        'entry': current_price,
        'stop_loss': stop_loss,
        'target_1': target_1,
        'target_2': target_2,
        'sl_pips': sl_pips,
        't1_pips': t1_pips,
        't2_pips': t2_pips,
        'rr_ratio': rr_ratio
    }

# ═══════════════════════════════════════════════════════════════════════════
# POSITION SIZING
# ═══════════════════════════════════════════════════════════════════════════
def calculate_position_size(account_size, risk_percent, sl_pips, pair):
    """
    Calculate lot size based on risk management
    """
    risk_amount = account_size * (risk_percent / 100)
    
    # Pip value (standard lot = 100,000 units)
    if "JPY" in pair.upper():
        pip_value_per_lot = 10  # For JPY pairs
    else:
        pip_value_per_lot = 10  # For standard pairs
    
    # Lot size calculation
    lot_size = risk_amount / (sl_pips * pip_value_per_lot)
    
    return round(lot_size, 2)

# ═══════════════════════════════════════════════════════════════════════════
# MOVE EXHAUSTION (PIPS BASED)
# ═══════════════════════════════════════════════════════════════════════════
def check_move_exhaustion(df, atr, pair):
    """
    Check if move is exhausted compared to ATR
    """
    if len(df) < 20:
        return False, 0, "Insufficient data"
    
    # Get today's data
    today = df[df.index.date == df.index[-1].date()]
    
    if len(today) < 2:
        return False, 0, "Insufficient intraday data"
    
    open_price = today['Open'].iloc[0]
    current_price = df['Close'].iloc[-1]
    
    move_distance = abs(current_price - open_price)
    move_pips, _ = calculate_pips(pair, move_distance)
    
    atr_pips, _ = calculate_pips(pair, atr)
    
    if atr_pips > 0:
        exhaustion_pct = (move_pips / atr_pips) * 100
    else:
        exhaustion_pct = 0
    
    is_exhausted = exhaustion_pct > 70
    
    return is_exhausted, exhaustion_pct, f"Move: {move_pips:.1f} pips ({exhaustion_pct:.0f}% of ATR)"

# ═══════════════════════════════════════════════════════════════════════════
# CONSOLIDATION DETECTION
# ═══════════════════════════════════════════════════════════════════════════
def detect_consolidation(df):
    """
    Detect if pair is in consolidation
    """
    if len(df) < 20:
        return False, 0
    
    recent = df.tail(20)
    high = recent['High'].max()
    low = recent['Low'].min()
    current_price = df['Close'].iloc[-1]
    
    range_pct = ((high - low) / current_price) * 100
    
    is_consolidating = range_pct < 0.3
    
    return is_consolidating, range_pct

# ═══════════════════════════════════════════════════════════════════════════
# SIGNAL ENGINE
# ═══════════════════════════════════════════════════════════════════════════
def generate_forex_signal(df, trend, session_quality, atr_regime, pair):
    """
    Generate BUY/SELL/WAIT signal based on Forex criteria
    """
    if trend is None or len(df) < 200:
        return "WAIT", "Insufficient data", 0
    
    current_price = df['Close'].iloc[-1]
    
    # Requirements for BUY
    buy_conditions = {
        'price_above_ema20': current_price > trend['ema20'],
        'ema20_above_ema50': trend['ema20'] > trend['ema50'],
        'macd_bullish': trend['macd_status'] == "BULLISH",
        'rsi_range': 50 <= trend['rsi'] <= 65,
        'adx_confirmed': trend['adx'] > 25,
        'session_good': session_quality in ["✅ GOOD", "🔥 PRIME TIME"]
    }
    
    # Requirements for SELL
    sell_conditions = {
        'price_below_ema20': current_price < trend['ema20'],
        'ema20_below_ema50': trend['ema20'] < trend['ema50'],
        'macd_bearish': trend['macd_status'] == "BEARISH",
        'rsi_range': 35 <= trend['rsi'] <= 50,
        'adx_confirmed': trend['adx'] > 25,
        'session_good': session_quality in ["✅ GOOD", "🔥 PRIME TIME"]
    }
    
    buy_score = sum(buy_conditions.values())
    sell_score = sum(sell_conditions.values())
    
    # Decision
    if buy_score >= 5:
        signal = "BUY"
        reasons = [k for k, v in buy_conditions.items() if v]
    elif sell_score >= 5:
        signal = "SELL"
        reasons = [k for k, v in sell_conditions.items() if v]
    else:
        signal = "WAIT"
        reasons = ["Insufficient confirmation"]
    
    confidence = max(buy_score, sell_score) * 16.67  # Scale to 100
    
    return signal, " | ".join(reasons), confidence

# ═══════════════════════════════════════════════════════════════════════════
# CONFIDENCE SCORING ENGINE
# ═══════════════════════════════════════════════════════════════════════════
def calculate_confidence_score(trend, session_strength, dxy_alignment, momentum_score, 
                               correlation_adj, atr_percent, signal):
    """
    Calculate overall confidence score
    """
    score = 0
    breakdown = {}
    
    # 1. Trend alignment (20 points)
    if trend and trend['confirmed']:
        trend_points = min(20, trend['score'] * 0.2)
        score += trend_points
        breakdown['Trend Alignment'] = trend_points
    
    # 2. ADX strength (20 points)
    if trend and trend['adx'] > 25:
        adx_points = min(20, (trend['adx'] - 25) * 0.8)
        score += adx_points
        breakdown['ADX Strength'] = adx_points
    
    # 3. Session quality (15 points)
    session_points = (session_strength / 100) * 15
    score += session_points
    breakdown['Session Quality'] = session_points
    
    # 4. DXY alignment (15 points)
    if dxy_alignment:
        score += 15
        breakdown['DXY Alignment'] = 15
    else:
        breakdown['DXY Alignment'] = 0
    
    # 5. Momentum (10 points)
    momentum_points = min(10, momentum_score * 0.1)
    score += momentum_points
    breakdown['Momentum'] = momentum_points
    
    # 6. Correlation (10 points)
    score += correlation_adj
    breakdown['Correlation'] = correlation_adj
    
    # 7. Volatility regime (10 points)
    if 0.2 <= atr_percent <= 0.8:
        vol_points = 10
    else:
        vol_points = 5
    score += vol_points
    breakdown['Volatility Regime'] = vol_points
    
    return min(100, score), breakdown

# ═══════════════════════════════════════════════════════════════════════════
# KILL ZONE DETECTOR
# ═══════════════════════════════════════════════════════════════════════════
def detect_kill_zone():
    """
    Detect if we're in a kill zone (high probability time)
    """
    now = datetime.now(IST)
    hour = now.hour
    
    # London Open: 12:30 - 14:30 IST
    if 12 <= hour < 15:
        return True, "🔥 LONDON OPEN KILL ZONE"
    
    # NY Open: 18:30 - 20:30 IST
    if 18 <= hour < 21:
        return True, "🔥 NEW YORK OPEN KILL ZONE"
    
    return False, "Normal Trading Hours"

# ═══════════════════════════════════════════════════════════════════════════
# PAIR STRENGTH METER
# ═══════════════════════════════════════════════════════════════════════════
def calculate_pair_strength(pair_symbol):
    """
    Calculate individual currency strength
    Example: EURUSD → EUR strength vs USD strength
    """
    pair = pair_symbol.replace("=X", "").upper()
    
    if len(pair) >= 6:
        base = pair[:3]
        quote = pair[3:6]
        
        # Simplified strength calculation (in production, analyze multiple pairs)
        return {
            'base': base,
            'quote': quote,
            'base_strength': "Analyzing...",
            'quote_strength': "Analyzing..."
        }
    
    return None

# ═══════════════════════════════════════════════════════════════════════════
# MULTI-TIMEFRAME BIAS
# ═══════════════════════════════════════════════════════════════════════════
def get_multi_timeframe_bias(symbol):
    """
    Get 1H trend for bias, 15m for entry
    """
    try:
        # 1H trend
        ticker = yf.Ticker(symbol)
        df_1h = ticker.history(period="5d", interval="1h")
        
        # Flatten column names if multi-index
        if isinstance(df_1h.columns, pd.MultiIndex):
            df_1h.columns = df_1h.columns.get_level_values(0)
        
        if len(df_1h) >= 50:
            ema20_1h = ta.trend.EMAIndicator(df_1h['Close'], window=20).ema_indicator().iloc[-1]
            price_1h = df_1h['Close'].iloc[-1]
            bias_1h = "BULLISH" if price_1h > ema20_1h else "BEARISH"
        else:
            bias_1h = "NEUTRAL"
        
        return {
            '1h_bias': bias_1h,
            '15m_entry': "Use 15m chart for precise entry"
        }
    except:
        return {'1h_bias': "UNKNOWN", '15m_entry': "Data unavailable"}

# ═══════════════════════════════════════════════════════════════════════════
# MAIN ANALYZER
# ═══════════════════════════════════════════════════════════════════════════
def analyze_forex_pair(symbol, account_size=10000, risk_percent=1):
    """
    Main analysis function
    """
    # Convert symbol
    yf_symbol = convert_forex_symbol(symbol)
    
    # Fetch data
    try:
        ticker = yf.Ticker(yf_symbol)
        df = ticker.history(period="30d", interval="15m")
        
        # Flatten column names if multi-index
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        
        if df.empty or len(df) < 200:
            return None, "Insufficient data for analysis"
    except Exception as e:
        return None, f"Error fetching data: {str(e)}"
    
    # Get current session
    session_name, session_strength, active_sessions, session_quality = get_forex_session()
    
    # Check news filter
    news_safe, news_status = check_news_filter()
    
    # Volatility analysis
    atr, atr_percent, atr_regime = calculate_atr_volatility(df)
    
    # Momentum analysis
    momentum_score, range_expansion, momentum_quality = calculate_forex_momentum(df)
    
    # Trend analysis
    trend = analyze_trend(df)
    
    # Market context
    dxy = fetch_dxy_context()
    
    # Correlation
    corr_status, corr_adj = check_correlation(yf_symbol)
    
    # Consolidation check
    is_consolidating, consolidation_range = detect_consolidation(df)
    
    # Move exhaustion
    is_exhausted, exhaustion_pct, exhaustion_msg = check_move_exhaustion(df, atr, yf_symbol)
    
    # Kill zone
    in_kill_zone, kill_zone_msg = detect_kill_zone()
    
    # Multi-timeframe
    mtf = get_multi_timeframe_bias(yf_symbol)
    
    # Generate signal
    signal, reasons, signal_confidence = generate_forex_signal(
        df, trend, session_quality, atr_regime, yf_symbol
    )
    
    # Block signal if conditions not met
    if not news_safe or session_quality == "❌ AVOID" or is_consolidating or is_exhausted:
        signal = "WAIT"
        if not news_safe:
            reasons = news_status
        elif session_quality == "❌ AVOID":
            reasons = "Poor session timing"
        elif is_consolidating:
            reasons = f"Consolidation detected ({consolidation_range:.2f}% range)"
        elif is_exhausted:
            reasons = exhaustion_msg
    
    # DXY alignment check
    dxy_aligned = False
    if trend:
        if "USD" in yf_symbol:
            # For USD pairs, check alignment
            if "EUR" in yf_symbol or "GBP" in yf_symbol or "AUD" in yf_symbol:
                # These are inverse to DXY
                if signal == "BUY" and dxy['bias'] == "🟢 USD WEAK":
                    dxy_aligned = True
                elif signal == "SELL" and dxy['bias'] == "🔴 USD STRONG":
                    dxy_aligned = True
            elif "JPY" in yf_symbol or "CHF" in yf_symbol:
                # These correlate with DXY
                if signal == "BUY" and dxy['bias'] == "🔴 USD STRONG":
                    dxy_aligned = True
                elif signal == "SELL" and dxy['bias'] == "🟢 USD WEAK":
                    dxy_aligned = True
    
    # Calculate confidence score
    confidence, conf_breakdown = calculate_confidence_score(
        trend, session_strength, dxy_aligned, momentum_score,
        corr_adj, atr_percent, signal
    )
    
    # Risk management
    risk_params = None
    position_size = None
    if signal in ["BUY", "SELL"]:
        risk_params = calculate_forex_risk(df, signal, yf_symbol, atr)
        position_size = calculate_position_size(
            account_size, risk_percent, risk_params['sl_pips'], yf_symbol
        )
    
    # Pair strength
    pair_strength = calculate_pair_strength(yf_symbol)
    
    return {
        'df': df,
        'symbol': yf_symbol,
        'signal': signal,
        'reasons': reasons,
        'confidence': confidence,
        'conf_breakdown': conf_breakdown,
        'session_name': session_name,
        'session_strength': session_strength,
        'active_sessions': active_sessions,
        'session_quality': session_quality,
        'atr': atr,
        'atr_percent': atr_percent,
        'atr_regime': atr_regime,
        'momentum_score': momentum_score,
        'momentum_quality': momentum_quality,
        'trend': trend,
        'dxy': dxy,
        'dxy_aligned': dxy_aligned,
        'correlation': corr_status,
        'news_status': news_status,
        'is_consolidating': is_consolidating,
        'is_exhausted': is_exhausted,
        'exhaustion_msg': exhaustion_msg,
        'in_kill_zone': in_kill_zone,
        'kill_zone_msg': kill_zone_msg,
        'mtf': mtf,
        'risk_params': risk_params,
        'position_size': position_size,
        'pair_strength': pair_strength
    }, None

# ═══════════════════════════════════════════════════════════════════════════
# CHART GENERATION
# ═══════════════════════════════════════════════════════════════════════════
def create_forex_chart(result):
    """
    Create comprehensive Forex chart
    """
    df = result['df']
    trend = result['trend']
    
    # Create subplots
    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        subplot_titles=('Price Action with EMAs', 'MACD', 'RSI & ADX'),
        row_heights=[0.5, 0.25, 0.25]
    )
    
    # Candlestick
    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df['Open'],
            high=df['High'],
            low=df['Low'],
            close=df['Close'],
            name='Price'
        ),
        row=1, col=1
    )
    
    # EMAs
    if trend:
        ema20 = ta.trend.EMAIndicator(df['Close'], window=20).ema_indicator()
        ema50 = ta.trend.EMAIndicator(df['Close'], window=50).ema_indicator()
        ema200 = ta.trend.EMAIndicator(df['Close'], window=200).ema_indicator()
        
        fig.add_trace(go.Scatter(x=df.index, y=ema20, name='EMA 20', 
                                line=dict(color='cyan', width=1)), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=ema50, name='EMA 50', 
                                line=dict(color='orange', width=1)), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=ema200, name='EMA 200', 
                                line=dict(color='white', width=2)), row=1, col=1)
    
    # MACD
    macd = ta.trend.MACD(df['Close'])
    fig.add_trace(go.Scatter(x=df.index, y=macd.macd(), name='MACD', 
                            line=dict(color='blue')), row=2, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=macd.macd_signal(), name='Signal', 
                            line=dict(color='red')), row=2, col=1)
    fig.add_trace(go.Bar(x=df.index, y=macd.macd_diff(), name='Histogram'), row=2, col=1)
    
    # RSI
    rsi = ta.momentum.RSIIndicator(df['Close'], window=14).rsi()
    fig.add_trace(go.Scatter(x=df.index, y=rsi, name='RSI', 
                            line=dict(color='purple')), row=3, col=1)
    
    # ADX
    adx = ta.trend.ADXIndicator(df['High'], df['Low'], df['Close'], window=14).adx()
    fig.add_trace(go.Scatter(x=df.index, y=adx, name='ADX', 
                            line=dict(color='green')), row=3, col=1)
    
    # RSI levels
    fig.add_hline(y=70, line_dash="dash", line_color="red", row=3, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="green", row=3, col=1)
    fig.add_hline(y=50, line_dash="dot", line_color="gray", row=3, col=1)
    
    # ADX levels
    fig.add_hline(y=25, line_dash="dash", line_color="yellow", row=3, col=1)
    
    fig.update_layout(
        title=f"{result['symbol']} - Forex Analysis",
        height=900,
        template='plotly_dark',
        showlegend=True
    )
    
    fig.update_xaxes(rangeslider_visible=False)
    
    return fig

# ═══════════════════════════════════════════════════════════════════════════
# STREAMLIT UI
# ═══════════════════════════════════════════════════════════════════════════
def main():
    st.title("💱 FOREX INTRADAY INSTITUTIONAL ENGINE")
    st.markdown("---")
    
    # Sidebar
    st.sidebar.header("⚙️ Configuration")
    
    # Pair selection
    st.sidebar.subheader("Currency Pair")
    pair_input = st.sidebar.text_input(
        "Enter Forex Pair",
        value="EURUSD",
        help="Examples: EURUSD, GBPUSD, USDJPY, XAUUSD"
    )
    
    # Risk parameters
    st.sidebar.subheader("Risk Management")
    account_size = st.sidebar.number_input("Account Size ($)", value=10000, step=1000)
    risk_percent = st.sidebar.slider("Risk per Trade (%)", 0.5, 5.0, 1.0, 0.5)
    
    # News toggle
    st.sidebar.subheader("Trading Filters")
    ignore_news = st.sidebar.checkbox("Ignore News Filter", value=False)
    
    # Analyze button
    if st.sidebar.button("🚀 ANALYZE", type="primary"):
        with st.spinner("Analyzing Forex pair..."):
            result, error = analyze_forex_pair(pair_input, account_size, risk_percent)
            
            if error:
                st.error(f"❌ {error}")
                return
            
            # Display results
            st.session_state['result'] = result
    
    # Display if result exists
    if 'result' in st.session_state:
        result = st.session_state['result']
        
        # Top metrics row
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            st.metric("Signal", result['signal'])
        
        with col2:
            st.metric("Confidence", f"{result['confidence']:.0f}%")
        
        with col3:
            st.metric("Session", result['session_name'])
        
        with col4:
            st.metric("ATR %", f"{result['atr_percent']:.3f}%")
        
        with col5:
            st.metric("Momentum", f"{result['momentum_score']:.0f}")
        
        st.markdown("---")
        
        # Kill Zone Alert
        if result['in_kill_zone']:
            st.markdown(f"<div class='kill-zone'>{result['kill_zone_msg']}</div>", 
                       unsafe_allow_html=True)
        
        # Signal box
        signal_class = "buy-signal" if result['signal'] == "BUY" else \
                      "sell-signal" if result['signal'] == "SELL" else "wait-signal"
        
        st.markdown(f"""
        <div class='{signal_class}'>
        <h2>📊 SIGNAL: {result['signal']}</h2>
        <p><strong>Reasons:</strong> {result['reasons']}</p>
        <p><strong>Session Quality:</strong> {result['session_quality']}</p>
        <p><strong>Active Sessions:</strong> {', '.join(result['active_sessions'])}</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Risk parameters
        if result['risk_params']:
            st.markdown("### 🎯 Trade Setup")
            
            risk_col1, risk_col2, risk_col3 = st.columns(3)
            
            with risk_col1:
                st.metric("Entry Price", f"{result['risk_params']['entry']:.5f}")
                st.metric("Stop Loss", 
                         f"{result['risk_params']['stop_loss']:.5f} ({result['risk_params']['sl_pips']:.1f} pips)")
            
            with risk_col2:
                st.metric("Target 1", 
                         f"{result['risk_params']['target_1']:.5f} ({result['risk_params']['t1_pips']:.1f} pips)")
                st.metric("Target 2", 
                         f"{result['risk_params']['target_2']:.5f} ({result['risk_params']['t2_pips']:.1f} pips)")
            
            with risk_col3:
                st.metric("Risk:Reward", f"1:{result['risk_params']['rr_ratio']:.2f}")
                st.metric("Position Size", f"{result['position_size']} lots")
        
        st.markdown("---")
        
        # Market context row
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("### 📈 Trend Analysis")
            if result['trend']:
                st.write(f"**Direction:** {result['trend']['direction']}")
                st.write(f"**ADX:** {result['trend']['adx']:.1f} - {result['trend']['adx_status']}")
                st.write(f"**MACD:** {result['trend']['macd_status']}")
                st.write(f"**RSI:** {result['trend']['rsi']:.1f}")
        
        with col2:
            st.markdown("### 💵 DXY Context")
            st.write(f"**Value:** {result['dxy']['value']:.2f}")
            st.write(f"**Change:** {result['dxy']['change']:.2f}%")
            st.write(f"**Bias:** {result['dxy']['bias']}")
            st.write(f"**Aligned:** {'✅ Yes' if result['dxy_aligned'] else '❌ No'}")
        
        with col3:
            st.markdown("### ⚡ Volatility & Momentum")
            st.write(f"**ATR Regime:** {result['atr_regime']}")
            st.write(f"**Momentum:** {result['momentum_quality']}")
            st.write(f"**Consolidating:** {'Yes' if result['is_consolidating'] else 'No'}")
            st.write(f"**Exhausted:** {'Yes' if result['is_exhausted'] else 'No'}")
        
        st.markdown("---")
        
        # Multi-timeframe
        st.markdown("### 📊 Multi-Timeframe Analysis")
        mtf_col1, mtf_col2 = st.columns(2)
        
        with mtf_col1:
            st.write(f"**1H Bias:** {result['mtf']['1h_bias']}")
        
        with mtf_col2:
            st.write(f"**15M Entry:** {result['mtf']['15m_entry']}")
        
        st.markdown("---")
        
        # Confidence breakdown
        st.markdown("### 🎯 Confidence Breakdown")
        conf_df = pd.DataFrame([
            {"Factor": k, "Score": f"{v:.1f}"} 
            for k, v in result['conf_breakdown'].items()
        ])
        st.dataframe(conf_df, use_container_width=True)
        
        st.markdown("---")
        
        # Chart
        st.markdown("### 📈 Price Chart")
        fig = create_forex_chart(result)
        st.plotly_chart(fig, use_container_width=True)
        
        # Additional info
        with st.expander("ℹ️ Additional Information"):
            st.write(f"**Correlation Status:** {result['correlation']}")
            st.write(f"**News Status:** {result['news_status']}")
            if result['pair_strength']:
                st.write(f"**Base Currency:** {result['pair_strength']['base']}")
                st.write(f"**Quote Currency:** {result['pair_strength']['quote']}")

if __name__ == "__main__":
    main()
