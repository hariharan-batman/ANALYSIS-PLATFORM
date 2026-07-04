import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import yfinance as yf
from datetime import datetime, timedelta
import numpy as np
from ta.trend import EMAIndicator, MACD
from ta.momentum import RSIIndicator
from ta.volatility import BollingerBands, AverageTrueRange
import pytz

st.set_page_config(page_title="Intraday Analysis", page_icon="📊", layout="wide")

# Custom CSS
st.markdown("""
    <style>
    .stMetric { background-color: rgba(128, 128, 128, 0.1); padding: 15px; border-radius: 10px; }
    h1 { color: #4CAF50; }
    .buy-signal { background-color: rgba(76, 175, 80, 0.15); padding: 10px; border-radius: 5px; border-left: 4px solid #4CAF50; }
    .sell-signal { background-color: rgba(244, 67, 54, 0.15); padding: 10px; border-radius: 5px; border-left: 4px solid #f44336; }
    .neutral-signal { background-color: rgba(255, 193, 7, 0.15); padding: 10px; border-radius: 5px; border-left: 4px solid #FFC107; }
    .no-trade-zone { background-color: rgba(255, 87, 34, 0.15); padding: 15px; border-radius: 5px; border-left: 4px solid #FF5722; }
    </style>
""", unsafe_allow_html=True)

# IST Timezone
IST = pytz.timezone('Asia/Kolkata')

# Market Session Configuration
MARKET_SESSIONS = {
    "Opening": {"start": "09:15", "end": "10:00", "rules": "Scalps only, Target-1 only"},
    "Best": {"start": "10:00", "end": "11:30", "rules": "Full setups allowed"},
    "Midday": {"start": "11:30", "end": "13:30", "rules": "❌ No trade"},
    "Late": {"start": "13:30", "end": "14:45", "rules": "Trend continuation only"},
    "Closing": {"start": "14:45", "end": "15:30", "rules": "❌ No fresh entries"}
}

# Helper Functions
@st.cache_data(ttl=300)
def fetch_intraday_data(ticker, period="5d", interval="15m"):
    """Fetch intraday data with timezone conversion to IST"""
    try:
        if not ticker.endswith(('.NS', '.BO')):
            ticker = ticker.upper()
        
        stock = yf.Ticker(ticker)
        df = stock.history(period=period, interval=interval)
        
        if df.empty:
            return None, None
        
        # Convert to IST
        df.index = df.index.tz_convert(IST)
        
        info = stock.info
        return df, info
    except Exception as e:
        st.error(f"Error fetching data: {str(e)}")
        return None, None

def detect_candle_interval(df):
    """Automatically detect candle interval in minutes"""
    if len(df) < 2:
        return 15
    
    time_diff = (df.index[-1] - df.index[-2]).total_seconds() / 60
    return int(time_diff)

def get_current_session(current_time):
    """Determine current market session"""
    time_str = current_time.strftime("%H:%M")
    
    for session_name, session_info in MARKET_SESSIONS.items():
        start = session_info["start"]
        end = session_info["end"]
        
        if start <= time_str < end:
            return session_name, session_info["rules"]
    
    return "Closed", "Market is closed"

def calculate_target_time_windows(df, entry_time, candle_interval):
    """Calculate real IST time windows for targets"""
    target_windows = {}
    
    # Define candle counts for each target based on interval
    if candle_interval == 5:
        candles = {"Target-1": 1, "Target-2": 3, "Target-3": 6}
    elif candle_interval == 15:
        candles = {"Target-1": 1, "Target-2": 2, "Target-3": 4}
    else:
        candles = {"Target-1": 1, "Target-2": 2, "Target-3": 3}
    
    market_close = entry_time.replace(hour=15, minute=30, second=0, microsecond=0)
    
    for target, num_candles in candles.items():
        target_time = entry_time + timedelta(minutes=candle_interval * num_candles)
        
        if target_time > market_close:
            target_windows[target] = None  # Invalid - exceeds market hours
        else:
            target_windows[target] = target_time.strftime("%H:%M IST")
    
    return target_windows, candles

def check_signal_expiry(entry_time, current_time, candle_interval):
    """Check if signal has expired"""
    if candle_interval == 5:
        expiry_candles = 3
    elif candle_interval == 15:
        expiry_candles = 2
    else:
        expiry_candles = 2
    
    expiry_time = entry_time + timedelta(minutes=candle_interval * expiry_candles)
    
    if current_time > expiry_time:
        return True, expiry_time
    
    return False, expiry_time

def detect_gap_day(df):
    """Detect gap opening for Indian markets"""
    if len(df) < 2:
        return False, 0
    
    # Get previous day's close and today's open
    prev_close = df['Close'].iloc[-2]
    today_open = df['Open'].iloc[-1]
    
    gap_pct = ((today_open - prev_close) / prev_close) * 100
    
    if abs(gap_pct) > 1:
        return True, gap_pct
    
    return False, gap_pct

def detect_market_regime(df):
    """Detect if market is in TREND or RANGE day"""
    if len(df) < 50:
        return "UNKNOWN"
    
    high = df['High'].tail(50).max()
    low = df['Low'].tail(50).min()
    range_pct = ((high - low) / low) * 100
    
    # Check ADX-like behavior using EMA slope
    ema_21 = EMAIndicator(df['Close'], window=21).ema_indicator()
    ema_slope = (ema_21.iloc[-1] - ema_21.iloc[-10]) / ema_21.iloc[-10] * 100
    
    if range_pct > 3 and abs(ema_slope) > 1:
        return "TREND DAY"
    else:
        return "RANGE DAY"

def calculate_vwap(df):
    """Calculate intraday VWAP (Volume Weighted Average Price)"""
    typical_price = (df['High'] + df['Low'] + df['Close']) / 3
    vwap = (typical_price * df['Volume']).cumsum() / df['Volume'].cumsum()
    return vwap

def detect_no_trade_zone(df):
    """Detect consolidation/no-trade zones"""
    if len(df) < 21:
        return False
    
    ema_9 = EMAIndicator(df['Close'], window=9).ema_indicator()
    ema_21 = EMAIndicator(df['Close'], window=21).ema_indicator()
    rsi = RSIIndicator(df['Close'], window=14).rsi()
    vwap = calculate_vwap(df)
    
    current_price = df['Close'].iloc[-1]
    current_rsi = rsi.iloc[-1]
    avg_volume = df['Volume'].tail(20).mean()
    current_volume = df['Volume'].iloc[-1]
    
    # Check conditions
    price_between_emas = (min(ema_9.iloc[-1], ema_21.iloc[-1]) < current_price < max(ema_9.iloc[-1], ema_21.iloc[-1]))
    rsi_neutral = 45 < current_rsi < 55
    low_volume = current_volume < avg_volume
    vwap_flat = abs(vwap.iloc[-1] - vwap.iloc[-10]) / vwap.iloc[-10] < 0.001
    
    if price_between_emas and rsi_neutral and low_volume:
        return True
    
    return False

def detect_false_breakout(df):
    """Detect false breakouts"""
    if len(df) < 3:
        return False
    
    last = df.iloc[-1]
    prev = df.iloc[-2]
    
    # Volume spike followed by collapse
    volume_spike = last['Volume'] > df['Volume'].tail(20).mean() * 1.5
    volume_collapse = prev['Volume'] < df['Volume'].tail(20).mean()
    
    # Price re-enters range
    resistance = df['High'].tail(50).quantile(0.80)
    support = df['Low'].tail(50).quantile(0.20)
    
    price_re_entered = support < last['Close'] < resistance
    
    if volume_spike and volume_collapse and price_re_entered:
        return True
    
    return False

def check_vwap_deviation(df):
    """Check if price is too far from VWAP"""
    current_price = df['Close'].iloc[-1]
    vwap = calculate_vwap(df).iloc[-1]
    
    deviation_pct = abs((current_price - vwap) / vwap) * 100
    
    if deviation_pct > 1.5:
        return True, deviation_pct
    
    return False, deviation_pct

def calculate_support_resistance(df, window=50):
    """Calculate support and resistance levels using quantile-based approach"""
    recent_data = df.tail(window)
    
    support = recent_data['Low'].quantile(0.20)
    resistance = recent_data['High'].quantile(0.80)
    
    return support, resistance

def detect_trend(df, window=5):
    """Detect trend using EMAs with slope confirmation"""
    close = df['Close']
    ema_9 = EMAIndicator(close, window=9).ema_indicator()
    ema_21 = EMAIndicator(close, window=21).ema_indicator()
    ema_50 = EMAIndicator(close, window=50).ema_indicator()
    
    current_price = close.iloc[-1]
    
    recent_ema_9 = ema_9.tail(window)
    recent_ema_21 = ema_21.tail(window)
    recent_ema_50 = ema_50.tail(window)
    
    uptrend_count = (recent_ema_9 > recent_ema_21).sum()
    downtrend_count = (recent_ema_9 < recent_ema_21).sum()
    
    if uptrend_count >= 4:
        if current_price > ema_9.iloc[-1] > ema_21.iloc[-1] > ema_50.iloc[-1]:
            return "STRONG UPTREND", "🟢"
        else:
            return "UPTREND", "🟢"
    elif downtrend_count >= 4:
        if current_price < ema_9.iloc[-1] < ema_21.iloc[-1] < ema_50.iloc[-1]:
            return "STRONG DOWNTREND", "🔴"
        else:
            return "DOWNTREND", "🔴"
    else:
        return "SIDEWAYS", "🟡"

def detect_candlestick_patterns(df):
    """Detect common candlestick patterns with improved accuracy and future prediction"""
    patterns = []
    
    if len(df) < 3:
        return patterns, "NEUTRAL", []
    
    last = df.iloc[-1]
    prev = df.iloc[-2]
    prev2 = df.iloc[-3] if len(df) > 2 else None
    
    open_price = last['Open']
    close_price = last['Close']
    high_price = last['High']
    low_price = last['Low']
    
    body = abs(close_price - open_price)
    range_price = high_price - low_price
    
    if range_price == 0:
        return [("No Clear Pattern", "⚪", "Wait for confirmation")], "NEUTRAL", []
    
    upper_wick = high_price - max(open_price, close_price)
    lower_wick = min(open_price, close_price) - low_price
    
    future_trend = "NEUTRAL"
    prediction_reasons = []
    
    # Bullish patterns
    if close_price > open_price and body > (range_price * 0.6):
        patterns.append(("Bullish Marubozu", "🟢", "Strong buying pressure"))
        future_trend = "BULLISH"
        prediction_reasons.append("Strong bullish candle suggests continuation upward")
    
    if close_price > open_price and prev['Close'] < prev['Open'] and close_price > prev['Open']:
        patterns.append(("Bullish Engulfing", "🟢", "Reversal signal"))
        future_trend = "BULLISH"
        prediction_reasons.append("Bullish engulfing indicates trend reversal to upside")
    
    if (lower_wick > body * 2 and upper_wick < body * 0.5 and 
        body < range_price * 0.3):
        patterns.append(("Hammer", "🟢", "Potential bullish reversal"))
        if len(df) >= 5:
            recent_trend = df['Close'].tail(5).is_monotonic_decreasing
            if recent_trend or prev['Close'] < prev['Open']:
                future_trend = "BULLISH_REVERSAL"
                prediction_reasons.append("Hammer after downtrend signals bullish reversal - expect upward movement")
    
    # Doji
    if body < (range_price * 0.1):
        patterns.append(("Doji", "🟡", "Indecision - potential reversal"))
        if len(df) >= 5:
            recent_closes = df['Close'].tail(5)
            if recent_closes.iloc[-2] < recent_closes.iloc[-5]:
                future_trend = "BULLISH_REVERSAL"
                prediction_reasons.append("Doji after downtrend signals potential bullish reversal")
            elif recent_closes.iloc[-2] > recent_closes.iloc[-5]:
                future_trend = "BEARISH_REVERSAL"
                prediction_reasons.append("Doji after uptrend signals potential bearish reversal")
    
    # Bearish patterns
    if close_price < open_price and body > (range_price * 0.6):
        patterns.append(("Bearish Marubozu", "🔴", "Strong selling pressure"))
        future_trend = "BEARISH"
        prediction_reasons.append("Strong bearish candle suggests continuation downward")
    
    if close_price < open_price and prev['Close'] > prev['Open'] and close_price < prev['Open']:
        patterns.append(("Bearish Engulfing", "🔴", "Reversal signal"))
        future_trend = "BEARISH"
        prediction_reasons.append("Bearish engulfing indicates trend reversal to downside")
    
    if (upper_wick > body * 2 and lower_wick < body * 0.5 and 
        body < range_price * 0.3):
        patterns.append(("Shooting Star", "🔴", "Potential bearish reversal"))
        if len(df) >= 5:
            recent_trend = df['Close'].tail(5).is_monotonic_increasing
            if recent_trend or prev['Close'] > prev['Open']:
                future_trend = "BEARISH_REVERSAL"
                prediction_reasons.append("Shooting Star after uptrend signals bearish reversal - expect downward movement")
    
    # Three candle patterns
    if prev2 is not None:
        if (prev2['Close'] < prev2['Open'] and 
            prev['Close'] > prev['Open'] and 
            close_price > open_price and 
            close_price > prev['Close']):
            patterns.append(("Morning Star", "🟢", "Strong bullish reversal"))
            future_trend = "BULLISH_REVERSAL"
            prediction_reasons.append("Morning Star pattern - strong bullish reversal confirmed")
        
        if (prev2['Close'] > prev2['Open'] and 
            prev['Close'] < prev['Open'] and 
            close_price < open_price and 
            close_price < prev['Close']):
            patterns.append(("Evening Star", "🔴", "Strong bearish reversal"))
            future_trend = "BEARISH_REVERSAL"
            prediction_reasons.append("Evening Star pattern - strong bearish reversal confirmed")
    
    if not patterns:
        patterns = [("No Clear Pattern", "⚪", "Wait for confirmation")]
    
    return patterns, future_trend, prediction_reasons

def create_candlestick_chart(df, patterns, future_trend, prediction_reasons):
    """Create a clean candlestick chart showing last 20-30 candles with pattern annotations"""
    
    df_display = df.tail(30)
    
    fig = go.Figure()
    
    fig.add_trace(
        go.Candlestick(
            x=df_display.index,
            open=df_display['Open'],
            high=df_display['High'],
            low=df_display['Low'],
            close=df_display['Close'],
            name='Price',
            increasing_line_color='#26a69a',
            decreasing_line_color='#ef5350',
            increasing_fillcolor='#26a69a',
            decreasing_fillcolor='#ef5350'
        )
    )
    
    last_candle = df_display.iloc[-1]
    pattern_text = "<br>".join([f"{p[1]} {p[0]}" for p in patterns])
    
    fig.add_annotation(
        x=df_display.index[-1],
        y=last_candle['High'],
        text=pattern_text,
        showarrow=True,
        arrowhead=2,
        arrowsize=1,
        arrowwidth=2,
        arrowcolor="#FFC107",
        ax=0,
        ay=-40,
        bgcolor="#1e2130",
        bordercolor="#FFC107",
        borderwidth=2,
        font=dict(size=12, color="white")
    )
    
    if future_trend == "BULLISH" or future_trend == "BULLISH_REVERSAL":
        fig.add_annotation(
            x=df_display.index[-1],
            y=last_candle['Close'],
            ax=50,
            ay=-60,
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            text="",
            showarrow=True,
            arrowhead=3,
            arrowsize=2,
            arrowwidth=3,
            arrowcolor="#4CAF50"
        )
        prediction_symbol = "📈"
    elif future_trend == "BEARISH" or future_trend == "BEARISH_REVERSAL":
        fig.add_annotation(
            x=df_display.index[-1],
            y=last_candle['Close'],
            ax=50,
            ay=60,
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            text="",
            showarrow=True,
            arrowhead=3,
            arrowsize=2,
            arrowwidth=3,
            arrowcolor="#f44336"
        )
        prediction_symbol = "📉"
    else:
        prediction_symbol = "↔️"
    
    fig.update_layout(
        title=f'Candlestick Pattern Analysis - {prediction_symbol} Predicted: {future_trend}',
        xaxis_title="Time",
        yaxis_title="Price",
        template='plotly_dark',
        height=600,
        hovermode='x unified',
        xaxis_rangeslider_visible=False,
        showlegend=False
    )
    
    return fig

def detect_volume_spike(df, window=20):
    """Detect if current volume is significantly higher than average"""
    if len(df) < window:
        return False, 0
    
    avg_volume = df['Volume'].tail(window).mean()
    current_volume = df['Volume'].iloc[-1]
    
    volume_ratio = current_volume / avg_volume if avg_volume > 0 else 0
    is_spike = volume_ratio > 1.5
    
    return is_spike, volume_ratio

def calculate_confidence_score(df, trend, signals, support, resistance, session_name, market_regime):
    """Calculate trading signal confidence score out of 100 with session and regime awareness"""
    score = 0
    reasons = []
    
    current_price = df['Close'].iloc[-1]
    
    # 1. Trend alignment (20 points)
    if "UPTREND" in trend and signals['signal'] == "BUY":
        score += 20
        reasons.append("✓ Trend aligned (20)")
    elif "DOWNTREND" in trend and signals['signal'] == "SELL":
        score += 20
        reasons.append("✓ Trend aligned (20)")
    else:
        reasons.append("✗ Trend not aligned (0)")
    
    # 2. RSI confirmation (15 points)
    rsi = RSIIndicator(df['Close'], window=14).rsi().iloc[-1]
    if signals['signal'] == "BUY" and 30 < rsi < 70:
        score += 15
        reasons.append("✓ RSI favorable (15)")
    elif signals['signal'] == "SELL" and 30 < rsi < 70:
        score += 15
        reasons.append("✓ RSI favorable (15)")
    else:
        reasons.append("✗ RSI not favorable (0)")
    
    # 3. MACD confirmation (15 points)
    macd_indicator = MACD(df['Close'])
    macd_line = macd_indicator.macd().iloc[-1]
    signal_line = macd_indicator.macd_signal().iloc[-1]
    
    if signals['signal'] == "BUY" and macd_line > signal_line:
        score += 15
        reasons.append("✓ MACD bullish (15)")
    elif signals['signal'] == "SELL" and macd_line < signal_line:
        score += 15
        reasons.append("✓ MACD bearish (15)")
    else:
        reasons.append("✗ MACD not confirming (0)")
    
    # 4. VWAP confirmation (15 points)
    vwap = calculate_vwap(df).iloc[-1]
    if signals['signal'] == "BUY" and current_price > vwap:
        score += 15
        reasons.append("✓ Price above VWAP (15)")
    elif signals['signal'] == "SELL" and current_price < vwap:
        score += 15
        reasons.append("✓ Price below VWAP (15)")
    else:
        reasons.append("✗ VWAP not confirming (0)")
    
    # 5. Volume spike (10 points)
    is_spike, volume_ratio = detect_volume_spike(df)
    if is_spike:
        score += 10
        reasons.append(f"✓ High volume ({volume_ratio:.1f}x) (10)")
    else:
        reasons.append("✗ Normal volume (0)")
    
    # 6. Session quality (15 points)
    if session_name == "Best":
        score += 15
        reasons.append("✓ Best trading session (15)")
    elif session_name == "Opening" or session_name == "Late":
        score += 7
        reasons.append("✓ Acceptable session (7)")
    else:
        reasons.append("✗ Poor session timing (0)")
    
    # 7. Market regime alignment (10 points)
    if market_regime == "TREND DAY" and signals['signal'] in ["BUY", "SELL"]:
        score += 10
        reasons.append("✓ Trend day - good for trends (10)")
    elif market_regime == "RANGE DAY":
        score -= 10
        reasons.append("✗ Range day - avoid trends (-10)")
    
    # Ensure score doesn't go below 0
    score = max(0, score)
    
    # Determine confidence level
    if score >= 75:
        confidence = "HIGH CONFIDENCE"
        color = "🟢"
    elif score >= 50:
        confidence = "MEDIUM CONFIDENCE"
        color = "🟡"
    else:
        confidence = "LOW CONFIDENCE - AVOID"
        color = "🔴"
    
    return score, confidence, color, reasons

def calculate_entry_exit(df, support, resistance, trend, session_name):
    """Calculate entry, exit with candle confirmation and session awareness"""
    current_price = df['Close'].iloc[-1]
    
    atr_indicator = AverageTrueRange(df['High'], df['Low'], df['Close'], window=14)
    atr = atr_indicator.average_true_range().iloc[-1]
    
    vwap = calculate_vwap(df).iloc[-1]
    macd_indicator = MACD(df['Close'])
    macd_line = macd_indicator.macd().iloc[-1]
    signal_line = macd_indicator.macd_signal().iloc[-1]
    
    ema_9 = EMAIndicator(df['Close'], window=9).ema_indicator().iloc[-1]
    
    # Check candle close confirmation
    last_candle = df.iloc[-1]
    candle_closed_bullish = last_candle['Close'] > vwap and last_candle['Close'] > ema_9
    candle_closed_bearish = last_candle['Close'] < vwap and last_candle['Close'] < ema_9
    
    signals = {}
    
    # Session restrictions
    if session_name == "Midday" or session_name == "Closing":
        signals = {
            "signal": "WAIT",
            "reason": f"No trading during {session_name} session",
            "entry": round(current_price, 2),
            "stop_loss": 0,
            "target1": 0,
            "target2": 0,
            "target3": 0,
            "profit1_pct": 0,
            "profit2_pct": 0,
            "profit3_pct": 0,
            "risk_reward": 0,
            "strategy_tag": "NO TRADE"
        }
        return signals
    
    # Calculate SL with buffer (SL-hunt protection)
    sl_buffer = atr * 0.3
    
    if "UPTREND" in trend and candle_closed_bullish and macd_line > signal_line:
        # Entry after candle close confirmation
        entry = current_price + (current_price * 0.001)  # 0.1% buffer
        stop_loss = support - sl_buffer
        
        # Risk-reward check
        risk = abs(entry - stop_loss)
        
        min_profit_5_pct = current_price * 1.05
        min_profit_10_pct = current_price * 1.10
        
        target1_atr = current_price + (atr * 1.5)
        target2_atr = current_price + (atr * 2.5)
        target3_atr = resistance
        
        target1 = max(target1_atr, min_profit_5_pct)
        target2 = max(target2_atr, min_profit_10_pct)
        target3 = max(target3_atr, current_price * 1.15)
        
        reward = abs(target1 - entry)
        risk_reward = reward / risk if risk > 0 else 0
        
        # Reject if R:R < 1.5
        if risk_reward < 1.5:
            signals = {
                "signal": "WAIT",
                "reason": f"Risk:Reward too low ({risk_reward:.2f}:1)",
                "entry": round(entry, 2),
                "stop_loss": round(stop_loss, 2),
                "target1": 0,
                "target2": 0,
                "target3": 0,
                "profit1_pct": 0,
                "profit2_pct": 0,
                "profit3_pct": 0,
                "risk_reward": round(risk_reward, 2),
                "strategy_tag": "REJECTED"
            }
            return signals
        
        profit1_pct = ((target1 - entry) / entry) * 100
        profit2_pct = ((target2 - entry) / entry) * 100
        profit3_pct = ((target3 - entry) / entry) * 100
        
        # Strategy tagging
        if session_name == "Opening":
            strategy_tag = "SCALP"
        elif "STRONG" in trend:
            strategy_tag = "MOMENTUM"
        else:
            strategy_tag = "TREND CONTINUATION"
        
        signals = {
            "signal": "BUY",
            "reason": "Candle closed above VWAP + EMA-9",
            "entry": round(entry, 2),
            "stop_loss": round(stop_loss, 2),
            "target1": round(target1, 2),
            "target2": round(target2, 2),
            "target3": round(target3, 2),
            "profit1_pct": round(profit1_pct, 2),
            "profit2_pct": round(profit2_pct, 2),
            "profit3_pct": round(profit3_pct, 2),
            "risk_reward": round(risk_reward, 2),
            "strategy_tag": strategy_tag
        }
        
    elif "DOWNTREND" in trend and candle_closed_bearish and macd_line < signal_line:
        entry = current_price - (current_price * 0.001)
        stop_loss = resistance + sl_buffer
        
        risk = abs(stop_loss - entry)
        
        min_profit_5_pct = current_price * 0.95
        min_profit_10_pct = current_price * 0.90
        
        target1_atr = current_price - (atr * 1.5)
        target2_atr = current_price - (atr * 2.5)
        target3_atr = support
        
        target1 = min(target1_atr, min_profit_5_pct)
        target2 = min(target2_atr, min_profit_10_pct)
        target3 = min(target3_atr, current_price * 0.85)
        
        reward = abs(entry - target1)
        risk_reward = reward / risk if risk > 0 else 0
        
        if risk_reward < 1.5:
            signals = {
                "signal": "WAIT",
                "reason": f"Risk:Reward too low ({risk_reward:.2f}:1)",
                "entry": round(entry, 2),
                "stop_loss": round(stop_loss, 2),
                "target1": 0,
                "target2": 0,
                "target3": 0,
                "profit1_pct": 0,
                "profit2_pct": 0,
                "profit3_pct": 0,
                "risk_reward": round(risk_reward, 2),
                "strategy_tag": "REJECTED"
            }
            return signals
        
        profit1_pct = ((entry - target1) / entry) * 100
        profit2_pct = ((entry - target2) / entry) * 100
        profit3_pct = ((entry - target3) / entry) * 100
        
        if session_name == "Opening":
            strategy_tag = "SCALP"
        elif "STRONG" in trend:
            strategy_tag = "MOMENTUM"
        else:
            strategy_tag = "TREND CONTINUATION"
        
        signals = {
            "signal": "SELL",
            "reason": "Candle closed below VWAP + EMA-9",
            "entry": round(entry, 2),
            "stop_loss": round(stop_loss, 2),
            "target1": round(target1, 2),
            "target2": round(target2, 2),
            "target3": round(target3, 2),
            "profit1_pct": round(profit1_pct, 2),
            "profit2_pct": round(profit2_pct, 2),
            "profit3_pct": round(profit3_pct, 2),
            "risk_reward": round(risk_reward, 2),
            "strategy_tag": strategy_tag
        }
    else:
        signals = {
            "signal": "WAIT",
            "reason": "No candle close confirmation or VWAP/MACD not aligned",
            "entry": round(current_price, 2),
            "stop_loss": round(support - atr, 2),
            "target1": round(resistance, 2),
            "target2": round(resistance + atr, 2),
            "target3": round(resistance + (atr * 2), 2),
            "profit1_pct": 0,
            "profit2_pct": 0,
            "profit3_pct": 0,
            "risk_reward": 0,
            "strategy_tag": "WAITING"
        }
    
    return signals

def create_advanced_chart(df, support, resistance, signals, trend):
    """Create comprehensive intraday chart with all indicators"""
    
    fig = make_subplots(
        rows=4, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.02,
        row_heights=[0.5, 0.15, 0.15, 0.2],
        subplot_titles=('Price Action with Signals', 'RSI', 'MACD', 'Volume')
    )
    
    # Candlestick
    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df['Open'],
            high=df['High'],
            low=df['Low'],
            close=df['Close'],
            name='Price',
            increasing_line_color='#26a69a',
            decreasing_line_color='#ef5350'
        ),
        row=1, col=1
    )
    
    # EMAs
    for period, color in [(9, '#2196F3'), (21, '#FF9800'), (50, '#9C27B0')]:
        ema = EMAIndicator(df['Close'], window=period).ema_indicator()
        fig.add_trace(
            go.Scatter(x=df.index, y=ema, name=f'EMA{period}', 
                      line=dict(color=color, width=1.5)),
            row=1, col=1
        )
    
    # VWAP
    vwap = calculate_vwap(df)
    fig.add_trace(
        go.Scatter(x=df.index, y=vwap, name='VWAP', 
                  line=dict(color='#00BCD4', width=2, dash='dot')),
        row=1, col=1
    )
    
    # Support/Resistance
    fig.add_hline(y=support, line_dash="dash", line_color="green", 
                  annotation_text="Support", row=1, col=1)
    fig.add_hline(y=resistance, line_dash="dash", line_color="red", 
                  annotation_text="Resistance", row=1, col=1)
    
    # Entry/SL/Targets
    if signals['signal'] == "BUY":
        fig.add_hline(y=signals['entry'], line_dash="dot", line_color="#4CAF50", 
                      annotation_text="Entry", row=1, col=1)
        fig.add_hline(y=signals['stop_loss'], line_dash="dot", line_color="#f44336", 
                      annotation_text="Stop Loss", row=1, col=1)
        if signals['target1'] > 0:
            fig.add_hline(y=signals['target1'], line_dash="dot", line_color="#FFC107", 
                          annotation_text="Target 1", row=1, col=1)
            fig.add_hline(y=signals['target2'], line_dash="dot", line_color="#FF9800", 
                          annotation_text="Target 2", row=1, col=1)
    elif signals['signal'] == "SELL":
        fig.add_hline(y=signals['entry'], line_dash="dot", line_color="#f44336", 
                      annotation_text="Entry", row=1, col=1)
        fig.add_hline(y=signals['stop_loss'], line_dash="dot", line_color="#4CAF50", 
                      annotation_text="Stop Loss", row=1, col=1)
        if signals['target1'] > 0:
            fig.add_hline(y=signals['target1'], line_dash="dot", line_color="#FFC107", 
                          annotation_text="Target 1", row=1, col=1)
    
    # RSI
    rsi = RSIIndicator(df['Close'], window=14).rsi()
    fig.add_trace(
        go.Scatter(x=df.index, y=rsi, name='RSI', 
                  line=dict(color='#9C27B0', width=2)),
        row=2, col=1
    )
    fig.add_hline(y=70, line_dash="dash", line_color="red", row=2, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="green", row=2, col=1)
    
    # MACD
    macd_indicator = MACD(df['Close'])
    macd_line = macd_indicator.macd()
    signal_line = macd_indicator.macd_signal()
    macd_hist = macd_indicator.macd_diff()
    
    fig.add_trace(
        go.Scatter(x=df.index, y=macd_line, name='MACD', 
                  line=dict(color='#2196F3', width=2)),
        row=3, col=1
    )
    fig.add_trace(
        go.Scatter(x=df.index, y=signal_line, name='Signal', 
                  line=dict(color='#FF9800', width=2)),
        row=3, col=1
    )
    
    colors_macd = ['red' if val < 0 else 'green' for val in macd_hist]
    fig.add_trace(
        go.Bar(x=df.index, y=macd_hist, name='MACD Histogram', 
               marker_color=colors_macd, showlegend=False),
        row=3, col=1
    )
    
    # Volume
    colors = ['red' if df['Close'].iloc[i] < df['Open'].iloc[i] else 'green' 
              for i in range(len(df))]
    fig.add_trace(
        go.Bar(x=df.index, y=df['Volume'], name='Volume', 
               marker_color=colors, showlegend=False),
        row=4, col=1
    )
    
    fig.update_layout(
        title=f'Intraday Analysis - {trend[0]} {trend[1]}',
        xaxis_rangeslider_visible=False,
        template='plotly_dark',
        height=1000,
        hovermode='x unified'
    )
    
    fig.update_xaxes(title_text="Time (IST)", row=4, col=1)
    fig.update_yaxes(title_text="Price", row=1, col=1)
    fig.update_yaxes(title_text="RSI", row=2, col=1)
    fig.update_yaxes(title_text="MACD", row=3, col=1)
    fig.update_yaxes(title_text="Volume", row=4, col=1)
    
    return fig

# Search function for stock lookup
@st.cache_data(ttl=3600)
def search_stocks_online(query):
    """Search for stocks using yfinance"""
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
    except Exception as e:
        return []

# Main App
st.title("📊 Professional Intraday Trading Engine - NSE")
st.markdown("### Complete Trade Lifecycle System with Indian Market Awareness")
st.markdown("---")

# Initialize session state
if 'selected_ticker_intraday' not in st.session_state:
    st.session_state.selected_ticker_intraday = ""

# Input Section
col1, col2 = st.columns([3, 1])

with col1:
    search_query = st.text_input("🔍 Search Stock (Indian Markets - NSE/BSE)", 
                                 placeholder="e.g., Reliance, TCS, Infosys...",
                                 help="Search by company name or ticker symbol",
                                 key="ticker_search_intraday")
    
    if search_query and len(search_query) >= 2:
        with st.spinner("🔍 Searching..."):
            search_results = search_stocks_online(search_query)
            
            if search_results:
                st.markdown("**💡 Search Results:**")
                
                result_options = ["Select a stock..."] + [r['display'] for r in search_results]
                selected_result = st.selectbox(
                    "Choose from results:", 
                    result_options,
                    label_visibility="collapsed",
                    key="select_result_intraday"
                )
                
                if selected_result != "Select a stock...":
                    selected_ticker = selected_result.split(" - ")[0]
                    st.session_state.selected_ticker_intraday = selected_ticker
                    st.success(f"✅ Selected: {selected_result}")
            else:
                st.info("💡 No results found. Try entering ticker with exchange (e.g., RELIANCE.NS, TCS.NS)")
                manual_ticker = st.text_input("Or enter ticker manually:", key="manual_ticker_intraday")
                if manual_ticker:
                    st.session_state.selected_ticker_intraday = manual_ticker

with col2:
    st.markdown("<br>", unsafe_allow_html=True)
    interval = st.selectbox("⏱️ Interval", 
                           ["5m", "15m", "30m", "1h"],
                           index=1)

# Show selected ticker
if st.session_state.selected_ticker_intraday:
    st.info(f"📊 Ready to analyze: **{st.session_state.selected_ticker_intraday}**")

# Analyze button
col1, col2 = st.columns([1, 3])
with col1:
    analyze_btn = st.button("🚀 Analyze Now", type="primary", use_container_width=True)
with col2:
    if st.button("🔄 Clear Selection", use_container_width=True):
        st.session_state.selected_ticker_intraday = ""
        st.rerun()

ticker = st.session_state.selected_ticker_intraday if st.session_state.selected_ticker_intraday else search_query

if analyze_btn and ticker:
    with st.spinner("🔄 Fetching data and analyzing..."):
        df, info = fetch_intraday_data(ticker, period="5d", interval=interval)
        
        if df is not None and not df.empty:
            # Get current IST time
            current_ist_time = datetime.now(IST)
            
            # Detect candle interval
            candle_interval = detect_candle_interval(df)
            
            # Get current session
            session_name, session_rules = get_current_session(current_ist_time)
            
            # Calculate indicators
            support, resistance = calculate_support_resistance(df)
            trend = detect_trend(df)
            patterns, future_trend, prediction_reasons = detect_candlestick_patterns(df)
            
            # Check for no-trade conditions
            is_no_trade_zone = detect_no_trade_zone(df)
            is_false_breakout = detect_false_breakout(df)
            is_gap_day, gap_pct = detect_gap_day(df)
            vwap_deviated, vwap_dev_pct = check_vwap_deviation(df)
            market_regime = detect_market_regime(df)
            
            # Calculate signals with session awareness
            signals = calculate_entry_exit(df, support, resistance, trend[0], session_name)
            
            # Calculate target time windows
            entry_time = df.index[-1]
            target_windows, target_candles = calculate_target_time_windows(df, entry_time, candle_interval)
            
            # Check signal expiry
            is_expired, expiry_time = check_signal_expiry(entry_time, current_ist_time, candle_interval)
            
            # Calculate confidence
            confidence_score, confidence_level, confidence_color, score_reasons = calculate_confidence_score(
                df, trend[0], signals, support, resistance, session_name, market_regime
            )
            
            current_price = df['Close'].iloc[-1]
            price_change = df['Close'].iloc[-1] - df['Close'].iloc[-2]
            price_change_pct = (price_change / df['Close'].iloc[-2]) * 100
            
            vwap_current = calculate_vwap(df).iloc[-1]
            is_volume_spike, volume_ratio = detect_volume_spike(df)
            
            # Display Session Info
            st.markdown("### ⏰ Market Session & Time")
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Current Time (IST)", current_ist_time.strftime("%H:%M"))
            with col2:
                session_color = "🟢" if session_name in ["Best", "Opening", "Late"] else "🔴"
                st.metric("Trading Session", f"{session_color} {session_name}")
            with col3:
                st.metric("Candle Interval", f"{candle_interval} min")
            with col4:
                st.metric("Market Regime", market_regime)
            
            st.info(f"**Session Rules:** {session_rules}")
            
            # Gap Day Warning
            if is_gap_day:
                st.warning(f"⚠️ **GAP DAY DETECTED:** Opening gap of {gap_pct:.2f}% - Wait 15-30 minutes for VWAP stabilization")
            
            st.markdown("---")
            
            # Display metrics
            st.markdown("### 📈 Current Market Status")
            col1, col2, col3, col4, col5, col6 = st.columns(6)
            
            with col1:
                st.metric("Current Price", f"₹{current_price:.2f}", 
                         f"{price_change_pct:+.2f}%")
            with col2:
                st.metric("Trend", trend[0], trend[1])
            with col3:
                st.metric("Support", f"₹{support:.2f}")
            with col4:
                st.metric("Resistance", f"₹{resistance:.2f}")
            with col5:
                rsi_current = RSIIndicator(df['Close'], window=14).rsi().iloc[-1]
                st.metric("RSI", f"{rsi_current:.1f}")
            with col6:
                st.metric("VWAP", f"₹{vwap_current:.2f}")
            
            st.markdown("---")
            
            # NO-TRADE WARNINGS
            if is_no_trade_zone:
                st.markdown("""
                <div class="no-trade-zone">
                    <h2>🚫 NO TRADE ZONE - MARKET CONSOLIDATING</h2>
                    <p>Price between EMAs, RSI neutral, low volume - Wait for clear breakout</p>
                </div>
                """, unsafe_allow_html=True)
            
            if is_false_breakout:
                st.error("⚠️ **FALSE BREAKOUT DETECTED** - Volume collapse after spike. Avoid this trade!")
            
            if vwap_deviated:
                st.warning(f"⚠️ **Price too far from VWAP** ({vwap_dev_pct:.2f}% deviation) - Avoid late entries")
            
            if market_regime == "RANGE DAY" and signals['signal'] in ["BUY", "SELL"]:
                st.warning("⚠️ **RANGE DAY** - Trend strategies may fail. Consider range-bound strategies instead.")
            
            st.markdown("---")
            
            # Confidence Score
            st.markdown("### 🎯 Signal Confidence Score")
            
            col1, col2 = st.columns([1, 2])
            with col1:
                st.markdown(f"""
                <div style="background-color: rgba(128, 128, 128, 0.1); padding: 20px; border-radius: 10px; text-align: center;">
                    <h1 style="color: {'#4CAF50' if confidence_score >= 75 else '#FFC107' if confidence_score >= 50 else '#f44336'}; margin: 0;">{confidence_score}/100</h1>
                    <h3 style="margin: 10px 0;">{confidence_color} {confidence_level}</h3>
                    <p style="margin: 0;">Volume: {'🔥 High' if is_volume_spike else 'Normal'}</p>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                st.markdown("**Score Breakdown:**")
                for reason in score_reasons:
                    st.markdown(f"- {reason}")
            
            st.markdown("---")
            
            # Trading Signals
            st.markdown("### 🎯 Trading Signal & Entry Confirmation")
            
            signal_class = "buy-signal" if signals['signal'] == "BUY" else "sell-signal" if signals['signal'] == "SELL" else "neutral-signal"
            
            st.markdown(f"""
            <div class="{signal_class}">
                <h2>{signals['signal']} SIGNAL - {signals['strategy_tag']}</h2>
                <p><strong>Reason:</strong> {signals['reason']}</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Signal Expiry
            if not is_expired and signals['signal'] in ["BUY", "SELL"]:
                st.success(f"✅ **Signal valid till:** {expiry_time.strftime('%H:%M IST')}")
            elif is_expired:
                st.error(f"❌ **Signal EXPIRED** at {expiry_time.strftime('%H:%M IST')} - Target-1 not hit in time")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown("#### 📍 Entry & Exit")
                st.metric("Entry Price", f"₹{signals['entry']:.2f}")
                st.metric("Stop Loss (with buffer)", f"₹{signals['stop_loss']:.2f}")
                st.metric("Risk/Reward", f"{signals['risk_reward']:.2f}:1")
                
                # R:R warning
                if signals['risk_reward'] > 0 and signals['risk_reward'] < 1.5:
                    st.warning("⚠️ R:R below 1.5 - Trade rejected!")
            
            with col2:
                st.markdown("#### 🎯 Targets & Time Windows")
                if target_windows['Target-1']:
                    st.metric(f"Target 1 @ {target_windows['Target-1']}", 
                             f"₹{signals['target1']:.2f}", 
                             f"+{signals['profit1_pct']:.2f}%" if signals['signal'] != "WAIT" else None)
                else:
                    st.warning("Target-1: Exceeds market hours")
                
                if target_windows['Target-2']:
                    st.metric(f"Target 2 @ {target_windows['Target-2']}", 
                             f"₹{signals['target2']:.2f}", 
                             f"+{signals['profit2_pct']:.2f}%" if signals['signal'] != "WAIT" else None)
                else:
                    st.warning("Target-2: Exceeds market hours")
                
                if target_windows['Target-3']:
                    st.metric(f"Target 3 @ {target_windows['Target-3']}", 
                             f"₹{signals['target3']:.2f}", 
                             f"+{signals['profit3_pct']:.2f}%" if signals['signal'] != "WAIT" else None)
                else:
                    st.warning("Target-3: Exceeds market hours - Avoid this trade")
            
            with col3:
                st.markdown("#### 📊 Key Levels")
                st.metric("Support Level", f"₹{support:.2f}")
                st.metric("Resistance Level", f"₹{resistance:.2f}")
                distance_to_support = ((current_price - support) / current_price) * 100
                st.metric("Distance to Support", f"{distance_to_support:.2f}%")
            
            st.markdown("---")
            
            # Candlestick Patterns
            st.markdown("### 🕯️ Candlestick Pattern Analysis")
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                candle_fig = create_candlestick_chart(df, patterns, future_trend, prediction_reasons)
                st.plotly_chart(candle_fig, use_container_width=True)
            
            with col2:
                st.markdown("#### 🔮 Pattern Prediction")
                
                st.markdown("**Detected Patterns:**")
                for pattern, emoji, description in patterns:
                    st.markdown(f"{emoji} **{pattern}**")
                    st.caption(description)
                
                st.markdown("---")
                
                if future_trend == "BULLISH" or future_trend == "BULLISH_REVERSAL":
                    st.success(f"**📈 Predicted: {future_trend}**")
                elif future_trend == "BEARISH" or future_trend == "BEARISH_REVERSAL":
                    st.error(f"**📉 Predicted: {future_trend}**")
                else:
                    st.warning(f"**↔️ Predicted: {future_trend}**")
                
                if prediction_reasons:
                    st.markdown("**Why this prediction?**")
                    for reason in prediction_reasons:
                        st.info(f"💡 {reason}")
            
            st.markdown("---")
            
            # Interactive Chart
            st.markdown("### 📊 Interactive Price Chart with Indicators")
            fig = create_advanced_chart(df, support, resistance, signals, trend)
            st.plotly_chart(fig, use_container_width=True)
            
            st.markdown("---")
            
            # Trading Plan
            st.markdown("### 📋 Professional Trading Plan")
            
            if signals['signal'] == "BUY" and confidence_score >= 60 and not is_no_trade_zone:
                st.success(f"""
                **{signals['strategy_tag']} - BUY Setup ({confidence_score}/100):**
                
                **📍 Entry Strategy:**
                - **Entry Price:** ₹{signals['entry']:.2f} (After candle close confirmation)
                - **Entry Time:** Enter after current candle closes above VWAP + EMA-9
                
                **🛡️ Risk Management:**
                - **Stop Loss:** ₹{signals['stop_loss']:.2f} (Includes ATR buffer for SL-hunt protection)
                - **Risk:Reward:** {signals['risk_reward']:.2f}:1
                
                **🎯 Profit Targets:**
                - **Target 1:** ₹{signals['target1']:.2f} (+{signals['profit1_pct']:.2f}%) @ {target_windows['Target-1']} - Book 1/3 position, Move SL to entry
                - **Target 2:** ₹{signals['target2']:.2f} (+{signals['profit2_pct']:.2f}%) @ {target_windows['Target-2']} - Book 1/3 position, Move SL to EMA-9
                - **Target 3:** ₹{signals['target3']:.2f} (+{signals['profit3_pct']:.2f}%) @ {target_windows['Target-3']} - Book remaining position
                
                **⏱️ Signal Expiry:** {expiry_time.strftime('%H:%M IST')} ({target_candles['Target-1']} candles)
                
                **✅ Confirmations:**
                - Candle closed above VWAP (₹{vwap_current:.2f})
                - MACD bullish crossover confirmed
                - {'🔥 High volume support' if is_volume_spike else 'Normal volume'}
                - {session_name} session - {session_rules}
                
                **⚠️ Discipline Rules:**
                - Risk only 1-2% of capital
                - No averaging down
                - Max 3 trades per symbol per day
                """)
            elif signals['signal'] == "SELL" and confidence_score >= 60 and not is_no_trade_zone:
                st.error(f"""
                **{signals['strategy_tag']} - SELL Setup ({confidence_score}/100):**
                
                **📍 Entry Strategy:**
                - **Entry Price:** ₹{signals['entry']:.2f} (After candle close confirmation)
                - **Entry Time:** Enter after current candle closes below VWAP + EMA-9
                
                **🛡️ Risk Management:**
                - **Stop Loss:** ₹{signals['stop_loss']:.2f} (Includes ATR buffer for SL-hunt protection)
                - **Risk:Reward:** {signals['risk_reward']:.2f}:1
                
                **🎯 Profit Targets:**
                - **Target 1:** ₹{signals['target1']:.2f} (+{signals['profit1_pct']:.2f}%) @ {target_windows['Target-1']} - Book 1/3 position, Move SL to entry
                - **Target 2:** ₹{signals['target2']:.2f} (+{signals['profit2_pct']:.2f}%) @ {target_windows['Target-2']} - Book 1/3 position, Move SL to EMA-9
                - **Target 3:** ₹{signals['target3']:.2f} (+{signals['profit3_pct']:.2f}%) @ {target_windows['Target-3']} - Book remaining position
                
                **⏱️ Signal Expiry:** {expiry_time.strftime('%H:%M IST')} ({target_candles['Target-1']} candles)
                
                **✅ Confirmations:**
                - Candle closed below VWAP (₹{vwap_current:.2f})
                - MACD bearish crossover confirmed
                - {'🔥 High volume support' if is_volume_spike else 'Normal volume'}
                - {session_name} session - {session_rules}
                
                **⚠️ Discipline Rules:**
                - Risk only 1-2% of capital
                - No averaging down
                - Max 3 trades per symbol per day
                """)
            else:
                st.warning(f"""
                **WAIT for Better Setup:**
                
                **Reason:** {signals['reason']}
                
                **Current Issues:**
                - Confidence score: {confidence_score}/100 (Need >= 60)
                - Session: {session_name} - {session_rules}
                - {'❌ No-trade zone detected' if is_no_trade_zone else ''}
                - {'❌ False breakout risk' if is_false_breakout else ''}
                - {'❌ Price too far from VWAP' if vwap_deviated else ''}
                
                **What to wait for:**
                - Clear candle close confirmation
                - VWAP alignment
                - Better session timing
                - Higher confidence score
                - Clear breakout from consolidation
                
                **Remember:** No trade is better than a forced trade!
                """)
            
            st.info("⚠️ **Disclaimer:** This is decision assistance, not guaranteed signals. Always manage risk and do your own analysis.")
            
        else:
            st.error("❌ Could not fetch data. Please check ticker symbol and try again.")

elif not ticker:
    st.info("👆 Enter a stock ticker to begin professional analysis")
    
    st.markdown("---")
    st.markdown("### 💡 Professional Trading Engine Features")
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        **🕐 Time & Session Awareness:**
        - IST timezone conversion
        - Market session detection
        - Target time window calculation
        - Signal expiry tracking
        - Gap day detection
        
        **📊 Technical Analysis:**
        - Multi-EMA trend detection
        - VWAP analysis
        - RSI & MACD confirmation
        - Support/Resistance (quantile-based)
        - Candlestick pattern recognition
        """)
    
    with col2:
        st.markdown("""
        **🎯 Risk Management:**
        - ATR-based stop-loss with buffer
        - Risk:Reward enforcement (min 1.5:1)
        - Candle-close confirmation only
        - Partial exit strategy
        - Position sizing guidance
        
        **🚫 No-Trade Detection:**
        - Consolidation zones
        - False breakouts
        - VWAP deviation alerts
        - Market regime analysis
        - Session-based restrictions
        """)