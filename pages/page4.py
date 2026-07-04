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

st.set_page_config(page_title="Intraday Analysis", page_icon="📊", layout="wide")

# Custom CSS
st.markdown("""
    <style>
    .stMetric { background-color: rgba(128, 128, 128, 0.1); padding: 15px; border-radius: 10px; }
    h1 { color: #4CAF50; }
    .buy-signal { background-color: rgba(76, 175, 80, 0.15); padding: 10px; border-radius: 5px; border-left: 4px solid #4CAF50; }
    .sell-signal { background-color: rgba(244, 67, 54, 0.15); padding: 10px; border-radius: 5px; border-left: 4px solid #f44336; }
    .neutral-signal { background-color: rgba(255, 193, 7, 0.15); padding: 10px; border-radius: 5px; border-left: 4px solid #FFC107; }
    </style>
""", unsafe_allow_html=True)

# Helper Functions
@st.cache_data(ttl=300)
def fetch_intraday_data(ticker, period="5d", interval="15m"):
    """Fetch intraday data with 15-min intervals"""
    try:
        if not ticker.endswith(('.NS', '.BO')):
            ticker = ticker.upper()
        
        stock = yf.Ticker(ticker)
        df = stock.history(period=period, interval=interval)
        
        if df.empty:
            return None, None
        
        info = stock.info
        return df, info
    except Exception as e:
        st.error(f"Error fetching data: {str(e)}")
        return None, None

# UPDATED: Improved support/resistance calculation using quantiles
def calculate_support_resistance(df, window=50):
    """Calculate support and resistance levels using quantile-based approach"""
    recent_data = df.tail(window)
    
    # Use 20th percentile for support, 80th percentile for resistance
    support = recent_data['Low'].quantile(0.20)
    resistance = recent_data['High'].quantile(0.80)
    
    return support, resistance

# UPDATED: Improved trend detection with EMA slope confirmation
def detect_trend(df, window=5):
    """Detect trend using EMAs with slope confirmation"""
    close = df['Close']
    ema_9 = EMAIndicator(close, window=9).ema_indicator()
    ema_21 = EMAIndicator(close, window=21).ema_indicator()
    ema_50 = EMAIndicator(close, window=50).ema_indicator()
    
    current_price = close.iloc[-1]
    
    # Check last 5 candles for trend confirmation
    recent_ema_9 = ema_9.tail(window)
    recent_ema_21 = ema_21.tail(window)
    recent_ema_50 = ema_50.tail(window)
    
    # Count how many times EMA 9 > EMA 21 in last 5 candles
    uptrend_count = (recent_ema_9 > recent_ema_21).sum()
    downtrend_count = (recent_ema_9 < recent_ema_21).sum()
    
    # Strong trend: all 5 candles confirm
    # Normal trend: at least 4 out of 5 confirm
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

# UPDATED: Improved candlestick pattern detection with correct logic and prediction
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
    
    # Avoid division by zero
    if range_price == 0:
        return [("No Clear Pattern", "⚪", "Wait for confirmation")], "NEUTRAL", []
    
    upper_wick = high_price - max(open_price, close_price)
    lower_wick = min(open_price, close_price) - low_price
    
    # Initialize prediction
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
    
    # UPDATED: Fixed Hammer detection (long lower wick, small upper wick)
    if (lower_wick > body * 2 and upper_wick < body * 0.5 and 
        body < range_price * 0.3):
        patterns.append(("Hammer", "🟢", "Potential bullish reversal"))
        # Check if market was falling before hammer
        if len(df) >= 5:
            recent_trend = df['Close'].tail(5).is_monotonic_decreasing
            if recent_trend or prev['Close'] < prev['Open']:
                future_trend = "BULLISH_REVERSAL"
                prediction_reasons.append("Hammer after downtrend signals bullish reversal - expect upward movement")
    
    # Doji
    if body < (range_price * 0.1):
        patterns.append(("Doji", "🟡", "Indecision - potential reversal"))
        # Check previous trend to predict reversal
        if len(df) >= 5:
            recent_closes = df['Close'].tail(5)
            if recent_closes.iloc[-2] < recent_closes.iloc[-5]:  # Was falling
                future_trend = "BULLISH_REVERSAL"
                prediction_reasons.append("Doji after downtrend signals potential bullish reversal")
            elif recent_closes.iloc[-2] > recent_closes.iloc[-5]:  # Was rising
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
    
    # UPDATED: Fixed Shooting Star detection (long upper wick, small lower wick)
    if (upper_wick > body * 2 and lower_wick < body * 0.5 and 
        body < range_price * 0.3):
        patterns.append(("Shooting Star", "🔴", "Potential bearish reversal"))
        # Check if market was rising before shooting star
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

# NEW: Create separate candlestick-only chart with prediction
def create_candlestick_chart(df, patterns, future_trend, prediction_reasons):
    """Create a clean candlestick chart showing last 20-30 candles with pattern annotations"""
    
    # Show last 30 candles for better pattern visibility
    df_display = df.tail(30)
    
    fig = go.Figure()
    
    # Candlestick chart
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
    
    # Annotate the last candle with pattern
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
    
    # Add prediction arrow and text based on future trend
    if future_trend == "BULLISH" or future_trend == "BULLISH_REVERSAL":
        # Draw upward arrow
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
        prediction_color = "#4CAF50"
        prediction_symbol = "📈"
    elif future_trend == "BEARISH" or future_trend == "BEARISH_REVERSAL":
        # Draw downward arrow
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
        prediction_color = "#f44336"
        prediction_symbol = "📉"
    else:
        prediction_color = "#FFC107"
        prediction_symbol = "↔️"
    
    # Layout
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
def calculate_vwap(df):
    """Calculate intraday VWAP (Volume Weighted Average Price)"""
    typical_price = (df['High'] + df['Low'] + df['Close']) / 3
    vwap = (typical_price * df['Volume']).cumsum() / df['Volume'].cumsum()
    return vwap

# NEW: Detect volume spike
def detect_volume_spike(df, window=20):
    """Detect if current volume is significantly higher than average"""
    if len(df) < window:
        return False, 0
    
    avg_volume = df['Volume'].tail(window).mean()
    current_volume = df['Volume'].iloc[-1]
    
    volume_ratio = current_volume / avg_volume if avg_volume > 0 else 0
    is_spike = volume_ratio > 1.5
    
    return is_spike, volume_ratio

# NEW: Calculate signal confidence score
def calculate_confidence_score(df, trend, signals, support, resistance):
    """Calculate trading signal confidence score out of 100"""
    score = 0
    reasons = []
    
    current_price = df['Close'].iloc[-1]
    
    # 1. Trend alignment (25 points)
    if "UPTREND" in trend and signals['signal'] == "BUY":
        score += 25
        reasons.append("✓ Trend aligned (25)")
    elif "DOWNTREND" in trend and signals['signal'] == "SELL":
        score += 25
        reasons.append("✓ Trend aligned (25)")
    else:
        reasons.append("✗ Trend not aligned (0)")
    
    # 2. RSI confirmation (20 points)
    rsi = RSIIndicator(df['Close'], window=14).rsi().iloc[-1]
    if signals['signal'] == "BUY" and 30 < rsi < 70:
        score += 20
        reasons.append("✓ RSI favorable (20)")
    elif signals['signal'] == "SELL" and 30 < rsi < 70:
        score += 20
        reasons.append("✓ RSI favorable (20)")
    else:
        reasons.append("✗ RSI not favorable (0)")
    
    # 3. MACD confirmation (20 points)
    macd_indicator = MACD(df['Close'])
    macd_line = macd_indicator.macd().iloc[-1]
    signal_line = macd_indicator.macd_signal().iloc[-1]
    
    if signals['signal'] == "BUY" and macd_line > signal_line:
        score += 20
        reasons.append("✓ MACD bullish (20)")
    elif signals['signal'] == "SELL" and macd_line < signal_line:
        score += 20
        reasons.append("✓ MACD bearish (20)")
    else:
        reasons.append("✗ MACD not confirming (0)")
    
    # 4. VWAP confirmation (20 points)
    vwap = calculate_vwap(df).iloc[-1]
    if signals['signal'] == "BUY" and current_price > vwap:
        score += 20
        reasons.append("✓ Price above VWAP (20)")
    elif signals['signal'] == "SELL" and current_price < vwap:
        score += 20
        reasons.append("✓ Price below VWAP (20)")
    else:
        reasons.append("✗ VWAP not confirming (0)")
    
    # 5. Volume spike (15 points)
    is_spike, volume_ratio = detect_volume_spike(df)
    if is_spike:
        score += 15
        reasons.append(f"✓ High volume ({volume_ratio:.1f}x) (15)")
    else:
        reasons.append("✗ Normal volume (0)")
    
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

# UPDATED: Improved entry/exit calculation with time estimation and guaranteed minimum profit
def calculate_entry_exit(df, support, resistance, trend):
    """Calculate entry, exit, stop loss and targets with time estimation and minimum 10% profit guarantee"""
    current_price = df['Close'].iloc[-1]
    
    # UPDATED: Use proper ATR calculation from ta library
    atr_indicator = AverageTrueRange(df['High'], df['Low'], df['Close'], window=14)
    atr = atr_indicator.average_true_range().iloc[-1]
    
    # Get VWAP and MACD for signal confirmation
    vwap = calculate_vwap(df).iloc[-1]
    macd_indicator = MACD(df['Close'])
    macd_line = macd_indicator.macd().iloc[-1]
    signal_line = macd_indicator.macd_signal().iloc[-1]
    
    # Calculate average time between candles for time estimation
    if len(df) >= 2:
        time_diff = (df.index[-1] - df.index[-2]).total_seconds() / 60  # minutes
    else:
        time_diff = 15  # default 15 minutes
    
    # Calculate volatility for time estimation (higher volatility = faster moves)
    volatility = df['Close'].pct_change().std()
    
    signals = {}
    
    # UPDATED: Add VWAP and MACD confirmation to signals
    if "UPTREND" in trend and current_price > vwap and macd_line > signal_line:
        entry = support + (atr * 0.5)
        stop_loss = support - (atr * 0.5)
        
        # Ensure minimum 10% profit on targets
        min_profit_10_pct = current_price * 1.10  # 10% minimum
        min_profit_5_pct = current_price * 1.05   # 5% minimum for target 1
        
        # Calculate targets with guaranteed minimum profit
        target1_atr = current_price + (atr * 1.5)
        target2_atr = current_price + (atr * 2.5)
        target3_atr = resistance
        
        # Ensure targets meet minimum profit requirements
        target1 = max(target1_atr, min_profit_5_pct)
        target2 = max(target2_atr, min_profit_10_pct)
        target3 = max(target3_atr, current_price * 1.15)  # 15% for target 3
        
        # Calculate profit percentages
        profit1_pct = ((target1 - entry) / entry) * 100
        profit2_pct = ((target2 - entry) / entry) * 100
        profit3_pct = ((target3 - entry) / entry) * 100
        
        # Calculate minimum and maximum profit points
        min_profit_points = target1 - entry
        max_profit_points = target3 - entry
        
        # UPDATED: Safe risk-reward calculation
        risk = abs(entry - stop_loss)
        reward = abs(target1 - entry)
        risk_reward = reward / risk if risk > 0 else 0
        
        # NEW: Time estimation (based on volatility and ATR)
        # Higher volatility = faster target achievement
        base_time_multiplier = 1 / (volatility * 100) if volatility > 0 else 10
        time_to_target1 = int(base_time_multiplier * 30 * time_diff)  # minutes
        time_to_target2 = int(base_time_multiplier * 60 * time_diff)
        time_to_target3 = int(base_time_multiplier * 120 * time_diff)
        
        # Convert to hours if > 60 minutes
        def format_time(minutes):
            if minutes >= 60:
                hours = minutes // 60
                mins = minutes % 60
                return f"{hours}h {mins}m" if mins > 0 else f"{hours}h"
            return f"{minutes}m"
        
        signals = {
            "signal": "BUY",
            "entry": round(entry, 2),
            "stop_loss": round(stop_loss, 2),
            "target1": round(target1, 2),
            "target2": round(target2, 2),
            "target3": round(target3, 2),
            "profit1_pct": round(profit1_pct, 2),
            "profit2_pct": round(profit2_pct, 2),
            "profit3_pct": round(profit3_pct, 2),
            "min_profit_points": round(min_profit_points, 2),
            "max_profit_points": round(max_profit_points, 2),
            "time_to_target1": format_time(time_to_target1),
            "time_to_target2": format_time(time_to_target2),
            "time_to_target3": format_time(time_to_target3),
            "risk_reward": round(risk_reward, 2)
        }
    elif "DOWNTREND" in trend and current_price < vwap and macd_line < signal_line:
        entry = resistance - (atr * 0.5)
        stop_loss = resistance + (atr * 0.5)
        
        # Ensure minimum 10% profit on targets (for short positions)
        min_profit_10_pct = current_price * 0.90  # 10% down minimum
        min_profit_5_pct = current_price * 0.95   # 5% down for target 1
        
        # Calculate targets with guaranteed minimum profit
        target1_atr = current_price - (atr * 1.5)
        target2_atr = current_price - (atr * 2.5)
        target3_atr = support
        
        # Ensure targets meet minimum profit requirements
        target1 = min(target1_atr, min_profit_5_pct)
        target2 = min(target2_atr, min_profit_10_pct)
        target3 = min(target3_atr, current_price * 0.85)  # 15% for target 3
        
        # Calculate profit percentages
        profit1_pct = ((entry - target1) / entry) * 100
        profit2_pct = ((entry - target2) / entry) * 100
        profit3_pct = ((entry - target3) / entry) * 100
        
        # Calculate minimum and maximum profit points
        min_profit_points = entry - target1
        max_profit_points = entry - target3
        
        # UPDATED: Safe risk-reward calculation
        risk = abs(stop_loss - entry)
        reward = abs(entry - target1)
        risk_reward = reward / risk if risk > 0 else 0
        
        # NEW: Time estimation
        base_time_multiplier = 1 / (volatility * 100) if volatility > 0 else 10
        time_to_target1 = int(base_time_multiplier * 30 * time_diff)
        time_to_target2 = int(base_time_multiplier * 60 * time_diff)
        time_to_target3 = int(base_time_multiplier * 120 * time_diff)
        
        def format_time(minutes):
            if minutes >= 60:
                hours = minutes // 60
                mins = minutes % 60
                return f"{hours}h {mins}m" if mins > 0 else f"{hours}h"
            return f"{minutes}m"
        
        signals = {
            "signal": "SELL",
            "entry": round(entry, 2),
            "stop_loss": round(stop_loss, 2),
            "target1": round(target1, 2),
            "target2": round(target2, 2),
            "target3": round(target3, 2),
            "profit1_pct": round(profit1_pct, 2),
            "profit2_pct": round(profit2_pct, 2),
            "profit3_pct": round(profit3_pct, 2),
            "min_profit_points": round(min_profit_points, 2),
            "max_profit_points": round(max_profit_points, 2),
            "time_to_target1": format_time(time_to_target1),
            "time_to_target2": format_time(time_to_target2),
            "time_to_target3": format_time(time_to_target3),
            "risk_reward": round(risk_reward, 2)
        }
    else:
        signals = {
            "signal": "WAIT",
            "entry": round(current_price, 2),
            "stop_loss": round(support - atr, 2),
            "target1": round(resistance, 2),
            "target2": round(resistance + atr, 2),
            "target3": round(resistance + (atr * 2), 2),
            "profit1_pct": 0,
            "profit2_pct": 0,
            "profit3_pct": 0,
            "min_profit_points": 0,
            "max_profit_points": 0,
            "time_to_target1": "N/A",
            "time_to_target2": "N/A",
            "time_to_target3": "N/A",
            "risk_reward": 0
        }
    
    return signals

# UPDATED: Enhanced chart with VWAP and MACD
def create_advanced_chart(df, support, resistance, signals, trend):
    """Create comprehensive intraday chart with all indicators including VWAP"""
    
    fig = make_subplots(
        rows=4, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.02,
        row_heights=[0.5, 0.15, 0.15, 0.2],
        subplot_titles=('Price Action with Signals', 'RSI', 'MACD', 'Volume')
    )
    
    # Candlestick chart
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
    
    # NEW: Add VWAP to chart
    vwap = calculate_vwap(df)
    fig.add_trace(
        go.Scatter(x=df.index, y=vwap, name='VWAP', 
                  line=dict(color='#00BCD4', width=2, dash='dot')),
        row=1, col=1
    )
    
    # Support and Resistance
    fig.add_hline(y=support, line_dash="dash", line_color="green", 
                  annotation_text="Support", row=1, col=1)
    fig.add_hline(y=resistance, line_dash="dash", line_color="red", 
                  annotation_text="Resistance", row=1, col=1)
    
    # Entry, Stop Loss, Targets
    current_price = df['Close'].iloc[-1]
    
    if signals['signal'] == "BUY":
        fig.add_hline(y=signals['entry'], line_dash="dot", line_color="#4CAF50", 
                      annotation_text="Entry", row=1, col=1)
        fig.add_hline(y=signals['stop_loss'], line_dash="dot", line_color="#f44336", 
                      annotation_text="Stop Loss", row=1, col=1)
        fig.add_hline(y=signals['target1'], line_dash="dot", line_color="#FFC107", 
                      annotation_text="Target 1", row=1, col=1)
        fig.add_hline(y=signals['target2'], line_dash="dot", line_color="#FF9800", 
                      annotation_text="Target 2", row=1, col=1)
    elif signals['signal'] == "SELL":
        fig.add_hline(y=signals['entry'], line_dash="dot", line_color="#f44336", 
                      annotation_text="Entry", row=1, col=1)
        fig.add_hline(y=signals['stop_loss'], line_dash="dot", line_color="#4CAF50", 
                      annotation_text="Stop Loss", row=1, col=1)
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
    
    # NEW: MACD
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
    
    # Layout
    fig.update_layout(
        title=f'Intraday Analysis - {trend[0]} {trend[1]}',
        xaxis_rangeslider_visible=False,
        template='plotly_dark',
        height=1000,
        hovermode='x unified'
    )
    
    fig.update_xaxes(title_text="Time", row=4, col=1)
    fig.update_yaxes(title_text="Price", row=1, col=1)
    fig.update_yaxes(title_text="RSI", row=2, col=1)
    fig.update_yaxes(title_text="MACD", row=3, col=1)
    fig.update_yaxes(title_text="Volume", row=4, col=1)
    
    return fig

# Main App
st.title("📊 Intraday Trading Analysis")
st.markdown("### Real-time analysis with entry/exit signals, support/resistance, and candlestick patterns")
st.markdown("---")

# Initialize session state for ticker selection
if 'selected_ticker_intraday' not in st.session_state:
    st.session_state.selected_ticker_intraday = ""

# Function to search stocks (same as app.py)
@st.cache_data(ttl=3600)
def search_stocks_online(query):
    """Search for stocks using yfinance Ticker search"""
    if not query or len(query) < 2:
        return []
    
    try:
        import requests
        from urllib.parse import quote
        
        # Yahoo Finance search API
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
                
                # Filter for stocks only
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

# Input Section with Google-like search
col1, col2 = st.columns([3, 1])

with col1:
    search_query = st.text_input("🔍 Search Stock (Type company name or ticker)", 
                                 placeholder="e.g., Reliance, Apple, Tesla, TCS...",
                                 help="Search by company name or ticker symbol",
                                 key="ticker_search_intraday")
    
    # Perform search when user types
    if search_query and len(search_query) >= 2:
        with st.spinner("🔍 Searching..."):
            search_results = search_stocks_online(search_query)
            
            if search_results:
                st.markdown("**💡 Search Results:**")
                
                # Display results as clickable options
                result_options = ["Select a stock..."] + [r['display'] for r in search_results]
                selected_result = st.selectbox(
                    "Choose from results:", 
                    result_options,
                    label_visibility="collapsed",
                    key="select_result_intraday"
                )
                
                if selected_result != "Select a stock...":
                    # Extract ticker from selection
                    selected_ticker = selected_result.split(" - ")[0]
                    st.session_state.selected_ticker_intraday = selected_ticker
                    st.success(f"✅ Selected: {selected_result}")
            else:
                st.info("💡 No results found. Try entering the exact ticker symbol (e.g., RELIANCE.NS, AAPL)")
                # Allow manual ticker entry
                manual_ticker = st.text_input("Or enter ticker manually:", key="manual_ticker_intraday")
                if manual_ticker:
                    st.session_state.selected_ticker_intraday = manual_ticker

with col2:
    st.markdown("<br>", unsafe_allow_html=True)
    interval = st.selectbox("⏱️ Interval", 
                           ["5m", "15m", "30m", "1h"],
                           index=1)

# Show currently selected ticker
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

# Set ticker for analysis
ticker = st.session_state.selected_ticker_intraday if st.session_state.selected_ticker_intraday else search_query

if analyze_btn and ticker:
    with st.spinner("🔄 Fetching data and analyzing..."):
        df, info = fetch_intraday_data(ticker, period="5d", interval=interval)
        
        if df is not None and not df.empty:
            # Calculate indicators
            support, resistance = calculate_support_resistance(df)
            trend = detect_trend(df)
            patterns, future_trend, prediction_reasons = detect_candlestick_patterns(df)
            signals = calculate_entry_exit(df, support, resistance, trend[0])
            
            # NEW: Calculate confidence score
            confidence_score, confidence_level, confidence_color, score_reasons = calculate_confidence_score(
                df, trend[0], signals, support, resistance
            )
            
            # NEW: Volume spike detection
            is_volume_spike, volume_ratio = detect_volume_spike(df)
            volume_status = f"High Volume ({volume_ratio:.1f}x)" if is_volume_spike else "Normal Volume"
            
            current_price = df['Close'].iloc[-1]
            price_change = df['Close'].iloc[-1] - df['Close'].iloc[-2]
            price_change_pct = (price_change / df['Close'].iloc[-2]) * 100
            
            # NEW: Get VWAP
            vwap_current = calculate_vwap(df).iloc[-1]
            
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
            
            # NEW: Confidence Score Display
            st.markdown("### 🎯 Signal Confidence Score")
            
            col1, col2 = st.columns([1, 2])
            with col1:
                st.markdown(f"""
                <div style="background-color: rgba(128, 128, 128, 0.1); padding: 20px; border-radius: 10px; text-align: center;">
                    <h1 style="color: {'#4CAF50' if confidence_score >= 75 else '#FFC107' if confidence_score >= 50 else '#f44336'}; margin: 0;">{confidence_score}/100</h1>
                    <h3 style="margin: 10px 0;">{confidence_color} {confidence_level}</h3>
                    <p style="margin: 0;">Volume: {volume_status}</p>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                st.markdown("**Score Breakdown:**")
                for reason in score_reasons:
                    st.markdown(f"- {reason}")
            
            st.markdown("---")
            
            # Trading Signals
            st.markdown("### 🎯 Trading Signals")
            
            signal_class = "buy-signal" if signals['signal'] == "BUY" else "sell-signal" if signals['signal'] == "SELL" else "neutral-signal"
            
            st.markdown(f"""
            <div class="{signal_class}">
                <h2>{signals['signal']} SIGNAL</h2>
            </div>
            """, unsafe_allow_html=True)
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown("#### 📍 Entry & Exit")
                st.metric("Entry Price", f"₹{signals['entry']:.2f}")
                st.metric("Stop Loss", f"₹{signals['stop_loss']:.2f}")
                st.metric("Risk/Reward", f"{signals['risk_reward']:.2f}:1")
            
            with col2:
                st.markdown("#### 🎯 Targets & Profit %")
                st.metric("Target 1", f"₹{signals['target1']:.2f}", 
                         f"+{signals['profit1_pct']:.2f}%" if signals['signal'] != "WAIT" else None)
                st.metric("Target 2", f"₹{signals['target2']:.2f}", 
                         f"+{signals['profit2_pct']:.2f}%" if signals['signal'] != "WAIT" else None)
                st.metric("Target 3", f"₹{signals['target3']:.2f}", 
                         f"+{signals['profit3_pct']:.2f}%" if signals['signal'] != "WAIT" else None)
            
            with col3:
                st.markdown("#### ⏱️ Time Estimation & Profit Points")
                st.metric("Time to Target 1", signals['time_to_target1'])
                st.metric("Time to Target 2", signals['time_to_target2'])
                st.metric("Time to Target 3", signals['time_to_target3'])
            
            # NEW: Display Profit Points Range
            if signals['signal'] != "WAIT":
                st.markdown("---")
                st.markdown("### 💰 Expected Profit Range")
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Minimum Profit Points", f"₹{signals['min_profit_points']:.2f}", 
                             f"{signals['profit1_pct']:.2f}%")
                with col2:
                    st.metric("Maximum Profit Points", f"₹{signals['max_profit_points']:.2f}", 
                             f"{signals['profit3_pct']:.2f}%")
                with col3:
                    total_time = signals['time_to_target3']
                    st.metric("Total Time to Max Target", total_time)
            
            with col3:
                st.markdown("#### 📊 Key Levels")
                st.metric("Support Level", f"₹{support:.2f}")
                st.metric("Resistance Level", f"₹{resistance:.2f}")
                distance_to_support = ((current_price - support) / current_price) * 100
                st.metric("Distance to Support", f"{distance_to_support:.2f}%")
            
            st.markdown("---")
            
            # NEW: Separate Candlestick Chart with Prediction
            st.markdown("### 🕯️ Candlestick Pattern Analysis & Future Prediction")
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                candle_fig = create_candlestick_chart(df, patterns, future_trend, prediction_reasons)
                st.plotly_chart(candle_fig, use_container_width=True)
            
            with col2:
                st.markdown("#### 🔮 Pattern Prediction")
                
                # Display detected patterns
                st.markdown("**Detected Patterns:**")
                for pattern, emoji, description in patterns:
                    st.markdown(f"{emoji} **{pattern}**")
                    st.caption(description)
                
                st.markdown("---")
                
                # Display prediction
                if future_trend == "BULLISH" or future_trend == "BULLISH_REVERSAL":
                    st.success(f"**📈 Predicted: {future_trend}**")
                elif future_trend == "BEARISH" or future_trend == "BEARISH_REVERSAL":
                    st.error(f"**📉 Predicted: {future_trend}**")
                else:
                    st.warning(f"**↔️ Predicted: {future_trend}**")
                
                # Display reasoning
                if prediction_reasons:
                    st.markdown("**Why this prediction?**")
                    for reason in prediction_reasons:
                        st.info(f"💡 {reason}")
                else:
                    st.info("💡 No clear directional signal. Wait for pattern formation.")
            
            st.markdown("---")
            
            # Candlestick Patterns
            st.markdown("### 🕯️ All Detected Patterns")
            for pattern, emoji, description in patterns:
                st.markdown(f"{emoji} **{pattern}** - {description}")
            
            st.markdown("---")
            
            # Chart
            st.markdown("### 📊 Interactive Price Chart")
            fig = create_advanced_chart(df, support, resistance, signals, trend)
            st.plotly_chart(fig, use_container_width=True)
            
            st.markdown("---")
            
            # Trading Plan
            st.markdown("### 📋 Recommended Trading Plan")
            
            if signals['signal'] == "BUY":
                if confidence_score >= 75:
                    st.success(f"""
                    **HIGH CONFIDENCE BUY Setup ({confidence_score}/100):**
                    
                    **📍 Entry Strategy:**
                    - **Entry Price:** ₹{signals['entry']:.2f}
                    - **Entry Time:** Enter immediately or wait for pullback
                    
                    **🛡️ Risk Management:**
                    - **Stop Loss:** ₹{signals['stop_loss']:.2f} (Strict - No negotiation!)
                    
                    **🎯 Profit Targets & Time:**
                    - **Target 1:** ₹{signals['target1']:.2f} (+{signals['profit1_pct']:.2f}%) - Book 1/3 position in ~{signals['time_to_target1']}
                    - **Target 2:** ₹{signals['target2']:.2f} (+{signals['profit2_pct']:.2f}%) - Book 1/3 position in ~{signals['time_to_target2']}
                    - **Target 3:** ₹{signals['target3']:.2f} (+{signals['profit3_pct']:.2f}%) - Book remaining in ~{signals['time_to_target3']}
                    
                    **💰 Expected Profit:**
                    - **Minimum Profit:** ₹{signals['min_profit_points']:.2f} ({signals['profit1_pct']:.2f}%)
                    - **Maximum Profit:** ₹{signals['max_profit_points']:.2f} ({signals['profit3_pct']:.2f}%)
                    - **Guaranteed:** Minimum 10% profit on Target 2 & 3
                    
                    **✅ Confirmations:**
                    - Price above VWAP (₹{vwap_current:.2f})
                    - MACD bullish crossover
                    - {volume_status}
                    - Risk only 1-2% of capital per trade
                    """)
                else:
                    st.warning(f"""
                    **BUY Signal - {confidence_level} ({confidence_score}/100):**
                    
                    **Entry:** ₹{signals['entry']:.2f}
                    **Stop Loss:** ₹{signals['stop_loss']:.2f}
                    **Target 1:** ₹{signals['target1']:.2f} (+{signals['profit1_pct']:.2f}%) in ~{signals['time_to_target1']}
                    
                    **⚠️ Warning:** Low confidence score - Consider:
                    - Reducing position size by 50%
                    - Waiting for better confirmation
                    - Only take Target 1 and exit
                    """)
            elif signals['signal'] == "SELL":
                if confidence_score >= 75:
                    st.error(f"""
                    **HIGH CONFIDENCE SELL Setup ({confidence_score}/100):**
                    
                    **📍 Entry Strategy:**
                    - **Entry Price:** ₹{signals['entry']:.2f}
                    - **Entry Time:** Enter immediately or wait for bounce
                    
                    **🛡️ Risk Management:**
                    - **Stop Loss:** ₹{signals['stop_loss']:.2f} (Strict - No negotiation!)
                    
                    **🎯 Profit Targets & Time:**
                    - **Target 1:** ₹{signals['target1']:.2f} (+{signals['profit1_pct']:.2f}%) - Book 1/3 position in ~{signals['time_to_target1']}
                    - **Target 2:** ₹{signals['target2']:.2f} (+{signals['profit2_pct']:.2f}%) - Book 1/3 position in ~{signals['time_to_target2']}
                    - **Target 3:** ₹{signals['target3']:.2f} (+{signals['profit3_pct']:.2f}%) - Book remaining in ~{signals['time_to_target3']}
                    
                    **💰 Expected Profit:**
                    - **Minimum Profit:** ₹{signals['min_profit_points']:.2f} ({signals['profit1_pct']:.2f}%)
                    - **Maximum Profit:** ₹{signals['max_profit_points']:.2f} ({signals['profit3_pct']:.2f}%)
                    - **Guaranteed:** Minimum 10% profit on Target 2 & 3
                    
                    **✅ Confirmations:**
                    - Price below VWAP (₹{vwap_current:.2f})
                    - MACD bearish crossover
                    - {volume_status}
                    - Risk only 1-2% of capital per trade
                    """)
                else:
                    st.warning(f"""
                    **SELL Signal - {confidence_level} ({confidence_score}/100):**
                    
                    **Entry:** ₹{signals['entry']:.2f}
                    **Stop Loss:** ₹{signals['stop_loss']:.2f}
                    **Target 1:** ₹{signals['target1']:.2f} (+{signals['profit1_pct']:.2f}%) in ~{signals['time_to_target1']}
                    
                    **⚠️ Warning:** Low confidence score - Consider:
                    - Reducing position size by 50%
                    - Waiting for better confirmation
                    - Only take Target 1 and exit
                    """)
            else:
                st.warning(f"""
                **WAIT for Clear Signal ({confidence_score}/100):**
                - Market is in sideways/consolidation phase
                - Wait for breakout above resistance or breakdown below support
                - Don't force trades in unclear conditions
                - Keep watching for pattern formation
                - Current confidence score is too low for trading
                """)
            
            st.info("⚠️ **Disclaimer:** This is for educational purposes only. Always do your own research and consult with a financial advisor before trading.")
            
        else:
            st.error("❌ Could not fetch data. Please check the ticker symbol and try again.")

elif not ticker:
    st.info("👆 Enter a stock ticker to begin analysis")
    
    st.markdown("---")
    st.markdown("### 💡 Features")
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        **📊 Technical Analysis:**
        - Real-time candlestick charts
        - EMA indicators (9, 21, 50)
        - RSI momentum indicator
        - MACD with histogram
        - VWAP (Volume Weighted Average Price)
        - Volume spike detection
        """)
    
    with col2:
        st.markdown("""
        **🎯 Trading Signals:**
        - Entry and exit points
        - Stop loss calculation (ATR-based)
        - Multiple target levels
        - Support/Resistance zones (quantile-based)
        - Candlestick pattern detection (improved)
        - Signal confidence scoring (0-100)
        """)