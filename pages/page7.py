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
import json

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
    .session-badge { padding: 5px 10px; border-radius: 5px; font-weight: bold; display: inline-block; margin: 5px; }
    .opening-session { background-color: #ff9800; color: white; }
    .best-session { background-color: #4CAF50; color: white; }
    .midday-session { background-color: #FFC107; color: black; }
    .closing-session { background-color: #f44336; color: white; }
    .state-waiting { background-color: #607D8B; color: white; padding: 8px 15px; border-radius: 5px; }
    .state-entered { background-color: #2196F3; color: white; padding: 8px 15px; border-radius: 5px; }
    .state-t1 { background-color: #FFC107; color: black; padding: 8px 15px; border-radius: 5px; }
    .state-t2 { background-color: #FF9800; color: white; padding: 8px 15px; border-radius: 5px; }
    .state-exited { background-color: #4CAF50; color: white; padding: 8px 15px; border-radius: 5px; }
    .state-stopped { background-color: #f44336; color: white; padding: 8px 15px; border-radius: 5px; }
    .rejection-box { background-color: rgba(244, 67, 54, 0.15); padding: 15px; border-radius: 10px; border: 2px solid #f44336; }
    </style>
""", unsafe_allow_html=True)

# Initialize session state for trade management
if 'trade_state' not in st.session_state:
    st.session_state.trade_state = "WAITING"
if 'active_trade' not in st.session_state:
    st.session_state.active_trade = None
if 'trade_journal' not in st.session_state:
    st.session_state.trade_journal = []
if 'daily_trades' not in st.session_state:
    st.session_state.daily_trades = 0
if 'daily_losses' not in st.session_state:
    st.session_state.daily_losses = 0
if 'locked_profit' not in st.session_state:
    st.session_state.locked_profit = 0
if 'remaining_qty' not in st.session_state:
    st.session_state.remaining_qty = 0

IST = pytz.timezone('Asia/Kolkata')

# Trade State Machine
class TradeStateMachine:
    def __init__(self):
        self.state = "WAITING"
        self.transitions = {
            "WAITING": ["ENTERED"],
            "ENTERED": ["TARGET_1_HIT", "STOPPED", "EXPIRED"],
            "TARGET_1_HIT": ["TARGET_2_HIT", "STOPPED", "EXPIRED"],
            "TARGET_2_HIT": ["EXITED", "STOPPED"],
            "EXITED": ["WAITING"],
            "STOPPED": ["WAITING"],
            "EXPIRED": ["WAITING"]
        }
    
    def can_transition(self, new_state):
        return new_state in self.transitions.get(self.state, [])
    
    def transition(self, new_state):
        if self.can_transition(new_state):
            self.state = new_state
            return True
        return False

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
    """Classify market session with strategy rules"""
    if not isinstance(current_time, datetime):
        current_time = pd.Timestamp(current_time)
    
    hour = current_time.hour
    minute = current_time.minute
    time_val = hour + minute / 60
    
    # Session rules
    if 9.25 <= time_val < 10:
        return "Opening Volatility", 0.7, "⚠️", "opening-session", "SCALP_ONLY"
    elif 10 <= time_val < 11.5:
        return "Best Trading Window", 1.2, "✅", "best-session", "FULL_SETUPS"
    elif 11.5 <= time_val < 13.5:
        return "Midday Consolidation", 0.0, "❌", "midday-session", "NO_TRADE"
    elif 13.5 <= time_val < 14.75:
        return "Trend Continuation", 1.0, "✓", "best-session", "TREND_ONLY"
    elif 14.75 <= time_val <= 15.5:
        return "Closing Volatility", 0.0, "❌", "closing-session", "NO_ENTRY"
    else:
        return "Out of Market Hours", 0.0, "❌", "neutral-signal", "CLOSED"

def detect_market_regime(df, window=50):
    """Detect if it's a TRENDING DAY or RANGE DAY"""
    if len(df) < window:
        return "UNKNOWN", 1.0
    
    high = df['High'].tail(window).max()
    low = df['Low'].tail(window).min()
    range_pct = ((high - low) / low) * 100
    
    # Calculate trend strength
    closes = df['Close'].tail(window)
    price_changes = closes.pct_change().abs()
    avg_move = price_changes.mean() * 100
    
    # ADX-like logic
    if range_pct > 3 and avg_move > 0.5:
        return "TRENDING_DAY", 1.2
    elif range_pct < 1.5:
        return "RANGE_DAY", 0.5
    else:
        return "NORMAL_DAY", 1.0

def get_higher_timeframe_bias(ticker, interval):
    """Get higher timeframe trend for MTF filter"""
    try:
        # Map to higher timeframe
        htf_map = {"5m": "15m", "15m": "30m", "30m": "1h"}
        htf_interval = htf_map.get(interval, "1h")
        
        stock = yf.Ticker(ticker)
        htf_df = stock.history(period="5d", interval=htf_interval)
        
        if htf_df.empty:
            return "NEUTRAL", 1.0
        
        htf_df = convert_to_ist(htf_df)
        
        close = htf_df['Close']
        ema_9 = EMAIndicator(close, window=9).ema_indicator()
        ema_21 = EMAIndicator(close, window=21).ema_indicator()
        
        if ema_9.iloc[-1] > ema_21.iloc[-1]:
            return "HTF_UPTREND", 1.1
        elif ema_9.iloc[-1] < ema_21.iloc[-1]:
            return "HTF_DOWNTREND", 1.1
        else:
            return "HTF_NEUTRAL", 0.9
    except:
        return "NEUTRAL", 1.0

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

def check_vwap_deviation(df):
    """Check if price too far from VWAP (late entry filter)"""
    current_price = df['Close'].iloc[-1]
    vwap = calculate_vwap(df).iloc[-1]
    deviation = abs((current_price - vwap) / vwap) * 100
    
    is_too_far = deviation > 1.5
    return is_too_far, deviation

def detect_false_breakout(df):
    """Detect false breakout pattern"""
    if len(df) < 3:
        return False, ""
    
    prev2 = df.iloc[-3]
    prev1 = df.iloc[-2]
    current = df.iloc[-1]
    
    # Breakout candle has high volume
    avg_volume = df['Volume'].tail(10).mean()
    breakout_volume_high = prev1['Volume'] > avg_volume * 1.5
    
    # Next candle volume collapses
    current_volume_low = current['Volume'] < avg_volume * 0.7
    
    # Price re-enters range
    support, resistance = calculate_support_resistance(df.tail(50))
    price_back_in_range = support < current['Close'] < resistance
    
    if breakout_volume_high and current_volume_low and price_back_in_range:
        return True, "High volume breakout → Volume collapse → Back in range"
    
    return False, ""

def calculate_support_resistance(df, window=50):
    """Calculate support and resistance"""
    recent_data = df.tail(window)
    support = recent_data['Low'].quantile(0.20)
    resistance = recent_data['High'].quantile(0.80)
    return support, resistance

def detect_trend(df, window=5):
    """Detect trend with strength multiplier"""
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

def check_entry_confirmation(df, signal_type):
    """Entry confirmation after candle close"""
    last_candle = df.iloc[-1]
    vwap = calculate_vwap(df).iloc[-1]
    ema_9 = EMAIndicator(df['Close'], window=9).ema_indicator().iloc[-1]
    
    if signal_type == "BUY":
        # Candle must close above VWAP AND EMA 9
        confirmed = last_candle['Close'] > vwap and last_candle['Close'] > ema_9
        return confirmed, "Candle closed above VWAP + EMA 9" if confirmed else "Waiting for candle close confirmation"
    
    elif signal_type == "SELL":
        confirmed = last_candle['Close'] < vwap and last_candle['Close'] < ema_9
        return confirmed, "Candle closed below VWAP + EMA 9" if confirmed else "Waiting for candle close confirmation"
    
    return False, "No confirmation"

def calculate_entry_with_buffer(price, signal_type, atr):
    """Add buffer to avoid SL hunt"""
    buffer = max(atr * 0.1, price * 0.001)  # 0.1% or ATR based
    
    if signal_type == "BUY":
        entry = price + buffer
    else:
        entry = price - buffer
    
    return entry, buffer

def calculate_sl_with_buffer(sl_price, signal_type, atr):
    """Add buffer to stop loss"""
    buffer = max(atr * 0.15, sl_price * 0.002)  # 0.2% or ATR based
    
    if signal_type == "BUY":
        sl = sl_price - buffer
    else:
        sl = sl_price + buffer
    
    return sl, buffer

def validate_risk_reward(entry, stop_loss, target1):
    """Validate minimum R:R of 1.5"""
    risk = abs(entry - stop_loss)
    reward = abs(target1 - entry)
    
    if risk == 0:
        return False, 0
    
    rr_ratio = reward / risk
    
    return rr_ratio >= 1.5, rr_ratio

def classify_strategy_tag(df, signal_type):
    """Classify trade strategy"""
    vwap = calculate_vwap(df).iloc[-1]
    current_price = df['Close'].iloc[-1]
    support, resistance = calculate_support_resistance(df)
    
    # Check recent price action
    recent_low = df['Low'].tail(5).min()
    recent_high = df['High'].tail(5).max()
    
    if signal_type == "BUY":
        if abs(current_price - vwap) / vwap < 0.003 and current_price > vwap:
            return "VWAP_BOUNCE"
        elif current_price > resistance:
            return "BREAKOUT"
        elif recent_low < support and current_price > support:
            return "PULLBACK"
        else:
            return "TREND_CONTINUATION"
    
    elif signal_type == "SELL":
        if abs(current_price - vwap) / vwap < 0.003 and current_price < vwap:
            return "VWAP_REJECTION"
        elif current_price < support:
            return "BREAKDOWN"
        elif recent_high > resistance and current_price < resistance:
            return "PULLBACK"
        else:
            return "TREND_CONTINUATION"
    
    return "REVERSAL"

def fetch_index_data(interval="15m"):
    """Fetch NIFTY and BANKNIFTY"""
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
    """Check index confirmation"""
    if nifty_df is None or banknifty_df is None:
        return True, "Index data unavailable", 1.0
    
    nifty_price = nifty_df['Close'].iloc[-1]
    nifty_vwap = calculate_vwap(nifty_df).iloc[-1]
    
    banknifty_price = banknifty_df['Close'].iloc[-1]
    banknifty_vwap = calculate_vwap(banknifty_df).iloc[-1]
    
    nifty_bullish = nifty_price > nifty_vwap
    banknifty_bullish = banknifty_price > banknifty_vwap
    
    if signal_type == "BUY":
        if nifty_bullish and banknifty_bullish:
            return True, "Both indices bullish ✓", 1.15
        elif not nifty_bullish and not banknifty_bullish:
            return False, "Both indices bearish ✗", 0.5
        else:
            return False, "Mixed index signals ⚠️", 0.7
    
    elif signal_type == "SELL":
        if not nifty_bullish and not banknifty_bullish:
            return True, "Both indices bearish ✓", 1.15
        elif nifty_bullish and banknifty_bullish:
            return False, "Both indices bullish ✗", 0.5
        else:
            return False, "Mixed index signals ⚠️", 0.7
    
    return True, "Neutral", 1.0

def calculate_advanced_entry_exit(df, support, resistance, trend, session_mode, regime, htf_bias, nifty_df, banknifty_df):
    """Advanced entry/exit with all validations"""
    current_price = df['Close'].iloc[-1]
    
    atr_indicator = AverageTrueRange(df['High'], df['Low'], df['Close'], window=14)
    atr = atr_indicator.average_true_range().iloc[-1]
    
    vwap = calculate_vwap(df).iloc[-1]
    
    rejections = []
    
    # Check VWAP deviation
    too_far, deviation = check_vwap_deviation(df)
    if too_far:
        rejections.append(f"Price {deviation:.2f}% away from VWAP (limit: 1.5%)")
    
    # Check false breakout
    is_false, false_reason = detect_false_breakout(df)
    if is_false:
        rejections.append(f"FALSE BREAKOUT: {false_reason}")
    
    # Determine signal type
    signal_type = None
    if "UPTREND" in trend[0] and current_price > vwap:
        signal_type = "BUY"
    elif "DOWNTREND" in trend[0] and current_price < vwap:
        signal_type = "SELL"
    
    if signal_type is None:
        return {"signal": "WAIT", "rejections": ["No clear trend + VWAP alignment"]}
    
    # Session validation
    if session_mode == "NO_TRADE":
        rejections.append("Midday session (11:30-13:30) - No trades allowed")
    elif session_mode == "NO_ENTRY":
        rejections.append("Closing session (14:45-15:30) - No fresh entries")
    elif session_mode == "SCALP_ONLY":
        rejections.append("Opening session - Scalp only (consider reducing targets)")
    
    # Regime validation
    if regime == "RANGE_DAY" and signal_type in ["BUY", "SELL"]:
        rejections.append("RANGE DAY detected - Trend strategies blocked")
    
    # MTF validation
    if signal_type == "BUY" and "DOWNTREND" in htf_bias:
        rejections.append(f"Higher timeframe is {htf_bias} (conflicts with BUY)")
    elif signal_type == "SELL" and "UPTREND" in htf_bias:
        rejections.append(f"Higher timeframe is {htf_bias} (conflicts with SELL)")
    
    # Entry confirmation
    confirmed, conf_msg = check_entry_confirmation(df, signal_type)
    if not confirmed:
        rejections.append(conf_msg)
    
    # Calculate entry with buffer
    entry, entry_buffer = calculate_entry_with_buffer(current_price, signal_type, atr)
    
    # Calculate SL
    if signal_type == "BUY":
        sl_base = support - (atr * 0.3)
    else:
        sl_base = resistance + (atr * 0.3)
    
    stop_loss, sl_buffer = calculate_sl_with_buffer(sl_base, signal_type, atr)
    
    # Calculate targets
    if signal_type == "BUY":
        target1 = entry + (atr * 1.5)
        target2 = entry + (atr * 2.5)
        target3 = entry + (atr * 3.5)
    else:
        target1 = entry - (atr * 1.5)
        target2 = entry - (atr * 2.5)
        target3 = entry - (atr * 3.5)
    
    # Validate R:R
    rr_valid, rr_ratio = validate_risk_reward(entry, stop_loss, target1)
    if not rr_valid:
        rejections.append(f"Risk:Reward {rr_ratio:.2f} < 1.5 (minimum required)")
    
    # Calculate profits
    if signal_type == "BUY":
        profit1_rs = target1 - entry
        profit2_rs = target2 - entry
        profit3_rs = target3 - entry
        loss_rs = entry - stop_loss
    else:
        profit1_rs = entry - target1
        profit2_rs = entry - target2
        profit3_rs = entry - target3
        loss_rs = stop_loss - entry
    
    profit1_pct = (profit1_rs / entry) * 100
    profit2_pct = (profit2_rs / entry) * 100
    profit3_pct = (profit3_rs / entry) * 100
    loss_pct = (loss_rs / entry) * 100
    
    # Strategy tag
    strategy_tag = classify_strategy_tag(df, signal_type)
    
    # Index check
    index_ok, index_msg, index_mult = check_index_alignment(nifty_df, banknifty_df, signal_type)
    if not index_ok:
        rejections.append(index_msg)
    
    signals = {
        "signal": signal_type if len(rejections) == 0 else "REJECTED",
        "entry": round(entry, 2),
        "entry_buffer": round(entry_buffer, 2),
        "stop_loss": round(stop_loss, 2),
        "sl_buffer": round(sl_buffer, 2),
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
        "rr_ratio": round(rr_ratio, 2),
        "strategy_tag": strategy_tag,
        "rejections": rejections,
        "index_mult": index_mult,
        "confirmation": conf_msg
    }
    
    return signals

def create_candlestick_chart(df, support, resistance, signals):
    """Create candlestick chart with patterns"""
    df_display = df.tail(50)
    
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
            decreasing_line_color='#ef5350'
        )
    )
    
    # EMAs
    for period, color in [(9, '#2196F3'), (21, '#FF9800'), (50, '#9C27B0')]:
        ema = EMAIndicator(df_display['Close'], window=period).ema_indicator()
        fig.add_trace(
            go.Scatter(x=df_display.index, y=ema, name=f'EMA{period}', 
                      line=dict(color=color, width=1.5))
        )
    
    # VWAP
    vwap = calculate_vwap(df_display)
    fig.add_trace(
        go.Scatter(x=df_display.index, y=vwap, name='VWAP', 
                  line=dict(color='#00BCD4', width=2, dash='dot'))
    )
    
    # Support/Resistance
    fig.add_hline(y=support, line_dash="dash", line_color="green", annotation_text="Support")
    fig.add_hline(y=resistance, line_dash="dash", line_color="red", annotation_text="Resistance")
    
    # Entry levels
    if signals.get('signal') in ['BUY', 'SELL']:
        fig.add_hline(y=signals['entry'], line_dash="dot", line_color="#FFC107", annotation_text="Entry")
        fig.add_hline(y=signals['stop_loss'], line_dash="dot", line_color="#f44336", annotation_text="SL")
        fig.add_hline(y=signals['target1'], line_dash="dot", line_color="#4CAF50", annotation_text="T1")
    
    fig.update_layout(
        title='Price Action with Key Levels',
        xaxis_title="Time (IST)",
        yaxis_title="Price (₹)",
        template='plotly_dark',
        height=600,
        hovermode='x unified',
        xaxis_rangeslider_visible=False
    )
    
    return fig

def create_indicator_chart(df):
    """Create indicator subplots"""
    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        row_heights=[0.4, 0.3, 0.3],
        subplot_titles=('RSI', 'MACD', 'Volume')
    )
    
    # RSI
    rsi = RSIIndicator(df['Close'], window=14).rsi()
    fig.add_trace(
        go.Scatter(x=df.index, y=rsi, name='RSI', line=dict(color='#9C27B0', width=2)),
        row=1, col=1
    )
    fig.add_hline(y=70, line_dash="dash", line_color="red", row=1, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="green", row=1, col=1)
    
    # MACD
    macd_indicator = MACD(df['Close'])
    macd_line = macd_indicator.macd()
    signal_line = macd_indicator.macd_signal()
    
    fig.add_trace(
        go.Scatter(x=df.index, y=macd_line, name='MACD', line=dict(color='#2196F3', width=2)),
        row=2, col=1
    )
    fig.add_trace(
        go.Scatter(x=df.index, y=signal_line, name='Signal', line=dict(color='#FF9800', width=2)),
        row=2, col=1
    )
    
    # Volume
    colors = ['red' if df['Close'].iloc[i] < df['Open'].iloc[i] else 'green' 
              for i in range(len(df))]
    fig.add_trace(
        go.Bar(x=df.index, y=df['Volume'], name='Volume', marker_color=colors),
        row=3, col=1
    )
    
    fig.update_layout(
        template='plotly_dark',
        height=600,
        hovermode='x unified',
        showlegend=True
    )
    
    return fig

def add_to_journal(ticker, signal, strategy_tag, session, entry, sl, targets, result, pnl, confidence):
    """Add trade to journal"""
    trade_entry = {
        'date': datetime.now(IST).strftime("%Y-%m-%d %H:%M"),
        'symbol': ticker,
        'session': session,
        'strategy': strategy_tag,
        'signal': signal,
        'entry': entry,
        'sl': sl,
        'targets': targets,
        'result': result,
        'pnl': pnl,
        'confidence': confidence
    }
    st.session_state.trade_journal.append(trade_entry)

# Main App
st.title("🇮🇳 Professional Intraday Trading Engine")
st.markdown("### Complete Trade Lifecycle System with State Management")
st.markdown("---")

# Sidebar
with st.sidebar:
    st.header("⚙️ Trading Settings")
    capital = st.number_input("💰 Capital (₹)", min_value=10000, value=100000, step=10000)
    risk_pct = st.slider("📊 Risk/Trade (%)", min_value=0.5, max_value=5.0, value=1.0, step=0.5)
    
    st.markdown("---")
    st.markdown("### 📊 Daily Discipline")
    st.metric("Trades Today", st.session_state.daily_trades)
    st.metric("Losses Today", st.session_state.daily_losses)
    
    # Risk limits
    if st.session_state.daily_trades >= 3:
        st.error("⚠️ Max 3 trades/symbol reached")
    if st.session_state.daily_losses >= 2:
        st.error("🛑 Trading HALTED - 2 losses today")
    
    st.markdown("---")
    st.info("**Market:** 09:15-15:30 IST")
    
    if st.button("🔄 Reset Daily Counters"):
        st.session_state.daily_trades = 0
        st.session_state.daily_losses = 0
        st.success("Counters reset!")

# Initialize
if 'selected_ticker' not in st.session_state:
    st.session_state.selected_ticker = ""

@st.cache_data(ttl=3600)
def search_stocks_online(query):
    if not query or len(query) < 2:
        return []
    
    try:
        import requests
        from urllib.parse import quote
        
        url = f"https://query2.finance.yahoo.com/v1/finance/search?q={quote(query)}&quotesCount=10"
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
    search_query = st.text_input("🔍 Search Stock", placeholder="e.g., Reliance, TCS...")
    
    if search_query and len(search_query) >= 2:
        search_results = search_stocks_online(search_query)
        
        if search_results:
            result_options = ["Select..."] + [r['display'] for r in search_results]
            selected_result = st.selectbox("Choose:", result_options, label_visibility="collapsed")
            
            if selected_result != "Select...":
                st.session_state.selected_ticker = selected_result.split(" - ")[0]
                st.success(f"✅ {selected_result}")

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
    
    # Check daily limits
    if st.session_state.daily_losses >= 2:
        st.error("### 🛑 TRADING HALTED FOR DISCIPLINE")
        st.warning("You've had 2 losses today. Stop trading and review your strategy.")
        st.stop()
    
    if st.session_state.daily_trades >= 3:
        st.warning("### ⚠️ Daily Trade Limit Reached")
        st.info("Max 3 trades per symbol per day. Consider reviewing existing trades.")
    
    with st.spinner("🔄 Analyzing..."):
        df, info = fetch_intraday_data(ticker, period="5d", interval=interval)
        
        if df is not None and not df.empty:
            candle_interval = detect_candle_interval(df)
            current_time = df.index[-1]
            
            # Get session
            session_name, session_mult, session_icon, session_class, session_mode = get_market_session(current_time)
            
            # Get regime
            regime, regime_mult = detect_market_regime(df)
            
            # Get HTF bias
            htf_bias, htf_mult = get_higher_timeframe_bias(ticker, interval)
            
            # Fetch indices
            nifty_df, banknifty_df = fetch_index_data(interval)
            
            # Calculate indicators
            support, resistance = calculate_support_resistance(df)
            trend = detect_trend(df)
            
            # Advanced signal calculation
            signals = calculate_advanced_entry_exit(
                df, support, resistance, trend, session_mode, 
                regime, htf_bias, nifty_df, banknifty_df
            )
            
            # Header
            st.markdown("### 📊 Market Overview")
            
            col1, col2, col3, col4, col5 = st.columns(5)
            with col1:
                st.metric("Time (IST)", current_time.strftime("%I:%M %p"))
            with col2:
                st.markdown(f'<div class="session-badge {session_class}">{session_icon} {session_name}</div>', unsafe_allow_html=True)
            with col3:
                st.metric("Regime", regime)
            with col4:
                st.metric("HTF Bias", htf_bias.replace("HTF_", ""))
            with col5:
                st.metric("Interval", f"{candle_interval}m")
            
            st.markdown("---")
            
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
            
            # TRADE REJECTION HANDLING
            if signals['signal'] == "REJECTED":
                st.markdown('<div class="rejection-box">', unsafe_allow_html=True)
                st.error("### 🚫 TRADE REJECTED - Low Quality Setup")
                st.markdown("**Rejection Reasons:**")
                for reason in signals['rejections']:
                    st.markdown(f"- ❌ {reason}")
                st.markdown("</div>", unsafe_allow_html=True)
                
                st.warning("""
                **What This Means:**
                - The system has identified this as a low-probability setup
                - One or more critical conditions are not met
                - Taking this trade would violate our risk rules
                
                **Recommendation:** Wait for a better setup that passes all filters.
                """)
                
                st.markdown("---")
            
            # VALID SIGNAL
            elif signals['signal'] in ['BUY', 'SELL']:
                signal_type = signals['signal']
                signal_class = "buy-signal" if signal_type == "BUY" else "sell-signal"
                
                st.markdown(f"""
                <div class="{signal_class}">
                    <h2>{'🟢 BUY' if signal_type == 'BUY' else '🔴 SELL'} SIGNAL - {signals['strategy_tag'].replace('_', ' ')}</h2>
                    <p><strong>Session:</strong> {session_icon} {session_name}</p>
                    <p><strong>Entry Confirmation:</strong> {signals['confirmation']}</p>
                </div>
                """, unsafe_allow_html=True)
                
                st.markdown("---")
                
                # Entry Details
                st.markdown("### 📍 Entry & Risk Management")
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.markdown("#### Entry Details")
                    st.metric("Entry Price", f"₹{signals['entry']:.2f}")
                    st.caption(f"Buffer: +₹{signals['entry_buffer']:.2f}")
                
                with col2:
                    st.markdown("#### Stop Loss")
                    st.metric("SL Price", f"₹{signals['stop_loss']:.2f}")
                    st.caption(f"Buffer: ₹{signals['sl_buffer']:.2f}")
                    st.metric("Risk:Reward", f"1:{signals['rr_ratio']:.2f}")
                
                with col3:
                    st.markdown("#### Risk (₹)")
                    st.metric("Loss if SL", f"₹{signals['loss_rs']:.2f}", f"-{signals['loss_pct']:.2f}%", delta_color="inverse")
                    
                    # Position sizing
                    risk_per_trade = capital * (risk_pct / 100)
                    qty = int(risk_per_trade / signals['loss_rs']) if signals['loss_rs'] > 0 else 0
                    st.metric("Quantity", f"{qty} shares")
                
                with col4:
                    st.markdown("#### Capital")
                    cap_used = qty * signals['entry']
                    st.metric("Required", f"₹{cap_used:,.0f}")
                    max_loss = qty * signals['loss_rs']
                    st.metric("Max Loss", f"₹{max_loss:,.2f}", delta_color="inverse")
                
                st.markdown("---")
                
                # Targets
                st.markdown("### 🎯 Profit Targets")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.markdown(f"""
                    <div class="trade-card">
                        <h4>Target 1: ₹{signals['target1']:.2f}</h4>
                        <p><strong>Profit:</strong> +₹{signals['profit1_rs']:.2f} (+{signals['profit1_pct']:.2f}%)</p>
                        <p><strong>Total:</strong> +₹{qty * signals['profit1_rs']:,.2f}</p>
                        <p><strong>Action:</strong> Book 1/3 position</p>
                        <p><strong>SL Update:</strong> Move to entry (breakeven)</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col2:
                    st.markdown(f"""
                    <div class="trade-card">
                        <h4>Target 2: ₹{signals['target2']:.2f}</h4>
                        <p><strong>Profit:</strong> +₹{signals['profit2_rs']:.2f} (+{signals['profit2_pct']:.2f}%)</p>
                        <p><strong>Total:</strong> +₹{qty * signals['profit2_rs']:,.2f}</p>
                        <p><strong>Action:</strong> Book 1/3 position</p>
                        <p><strong>SL Update:</strong> Trail below EMA 9</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col3:
                    st.markdown(f"""
                    <div class="trade-card">
                        <h4>Target 3: ₹{signals['target3']:.2f}</h4>
                        <p><strong>Profit:</strong> +₹{signals['profit3_rs']:.2f} (+{signals['profit3_pct']:.2f}%)</p>
                        <p><strong>Total:</strong> +₹{qty * signals['profit3_rs']:,.2f}</p>
                        <p><strong>Action:</strong> Exit remaining position</p>
                        <p><strong>Max Profit:</strong> ₹{qty * signals['profit3_rs']:,.2f}</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                st.markdown("---")
                
                # Trade Plan
                st.markdown("### 📋 Complete Trading Plan")
                st.success(f"""
                **Strategy:** {signals['strategy_tag'].replace('_', ' ')}  
                **Risk:Reward:** 1:{signals['rr_ratio']:.2f} ✓ (Minimum 1.5 required)  
                **Entry Confirmation:** {signals['confirmation']}
                
                **🎯 Execution Steps:**
                1. **Entry:** ₹{signals['entry']:.2f} (includes buffer protection)
                2. **Stop Loss:** ₹{signals['stop_loss']:.2f} (strict - no negotiation)
                3. **Position Size:** {qty} shares (₹{cap_used:,.0f})
                4. **Max Risk:** ₹{max_loss:,.2f} ({risk_pct}% of capital)
                
                **🎯 Target Management:**
                - **T1 Hit:** Book 1/3 → Move SL to entry (risk-free)
                - **T2 Hit:** Book 1/3 → Trail SL below EMA 9
                - **T3 Hit:** Exit remaining → Lock maximum profit
                
                **💰 Profit Potential:**
                - Minimum (T1): ₹{qty * signals['profit1_rs']:,.2f}
                - Maximum (T3): ₹{qty * signals['profit3_rs']:,.2f}
                """)
                
                st.markdown("---")
            
            elif signals['signal'] == "WAIT":
                st.warning("### ⏸️ WAIT - No Clear Setup")
                st.info("Market conditions not favorable. Wait for better opportunity.")
            
            # Charts
            st.markdown("### 📊 Price Action Analysis")
            chart1 = create_candlestick_chart(df, support, resistance, signals)
            st.plotly_chart(chart1, use_container_width=True)
            
            st.markdown("### 📈 Technical Indicators")
            chart2 = create_indicator_chart(df.tail(50))
            st.plotly_chart(chart2, use_container_width=True)
            
            st.markdown("---")
            
            # Trade Journal
            if len(st.session_state.trade_journal) > 0:
                st.markdown("### 📓 Trade Journal")
                journal_df = pd.DataFrame(st.session_state.trade_journal)
                st.dataframe(journal_df, use_container_width=True)
            
            st.markdown("---")
            st.info("⚠️ **Disclaimer:** Educational purposes only. Trade at your own risk.")
            
        else:
            st.error("❌ Could not fetch data")

elif not ticker:
    st.info("👆 Search and select a stock")
    
    st.markdown("---")
    st.markdown("### 💡 Professional Features")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        **🎯 Trade Lifecycle:**
        - State machine management
        - Entry confirmation required
        - Buffer protection (SL-hunt)
        - R:R validation (min 1.5)
        """)
    
    with col2:
        st.markdown("""
        **🛡️ Risk Filters:**
        - Session-specific rules
        - Multi-timeframe bias
        - VWAP deviation check
        - False breakout detection
        """)
    
    with col3:
        st.markdown("""
        **📊 Discipline:**
        - Max 3 trades/day
        - Stop after 2 losses
        - Trade journal logging
        - Strategy tagging
        """)