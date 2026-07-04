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

st.set_page_config(page_title="Indian Intraday Engine", page_icon="🇮🇳", layout="wide")

# Custom CSS
st.markdown("""
    <style>
    .stMetric { background-color: rgba(128, 128, 128, 0.1); padding: 15px; border-radius: 10px; }
    h1 { color: #FF9933; }
    .buy-signal { background-color: rgba(76, 175, 80, 0.15); padding: 15px; border-radius: 10px; border-left: 5px solid #4CAF50; }
    .sell-signal { background-color: rgba(244, 67, 54, 0.15); padding: 15px; border-radius: 10px; border-left: 5px solid #f44336; }
    .no-trade { background-color: rgba(255, 193, 7, 0.15); padding: 15px; border-radius: 10px; border-left: 5px solid #FFC107; }
    .session-opening { background-color: rgba(156, 39, 176, 0.2); padding: 10px; border-radius: 5px; }
    .session-best { background-color: rgba(76, 175, 80, 0.2); padding: 10px; border-radius: 5px; }
    .session-avoid { background-color: rgba(255, 152, 0, 0.2); padding: 10px; border-radius: 5px; }
    .session-closing { background-color: rgba(244, 67, 54, 0.2); padding: 10px; border-radius: 5px; }
    </style>
""", unsafe_allow_html=True)

# IST Timezone
IST = pytz.timezone('Asia/Kolkata')

# Market session definitions
MARKET_OPEN = datetime.strptime("09:15", "%H:%M").time()
MARKET_CLOSE = datetime.strptime("15:30", "%H:%M").time()

def get_market_session(current_time):
    """Classify market session based on IST time"""
    time_obj = current_time.time()
    
    if datetime.strptime("09:15", "%H:%M").time() <= time_obj < datetime.strptime("10:00", "%H:%M").time():
        return "OPENING", "⚡", 0.8, "session-opening", "High volatility - Use caution"
    elif datetime.strptime("10:00", "%H:%M").time() <= time_obj < datetime.strptime("11:30", "%H:%M").time():
        return "BEST WINDOW", "✅", 1.2, "session-best", "Optimal trading time"
    elif datetime.strptime("11:30", "%H:%M").time() <= time_obj < datetime.strptime("13:30", "%H:%M").time():
        return "MIDDAY CHOP", "⚠️", 0.5, "session-avoid", "Low volume - Avoid new trades"
    elif datetime.strptime("13:30", "%H:%M").time() <= time_obj < datetime.strptime("14:45", "%H:%M").time():
        return "TREND WINDOW", "📈", 1.0, "session-best", "Trend continuation phase"
    elif datetime.strptime("14:45", "%H:%M").time() <= time_obj <= datetime.strptime("15:30", "%H:%M").time():
        return "CLOSING", "🔴", 0.7, "session-closing", "Closing volatility - Square off positions"
    else:
        return "MARKET CLOSED", "❌", 0.0, "no-trade", "Market not in session"

def detect_candle_interval(df):
    """Automatically detect candle interval in minutes"""
    if len(df) < 2:
        return 15
    time_diff = (df.index[-1] - df.index[-2]).total_seconds() / 60
    return int(time_diff)

def convert_to_ist(df):
    """Convert dataframe timestamps to IST"""
    if df.index.tz is None:
        df.index = df.index.tz_localize('UTC')
    df.index = df.index.tz_convert(IST)
    return df

def calculate_target_times(entry_time, interval, candles_per_target):
    """Calculate realistic target times based on candle intervals"""
    target_times = []
    for candles in candles_per_target:
        target_time = entry_time + timedelta(minutes=interval * candles)
        target_times.append(target_time)
    return target_times

def check_time_available(current_time, target_time):
    """Check if target time is within market hours"""
    market_close_datetime = datetime.combine(current_time.date(), MARKET_CLOSE)
    market_close_datetime = IST.localize(market_close_datetime)
    
    if target_time > market_close_datetime:
        return False, "Exceeds market close"
    
    time_left = (market_close_datetime - current_time).total_seconds() / 60
    return True, f"{int(time_left)} mins left"

def detect_gap(df):
    """Detect gap opening"""
    if len(df) < 2:
        return False, 0
    
    prev_close = df['Close'].iloc[-2]
    today_open = df['Open'].iloc[-1]
    gap_pct = ((today_open - prev_close) / prev_close) * 100
    
    return abs(gap_pct) > 1, gap_pct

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
        
        df = convert_to_ist(df)
        info = stock.info
        return df, info
    except Exception as e:
        st.error(f"Error fetching data: {str(e)}")
        return None, None

@st.cache_data(ttl=300)
def fetch_index_data(index_symbol, period="1d", interval="5m"):
    """Fetch NIFTY/BANKNIFTY data for bias confirmation"""
    try:
        stock = yf.Ticker(index_symbol)
        df = stock.history(period=period, interval=interval)
        if df.empty:
            return None
        df = convert_to_ist(df)
        return df
    except:
        return None

def calculate_vwap(df):
    """Calculate VWAP"""
    typical_price = (df['High'] + df['Low'] + df['Close']) / 3
    vwap = (typical_price * df['Volume']).cumsum() / df['Volume'].cumsum()
    return vwap

def get_index_bias():
    """Get NIFTY and BANKNIFTY bias"""
    nifty_df = fetch_index_data("^NSEI")
    banknifty_df = fetch_index_data("^NSEBANK")
    
    bias = {"nifty": "NEUTRAL", "banknifty": "NEUTRAL", "aligned": False}
    
    if nifty_df is not None and len(nifty_df) > 0:
        nifty_vwap = calculate_vwap(nifty_df).iloc[-1]
        nifty_price = nifty_df['Close'].iloc[-1]
        bias['nifty'] = "BULLISH" if nifty_price > nifty_vwap else "BEARISH"
    
    if banknifty_df is not None and len(banknifty_df) > 0:
        bn_vwap = calculate_vwap(banknifty_df).iloc[-1]
        bn_price = banknifty_df['Close'].iloc[-1]
        bias['banknifty'] = "BULLISH" if bn_price > bn_vwap else "BEARISH"
    
    bias['aligned'] = bias['nifty'] == bias['banknifty']
    return bias

def calculate_support_resistance(df, window=50):
    """Calculate support and resistance using quantiles"""
    recent_data = df.tail(window)
    support = recent_data['Low'].quantile(0.20)
    resistance = recent_data['High'].quantile(0.80)
    return support, resistance

def detect_no_trade_zone(df, vwap):
    """Detect if market is in consolidation - NO TRADE ZONE"""
    close = df['Close']
    ema_9 = EMAIndicator(close, window=9).ema_indicator().iloc[-1]
    ema_21 = EMAIndicator(close, window=21).ema_indicator().iloc[-1]
    rsi = RSIIndicator(close, window=14).rsi().iloc[-1]
    current_price = close.iloc[-1]
    
    avg_volume = df['Volume'].tail(20).mean()
    current_volume = df['Volume'].iloc[-1]
    
    # Check consolidation conditions
    price_between_emas = min(ema_9, ema_21) < current_price < max(ema_9, ema_21)
    rsi_neutral = 45 < rsi < 55
    low_volume = current_volume < avg_volume * 0.8
    near_vwap = abs(current_price - vwap) / vwap < 0.003  # Within 0.3%
    
    no_trade = price_between_emas and rsi_neutral and (low_volume or near_vwap)
    
    reasons = []
    if price_between_emas:
        reasons.append("Price trapped between EMAs")
    if rsi_neutral:
        reasons.append("RSI in neutral zone (45-55)")
    if low_volume:
        reasons.append("Volume below average")
    if near_vwap:
        reasons.append("Price flat at VWAP")
    
    return no_trade, reasons

def detect_price_rejection(df):
    """Detect strong price rejections (wicks)"""
    last = df.iloc[-1]
    open_price = last['Open']
    close_price = last['Close']
    high_price = last['High']
    low_price = last['Low']
    
    body = abs(close_price - open_price)
    range_price = high_price - low_price
    
    if range_price == 0:
        return None, 0
    
    upper_wick = high_price - max(open_price, close_price)
    lower_wick = min(open_price, close_price) - low_price
    
    # Strong rejection if wick > 2x body
    if lower_wick > body * 2 and upper_wick < body * 0.5:
        return "BULLISH_REJECTION", (lower_wick / range_price) * 100
    elif upper_wick > body * 2 and lower_wick < body * 0.5:
        return "BEARISH_REJECTION", (upper_wick / range_price) * 100
    
    return None, 0

def calculate_confidence_score(df, trend, vwap, session_multiplier, index_bias, rejection_type):
    """Calculate confidence score 0-100 with Indian market factors"""
    score = 0
    breakdown = []
    
    current_price = df['Close'].iloc[-1]
    rsi = RSIIndicator(df['Close'], window=14).rsi().iloc[-1]
    
    # 1. Trend strength (25 points)
    if "STRONG" in trend:
        score += 25
        breakdown.append("Strong trend: +25")
    elif "UPTREND" in trend or "DOWNTREND" in trend:
        score += 15
        breakdown.append("Moderate trend: +15")
    else:
        breakdown.append("No clear trend: +0")
    
    # 2. Volume confirmation (20 points)
    avg_volume = df['Volume'].tail(20).mean()
    current_volume = df['Volume'].iloc[-1]
    if current_volume > avg_volume * 1.5:
        score += 20
        breakdown.append("High volume: +20")
    elif current_volume > avg_volume:
        score += 10
        breakdown.append("Above avg volume: +10")
    else:
        breakdown.append("Low volume: +0")
    
    # 3. Session quality (20 points)
    session_points = int(20 * session_multiplier)
    score += session_points
    breakdown.append(f"Session quality: +{session_points}")
    
    # 4. Index alignment (15 points)
    if index_bias['aligned']:
        score += 15
        breakdown.append("Index aligned: +15")
    else:
        score += 5
        breakdown.append("Index mixed: +5")
    
    # 5. Price rejection strength (20 points)
    if rejection_type:
        rejection_score = min(20, int(20))
        score += rejection_score
        breakdown.append(f"Strong rejection: +{rejection_score}")
    else:
        breakdown.append("No rejection: +0")
    
    return min(score, 100), breakdown

def calculate_signal_expiry(current_time, interval, candles_till_expiry):
    """Calculate when signal expires"""
    expiry_time = current_time + timedelta(minutes=interval * candles_till_expiry)
    return expiry_time

def calculate_indian_targets(df, support, resistance, trend, vwap_value, index_bias):
    """Calculate targets with IST times, INR profits, and Indian market logic"""
    current_price = df['Close'].iloc[-1]
    current_time = df.index[-1]
    interval = detect_candle_interval(df)
    
    # ATR for target calculation
    atr = AverageTrueRange(df['High'], df['Low'], df['Close'], window=14).average_true_range().iloc[-1]
    
    # Check index alignment
    can_buy = index_bias['nifty'] == "BULLISH" and index_bias['banknifty'] == "BULLISH"
    can_sell = index_bias['nifty'] == "BEARISH" and index_bias['banknifty'] == "BEARISH"
    
    signals = {}
    
    # Signal expiry
    candles_expiry = 3 if interval == 5 else 2
    expiry_time = calculate_signal_expiry(current_time, interval, candles_expiry)
    
    if "UPTREND" in trend and current_price > vwap_value and can_buy:
        entry = current_price
        stop_loss = entry - (atr * 1.5)
        
        # Targets with minimum profit guarantee
        target1 = entry + (atr * 1.2)
        target2 = entry + (atr * 2.0)
        target3 = min(resistance, entry + (atr * 3.0))
        
        # Ensure minimum profits
        target1 = max(target1, entry * 1.005)  # Min 0.5%
        target2 = max(target2, entry * 1.01)   # Min 1%
        target3 = max(target3, entry * 1.015)  # Min 1.5%
        
        # Calculate candles per target based on interval
        if interval == 5:
            candles_per_target = [2, 6, 12]  # 10min, 30min, 1hr
        elif interval == 15:
            candles_per_target = [1, 3, 6]   # 15min, 45min, 1.5hr
        else:
            candles_per_target = [1, 2, 4]   # Proportional
        
        target_times = calculate_target_times(current_time, interval, candles_per_target)
        
        # Check time availability
        t1_valid, t1_msg = check_time_available(current_time, target_times[0])
        t2_valid, t2_msg = check_time_available(current_time, target_times[1])
        t3_valid, t3_msg = check_time_available(current_time, target_times[2])
        
        if not t1_valid:
            return {
                "signal": "AVOID",
                "reason": "Insufficient time in session for Target 1"
            }
        
        signals = {
            "signal": "BUY",
            "trade_type": "MOMENTUM" if interval <= 5 else "TREND",
            "entry": round(entry, 2),
            "stop_loss": round(stop_loss, 2),
            "target1": round(target1, 2),
            "target2": round(target2, 2),
            "target3": round(target3, 2),
            "profit1_inr": round(target1 - entry, 2),
            "profit2_inr": round(target2 - entry, 2),
            "profit3_inr": round(target3 - entry, 2),
            "loss_inr": round(entry - stop_loss, 2),
            "profit1_pct": round(((target1 - entry) / entry) * 100, 2),
            "profit2_pct": round(((target2 - entry) / entry) * 100, 2),
            "profit3_pct": round(((target3 - entry) / entry) * 100, 2),
            "loss_pct": round(((entry - stop_loss) / entry) * 100, 2),
            "target1_time": target_times[0].strftime("%I:%M %p"),
            "target2_time": target_times[1].strftime("%I:%M %p"),
            "target3_time": target_times[2].strftime("%I:%M %p"),
            "target1_valid": t1_valid,
            "target2_valid": t2_valid,
            "target3_valid": t3_valid,
            "signal_expiry": expiry_time.strftime("%I:%M %p"),
            "entry_time": current_time.strftime("%I:%M %p")
        }
        
    elif "DOWNTREND" in trend and current_price < vwap_value and can_sell:
        entry = current_price
        stop_loss = entry + (atr * 1.5)
        
        target1 = entry - (atr * 1.2)
        target2 = entry - (atr * 2.0)
        target3 = max(support, entry - (atr * 3.0))
        
        target1 = min(target1, entry * 0.995)
        target2 = min(target2, entry * 0.99)
        target3 = min(target3, entry * 0.985)
        
        if interval == 5:
            candles_per_target = [2, 6, 12]
        elif interval == 15:
            candles_per_target = [1, 3, 6]
        else:
            candles_per_target = [1, 2, 4]
        
        target_times = calculate_target_times(current_time, interval, candles_per_target)
        
        t1_valid, t1_msg = check_time_available(current_time, target_times[0])
        t2_valid, t2_msg = check_time_available(current_time, target_times[1])
        t3_valid, t3_msg = check_time_available(current_time, target_times[2])
        
        if not t1_valid:
            return {
                "signal": "AVOID",
                "reason": "Insufficient time in session for Target 1"
            }
        
        signals = {
            "signal": "SELL",
            "trade_type": "MOMENTUM" if interval <= 5 else "TREND",
            "entry": round(entry, 2),
            "stop_loss": round(stop_loss, 2),
            "target1": round(target1, 2),
            "target2": round(target2, 2),
            "target3": round(target3, 2),
            "profit1_inr": round(entry - target1, 2),
            "profit2_inr": round(entry - target2, 2),
            "profit3_inr": round(entry - target3, 2),
            "loss_inr": round(stop_loss - entry, 2),
            "profit1_pct": round(((entry - target1) / entry) * 100, 2),
            "profit2_pct": round(((entry - target2) / entry) * 100, 2),
            "profit3_pct": round(((entry - target3) / entry) * 100, 2),
            "loss_pct": round(((stop_loss - entry) / entry) * 100, 2),
            "target1_time": target_times[0].strftime("%I:%M %p"),
            "target2_time": target_times[1].strftime("%I:%M %p"),
            "target3_time": target_times[2].strftime("%I:%M %p"),
            "target1_valid": t1_valid,
            "target2_valid": t2_valid,
            "target3_valid": t3_valid,
            "signal_expiry": expiry_time.strftime("%I:%M %p"),
            "entry_time": current_time.strftime("%I:%M %p")
        }
    else:
        # Index not aligned or no clear trend
        reason = "No clear trend" if "SIDEWAYS" in trend else "Index bias not aligned - Wait for confirmation"
        signals = {
            "signal": "WAIT",
            "reason": reason
        }
    
    return signals

def suggest_position_size(capital, risk_per_trade, entry, stop_loss):
    """Suggest position sizing based on capital and risk"""
    if capital <= 0 or entry <= 0 or stop_loss <= 0:
        return 0, 0
    
    risk_amount = capital * (risk_per_trade / 100)
    risk_per_share = abs(entry - stop_loss)
    
    if risk_per_share == 0:
        return 0, 0
    
    quantity = int(risk_amount / risk_per_share)
    capital_used = quantity * entry
    
    return quantity, round(capital_used, 2)

def detect_trend(df):
    """Detect trend with EMA slope confirmation"""
    close = df['Close']
    ema_9 = EMAIndicator(close, window=9).ema_indicator()
    ema_21 = EMAIndicator(close, window=21).ema_indicator()
    ema_50 = EMAIndicator(close, window=50).ema_indicator()
    
    current_price = close.iloc[-1]
    
    # Check last 5 candles
    window = min(5, len(df))
    recent_ema_9 = ema_9.tail(window)
    recent_ema_21 = ema_21.tail(window)
    
    uptrend_count = (recent_ema_9 > recent_ema_21).sum()
    downtrend_count = (recent_ema_9 < recent_ema_21).sum()
    
    if uptrend_count >= 4:
        if current_price > ema_9.iloc[-1] > ema_21.iloc[-1] > ema_50.iloc[-1]:
            return "STRONG UPTREND", "🟢"
        return "UPTREND", "🟢"
    elif downtrend_count >= 4:
        if current_price < ema_9.iloc[-1] < ema_21.iloc[-1] < ema_50.iloc[-1]:
            return "STRONG DOWNTREND", "🔴"
        return "DOWNTREND", "🔴"
    
    return "SIDEWAYS", "🟡"

def create_indian_chart(df, support, resistance, signals, vwap):
    """Create chart with Indian market focus"""
    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.02,
        row_heights=[0.6, 0.2, 0.2],
        subplot_titles=('Price Action (IST)', 'RSI', 'Volume')
    )
    
    # Candlesticks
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
    
    # Targets if available
    if signals.get('signal') in ['BUY', 'SELL']:
        fig.add_hline(y=signals['entry'], line_dash="dot", line_color="#FFC107", 
                      annotation_text="Entry", row=1, col=1)
        fig.add_hline(y=signals['stop_loss'], line_dash="dot", line_color="#f44336", 
                      annotation_text="SL", row=1, col=1)
        if signals.get('target1_valid'):
            fig.add_hline(y=signals['target1'], line_dash="dot", line_color="#4CAF50", 
                          annotation_text="T1", row=1, col=1)
    
    # RSI
    rsi = RSIIndicator(df['Close'], window=14).rsi()
    fig.add_trace(
        go.Scatter(x=df.index, y=rsi, name='RSI', 
                  line=dict(color='#9C27B0', width=2)),
        row=2, col=1
    )
    fig.add_hline(y=70, line_dash="dash", line_color="red", row=2, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="green", row=2, col=1)
    fig.add_hline(y=45, line_dash="dash", line_color="yellow", row=2, col=1)
    fig.add_hline(y=55, line_dash="dash", line_color="yellow", row=2, col=1)
    
    # Volume
    colors = ['red' if df['Close'].iloc[i] < df['Open'].iloc[i] else 'green' 
              for i in range(len(df))]
    fig.add_trace(
        go.Bar(x=df.index, y=df['Volume'], name='Volume', 
               marker_color=colors, showlegend=False),
        row=3, col=1
    )
    
    fig.update_layout(
        title='Indian Intraday Trading Chart (IST)',
        xaxis_rangeslider_visible=False,
        template='plotly_dark',
        height=800,
        hovermode='x unified'
    )
    
    return fig

# Main App
st.title("🇮🇳 Indian Intraday Trading Engine")
st.markdown("### NSE Equity Markets | Time-Based Targets | Session-Aware Analysis")
st.markdown("---")

# Session state
if 'selected_ticker' not in st.session_state:
    st.session_state.selected_ticker = ""

# Search function
@st.cache_data(ttl=3600)
def search_stocks_online(query):
    """Search stocks"""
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

# Input section
col1, col2, col3 = st.columns([2, 1, 1])

with col1:
    search_query = st.text_input("🔍 Search NSE Stock", 
                                 placeholder="e.g., Reliance, TCS, HDFC...",
                                 key="ticker_search")
    
    if search_query and len(search_query) >= 2:
        with st.spinner("🔍 Searching..."):
            search_results = search_stocks_online(search_query)
            
            if search_results:
                st.markdown("**💡 Results:**")
                result_options = ["Select..."] + [r['display'] for r in search_results]
                selected_result = st.selectbox(
                    "Choose:",
                    result_options,
                    label_visibility="collapsed"
                )
                
                if selected_result != "Select...":
                    selected_ticker = selected_result.split(" - ")[0]
                    st.session_state.selected_ticker = selected_ticker
                    st.success(f"✅ {selected_result}")

with col2:
    interval = st.selectbox("⏱️ Candle Interval", 
                           ["5m", "15m", "30m", "1h"],
                           index=1)

with col3:
    capital = st.number_input("💰 Capital (₹)", min_value=10000, value=100000, step=10000)

# Display selected ticker
if st.session_state.selected_ticker:
    st.info(f"📊 Selected: **{st.session_state.selected_ticker}** | Capital: ₹{capital:,}")

# Buttons
col1, col2 = st.columns([1, 3])
with col1:
    analyze_btn = st.button("🚀 Analyze", type="primary", use_container_width=True)
with col2:
    if st.button("🔄 Reset", use_container_width=True):
        st.session_state.selected_ticker = ""
        st.rerun()

ticker = st.session_state.selected_ticker if st.session_state.selected_ticker else search_query

if analyze_btn and ticker:
    with st.spinner("🔄 Analyzing with Indian market rules..."):
        df, info = fetch_intraday_data(ticker, period="5d", interval=interval)
        
        if df is not None and not df.empty:
            # Get current time
            current_time = df.index[-1]
            current_price = df['Close'].iloc[-1]
            
            # Market session
            session_name, session_emoji, session_mult, session_class, session_desc = get_market_session(current_time)
            
            # Check if market is open
            if session_name == "MARKET CLOSED":
                st.error("❌ Market is currently closed. Trading hours: 09:15 AM - 03:30 PM IST")
                st.stop()
            
            # Gap detection
            is_gap, gap_pct = detect_gap(df)
            
            # Calculate indicators
            support, resistance = calculate_support_resistance(df)
            vwap = calculate_vwap(df)
            vwap_current = vwap.iloc[-1]
            trend = detect_trend(df)
            
            # Get index bias
            index_bias = get_index_bias()
            
            # Check no-trade zone
            is_no_trade, no_trade_reasons = detect_no_trade_zone(df, vwap_current)
            
            # Price rejection
            rejection_type, rejection_strength = detect_price_rejection(df)
            
            # Calculate confidence
            confidence_score, confidence_breakdown = calculate_confidence_score(
                df, trend[0], vwap_current, session_mult, index_bias, rejection_type
            )
            
            # Calculate signals
            signals = calculate_indian_targets(df, support, resistance, trend[0], vwap_current, index_bias)
            
            # Display current status
            st.markdown("### 📊 Market Status (IST)")
            
            col1, col2, col3, col4, col5 = st.columns(5)
            
            with col1:
                st.metric("Current Price", f"₹{current_price:.2f}")
            with col2:
                st.metric("Time", current_time.strftime("%I:%M %p"))
            with col3:
                st.markdown(f"""
                <div class="{session_class}">
                    <h4>{session_emoji} {session_name}</h4>
                    <p style="font-size: 0.8em; margin: 0;">{session_desc}</p>
                </div>
                """, unsafe_allow_html=True)
            with col4:
                st.metric("Trend", trend[0], trend[1])
            with col5:
                st.metric("VWAP", f"₹{vwap_current:.2f}")
            
            st.markdown("---")
            
            # Index bias
            st.markdown("### 🏛️ Index Bias")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                nifty_color = "🟢" if index_bias['nifty'] == "BULLISH" else "🔴"
                st.metric("NIFTY", index_bias['nifty'], nifty_color)
            with col2:
                bn_color = "🟢" if index_bias['banknifty'] == "BULLISH" else "🔴"
                st.metric("BANKNIFTY", index_bias['banknifty'], bn_color)
            with col3:
                align_status = "✅ ALIGNED" if index_bias['aligned'] else "⚠️ CONFLICTING"
                st.metric("Alignment", align_status)
            
            st.markdown("---")
            
            # Gap warning
            if is_gap:
                st.warning(f"⚠️ **GAP DETECTED:** {gap_pct:+.2f}% | Wait 15-30 minutes for stabilization")
            
            # No-trade zone
            if is_no_trade:
                st.markdown("### 🚫 NO TRADE ZONE - MARKET CONSOLIDATING")
                st.markdown(f"""
                <div class="no-trade">
                    <h3>⚠️ AVOID NEW TRADES</h3>
                    <p><strong>Reasons:</strong></p>
                    <ul>
                        {''.join([f'<li>{reason}</li>' for reason in no_trade_reasons])}
                    </ul>
                    <p><strong>Action:</strong> Wait for breakout or clear directional move</p>
                </div>
                """, unsafe_allow_html=True)
                st.markdown("---")
            
            # Confidence score
            st.markdown("### 🎯 Signal Confidence")
            
            col1, col2 = st.columns([1, 2])
            
            with col1:
                if confidence_score >= 80:
                    confidence_color = "#4CAF50"
                    confidence_text = "HIGH PROBABILITY"
                    position_advice = "Full Position"
                elif confidence_score >= 60:
                    confidence_color = "#FFC107"
                    confidence_text = "MODERATE"
                    position_advice = "Half Position"
                else:
                    confidence_color = "#f44336"
                    confidence_text = "LOW - AVOID"
                    position_advice = "No Trade"
                
                st.markdown(f"""
                <div style="background-color: rgba(128, 128, 128, 0.1); padding: 20px; border-radius: 10px; text-align: center;">
                    <h1 style="color: {confidence_color}; margin: 0;">{confidence_score}/100</h1>
                    <h3 style="margin: 10px 0;">{confidence_text}</h3>
                    <p style="margin: 0;"><strong>Suggested:</strong> {position_advice}</p>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                st.markdown("**Score Breakdown:**")
                for item in confidence_breakdown:
                    st.markdown(f"- {item}")
            
            st.markdown("---")
            
            # Trading signal
            if signals.get('signal') == 'AVOID':
                st.error(f"❌ **AVOID TRADE:** {signals.get('reason')}")
            
            elif signals.get('signal') == 'WAIT':
                st.warning(f"⏸️ **WAIT FOR SETUP:** {signals.get('reason')}")
            
            elif signals.get('signal') in ['BUY', 'SELL']:
                signal_class = "buy-signal" if signals['signal'] == "BUY" else "sell-signal"
                
                st.markdown(f"### 🎯 {signals['signal']} Signal - {signals['trade_type']}")
                
                st.markdown(f"""
                <div class="{signal_class}">
                    <h2>🚀 {signals['signal']} SETUP</h2>
                    <p><strong>Type:</strong> {signals['trade_type']} | <strong>Valid Till:</strong> {signals['signal_expiry']} IST</p>
                </div>
                """, unsafe_allow_html=True)
                
                # Entry & Risk
                st.markdown("### 📍 Entry & Risk Management")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Entry Price", f"₹{signals['entry']:.2f}")
                    st.caption(f"Entry Time: {signals['entry_time']} IST")
                
                with col2:
                    st.metric("Stop Loss", f"₹{signals['stop_loss']:.2f}", 
                             f"-₹{signals['loss_inr']:.2f} ({signals['loss_pct']:.2f}%)")
                
                with col3:
                    if confidence_score >= 80:
                        qty, cap_used = suggest_position_size(capital, 1, signals['entry'], signals['stop_loss'])
                    elif confidence_score >= 60:
                        qty, cap_used = suggest_position_size(capital, 0.5, signals['entry'], signals['stop_loss'])
                    else:
                        qty, cap_used = 0, 0
                    
                    st.metric("Suggested Qty", f"{qty} shares")
                    st.caption(f"Capital: ₹{cap_used:,.0f}")
                
                st.markdown("---")
                
                # Targets
                st.markdown("### 🎯 Profit Targets (Time-Sensitive)")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    status1 = "✅" if signals['target1_valid'] else "❌"
                    st.markdown(f"""
                    <div style="background-color: rgba(76, 175, 80, 0.15); padding: 15px; border-radius: 10px;">
                        <h4>{status1} TARGET 1</h4>
                        <h3 style="margin: 5px 0;">₹{signals['target1']:.2f}</h3>
                        <p style="margin: 5px 0;"><strong>Profit:</strong> +₹{signals['profit1_inr']:.2f} ({signals['profit1_pct']:.2f}%)</p>
                        <p style="margin: 5px 0;"><strong>Time:</strong> {signals['target1_time']} IST</p>
                        <p style="font-size: 0.8em; margin: 0;">Book 1/3 position</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col2:
                    status2 = "✅" if signals['target2_valid'] else "❌"
                    st.markdown(f"""
                    <div style="background-color: rgba(139, 195, 74, 0.15); padding: 15px; border-radius: 10px;">
                        <h4>{status2} TARGET 2</h4>
                        <h3 style="margin: 5px 0;">₹{signals['target2']:.2f}</h3>
                        <p style="margin: 5px 0;"><strong>Profit:</strong> +₹{signals['profit2_inr']:.2f} ({signals['profit2_pct']:.2f}%)</p>
                        <p style="margin: 5px 0;"><strong>Time:</strong> {signals['target2_time']} IST</p>
                        <p style="font-size: 0.8em; margin: 0;">Book 1/3 position</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col3:
                    status3 = "✅" if signals['target3_valid'] else "❌"
                    st.markdown(f"""
                    <div style="background-color: rgba(255, 193, 7, 0.15); padding: 15px; border-radius: 10px;">
                        <h4>{status3} TARGET 3</h4>
                        <h3 style="margin: 5px 0;">₹{signals['target3']:.2f}</h3>
                        <p style="margin: 5px 0;"><strong>Profit:</strong> +₹{signals['profit3_inr']:.2f} ({signals['profit3_pct']:.2f}%)</p>
                        <p style="margin: 5px 0;"><strong>Time:</strong> {signals['target3_time']} IST</p>
                        <p style="font-size: 0.8em; margin: 0;">Book remaining</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Trailing stop logic
                st.markdown("---")
                st.markdown("### 🔄 Trailing Stop-Loss Strategy")
                st.info("""
                **Candle-Based Trailing:**
                - After Target 1 hit → Move SL to Entry (Breakeven)
                - After Target 2 hit → Trail SL below EMA 9
                - Strong momentum candle → SL to previous candle low/high
                
                **No tick-based trailing - Use candle structure only**
                """)
                
                st.markdown("---")
                
                # Chart
                st.markdown("### 📊 Indian Market Chart")
                fig = create_indian_chart(df, support, resistance, signals, vwap)
                st.plotly_chart(fig, use_container_width=True)
                
                st.markdown("---")
                
                # Execution advice
                st.markdown("### 📋 Execution Checklist")
                
                if confidence_score >= 80:
                    st.success(f"""
                    **HIGH PROBABILITY SETUP:**
                    
                    ✅ **Pre-Trade:**
                    - Confirm indices aligned: {index_bias['nifty']} & {index_bias['banknifty']}
                    - Price action supports {signals['signal']} (price {"above" if signals['signal'] == "BUY" else "below"} VWAP)
                    - Session: {session_name} - {session_desc}
                    
                    ✅ **Entry:**
                    - Enter at ₹{signals['entry']:.2f} or better
                    - Place SL immediately at ₹{signals['stop_loss']:.2f}
                    - Signal expires at {signals['signal_expiry']} IST
                    
                    ✅ **Exit Plan:**
                    - T1: ₹{signals['target1']:.2f} by {signals['target1_time']} (Book 1/3)
                    - T2: ₹{signals['target2']:.2f} by {signals['target2_time']} (Book 1/3)
                    - T3: ₹{signals['target3']:.2f} by {signals['target3_time']} (Exit all)
                    - Move SL to breakeven after T1
                    
                    ⚠️ **Risk:**
                    - Max loss per share: ₹{signals['loss_inr']:.2f}
                    - Total risk: ₹{signals['loss_inr'] * qty:.2f} ({signals['loss_pct']:.2f}%)
                    """)
                    
                elif confidence_score >= 60:
                    st.warning(f"""
                    **MODERATE SETUP - REDUCE POSITION:**
                    
                    - Take half position only
                    - Tighter stop-loss management
                    - Book profits quickly at T1
                    - Signal valid till {signals['signal_expiry']} IST
                    """)
                
                else:
                    st.error("""
                    **LOW CONFIDENCE - AVOID TRADE**
                    
                    Wait for better setup with:
                    - Clear trend alignment
                    - Index support
                    - Better session timing
                    """)
            
            st.markdown("---")
            st.info("⚠️ **Disclaimer:** For educational purposes only. This is not investment advice. Trade at your own risk.")
            
        else:
            st.error("❌ Could not fetch data. Check ticker symbol.")

elif not ticker:
    st.info("👆 Search and select an NSE stock to begin")
    
    st.markdown("---")
    st.markdown("### 🇮🇳 Indian Intraday Engine Features")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        **📊 Session-Aware Analysis:**
        - Opening volatility (09:15-10:00)
        - Best window (10:00-11:30)
        - Midday chop detection (11:30-13:30)
        - Trend continuation (13:30-14:45)
        - Closing hour management (14:45-15:30)
        
        **⏰ Time-Based Targets:**
        - Candle-interval aware
        - IST timestamps on all targets
        - Market close validation
        - Signal expiry tracking
        """)
    
    with col2:
        st.markdown("""
        **💰 Risk Management:**
        - INR-based profit/loss
        - Position sizing suggestions
        - Trailing stop strategies
        - Capital protection
        
        **🎯 Indian Market Logic:**
        - NIFTY/BANKNIFTY bias
        - Gap day handling
        - No-trade zone detection
        - Price action priority
        """)