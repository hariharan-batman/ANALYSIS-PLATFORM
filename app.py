import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
import yfinance as yf
import ta
from ta.trend import EMAIndicator
from ta.momentum import RSIIndicator
from ta.volatility import AverageTrueRange  # UPDATED: Added ATR import

# Page Configuration
st.set_page_config(
    page_title="Professional Stock Analyzer",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional look
st.markdown("""
    <style>
    .stMetric {
        background-color: rgba(128, 128, 128, 0.1);
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    h1 {
        color: #4CAF50;
        font-weight: 700;
    }
    h2 {
        color: #64B5F6;
    }
    .auto-fill-badge {
        background-color: #4CAF50;
        color: white;
        padding: 5px 10px;
        border-radius: 5px;
        font-size: 12px;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize session state
if 'analysis_history' not in st.session_state:
    st.session_state.analysis_history = []
if 'watchlist' not in st.session_state:
    st.session_state.watchlist = []
if 'auto_filled' not in st.session_state:
    st.session_state.auto_filled = False
if 'last_ticker' not in st.session_state:
    st.session_state.last_ticker = ""
if 'search_results' not in st.session_state:
    st.session_state.search_results = []

# Function to search stocks from Yahoo Finance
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
        # Fallback to basic search if API fails
        return []

# UPDATED: Function to fetch and calculate all data with improved calculations
@st.cache_data(ttl=300)
def fetch_stock_data(ticker_symbol):
    try:
        # Add .NS for NSE stocks if not specified
        if not ticker_symbol.endswith(('.NS', '.BO', '.NYSE', '.NASDAQ')):
            # Try NSE first
            ticker_symbol_ns = ticker_symbol.upper() + '.NS'
            ticker = yf.Ticker(ticker_symbol_ns)
            info_test = ticker.info
            
            # If NSE doesn't work, try without suffix (US stocks)
            if not info_test or 'regularMarketPrice' not in info_test:
                ticker_symbol = ticker_symbol.upper()
                ticker = yf.Ticker(ticker_symbol)
            else:
                ticker_symbol = ticker_symbol_ns
        else:
            ticker = yf.Ticker(ticker_symbol)
        
        # Get stock info
        info = ticker.info
        
        # Get historical data (6 months for better calculation)
        hist = ticker.history(period="6mo")
        
        if hist.empty:
            return None
        
        # Calculate technical indicators
        close_prices = hist['Close']
        high_prices = hist['High']
        low_prices = hist['Low']
        
        # EMAs
        ema20 = EMAIndicator(close_prices, window=20).ema_indicator().iloc[-1]
        ema50 = EMAIndicator(close_prices, window=50).ema_indicator().iloc[-1]
        ema200 = EMAIndicator(close_prices, window=200).ema_indicator().iloc[-1]
        
        # UPDATED: Calculate EMA20 slope (last 5 candles)
        ema20_series = EMAIndicator(close_prices, window=20).ema_indicator()
        ema20_slope = (ema20_series.iloc[-1] - ema20_series.iloc[-6]) / 5 if len(ema20_series) >= 6 else 0
        
        # RSI
        rsi = RSIIndicator(close_prices, window=14).rsi().iloc[-1]
        
        # UPDATED: Calculate ATR for volatility filter
        atr = AverageTrueRange(high_prices, low_prices, close_prices, window=14).average_true_range().iloc[-1]
        
        # Current price
        current_price = close_prices.iloc[-1]
        
        # UPDATED: Volume analysis - 20-day rolling mean vs latest volume
        volume_20d_avg = hist['Volume'].rolling(window=20).mean().iloc[-1]
        recent_volume = hist['Volume'].iloc[-1]
        volume_ratio = recent_volume / volume_20d_avg if volume_20d_avg > 0 else 0
        
        if volume_ratio >= 1.5:
            volume_status = "High"
        elif volume_ratio >= 0.7:
            volume_status = "Average"
        else:
            volume_status = "Low"
        
        # Company details
        company_name = info.get('longName', info.get('shortName', ticker_symbol))
        sector = info.get('sector', 'Unknown')
        
        # Market cap classification
        market_cap_value = info.get('marketCap', 0)
        if market_cap_value > 200000000000:  # 20000 Cr
            market_cap = "Large"
        elif market_cap_value > 50000000000:  # 5000 Cr
            market_cap = "Mid"
        else:
            market_cap = "Small"
        
        # Fundamental data with safe handling
        revenue_growth = info.get('revenueGrowth', 0) * 100 if info.get('revenueGrowth') else 0
        profit_margin = info.get('profitMargins', 0) * 100 if info.get('profitMargins') else 0
        roe = info.get('returnOnEquity', 0) * 100 if info.get('returnOnEquity') else 0
        debt_to_equity = info.get('debtToEquity', 0) / 100 if info.get('debtToEquity') else 0
        earnings_growth = info.get('earningsGrowth', 0) * 100 if info.get('earningsGrowth') else 0
        
        return {
            'company_name': company_name,
            'sector': sector,
            'market_cap': market_cap,
            'current_price': round(current_price, 2),
            'ema20': round(ema20, 2),
            'ema50': round(ema50, 2),
            'ema200': round(ema200, 2),
            'ema20_slope': ema20_slope,  # UPDATED: Added slope
            'rsi': round(rsi, 2),
            'atr': round(atr, 2),  # UPDATED: Added ATR
            'volume_status': volume_status,
            'revenue_growth': round(revenue_growth, 2),
            'profit_growth': round(earnings_growth, 2),
            'roe': round(roe, 2),
            'debt_to_equity': round(debt_to_equity, 2),
            'ticker': ticker_symbol
        }
    except Exception as e:
        st.error(f"Error fetching data: {str(e)}")
        return None

# UPDATED: Analysis Function with improved logic
def analyze_company(company_name, sector, market_cap, current_price, ema20, ema50, ema200, 
                   rsi, volume_status, revenue_growth, profit_growth, roe, debt_to_equity,
                   ema20_slope=0, atr=0):
    
    results = {}
    
    # UPDATED: 1. Scalping Analysis - Added price above EMA20 and ATR filter
    scalping_score = 0
    scalping_reasons = []
    
    # Check if ATR is extremely low (blocks scalping)
    atr_threshold = current_price * 0.005  # 0.5% of price
    low_volatility = atr < atr_threshold if atr > 0 else False
    
    if low_volatility:
        scalping_verdict = "NO"
        scalping_reasons = [
            "❌ Extremely low volatility (ATR too low)",
            "❌ Not suitable for scalping - insufficient price movement"
        ]
        scalping_score = 0
    else:
        # Price above EMA20 (30 points)
        if current_price > ema20:
            scalping_score += 30
        
        # High volume (40 points)
        if volume_status == "High":
            scalping_score += 40
        
        # RSI in optimal range (30 points)
        if 50 <= rsi <= 65:
            scalping_score += 30
        
        scalping_verdict = "YES" if scalping_score >= 90 else "NO"
        
        if scalping_verdict == "YES":
            scalping_reasons = [
                "✅ Price above EMA20 showing short-term strength",
                "✅ High volume indicates sufficient liquidity",
                "✅ RSI in optimal range (50-65) for quick trades",
                "✅ Good volatility conditions for scalping"
            ]
        else:
            if current_price <= ema20:
                scalping_reasons.append(f"❌ Price (₹{current_price:.2f}) not above EMA20 (₹{ema20:.2f})")
            if volume_status != "High":
                scalping_reasons.append("❌ Volume is not high enough for scalping")
            if not (50 <= rsi <= 65):
                scalping_reasons.append(f"❌ RSI ({rsi:.1f}) not in scalping range (50-65)")
    
    results["Scalping"] = {"verdict": scalping_verdict, "reasons": scalping_reasons, "score": scalping_score}
    
    # UPDATED: 2. Intraday Analysis - Added EMA200 trend filter and ATR check
    intraday_score = 0
    intraday_reasons = []
    
    # Block intraday if volatility is too low
    if low_volatility:
        intraday_verdict = "AVOID"
        intraday_reasons = [
            "❌ Extremely low volatility",
            "❌ Not suitable for intraday trading"
        ]
        intraday_score = 0
    else:
        # Price above EMA200 (long-term trend filter) - 25 points
        if current_price > ema200:
            intraday_score += 25
        
        # Price above EMA20 - 25 points
        if current_price > ema20:
            intraday_score += 25
        
        # EMA20 > EMA50 - 25 points
        if ema20 > ema50:
            intraday_score += 25
        
        # RSI > 55 and volume adequate - 25 points
        if rsi > 55 and volume_status in ["Average", "High"]:
            intraday_score += 25
        
        if intraday_score == 100:
            intraday_verdict = "YES"
            intraday_reasons = [
                "✅ Price above EMA200 confirming long-term uptrend",
                "✅ Price above EMA20 showing short-term strength",
                "✅ EMA20 > EMA50 confirms upward momentum",
                f"✅ RSI ({rsi:.1f}) above 55 with adequate volume"
            ]
        elif intraday_score >= 50:
            intraday_verdict = "WAIT"
            intraday_reasons = []
            if current_price <= ema200:
                intraday_reasons.append(f"⚠️ Price not above EMA200 (₹{ema200:.2f}) - long-term trend not confirmed")
            if current_price <= ema20:
                intraday_reasons.append(f"⚠️ Price (₹{current_price:.2f}) not above EMA20")
            if ema20 <= ema50:
                intraday_reasons.append("⚠️ EMA20 not above EMA50")
            if rsi <= 55:
                intraday_reasons.append(f"⚠️ RSI ({rsi:.1f}) not strong enough")
        else:
            intraday_verdict = "AVOID"
            intraday_reasons = [
                "❌ Multiple conditions not met for intraday trading",
                "❌ Weak momentum indicators",
                "❌ Not recommended for same-day trades"
            ]
    
    results["Intraday"] = {"verdict": intraday_verdict, "reasons": intraday_reasons, "score": intraday_score}
    
    # UPDATED: 3. Swing Trading Analysis - Added EMA50 > EMA200 confirmation
    swing_score = 0
    swing_reasons = []
    
    # Price above EMA50 - 50 points
    if current_price > ema50:
        swing_score += 50
    
    # EMA50 > EMA200 (trend confirmation) - 30 points
    if ema50 > ema200:
        swing_score += 30
    
    # RSI in balanced zone - 20 points
    if 50 <= rsi <= 65:
        swing_score += 20
    
    swing_verdict = "YES" if swing_score >= 90 else "NO"
    
    if swing_verdict == "YES":
        swing_reasons = [
            "✅ Price above EMA50 indicates medium-term strength",
            "✅ EMA50 > EMA200 confirms overall uptrend",
            f"✅ RSI ({rsi:.1f}) in balanced zone (50-65)",
            "✅ Setup looks stable for 5-15 day holding"
        ]
    else:
        if current_price <= ema50:
            swing_reasons.append(f"❌ Price (₹{current_price:.2f}) not above EMA50 (₹{ema50:.2f})")
        if ema50 <= ema200:
            swing_reasons.append("❌ EMA50 not above EMA200 - trend not confirmed")
        if not (50 <= rsi <= 65):
            swing_reasons.append(f"⚠️ RSI ({rsi:.1f}) outside optimal range (50-65)")
        swing_reasons.append("⚠️ Conditions not favorable for swing trading")
    
    results["Swing Trading"] = {"verdict": swing_verdict, "reasons": swing_reasons, "score": swing_score}
    
    # UPDATED: 4. Positional Trading Analysis - Added profit growth check
    positional_score = 0
    positional_reasons = []
    
    # Price above EMA200 - 25 points
    if current_price > ema200:
        positional_score += 25
    
    # EMA50 > EMA200 - 25 points
    if ema50 > ema200:
        positional_score += 25
    
    # Revenue growth AND profit growth both > 10% - 25 points
    if revenue_growth > 10 and profit_growth > 10:
        positional_score += 25
    
    # Debt-to-equity < 1 - 25 points
    if debt_to_equity < 1:
        positional_score += 25
    
    positional_verdict = "ACCUMULATE" if positional_score == 100 else "NO"
    
    if positional_verdict == "ACCUMULATE":
        positional_reasons = [
            "✅ Price above EMA200 showing long-term uptrend",
            "✅ EMA50 > EMA200 confirms trend strength",
            f"✅ Revenue growth ({revenue_growth:.1f}%) and profit growth ({profit_growth:.1f}%) both above 10%",
            f"✅ Healthy debt-to-equity ratio ({debt_to_equity:.2f})"
        ]
    else:
        if current_price <= ema200:
            positional_reasons.append(f"❌ Price not above EMA200 (₹{ema200:.2f})")
        if ema50 <= ema200:
            positional_reasons.append("❌ EMA50 not above EMA200")
        if revenue_growth <= 10 or profit_growth <= 10:
            positional_reasons.append(f"⚠️ Revenue ({revenue_growth:.1f}%) or profit growth ({profit_growth:.1f}%) below 10%")
        if debt_to_equity >= 1:
            positional_reasons.append(f"⚠️ Debt-to-equity ({debt_to_equity:.2f}) above 1")
    
    results["Positional Trading"] = {"verdict": positional_verdict, "reasons": positional_reasons, "score": positional_score}
    
    # UPDATED: 5. Long-Term Investment Analysis - Relaxed thresholds
    longterm_score = 0
    longterm_reasons = []
    
    # Revenue growth > 8% - 25 points
    if revenue_growth > 8:
        longterm_score += 25
    
    # Profit growth > 10% - 25 points
    if profit_growth > 10:
        longterm_score += 25
    
    # ROE > 15% - 25 points
    if roe > 15:
        longterm_score += 25
    
    # Debt-to-equity < 1 - 25 points
    if debt_to_equity < 1:
        longterm_score += 25
    
    if longterm_score == 100:
        longterm_verdict = "STRONG"
        longterm_reasons = [
            f"✅ Strong revenue growth ({revenue_growth:.1f}%) above 8%",
            f"✅ Healthy profit growth ({profit_growth:.1f}%) above 10%",
            f"✅ Excellent ROE ({roe:.1f}%) above 15%",
            f"✅ Conservative debt level ({debt_to_equity:.2f})"
        ]
    elif longterm_score >= 50:
        longterm_verdict = "MODERATE"
        longterm_reasons = []
        if revenue_growth > 8:
            longterm_reasons.append(f"✅ Revenue growth ({revenue_growth:.1f}%) is good")
        else:
            longterm_reasons.append(f"⚠️ Revenue growth ({revenue_growth:.1f}%) below 8%")
        if profit_growth > 10:
            longterm_reasons.append(f"✅ Profit growth ({profit_growth:.1f}%) is good")
        else:
            longterm_reasons.append(f"⚠️ Profit growth ({profit_growth:.1f}%) below 10%")
        if roe > 15:
            longterm_reasons.append(f"✅ ROE ({roe:.1f}%) is strong")
        else:
            longterm_reasons.append(f"⚠️ ROE ({roe:.1f}%) below 15%")
        if debt_to_equity < 1:
            longterm_reasons.append(f"✅ Debt-to-equity ({debt_to_equity:.2f}) is healthy")
        else:
            longterm_reasons.append(f"⚠️ Debt-to-equity ({debt_to_equity:.2f}) above 1")
    else:
        longterm_verdict = "WEAK"
        longterm_reasons = [
            "❌ Multiple fundamental parameters below threshold",
            "❌ Not recommended for long-term investment",
            "⚠️ Consider other opportunities"
        ]
    
    results["Long-Term Investment"] = {"verdict": longterm_verdict, "reasons": longterm_reasons, "score": longterm_score}
    
    # UPDATED: Calculate weighted overall score
    weighted_score = (
        scalping_score * 0.10 +      # 10%
        intraday_score * 0.20 +      # 20%
        swing_score * 0.25 +         # 25%
        positional_score * 0.20 +    # 20%
        longterm_score * 0.25        # 25%
    )
    
    return results, weighted_score

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/000000/line-chart.png", width=80)
    st.title("📊 Stock Analyzer Pro")
    st.markdown("---")
    
    page = st.radio("Navigation", 
                    ["🎯 Analysis", "📊 Dashboard", "⭐ Watchlist", "📜 History"],
                    label_visibility="collapsed")
    
    st.markdown("---")
    st.markdown("### 📈 Quick Stats")
    st.metric("Total Analyses", len(st.session_state.analysis_history))
    st.metric("Watchlist Items", len(st.session_state.watchlist))
    
    st.markdown("---")
    st.markdown("### ⚙️ Settings")
    show_charts = st.checkbox("Show Charts", value=True)
    export_format = st.selectbox("Export Format", ["CSV", "JSON"])
    
    st.markdown("---")
    st.markdown("### 💡 Quick Guide")
    st.info("""
    **Indian Stocks:**
    - RELIANCE, TCS, INFY
    - HDFCBANK, WIPRO
    
    **US Stocks:**
    - AAPL, GOOGL, MSFT
    - TSLA, AMZN
    """)

# PAGE 1: ANALYSIS
if page == "🎯 Analysis":
    st.title("📈 Professional Stock Analysis")
    st.markdown("### Search and analyze any stock from worldwide markets! 🌍")
    st.markdown("---")
    
    # Ticker search with live results
    col1, col2 = st.columns([3, 1])
    with col1:
        search_query = st.text_input("🔍 Search Stock (Type company name or ticker)", 
                                     placeholder="e.g., Reliance, Apple, Tesla, TCS...",
                                     help="Search by company name or ticker symbol",
                                     key="ticker_search")
        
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
                        label_visibility="collapsed"
                    )
                    
                    if selected_result != "Select a stock...":
                        # Extract ticker from selection
                        selected_ticker = selected_result.split(" - ")[0]
                        st.session_state.selected_ticker = selected_ticker
                        st.success(f"✅ Selected: {selected_result}")
                else:
                    st.info("💡 No results found. Try entering the exact ticker symbol (e.g., RELIANCE.NS, AAPL)")
                    # Allow manual ticker entry
                    manual_ticker = st.text_input("Or enter ticker manually:", key="manual_ticker")
                    if manual_ticker:
                        st.session_state.selected_ticker = manual_ticker
    
    with col2:
        st.markdown("<br>", unsafe_allow_html=True)
        fetch_btn = st.button("🔄 Fetch Data", type="primary", use_container_width=True)
    
    # Show currently selected ticker
    if 'selected_ticker' in st.session_state and st.session_state.selected_ticker:
        st.info(f"📊 Ready to analyze: **{st.session_state.selected_ticker}**")
    
    # Auto-fetch when button clicked
    if fetch_btn:
        ticker_to_fetch = st.session_state.get('selected_ticker', search_query)
        
        if not ticker_to_fetch:
            st.error("⚠️ Please search and select a stock first!")
        else:
            with st.spinner(f"🔍 Fetching data for {ticker_to_fetch}..."):
                stock_data = fetch_stock_data(ticker_to_fetch)
                
                if stock_data:
                    st.session_state.auto_filled = True
                    st.session_state.stock_data = stock_data
                    st.session_state.last_ticker = ticker_to_fetch
                    st.success(f"✅ Data fetched successfully for {stock_data['company_name']}!")
                    st.balloons()
                else:
                    st.error(f"❌ Could not fetch data for '{ticker_to_fetch}'. Please verify the ticker symbol.")
                    st.session_state.auto_filled = False
    
    # Display form with auto-filled data
    if st.session_state.auto_filled and 'stock_data' in st.session_state:
        data = st.session_state.stock_data
        
        st.markdown("---")
        st.markdown("### 📊 Auto-Filled Data")
        st.markdown('<span class="auto-fill-badge">✨ AUTO-FILLED FROM LIVE MARKET</span>', unsafe_allow_html=True)
        
        # Company Information
        with st.expander("📋 Company Information", expanded=True):
            col1, col2 = st.columns(2)
            with col1:
                company_name = st.text_input("🏢 Company Name", value=data['company_name'])
                sector = st.text_input("🏭 Sector", value=data['sector'])
            with col2:
                market_cap = st.selectbox("💰 Market Cap", ["Small", "Mid", "Large"], 
                                         index=["Small", "Mid", "Large"].index(data['market_cap']))
                current_price = st.number_input("💵 Current Price (₹)", value=float(data['current_price']), 
                                               step=0.01, format="%.2f")
        
        # Technical Indicators
        with st.expander("📊 Technical Indicators", expanded=True):
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                ema20 = st.number_input("EMA 20", value=float(data['ema20']), step=0.01, format="%.2f")
            with col2:
                ema50 = st.number_input("EMA 50", value=float(data['ema50']), step=0.01, format="%.2f")
            with col3:
                ema200 = st.number_input("EMA 200", value=float(data['ema200']), step=0.01, format="%.2f")
            with col4:
                rsi = st.number_input("RSI", value=float(data['rsi']), min_value=0.0, 
                                     max_value=100.0, step=0.1, format="%.1f")
            
            volume_status = st.select_slider("📊 Volume Status", 
                                            options=["Low", "Average", "High"],
                                            value=data['volume_status'])
        
        # Fundamental Metrics
        with st.expander("📈 Fundamental Metrics", expanded=True):
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                revenue_growth = st.number_input("Revenue Growth (%)", value=float(data['revenue_growth']), 
                                                step=0.1, format="%.1f")
            with col2:
                profit_growth = st.number_input("Profit Growth (%)", value=float(data['profit_growth']), 
                                               step=0.1, format="%.1f")
            with col3:
                roe = st.number_input("ROE (%)", value=float(data['roe']), step=0.1, format="%.1f")
            with col4:
                debt_to_equity = st.number_input("Debt-to-Equity", value=float(data['debt_to_equity']), 
                                                 min_value=0.0, step=0.01, format="%.2f")
        
        st.markdown("---")
        
        col1, col2, col3 = st.columns([2, 2, 1])
        with col1:
            analyze_btn = st.button("🔍 Analyze Company", type="primary", use_container_width=True)
        with col2:
            add_watchlist_btn = st.button("⭐ Add to Watchlist", use_container_width=True)
        with col3:
            if st.button("🔄 Reset"):
                st.session_state.auto_filled = False
                st.rerun()
        
        if analyze_btn:
            with st.spinner("Analyzing company data..."):
                # UPDATED: Pass additional parameters to analysis function
                results, overall_score = analyze_company(
                    company_name, sector, market_cap, current_price, ema20, 
                    ema50, ema200, rsi, volume_status, revenue_growth, 
                    profit_growth, roe, debt_to_equity,
                    ema20_slope=data.get('ema20_slope', 0),
                    atr=data.get('atr', 0)
                )
                
                # Save to history
                analysis_data = {
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "company": company_name,
                    "sector": sector,
                    "price": current_price,
                    "overall_score": overall_score,
                    "results": results,
                    "ticker": data.get('ticker', st.session_state.get('selected_ticker', ''))
                }
                st.session_state.analysis_history.append(analysis_data)
                
                # Display Results
                st.success(f"✅ Analysis Complete for **{company_name}**")
                
                # Overall Score Card
                st.markdown("### 🎯 Overall Analysis Score")
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Overall Score", f"{overall_score:.1f}/100")
                with col2:
                    rating = "🟢 Excellent" if overall_score >= 75 else "🟡 Moderate" if overall_score >= 50 else "🔴 Poor"
                    st.metric("Rating", rating)
                with col3:
                    st.metric("Market Cap", market_cap)
                with col4:
                    st.metric("Sector", sector)
                
                # Charts
                if show_charts:
                    st.markdown("---")
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        # Score Distribution
                        trade_types = ["Scalping", "Intraday", "Swing", "Positional", "Long-Term"]
                        scores = [results[k]["score"] for k in ["Scalping", "Intraday", "Swing Trading", "Positional Trading", "Long-Term Investment"]]
                        
                        fig1 = go.Figure(data=[
                            go.Bar(x=trade_types, y=scores, 
                                   marker_color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7'],
                                   text=scores, textposition='auto')
                        ])
                        fig1.update_layout(
                            title="Trading Strategy Scores",
                            xaxis_title="Strategy",
                            yaxis_title="Score (out of 100)",
                            template="plotly_dark",
                            height=400
                        )
                        st.plotly_chart(fig1, use_container_width=True)
                    
                    with col2:
                        # EMA Chart
                        fig2 = go.Figure()
                        fig2.add_trace(go.Scatter(x=['Price', 'EMA20', 'EMA50', 'EMA200'], 
                                                 y=[current_price, ema20, ema50, ema200],
                                                 mode='lines+markers',
                                                 name='Price vs EMAs',
                                                 line=dict(color='#4CAF50', width=3),
                                                 marker=dict(size=10)))
                        fig2.update_layout(
                            title="Price vs Moving Averages",
                            xaxis_title="Indicator",
                            yaxis_title="Value (₹)",
                            template="plotly_dark",
                            height=400
                        )
                        st.plotly_chart(fig2, use_container_width=True)
                    
                    # RSI Gauge
                    fig3 = go.Figure(go.Indicator(
                        mode = "gauge+number+delta",
                        value = rsi,
                        domain = {'x': [0, 1], 'y': [0, 1]},
                        title = {'text': "RSI Indicator"},
                        delta = {'reference': 50},
                        gauge = {
                            'axis': {'range': [None, 100]},
                            'bar': {'color': "darkblue"},
                            'steps': [
                                {'range': [0, 30], 'color': "lightgreen"},
                                {'range': [30, 70], 'color': "yellow"},
                                {'range': [70, 100], 'color': "lightcoral"}],
                            'threshold': {
                                'line': {'color': "red", 'width': 4},
                                'thickness': 0.75,
                                'value': 70}}))
                    fig3.update_layout(template="plotly_dark", height=300)
                    st.plotly_chart(fig3, use_container_width=True)
                
                st.markdown("---")
                st.markdown("### 📊 Detailed Analysis by Trading Type")
                
                # Detailed Results
                trade_types_full = ["Scalping", "Intraday", "Swing Trading", "Positional Trading", "Long-Term Investment"]
                icons = ["⚡", "📈", "🔄", "📊", "🏆"]
                
                for i, trade_type in enumerate(trade_types_full):
                    verdict = results[trade_type]["verdict"]
                    reasons = results[trade_type]["reasons"]
                    score = results[trade_type]["score"]
                    
                    # Styling based on verdict
                    if verdict in ["YES", "STRONG", "ACCUMULATE"]:
                        verdict_color = "#4CAF50"
                    elif verdict in ["MODERATE", "WAIT"]:
                        verdict_color = "#FFC107"
                    else:
                        verdict_color = "#f44336"
                    
                    with st.container():
                        col1, col2 = st.columns([3, 1])
                        with col1:
                            st.markdown(f"#### {icons[i]} {trade_type}")
                        with col2:
                            st.markdown(f"<h3 style='color: {verdict_color}; text-align: right;'>{verdict}</h3>", unsafe_allow_html=True)
                        
                        # Progress bar for score
                        st.progress(score / 100)
                        st.caption(f"Confidence Score: {score}/100")
                        
                        # Reasons
                        for reason in reasons:
                            st.markdown(f"- {reason}")
                        
                        st.markdown("---")
                
                # Final Summary
                st.markdown("### 🎯 Final Investment Summary")
                
                suitable = []
                not_suitable = []
                
                for trade_type in trade_types_full:
                    verdict = results[trade_type]["verdict"]
                    if verdict in ["YES", "STRONG", "ACCUMULATE", "MODERATE"]:
                        suitable.append(trade_type)
                    else:
                        not_suitable.append(trade_type)
                
                col1, col2 = st.columns(2)
                with col1:
                    if suitable:
                        st.success(f"**✅ Suitable for:**\n\n" + "\n".join([f"- {s}" for s in suitable]))
                
                with col2:
                    if not_suitable:
                        st.error(f"**❌ Not suitable for:**\n\n" + "\n".join([f"- {s}" for s in not_suitable]))
                
                st.info("⚠️ **Disclaimer:** This is strictly rule-based decision support. Not financial advice. Always do your own research before investing.")
        
        if add_watchlist_btn:
            watchlist_item = {
                "company": company_name,
                "sector": sector,
                "price": current_price,
                "ticker": data.get('ticker', st.session_state.get('selected_ticker', '')),
                "added_on": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
            st.session_state.watchlist.append(watchlist_item)
            st.success(f"⭐ {company_name} added to watchlist!")
    
    else:
        st.info("👆 Search for any stock by typing the company name or ticker symbol!")
        st.markdown("---")
        st.markdown("### 🌟 Popular Searches")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("**🇮🇳 Indian Stocks**")
            st.markdown("- Reliance")
            st.markdown("- TCS")
            st.markdown("- Infosys")
            st.markdown("- HDFC Bank")
        with col2:
            st.markdown("**🇺🇸 US Stocks**")
            st.markdown("- Apple")
            st.markdown("- Microsoft")
            st.markdown("- Google")
            st.markdown("- Tesla")
        with col3:
            st.markdown("**💡 How to Search**")
            st.markdown("- Type company name")
            st.markdown("- Type ticker (AAPL)")
            st.markdown("- Partial names work")
            st.markdown("- Get live results!")
        
        st.markdown("---")
        st.markdown("### 📚 How to Use")
        st.markdown("""
        1. **Search Stock** - Type company name or ticker (e.g., "Apple", "Reliance", "TSLA")
        2. **Select from Results** - Choose from live search results
        3. **Click Fetch Data** - All technical and fundamental data will be automatically fetched
        4. **Review Data** - Check the auto-filled values (you can edit if needed)
        5. **Analyze** - Click 'Analyze Company' to get comprehensive trading recommendations
        6. **Add to Watchlist** - Save interesting stocks for future reference
        """)

# PAGE 2: DASHBOARD
elif page == "📊 Dashboard":
    st.title("📊 Analysis Dashboard")
    
    if len(st.session_state.analysis_history) == 0:
        st.info("📭 No analysis data yet. Perform some analyses to see the dashboard!")
    else:
        # Summary metrics
        col1, col2, col3, col4 = st.columns(4)
        
        avg_score = sum([a['overall_score'] for a in st.session_state.analysis_history]) / len(st.session_state.analysis_history)
        
        with col1:
            st.metric("Total Analyses", len(st.session_state.analysis_history))
        with col2:
            st.metric("Average Score", f"{avg_score:.1f}/100")
        with col3:
            strong_count = sum([1 for a in st.session_state.analysis_history if a['overall_score'] >= 75])
            st.metric("Strong Candidates", strong_count)
        with col4:
            unique_sectors = len(set([a['sector'] for a in st.session_state.analysis_history]))
            st.metric("Sectors Analyzed", unique_sectors)
        
        st.markdown("---")
        
        # Charts
        col1, col2 = st.columns(2)
        
        with col1:
            # Score trend
            df_history = pd.DataFrame([
                {"Company": a['company'], "Score": a['overall_score'], "Time": a['timestamp']} 
                for a in st.session_state.analysis_history
            ])
            
            fig = px.line(df_history, x="Time", y="Score", markers=True, 
                         title="Analysis Score Trend", text="Company")
            fig.update_layout(template="plotly_dark")
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Sector distribution
            sector_counts = {}
            for a in st.session_state.analysis_history:
                sector = a['sector']
                sector_counts[sector] = sector_counts.get(sector, 0) + 1
            
            fig = px.pie(values=list(sector_counts.values()), 
                        names=list(sector_counts.keys()),
                        title="Sector Distribution")
            fig.update_layout(template="plotly_dark")
            st.plotly_chart(fig, use_container_width=True)
        
        # Recent analyses table
        st.markdown("### 📋 Recent Analyses")
        recent_analyses = list(reversed(st.session_state.analysis_history))[:10]
        df_display = pd.DataFrame([
            {
                "Company": a['company'],
                "Sector": a['sector'],
                "Price": f"₹{a['price']:.2f}",
                "Score": f"{a['overall_score']:.1f}",
                "Ticker": a.get('ticker', 'N/A'),
                "Timestamp": a['timestamp']
            }
            for a in recent_analyses
        ])
        st.dataframe(df_display, use_container_width=True)

# PAGE 3: WATCHLIST
elif page == "⭐ Watchlist":
    st.title("⭐ My Watchlist")
    
    if len(st.session_state.watchlist) == 0:
        st.info("📭 Your watchlist is empty. Add companies from the Analysis page!")
    else:
        st.markdown(f"### You have {len(st.session_state.watchlist)} companies in your watchlist")
        st.markdown("---")
        
        for idx, item in enumerate(st.session_state.watchlist):
            with st.container():
                col1, col2, col3, col4, col5 = st.columns([2, 2, 1, 1, 1])
                with col1:
                    st.markdown(f"### {item['company']}")
                with col2:
                    st.markdown(f"**Sector:** {item['sector']}")
                with col3:
                    st.markdown(f"**Price:** ₹{item['price']:.2f}")
                with col4:
                    if st.button("🔄", key=f"refresh_{idx}", help="Refresh data"):
                        with st.spinner("Refreshing..."):
                            new_data = fetch_stock_data(item.get('ticker', ''))
                            if new_data:
                                st.session_state.watchlist[idx]['price'] = new_data['current_price']
                                st.success("✅ Updated!")
                                st.rerun()
                            else:
                                st.error("❌ Failed to refresh")
                with col5:
                    if st.button("🗑️", key=f"del_{idx}", help="Remove from watchlist"):
                        st.session_state.watchlist.pop(idx)
                        st.rerun()
                
                st.caption(f"Ticker: {item.get('ticker', 'N/A')} | Added: {item['added_on']}")
                st.markdown("---")

# PAGE 4: HISTORY
elif page == "📜 History":
    st.title("📜 Analysis History")
    
    if len(st.session_state.analysis_history) == 0:
        st.info("📭 No history available yet. Start analyzing companies!")
    else:
        # Filter options
        col1, col2, col3 = st.columns(3)
        with col1:
            search_company = st.text_input("🔍 Search by company name")
        with col2:
            min_score = st.slider("Minimum score filter", 0, 100, 0)
        with col3:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("📥 Export History", use_container_width=True):
                df_export = pd.DataFrame([
                    {
                        "Company": a['company'],
                        "Sector": a['sector'],
                        "Price": a['price'],
                        "Score": a['overall_score'],
                        "Ticker": a.get('ticker', 'N/A'),
                        "Timestamp": a['timestamp']
                    }
                    for a in st.session_state.analysis_history
                ])
                
                csv = df_export.to_csv(index=False)
                st.download_button(
                    label="Download CSV",
                    data=csv,
                    file_name=f"analysis_history_{datetime.now().strftime('%Y%m%d')}.csv",
                    mime="text/csv"
                )
        
        st.markdown("---")
        
        # Display filtered history
        filtered_count = 0
        for idx, analysis in enumerate(reversed(st.session_state.analysis_history)):
            if search_company and search_company.lower() not in analysis['company'].lower():
                continue
            if analysis['overall_score'] < min_score:
                continue
            
            filtered_count += 1
            
            with st.expander(f"🏢 {analysis['company']} - Score: {analysis['overall_score']:.1f}/100 ({analysis['timestamp']})"):
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Sector", analysis['sector'])
                with col2:
                    st.metric("Price", f"₹{analysis['price']:.2f}")
                with col3:
                    st.metric("Overall Score", f"{analysis['overall_score']:.1f}/100")
                with col4:
                    st.metric("Ticker", analysis.get('ticker', 'N/A'))
                
                st.markdown("#### Trading Strategy Results")
                for strategy, data in analysis['results'].items():
                    verdict_emoji = "✅" if data['verdict'] in ["YES", "STRONG", "ACCUMULATE"] else "⚠️" if data['verdict'] in ["MODERATE", "WAIT"] else "❌"
                    st.markdown(f"{verdict_emoji} **{strategy}:** {data['verdict']} (Score: {data['score']}/100)")
        
        if filtered_count == 0:
            st.warning("No analyses match your filter criteria.")

# Footer
st.markdown("---")
st.markdown("""
    <div style='text-align: center; color: #666; padding: 20px;'>
        <p><strong>Stock Analyzer Pro v3.1 - Enhanced Analysis Edition</strong></p>
        <p>Powered by yfinance & ta-lib | Real-time data | Advanced rule-based analysis</p>
        <p>⚠️ Not financial advice. Always do your own research before investing.</p>
    </div>
""", unsafe_allow_html=True)