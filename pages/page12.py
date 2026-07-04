"""
AI-Powered ETF, Metals & Market Intelligence Platform (India-Focused)
Senior Python Quantitative Developer & AI Engineer Implementation
"""

import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import requests
from bs4 import BeautifulSoup
import feedparser
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Technical Analysis
try:
    import ta
except ImportError:
    st.warning("Install ta library: pip install ta")

# Financial Sentiment
try:
    from transformers import pipeline
    sentiment_pipeline = pipeline("sentiment-analysis", model="ProsusAI/finbert")
except Exception as e:
    sentiment_pipeline = None
    st.warning(f"FinBERT not available: {e}")

# OpenAI Integration
try:
    import openai
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

# Page Configuration
st.set_page_config(
    page_title="AI Market Intelligence Platform",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        margin: 1rem 0;
    }
    .bullish {
        color: #00ff00;
        font-weight: bold;
    }
    .bearish {
        color: #ff0000;
        font-weight: bold;
    }
    .neutral {
        color: #ffa500;
        font-weight: bold;
    }
    .crash-alert {
        background-color: #ff4444;
        padding: 1rem;
        border-radius: 5px;
        color: white;
        font-weight: bold;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# 1️⃣ ETF SEARCH & DISCOVERY MODULE
# ============================================================================

@st.cache_data(ttl=3600)
def get_indian_etfs():
    """Get list of Indian ETFs"""
    indian_etfs = {
        "GOLDBEES.NS": {"name": "Nippon India ETF Gold BeES", "category": "Commodity", "exchange": "NSE"},
        "SILVRBEES.NS": {"name": "Nippon India ETF Silver BeES", "category": "Commodity", "exchange": "NSE"},
        "NIFTYBEES.NS": {"name": "Nippon India ETF Nifty BeES", "category": "Equity Index", "exchange": "NSE"},
        "JUNIORBEES.NS": {"name": "Nippon India ETF Junior BeES", "category": "Equity Index", "exchange": "NSE"},
        "BANKBEES.NS": {"name": "Nippon India ETF Bank BeES", "category": "Banking", "exchange": "NSE"},
        "ITETF.NS": {"name": "Nippon India ETF IT", "category": "Technology", "exchange": "NSE"},
        "PSUBNKBEES.NS": {"name": "Nippon India ETF PSU Bank BeES", "category": "Banking", "exchange": "NSE"},
        "SHARIABEES.NS": {"name": "Nippon India ETF Shariah BeES", "category": "Equity Index", "exchange": "NSE"},
        "MOM100.NS": {"name": "Motilal Oswal MOSt Shares M100 ETF", "category": "Equity Index", "exchange": "NSE"},
        "LIQUIDBEES.NS": {"name": "Nippon India ETF Liquid BeES", "category": "Debt", "exchange": "NSE"},
    }
    return indian_etfs

@st.cache_data(ttl=3600)
def get_global_etfs():
    """Get list of Global ETFs"""
    global_etfs = {
        "SPY": {"name": "SPDR S&P 500 ETF", "category": "US Equity", "exchange": "NYSE"},
        "QQQ": {"name": "Invesco QQQ Trust", "category": "US Tech", "exchange": "NASDAQ"},
        "GLD": {"name": "SPDR Gold Shares", "category": "Commodity", "exchange": "NYSE"},
        "SLV": {"name": "iShares Silver Trust", "category": "Commodity", "exchange": "NYSE"},
        "IWM": {"name": "iShares Russell 2000 ETF", "category": "US Small Cap", "exchange": "NYSE"},
        "EEM": {"name": "iShares MSCI Emerging Markets ETF", "category": "Emerging Markets", "exchange": "NYSE"},
        "VTI": {"name": "Vanguard Total Stock Market ETF", "category": "US Equity", "exchange": "NYSE"},
        "DIA": {"name": "SPDR Dow Jones Industrial Average ETF", "category": "US Equity", "exchange": "NYSE"},
        "TLT": {"name": "iShares 20+ Year Treasury Bond ETF", "category": "Bonds", "exchange": "NASDAQ"},
        "XLE": {"name": "Energy Select Sector SPDR Fund", "category": "Energy", "exchange": "NYSE"},
    }
    return global_etfs

def search_etfs(query, region="all"):
    """Search ETFs by name, symbol, or category"""
    indian_etfs = get_indian_etfs()
    global_etfs = get_global_etfs()
    
    if region == "india":
        etfs = indian_etfs
    elif region == "global":
        etfs = global_etfs
    else:
        etfs = {**indian_etfs, **global_etfs}
    
    if not query:
        return etfs
    
    query = query.lower()
    filtered = {}
    
    for symbol, info in etfs.items():
        if (query in symbol.lower() or 
            query in info["name"].lower() or 
            query in info["category"].lower()):
            filtered[symbol] = info
    
    return filtered

# ============================================================================
# 2️⃣ ETF PRICE & QUANT ANALYSIS MODULE
# ============================================================================

@st.cache_data(ttl=300)
def get_etf_data(symbol, period="1y"):
    """Fetch ETF price data and calculate metrics"""
    try:
        ticker = yf.Ticker(symbol)
        hist = ticker.history(period=period)
        
        if hist.empty:
            return None
        
        # Calculate metrics
        returns = hist['Close'].pct_change()
        volatility = returns.std() * np.sqrt(252) * 100  # Annualized
        
        # Drawdown
        cumulative = (1 + returns).cumprod()
        running_max = cumulative.cummax()
        drawdown = ((cumulative - running_max) / running_max * 100).min()
        
        # Trend
        if len(hist) > 20:
            recent_change = ((hist['Close'].iloc[-1] - hist['Close'].iloc[-20]) / hist['Close'].iloc[-20]) * 100
            if recent_change > 5:
                trend = "Up"
            elif recent_change < -5:
                trend = "Down"
            else:
                trend = "Sideways"
        else:
            trend = "Insufficient Data"
        
        # Total return
        total_return = ((hist['Close'].iloc[-1] - hist['Close'].iloc[0]) / hist['Close'].iloc[0]) * 100
        
        return {
            "data": hist,
            "returns": returns,
            "volatility": volatility,
            "drawdown": drawdown,
            "trend": trend,
            "total_return": total_return,
            "current_price": hist['Close'].iloc[-1],
            "ticker_info": ticker.info
        }
    except Exception as e:
        st.error(f"Error fetching data for {symbol}: {e}")
        return None

def plot_etf_chart(hist_data, symbol):
    """Plot ETF price chart"""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=hist_data.index,
        y=hist_data['Close'],
        mode='lines',
        name='Close Price',
        line=dict(color='#1f77b4', width=2)
    ))
    
    fig.update_layout(
        title=f"{symbol} Price History",
        xaxis_title="Date",
        yaxis_title="Price",
        template="plotly_dark",
        hovermode='x unified',
        height=400
    )
    
    return fig

# ============================================================================
# 3️⃣ ETF COMPOSITION & HOLDINGS ANALYZER
# ============================================================================

def get_etf_holdings(symbol):
    """Fetch ETF holdings and sector allocation"""
    try:
        ticker = yf.Ticker(symbol)
        info = ticker.info
        
        # Try to get holdings (limited for free tier)
        holdings = {}
        
        # Get sector weights if available
        try:
            if hasattr(ticker, 'funds_data') and ticker.funds_data:
                sector_weights = ticker.funds_data.get('sector_weightings', {})
                if sector_weights:
                    holdings['sectors'] = sector_weights
        except:
            pass
        
        # Basic info
        holdings['info'] = {
            "Total Assets": info.get('totalAssets', 'N/A'),
            "Expense Ratio": info.get('annualReportExpenseRatio', 'N/A'),
            "YTD Return": info.get('ytdReturn', 'N/A'),
            "Category": info.get('category', 'N/A'),
        }
        
        return holdings
    except Exception as e:
        return {"error": str(e)}

# ============================================================================
# 4️⃣ GLOBAL + POLITICAL NEWS ENGINE
# ============================================================================

@st.cache_data(ttl=1800)
def get_global_news():
    """Fetch worldwide financial and political news"""
    all_news = []
    
    # RSS Feeds
    feeds = {
        "Bloomberg": "https://www.bloomberg.com/feed/podcast/etf-report.xml",
        "Reuters Business": "https://www.reutersagency.com/feed/?taxonomy=best-topics&post_type=best",
        "CNBC": "https://www.cnbc.com/id/100003114/device/rss/rss.html",
        "Economic Times India": "https://economictimes.indiatimes.com/rssfeedstopstories.cms",
    }
    
    for source, url in feeds.items():
        try:
            feed = feedparser.parse(url)
            for entry in feed.entries[:5]:  # Top 5 from each
                all_news.append({
                    "source": source,
                    "headline": entry.get('title', ''),
                    "link": entry.get('link', ''),
                    "published": entry.get('published', ''),
                    "summary": entry.get('summary', '')[:200]
                })
        except Exception as e:
            st.warning(f"Could not fetch from {source}: {e}")
    
    # Financial news using stocknews (if available)
    try:
        from stocknews import StockNews
        sn = StockNews(["SPY", "GLD", "^GSPC"], save_news=False)
        df_news = sn.read_rss()
        
        for _, row in df_news.head(10).iterrows():
            all_news.append({
                "source": row.get('publisher', 'Financial News'),
                "headline": row.get('title', ''),
                "link": row.get('link', ''),
                "published": row.get('published', ''),
                "summary": row.get('summary', '')[:200]
            })
    except Exception as e:
        st.warning(f"StockNews unavailable: {e}")
    
    return all_news

# ============================================================================
# 5️⃣ SENTIMENT & MACRO IMPACT ENGINE
# ============================================================================

def analyze_sentiment_finbert(text):
    """Analyze financial sentiment using FinBERT"""
    if sentiment_pipeline is None:
        return {"label": "NEUTRAL", "score": 0.5}
    
    try:
        result = sentiment_pipeline(text[:512])[0]  # FinBERT has 512 token limit
        return result
    except Exception as e:
        return {"label": "NEUTRAL", "score": 0.5}

def calculate_macro_risk(news_items):
    """Calculate macro risk index from news"""
    risk_keywords = [
        'crash', 'recession', 'war', 'inflation', 'crisis', 'collapse',
        'panic', 'selloff', 'plunge', 'tumble', 'volatility', 'uncertainty',
        'rate hike', 'default', 'bankruptcy', 'layoffs'
    ]
    
    risk_count = 0
    total_articles = len(news_items)
    
    for article in news_items:
        text = (article.get('headline', '') + ' ' + article.get('summary', '')).lower()
        for keyword in risk_keywords:
            if keyword in text:
                risk_count += 1
                break
    
    if total_articles == 0:
        return 50
    
    risk_index = min(100, (risk_count / total_articles) * 100 + 30)
    return risk_index

def analyze_news_sentiment(news_items):
    """Analyze sentiment across all news"""
    sentiments = []
    
    for article in news_items[:20]:  # Analyze top 20
        text = article.get('headline', '') + ' ' + article.get('summary', '')
        sentiment = analyze_sentiment_finbert(text)
        
        # Convert to numeric score
        if sentiment['label'] == 'positive':
            score = sentiment['score']
        elif sentiment['label'] == 'negative':
            score = -sentiment['score']
        else:
            score = 0
        
        sentiments.append({
            "article": article.get('headline', '')[:50],
            "sentiment": sentiment['label'],
            "score": score,
            "confidence": sentiment['score']
        })
    
    # Aggregate
    if sentiments:
        avg_sentiment = np.mean([s['score'] for s in sentiments])
        positive_count = sum(1 for s in sentiments if s['score'] > 0.2)
        negative_count = sum(1 for s in sentiments if s['score'] < -0.2)
        neutral_count = len(sentiments) - positive_count - negative_count
        
        return {
            "sentiments": sentiments,
            "avg_sentiment": avg_sentiment,
            "positive_count": positive_count,
            "negative_count": negative_count,
            "neutral_count": neutral_count
        }
    
    return None

# ============================================================================
# 6️⃣ COMEX GOLD & SILVER ANALYSIS
# ============================================================================

@st.cache_data(ttl=300)
def analyze_comex_metals():
    """Analyze COMEX Gold and Silver futures"""
    metals_data = {}
    
    # Gold Futures (GC=F)
    try:
        gold = yf.Ticker("GC=F")
        gold_hist = gold.history(period="3mo")
        
        if not gold_hist.empty:
            # Calculate technicals
            gold_hist['RSI'] = ta.momentum.RSIIndicator(gold_hist['Close']).rsi()
            macd = ta.trend.MACD(gold_hist['Close'])
            gold_hist['MACD'] = macd.macd()
            gold_hist['MACD_Signal'] = macd.macd_signal()
            
            # Support and Resistance
            recent_high = gold_hist['High'].tail(20).max()
            recent_low = gold_hist['Low'].tail(20).min()
            
            # Trend
            sma_20 = gold_hist['Close'].rolling(20).mean().iloc[-1]
            current_price = gold_hist['Close'].iloc[-1]
            
            if current_price > sma_20 * 1.02:
                trend = "Bullish"
            elif current_price < sma_20 * 0.98:
                trend = "Bearish"
            else:
                trend = "Neutral"
            
            metals_data['gold'] = {
                "data": gold_hist,
                "current_price": current_price,
                "rsi": gold_hist['RSI'].iloc[-1],
                "macd": gold_hist['MACD'].iloc[-1],
                "macd_signal": gold_hist['MACD_Signal'].iloc[-1],
                "resistance": recent_high,
                "support": recent_low,
                "trend": trend,
                "volume": gold_hist['Volume'].iloc[-1]
            }
    except Exception as e:
        st.error(f"Error fetching Gold data: {e}")
    
    # Silver Futures (SI=F)
    try:
        silver = yf.Ticker("SI=F")
        silver_hist = silver.history(period="3mo")
        
        if not silver_hist.empty:
            # Calculate technicals
            silver_hist['RSI'] = ta.momentum.RSIIndicator(silver_hist['Close']).rsi()
            macd = ta.trend.MACD(silver_hist['Close'])
            silver_hist['MACD'] = macd.macd()
            silver_hist['MACD_Signal'] = macd.macd_signal()
            
            # Support and Resistance
            recent_high = silver_hist['High'].tail(20).max()
            recent_low = silver_hist['Low'].tail(20).min()
            
            # Trend
            sma_20 = silver_hist['Close'].rolling(20).mean().iloc[-1]
            current_price = silver_hist['Close'].iloc[-1]
            
            if current_price > sma_20 * 1.02:
                trend = "Bullish"
            elif current_price < sma_20 * 0.98:
                trend = "Bearish"
            else:
                trend = "Neutral"
            
            metals_data['silver'] = {
                "data": silver_hist,
                "current_price": current_price,
                "rsi": silver_hist['RSI'].iloc[-1],
                "macd": silver_hist['MACD'].iloc[-1],
                "macd_signal": silver_hist['MACD_Signal'].iloc[-1],
                "resistance": recent_high,
                "support": recent_low,
                "trend": trend,
                "volume": silver_hist['Volume'].iloc[-1]
            }
    except Exception as e:
        st.error(f"Error fetching Silver data: {e}")
    
    return metals_data

# ============================================================================
# 7️⃣ NEXT-DAY PRICE APPROXIMATION
# ============================================================================

def estimate_next_day_price(hist_data, symbol_name="Asset"):
    """Probabilistic next-day price estimation"""
    if hist_data is None or len(hist_data) < 30:
        return None
    
    # Feature engineering
    df = hist_data.copy()
    df['Returns'] = df['Close'].pct_change()
    df['Volatility'] = df['Returns'].rolling(20).std()
    df['MA_5'] = df['Close'].rolling(5).mean()
    df['MA_20'] = df['Close'].rolling(20).mean()
    df['Volume_MA'] = df['Volume'].rolling(20).mean()
    
    # RSI
    df['RSI'] = ta.momentum.RSIIndicator(df['Close']).rsi()
    
    # Drop NaN
    df = df.dropna()
    
    if len(df) < 20:
        return None
    
    # Prepare features
    features = ['Returns', 'Volatility', 'MA_5', 'MA_20', 'Volume', 'RSI']
    X = df[features].values[:-1]  # All but last
    y = df['Close'].values[1:]    # Shifted by 1
    
    # Train simple model
    model = LinearRegression()
    model.fit(X, y)
    
    # Predict next day
    last_features = df[features].values[-1].reshape(1, -1)
    predicted_price = model.predict(last_features)[0]
    
    # Calculate confidence interval (±1 std)
    predictions = model.predict(X)
    errors = y - predictions
    std_error = np.std(errors)
    
    current_price = df['Close'].iloc[-1]
    price_change_pct = ((predicted_price - current_price) / current_price) * 100
    
    # Determine sentiment
    if price_change_pct > 1:
        direction = "Bullish"
        prob_bullish = min(75, 50 + price_change_pct * 5)
    elif price_change_pct < -1:
        direction = "Bearish"
        prob_bullish = max(25, 50 + price_change_pct * 5)
    else:
        direction = "Neutral"
        prob_bullish = 50
    
    return {
        "current_price": current_price,
        "predicted_price": predicted_price,
        "price_change": predicted_price - current_price,
        "price_change_pct": price_change_pct,
        "lower_bound": predicted_price - std_error,
        "upper_bound": predicted_price + std_error,
        "direction": direction,
        "prob_bullish": prob_bullish,
        "prob_neutral": 100 - abs(prob_bullish - 50) * 2,
        "prob_bearish": 100 - prob_bullish,
        "confidence": max(40, min(80, 70 - abs(price_change_pct) * 2))
    }

def plot_candlestick_forecast(hist_data, forecast, symbol):
    """Plot candlestick with next-day forecast"""
    if hist_data is None or forecast is None:
        return None
    
    # Last 30 days
    df = hist_data.tail(30).copy()
    
    fig = go.Figure()
    
    # Historical candlesticks
    fig.add_trace(go.Candlestick(
        x=df.index,
        open=df['Open'],
        high=df['High'],
        low=df['Low'],
        close=df['Close'],
        name='Historical'
    ))
    
    # Forecast candle (estimated)
    next_date = df.index[-1] + pd.Timedelta(days=1)
    forecast_open = df['Close'].iloc[-1]
    forecast_close = forecast['predicted_price']
    forecast_high = forecast['upper_bound']
    forecast_low = forecast['lower_bound']
    
    fig.add_trace(go.Candlestick(
        x=[next_date],
        open=[forecast_open],
        high=[forecast_high],
        low=[forecast_low],
        close=[forecast_close],
        name='Forecast',
        increasing_line_color='cyan',
        decreasing_line_color='magenta'
    ))
    
    fig.update_layout(
        title=f"{symbol} - Next Day Forecast",
        xaxis_title="Date",
        yaxis_title="Price",
        template="plotly_dark",
        xaxis_rangeslider_visible=False,
        height=500
    )
    
    return fig

# ============================================================================
# 8️⃣ MARKET CRASH DETECTION ENGINE
# ============================================================================

def detect_market_crash(etf_data, news_items, sentiment_analysis):
    """Detect market crash risk"""
    risk_factors = []
    risk_score = 0
    
    # 1. Volatility Spike
    if etf_data and etf_data.get('volatility', 0) > 30:
        risk_factors.append("High Volatility Detected")
        risk_score += 25
    
    # 2. Sharp Drawdown
    if etf_data and etf_data.get('drawdown', 0) < -15:
        risk_factors.append("Severe Drawdown Alert")
        risk_score += 30
    
    # 3. Negative Sentiment
    if sentiment_analysis:
        if sentiment_analysis['avg_sentiment'] < -0.3:
            risk_factors.append("Negative Market Sentiment")
            risk_score += 20
    
    # 4. Fear Keywords in News
    fear_keywords = ['crash', 'panic', 'collapse', 'crisis']
    fear_count = 0
    for article in news_items[:10]:
        text = (article.get('headline', '') + ' ' + article.get('summary', '')).lower()
        if any(keyword in text for keyword in fear_keywords):
            fear_count += 1
    
    if fear_count >= 3:
        risk_factors.append("Fear-Inducing News Headlines")
        risk_score += 25
    
    # Determine Risk Level
    if risk_score >= 60:
        risk_level = "High"
        color = "red"
    elif risk_score >= 35:
        risk_level = "Medium"
        color = "orange"
    else:
        risk_level = "Low"
        color = "green"
    
    return {
        "risk_level": risk_level,
        "risk_score": risk_score,
        "risk_factors": risk_factors,
        "color": color,
        "explanation": f"Market crash risk is {risk_level.lower()} based on {len(risk_factors)} risk factors."
    }

# ============================================================================
# 9️⃣ AI INSIGHT & REASONING ENGINE (LLM)
# ============================================================================

def generate_ai_insights(etf_data, metals_data, news_items, sentiment_analysis, openai_api_key=None):
    """Generate AI-powered market insights using LLM"""
    if not OPENAI_AVAILABLE or not openai_api_key:
        return generate_rule_based_insights(etf_data, metals_data, news_items, sentiment_analysis)
    
    try:
        openai.api_key = openai_api_key
        
        # Prepare context
        context = f"""
        Market Analysis Context:
        
        ETF Performance:
        - Volatility: {etf_data.get('volatility', 'N/A')}%
        - Trend: {etf_data.get('trend', 'N/A')}
        - Total Return: {etf_data.get('total_return', 'N/A')}%
        
        Metals (Gold/Silver):
        - Gold Trend: {metals_data.get('gold', {}).get('trend', 'N/A')}
        - Silver Trend: {metals_data.get('silver', {}).get('trend', 'N/A')}
        
        News Sentiment:
        - Average Sentiment: {sentiment_analysis.get('avg_sentiment', 0) if sentiment_analysis else 'N/A'}
        - Positive Articles: {sentiment_analysis.get('positive_count', 0) if sentiment_analysis else 0}
        - Negative Articles: {sentiment_analysis.get('negative_count', 0) if sentiment_analysis else 0}
        
        Recent Headlines:
        {chr(10).join([f"- {item.get('headline', '')[:100]}" for item in news_items[:5]])}
        
        Provide 3-5 professional bullet insights about:
        1. Market outlook (Bullish/Neutral/Bearish)
        2. Key risks and opportunities
        3. Factors affecting prices
        4. Investment recommendation
        """
        
        response = openai.ChatCompletion.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "You are a senior quantitative analyst providing market insights."},
                {"role": "user", "content": context}
            ],
            max_tokens=500,
            temperature=0.7
        )
        
        insights = response.choices[0].message.content
        
        # Determine outlook
        insights_lower = insights.lower()
        if 'bullish' in insights_lower or 'positive' in insights_lower:
            outlook = "Bullish"
        elif 'bearish' in insights_lower or 'negative' in insights_lower:
            outlook = "Bearish"
        else:
            outlook = "Neutral"
        
        return {
            "insights": insights,
            "outlook": outlook,
            "confidence": "High" if openai_api_key else "Medium"
        }
        
    except Exception as e:
        st.warning(f"OpenAI API error: {e}")
        return generate_rule_based_insights(etf_data, metals_data, news_items, sentiment_analysis)

def generate_rule_based_insights(etf_data, metals_data, news_items, sentiment_analysis):
    """Generate insights using rule-based logic"""
    insights = []
    
    # ETF Analysis
    if etf_data:
        if etf_data.get('trend') == 'Up':
            insights.append("✓ ETF shows strong upward momentum with positive trend")
        elif etf_data.get('trend') == 'Down':
            insights.append("⚠ ETF experiencing downward pressure, caution advised")
        
        if etf_data.get('volatility', 0) > 25:
            insights.append("⚠ High volatility detected - increased risk environment")
    
    # Metals Analysis
    if metals_data:
        gold_trend = metals_data.get('gold', {}).get('trend', 'Neutral')
        if gold_trend == 'Bullish':
            insights.append("✓ Gold showing bullish signals - safe haven demand")
    
    # Sentiment Analysis
    if sentiment_analysis:
        if sentiment_analysis.get('avg_sentiment', 0) > 0.2:
            insights.append("✓ Positive market sentiment supports upside potential")
            outlook = "Bullish"
        elif sentiment_analysis.get('avg_sentiment', 0) < -0.2:
            insights.append("⚠ Negative sentiment may pressure prices lower")
            outlook = "Bearish"
        else:
            outlook = "Neutral"
    else:
        outlook = "Neutral"
    
    # Risk factors
    if etf_data and etf_data.get('drawdown', 0) < -10:
        insights.append("⚠ Significant drawdown observed - recovery phase uncertain")
    
    if not insights:
        insights.append("Market conditions remain mixed with no clear directional bias")
    
    return {
        "insights": "\n".join(insights),
        "outlook": outlook,
        "confidence": "Medium"
    }

# ============================================================================
# 🔟 METALS INVESTMENT RATING MODULE
# ============================================================================

def calculate_metal_rating(metal_data, sentiment_avg, news_items):
    """Calculate investment rating for Gold/Silver"""
    if not metal_data:
        return "Hold", "Insufficient data"
    
    score = 50  # Neutral baseline
    reasons = []
    
    # Technical Score
    rsi = metal_data.get('rsi', 50)
    if rsi < 30:
        score += 15
        reasons.append("RSI oversold (bullish)")
    elif rsi > 70:
        score -= 15
        reasons.append("RSI overbought (bearish)")
    
    # Trend Score
    if metal_data.get('trend') == 'Bullish':
        score += 20
        reasons.append("Strong uptrend")
    elif metal_data.get('trend') == 'Bearish':
        score -= 20
        reasons.append("Downtrend present")
    
    # MACD Score
    macd = metal_data.get('macd', 0)
    macd_signal = metal_data.get('macd_signal', 0)
    if macd > macd_signal:
        score += 10
        reasons.append("MACD bullish crossover")
    else:
        score -= 10
        reasons.append("MACD bearish")
    
    # Sentiment Score
    if sentiment_avg > 0.2:
        score += 15
        reasons.append("Positive market sentiment")
    elif sentiment_avg < -0.2:
        score -= 15
        reasons.append("Negative market sentiment")
    
    # Determine Rating
    if score >= 75:
        rating = "Strong Buy"
    elif score >= 60:
        rating = "Buy"
    elif score >= 40:
        rating = "Hold"
    else:
        rating = "Avoid"
    
    justification = " | ".join(reasons) if reasons else "Mixed signals"
    
    return rating, justification

# ============================================================================
# MAIN DASHBOARD
# ============================================================================

def main():
    st.markdown('<div class="main-header">📊 AI Market Intelligence Platform</div>', unsafe_allow_html=True)
    st.markdown("**Professional-Grade ETF, Metals & Market Analysis (India + Global)**")
    
    # Sidebar Configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # OpenAI API Key
        openai_key = st.text_input("OpenAI API Key (Optional)", type="password", 
                                    help="For AI-powered insights using GPT")
        
        # Region Selection
        region = st.selectbox("Select Region", ["all", "india", "global"])
        
        # Analysis Period
        period = st.selectbox("Analysis Period", ["1mo", "3mo", "6mo", "1y"])
        
        st.markdown("---")
        st.info("💡 **Tip**: This platform provides probabilistic estimates, not guarantees.")
    
    # ========================================================================
    # 1️⃣ ETF SEARCH BAR
    # ========================================================================
    st.header("🔍 ETF Search & Discovery")
    
    search_query = st.text_input("Search ETFs by Name, Symbol, or Category", 
                                  placeholder="e.g., Gold, SPY, Banking...")
    
    etfs = search_etfs(search_query, region)
    
    if etfs:
        st.success(f"Found {len(etfs)} ETFs")
        
        # Display as table
        etf_df = pd.DataFrame([
            {"Symbol": symbol, **info}
            for symbol, info in etfs.items()
        ])
        
        st.dataframe(etf_df, use_container_width=True)
        
        # Select ETF
        selected_symbol = st.selectbox("Select ETF for Analysis", list(etfs.keys()))
        
        if selected_symbol:
            st.markdown("---")
            
            # ================================================================
            # 2️⃣ ETF PRICE & QUANT ANALYSIS
            # ================================================================
            st.header(f"📈 {selected_symbol} - Price & Performance Analysis")
            
            with st.spinner("Fetching ETF data..."):
                etf_data = get_etf_data(selected_symbol, period)
            
            if etf_data:
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Current Price", f"${etf_data['current_price']:.2f}")
                
                with col2:
                    st.metric("Total Return", f"{etf_data['total_return']:.2f}%")
                
                with col3:
                    st.metric("Volatility", f"{etf_data['volatility']:.2f}%")
                
                with col4:
                    trend_color = "🟢" if etf_data['trend'] == 'Up' else "🔴" if etf_data['trend'] == 'Down' else "🟡"
                    st.metric("Trend", f"{trend_color} {etf_data['trend']}")
                
                # Price Chart
                fig = plot_etf_chart(etf_data['data'], selected_symbol)
                st.plotly_chart(fig, use_container_width=True)
                
                # ============================================================
                # 3️⃣ ETF COMPOSITION & HOLDINGS
                # ============================================================
                st.subheader("📊 ETF Composition & Holdings")
                
                holdings = get_etf_holdings(selected_symbol)
                
                if 'error' not in holdings:
                    if 'info' in holdings:
                        info_df = pd.DataFrame([holdings['info']])
                        st.dataframe(info_df.T, use_container_width=True)
                    
                    if 'sectors' in holdings and holdings['sectors']:
                        sector_df = pd.DataFrame(list(holdings['sectors'].items()), 
                                                columns=['Sector', 'Weight'])
                        fig_pie = px.pie(sector_df, names='Sector', values='Weight', 
                                        title='Sector Allocation')
                        st.plotly_chart(fig_pie, use_container_width=True)
                else:
                    st.info("Detailed holdings data not available for this ETF")
            else:
                st.error("Could not fetch ETF data")
    
    st.markdown("---")
    
    # ========================================================================
    # 4️⃣ GLOBAL + POLITICAL NEWS ENGINE
    # ========================================================================
    st.header("🌍 Global & Political News Feed")
    
    with st.spinner("Fetching worldwide news..."):
        news_items = get_global_news()
    
    if news_items:
        st.success(f"Loaded {len(news_items)} news articles")
        
        # Display news
        for i, article in enumerate(news_items[:10]):
            with st.expander(f"{article.get('source', 'Unknown')} - {article.get('headline', 'No title')[:80]}..."):
                st.write(f"**Published:** {article.get('published', 'Unknown')}")
                st.write(article.get('summary', 'No summary available'))
                if article.get('link'):
                    st.markdown(f"[Read Full Article]({article['link']})")
    else:
        st.warning("No news available")
    
    st.markdown("---")
    
    # ========================================================================
    # 5️⃣ SENTIMENT & MACRO IMPACT ENGINE
    # ========================================================================
    st.header("📊 Sentiment & Macro Risk Analysis")
    
    with st.spinner("Analyzing news sentiment..."):
        sentiment_analysis = analyze_news_sentiment(news_items)
        macro_risk = calculate_macro_risk(news_items)
    
    if sentiment_analysis:
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Avg Sentiment", f"{sentiment_analysis['avg_sentiment']:.2f}")
        
        with col2:
            st.metric("Positive News", sentiment_analysis['positive_count'], 
                     delta_color="normal")
        
        with col3:
            st.metric("Negative News", sentiment_analysis['negative_count'], 
                     delta_color="inverse")
        
        with col4:
            st.metric("Macro Risk Index", f"{macro_risk:.0f}/100")
        
        # Sentiment Distribution
        sentiment_counts = {
            'Positive': sentiment_analysis['positive_count'],
            'Neutral': sentiment_analysis['neutral_count'],
            'Negative': sentiment_analysis['negative_count']
        }
        
        fig_sent = px.bar(x=list(sentiment_counts.keys()), y=list(sentiment_counts.values()),
                         labels={'x': 'Sentiment', 'y': 'Count'},
                         title='News Sentiment Distribution',
                         color=list(sentiment_counts.keys()),
                         color_discrete_map={'Positive': 'green', 'Neutral': 'gray', 'Negative': 'red'})
        st.plotly_chart(fig_sent, use_container_width=True)
    
    st.markdown("---")
    
    # ========================================================================
    # 6️⃣ COMEX GOLD & SILVER ANALYSIS
    # ========================================================================
    st.header("🥇 COMEX Gold & Silver Analysis")
    
    with st.spinner("Analyzing precious metals..."):
        metals_data = analyze_comex_metals()
    
    if metals_data:
        tab1, tab2 = st.tabs(["Gold", "Silver"])
        
        with tab1:
            if 'gold' in metals_data:
                gold = metals_data['gold']
                
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Gold Price", f"${gold['current_price']:.2f}")
                
                with col2:
                    st.metric("RSI", f"{gold['rsi']:.1f}")
                
                with col3:
                    st.metric("Trend", gold['trend'])
                
                with col4:
                    st.metric("Support", f"${gold['support']:.2f}")
                
                # Candlestick Chart
                fig_gold = go.Figure(data=[go.Candlestick(
                    x=gold['data'].tail(30).index,
                    open=gold['data'].tail(30)['Open'],
                    high=gold['data'].tail(30)['High'],
                    low=gold['data'].tail(30)['Low'],
                    close=gold['data'].tail(30)['Close']
                )])
                fig_gold.update_layout(title="Gold Futures (GC=F) - Last 30 Days",
                                      xaxis_rangeslider_visible=False,
                                      template="plotly_dark",
                                      height=400)
                st.plotly_chart(fig_gold, use_container_width=True)
            else:
                st.warning("Gold data unavailable")
        
        with tab2:
            if 'silver' in metals_data:
                silver = metals_data['silver']
                
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Silver Price", f"${silver['current_price']:.2f}")
                
                with col2:
                    st.metric("RSI", f"{silver['rsi']:.1f}")
                
                with col3:
                    st.metric("Trend", silver['trend'])
                
                with col4:
                    st.metric("Support", f"${silver['support']:.2f}")
                
                # Candlestick Chart
                fig_silver = go.Figure(data=[go.Candlestick(
                    x=silver['data'].tail(30).index,
                    open=silver['data'].tail(30)['Open'],
                    high=silver['data'].tail(30)['High'],
                    low=silver['data'].tail(30)['Low'],
                    close=silver['data'].tail(30)['Close']
                )])
                fig_silver.update_layout(title="Silver Futures (SI=F) - Last 30 Days",
                                        xaxis_rangeslider_visible=False,
                                        template="plotly_dark",
                                        height=400)
                st.plotly_chart(fig_silver, use_container_width=True)
            else:
                st.warning("Silver data unavailable")
    
    st.markdown("---")
    
    # ========================================================================
    # 7️⃣ NEXT-DAY PRICE APPROXIMATION
    # ========================================================================
    st.header("🔮 Next-Day Price Forecast (Probabilistic)")
    
    forecast_tabs = st.tabs(["ETF Forecast", "Gold Forecast", "Silver Forecast"])
    
    with forecast_tabs[0]:
        if etf_data and etf_data.get('data') is not None:
            with st.spinner("Generating ETF forecast..."):
                forecast = estimate_next_day_price(etf_data['data'], selected_symbol)
            
            if forecast:
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Current Price", f"${forecast['current_price']:.2f}")
                
                with col2:
                    st.metric("Predicted Price", f"${forecast['predicted_price']:.2f}",
                             delta=f"{forecast['price_change_pct']:.2f}%")
                
                with col3:
                    st.metric("Direction", forecast['direction'])
                
                # Probability bars
                prob_df = pd.DataFrame({
                    'Outcome': ['Bullish', 'Neutral', 'Bearish'],
                    'Probability': [forecast['prob_bullish'], 
                                   forecast['prob_neutral'], 
                                   forecast['prob_bearish']]
                })
                
                fig_prob = px.bar(prob_df, x='Outcome', y='Probability',
                                 title='Next-Day Probability Distribution',
                                 color='Outcome',
                                 color_discrete_map={'Bullish': 'green', 
                                                    'Neutral': 'gray', 
                                                    'Bearish': 'red'})
                st.plotly_chart(fig_prob, use_container_width=True)
                
                st.info(f"⚠️ Confidence: {forecast['confidence']:.0f}% | " 
                       f"Range: ${forecast['lower_bound']:.2f} - ${forecast['upper_bound']:.2f}")
    
    with forecast_tabs[1]:
        if 'gold' in metals_data:
            with st.spinner("Generating Gold forecast..."):
                gold_forecast = estimate_next_day_price(metals_data['gold']['data'], "Gold")
            
            if gold_forecast:
                fig_gold_forecast = plot_candlestick_forecast(
                    metals_data['gold']['data'], 
                    gold_forecast, 
                    "Gold (GC=F)"
                )
                if fig_gold_forecast:
                    st.plotly_chart(fig_gold_forecast, use_container_width=True)
                
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Predicted Gold", f"${gold_forecast['predicted_price']:.2f}",
                             delta=f"{gold_forecast['price_change_pct']:.2f}%")
                with col2:
                    st.metric("Direction", gold_forecast['direction'])
    
    with forecast_tabs[2]:
        if 'silver' in metals_data:
            with st.spinner("Generating Silver forecast..."):
                silver_forecast = estimate_next_day_price(metals_data['silver']['data'], "Silver")
            
            if silver_forecast:
                fig_silver_forecast = plot_candlestick_forecast(
                    metals_data['silver']['data'], 
                    silver_forecast, 
                    "Silver (SI=F)"
                )
                if fig_silver_forecast:
                    st.plotly_chart(fig_silver_forecast, use_container_width=True)
                
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Predicted Silver", f"${silver_forecast['predicted_price']:.2f}",
                             delta=f"{silver_forecast['price_change_pct']:.2f}%")
                with col2:
                    st.metric("Direction", silver_forecast['direction'])
    
    st.markdown("---")
    
    # ========================================================================
    # 8️⃣ MARKET CRASH DETECTION ENGINE
    # ========================================================================
    st.header("⚠️ Market Crash Risk Detection")
    
    crash_analysis = detect_market_crash(etf_data, news_items, sentiment_analysis)
    
    if crash_analysis['risk_level'] == 'High':
        st.markdown(f'<div class="crash-alert">🚨 HIGH CRASH RISK DETECTED 🚨</div>', 
                   unsafe_allow_html=True)
    elif crash_analysis['risk_level'] == 'Medium':
        st.warning(f"⚠️ Medium Crash Risk - Score: {crash_analysis['risk_score']}/100")
    else:
        st.success(f"✅ Low Crash Risk - Score: {crash_analysis['risk_score']}/100")
    
    st.write("**Risk Factors Identified:**")
    if crash_analysis['risk_factors']:
        for factor in crash_analysis['risk_factors']:
            st.write(f"- {factor}")
    else:
        st.write("- No significant risk factors detected")
    
    st.info(crash_analysis['explanation'])
    
    st.markdown("---")
    
    # ========================================================================
    # 9️⃣ AI INSIGHT & REASONING ENGINE
    # ========================================================================
    st.header("🤖 AI-Powered Market Insights")
    
    with st.spinner("Generating AI insights..."):
        ai_insights = generate_ai_insights(etf_data, metals_data, news_items, 
                                          sentiment_analysis, openai_key)
    
    if ai_insights:
        outlook = ai_insights['outlook']
        
        if outlook == "Bullish":
            st.success(f"📈 **Market Outlook: {outlook}**")
        elif outlook == "Bearish":
            st.error(f"📉 **Market Outlook: {outlook}**")
        else:
            st.info(f"➡️ **Market Outlook: {outlook}**")
        
        st.markdown("**Key Insights:**")
        st.write(ai_insights['insights'])
        
        st.caption(f"Confidence Level: {ai_insights.get('confidence', 'Medium')}")
    
    st.markdown("---")
    
    # ========================================================================
    # 🔟 METALS INVESTMENT RATING
    # ========================================================================
    st.header("⭐ Metals Investment Rating (Today)")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🥇 Gold Rating")
        if 'gold' in metals_data:
            sentiment_avg = sentiment_analysis.get('avg_sentiment', 0) if sentiment_analysis else 0
            gold_rating, gold_justification = calculate_metal_rating(
                metals_data['gold'], sentiment_avg, news_items
            )
            
            if gold_rating == "Strong Buy":
                st.success(f"**Rating: {gold_rating}** 🚀")
            elif gold_rating == "Buy":
                st.success(f"**Rating: {gold_rating}** ✅")
            elif gold_rating == "Hold":
                st.warning(f"**Rating: {gold_rating}** ⏸️")
            else:
                st.error(f"**Rating: {gold_rating}** ❌")
            
            st.write(f"**Justification:** {gold_justification}")
        else:
            st.info("Gold data unavailable")
    
    with col2:
        st.subheader("🥈 Silver Rating")
        if 'silver' in metals_data:
            sentiment_avg = sentiment_analysis.get('avg_sentiment', 0) if sentiment_analysis else 0
            silver_rating, silver_justification = calculate_metal_rating(
                metals_data['silver'], sentiment_avg, news_items
            )
            
            if silver_rating == "Strong Buy":
                st.success(f"**Rating: {silver_rating}** 🚀")
            elif silver_rating == "Buy":
                st.success(f"**Rating: {silver_rating}** ✅")
            elif silver_rating == "Hold":
                st.warning(f"**Rating: {silver_rating}** ⏸️")
            else:
                st.error(f"**Rating: {silver_rating}** ❌")
            
            st.write(f"**Justification:** {silver_justification}")
        else:
            st.info("Silver data unavailable")
    
    # Footer
    st.markdown("---")
    st.caption("⚠️ Disclaimer: This platform provides probabilistic analysis for research purposes only. "
              "Not financial advice. Past performance does not guarantee future results.")
    st.caption("🔧 Built with: Streamlit • yfinance • FinBERT • OpenAI • Technical Analysis")

if __name__ == "__main__":
    main()
