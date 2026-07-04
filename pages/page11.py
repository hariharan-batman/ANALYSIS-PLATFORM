"""
🌍 AI-Powered ETF, Metals & Market Intelligence Platform (India-Focused)
===========================================================================

REQUIRED PACKAGES:
pip install streamlit yfinance stocknews pandas numpy plotly ta scikit-learn openai requests feedparser beautifulsoup4
"""

import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import requests
import feedparser
from textblob import TextBlob
import ta
from sklearn.linear_model import LinearRegression
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="AI Market Intelligence", page_icon="🌍", layout="wide")

# =============================================================================
# SESSION STATE INITIALIZATION
# =============================================================================

if 'market_cache' not in st.session_state:
    st.session_state.market_cache = {}

if 'crash_alerts' not in st.session_state:
    st.session_state.crash_alerts = []

if 'openai_api_key' not in st.session_state:
    st.session_state.openai_api_key = ""

# =============================================================================
# ETF DATABASE (INDIA + GLOBAL)
# =============================================================================

INDIAN_ETFS = {
    "NIFTYBEES.NS": {"name": "Nippon India ETF Nifty BeES", "category": "Index", "country": "India"},
    "JUNIORBEES.NS": {"name": "Nippon India ETF Junior BeES", "category": "Index", "country": "India"},
    "GOLDBEES.NS": {"name": "Nippon India ETF Gold BeES", "category": "Commodity", "country": "India"},
    "SILVERBEES.NS": {"name": "Nippon India ETF Silver BeES", "category": "Commodity", "country": "India"},
    "LIQUIDBEES.NS": {"name": "Nippon India ETF Liquid BeES", "category": "Debt", "country": "India"},
    "BANKBEES.NS": {"name": "Nippon India ETF Bank BeES", "category": "Sectoral", "country": "India"},
    "ITBEES.NS": {"name": "Nippon India ETF IT BeES", "category": "Sectoral", "country": "India"},
    "PSUBNKBEES.NS": {"name": "Nippon India ETF PSU Bank BeES", "category": "Sectoral", "country": "India"},
}

GLOBAL_ETFS = {
    "SPY": {"name": "SPDR S&P 500 ETF", "category": "Index", "country": "USA"},
    "QQQ": {"name": "Invesco QQQ Trust", "category": "Technology", "country": "USA"},
    "DIA": {"name": "SPDR Dow Jones Industrial Average ETF", "category": "Index", "country": "USA"},
    "IWM": {"name": "iShares Russell 2000 ETF", "category": "Small Cap", "country": "USA"},
    "GLD": {"name": "SPDR Gold Shares", "category": "Commodity", "country": "USA"},
    "SLV": {"name": "iShares Silver Trust", "category": "Commodity", "country": "USA"},
    "USO": {"name": "United States Oil Fund", "category": "Commodity", "country": "USA"},
    "EFA": {"name": "iShares MSCI EAFE ETF", "category": "International", "country": "Global"},
    "EEM": {"name": "iShares MSCI Emerging Markets ETF", "category": "Emerging", "country": "Global"},
    "VTI": {"name": "Vanguard Total Stock Market ETF", "category": "Index", "country": "USA"},
    "ARKK": {"name": "ARK Innovation ETF", "category": "Innovation", "country": "USA"},
}

ALL_ETFS = {**INDIAN_ETFS, **GLOBAL_ETFS}

# COMEX Metals Tickers
COMEX_METALS = {
    "GC=F": {"name": "Gold Futures", "symbol": "GC", "market": "COMEX"},
    "SI=F": {"name": "Silver Futures", "symbol": "SI", "market": "COMEX"},
}

# =============================================================================
# 1. ETF SEARCH & DISCOVERY MODULE
# =============================================================================

def search_etfs(query):
    """
    Searches ETFs by name, symbol, or country
    Returns: list of matching ETFs
    """
    query = query.lower()
    results = []
    
    for ticker, info in ALL_ETFS.items():
        if (query in ticker.lower() or 
            query in info['name'].lower() or 
            query in info['category'].lower() or
            query in info['country'].lower()):
            results.append({
                'ticker': ticker,
                'name': info['name'],
                'category': info['category'],
                'country': info['country']
            })
    
    return results

# =============================================================================
# 2. ETF PRICE & QUANT ANALYSIS MODULE
# =============================================================================

@st.cache_data(ttl=3600)
def get_etf_data(ticker, period="6mo"):
    """
    Fetches ETF price data and calculates quantitative metrics
    """
    try:
        etf = yf.Ticker(ticker)
        df = etf.history(period=period)
        
        if df.empty:
            return None
        
        # Calculate metrics
        current_price = df['Close'].iloc[-1]
        start_price = df['Close'].iloc[0]
        total_return = ((current_price - start_price) / start_price) * 100
        
        # Daily returns
        df['Daily_Return'] = df['Close'].pct_change()
        avg_return = df['Daily_Return'].mean() * 100
        volatility = df['Daily_Return'].std() * np.sqrt(252) * 100
        
        # Sharpe Ratio
        sharpe = (df['Daily_Return'].mean() / df['Daily_Return'].std()) * np.sqrt(252) if df['Daily_Return'].std() > 0 else 0
        
        # Max Drawdown
        cumulative = (1 + df['Daily_Return']).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        max_drawdown = drawdown.min() * 100
        
        # Trend Analysis
        df['SMA_20'] = df['Close'].rolling(20).mean()
        df['SMA_50'] = df['Close'].rolling(50).mean()
        
        if len(df) >= 50:
            if df['Close'].iloc[-1] > df['SMA_20'].iloc[-1] > df['SMA_50'].iloc[-1]:
                trend = "UPTREND"
            elif df['Close'].iloc[-1] < df['SMA_20'].iloc[-1] < df['SMA_50'].iloc[-1]:
                trend = "DOWNTREND"
            else:
                trend = "SIDEWAYS"
        else:
            trend = "INSUFFICIENT_DATA"
        
        # Technical Indicators
        try:
            df['RSI'] = ta.momentum.RSIIndicator(df['Close'], window=14).rsi()
            macd = ta.trend.MACD(df['Close'])
            df['MACD'] = macd.macd()
            df['MACD_Signal'] = macd.macd_signal()
        except:
            pass
        
        return {
            'ticker': ticker,
            'current_price': current_price,
            'total_return': total_return,
            'avg_return': avg_return,
            'volatility': volatility,
            'sharpe_ratio': sharpe,
            'max_drawdown': max_drawdown,
            'trend': trend,
            'df': df,
            'info': etf.info
        }
    except Exception as e:
        st.error(f"Error fetching ETF data: {e}")
        return None

# =============================================================================
# 3. GLOBAL + POLITICAL NEWS ENGINE
# =============================================================================

@st.cache_data(ttl=1800)
def get_global_news():
    """
    Fetches global financial and political news from multiple RSS feeds
    """
    news_feeds = [
        {"name": "Reuters Business", "url": "https://www.reutersagency.com/feed/?taxonomy=best-topics&post_type=best"},
        {"name": "CNBC World", "url": "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=15839069"},
        {"name": "Economic Times", "url": "https://economictimes.indiatimes.com/rssfeedstopstories.cms"},
        {"name": "Bloomberg Markets", "url": "https://www.bloomberg.com/feed/podcast/etf-report"},
    ]
    
    all_articles = []
    
    for feed in news_feeds:
        try:
            parsed = feedparser.parse(feed['url'])
            for entry in parsed.entries[:10]:
                all_articles.append({
                    'title': entry.get('title', ''),
                    'source': feed['name'],
                    'link': entry.get('link', ''),
                    'published': entry.get('published', ''),
                    'summary': entry.get('summary', '')[:300] if entry.get('summary') else ''
                })
        except Exception as e:
            continue
    
    # Add Yahoo Finance news as fallback
    try:
        tickers = ["^GSPC", "^IXIC", "^DJI", "^NSEI"]
        for ticker in tickers:
            etf = yf.Ticker(ticker)
            for article in etf.news[:5]:
                all_articles.append({
                    'title': article.get('title', ''),
                    'source': article.get('publisher', 'Yahoo Finance'),
                    'link': article.get('link', ''),
                    'published': datetime.fromtimestamp(article.get('providerPublishTime', 0)).strftime('%Y-%m-%d %H:%M'),
                    'summary': article.get('summary', '')[:300]
                })
    except:
        pass
    
    return all_articles[:50]  # Return top 50

# =============================================================================
# 4. SENTIMENT & MACRO IMPACT ENGINE
# =============================================================================

def analyze_sentiment_advanced(text):
    """
    Advanced sentiment analysis with financial context
    """
    try:
        blob = TextBlob(text)
        polarity = blob.sentiment.polarity
        
        # Financial keywords impact
        bullish_keywords = ['growth', 'surge', 'rally', 'gain', 'profit', 'positive', 'strong', 'beat']
        bearish_keywords = ['fall', 'drop', 'crash', 'loss', 'negative', 'weak', 'miss', 'decline']
        
        text_lower = text.lower()
        bullish_count = sum(1 for word in bullish_keywords if word in text_lower)
        bearish_count = sum(1 for word in bearish_keywords if word in text_lower)
        
        # Adjust polarity based on keywords
        keyword_adjustment = (bullish_count - bearish_count) * 0.1
        adjusted_polarity = np.clip(polarity + keyword_adjustment, -1, 1)
        
        # Classify
        if adjusted_polarity > 0.15:
            sentiment = "POSITIVE"
            emoji = "🟢"
        elif adjusted_polarity < -0.15:
            sentiment = "NEGATIVE"
            emoji = "🔴"
        else:
            sentiment = "NEUTRAL"
            emoji = "⚪"
        
        score = ((adjusted_polarity + 1) / 2) * 100
        
        # Detect macro risk keywords
        macro_risk_keywords = ['war', 'inflation', 'recession', 'crisis', 'crash', 'collapse', 'fear']
        macro_risk_score = sum(1 for word in macro_risk_keywords if word in text_lower) * 20
        
        # Commodity impact
        commodity_keywords = ['gold', 'silver', 'oil', 'commodity', 'metal']
        commodity_impact = any(word in text_lower for word in commodity_keywords)
        
        return {
            'sentiment': sentiment,
            'polarity': adjusted_polarity,
            'score': score,
            'emoji': emoji,
            'macro_risk_score': min(macro_risk_score, 100),
            'commodity_impact': commodity_impact
        }
    except:
        return {
            'sentiment': 'UNKNOWN',
            'polarity': 0,
            'score': 50,
            'emoji': '⚪',
            'macro_risk_score': 0,
            'commodity_impact': False
        }

def analyze_news_sentiment_bulk(articles):
    """
    Analyzes sentiment for multiple articles
    """
    analyzed = []
    sentiment_scores = []
    macro_risks = []
    commodity_articles = []
    
    for article in articles:
        text = f"{article['title']} {article.get('summary', '')}"
        sentiment = analyze_sentiment_advanced(text)
        
        article['sentiment'] = sentiment
        analyzed.append(article)
        sentiment_scores.append(sentiment['score'])
        macro_risks.append(sentiment['macro_risk_score'])
        
        if sentiment['commodity_impact']:
            commodity_articles.append(article)
    
    avg_sentiment = np.mean(sentiment_scores) if sentiment_scores else 50
    avg_macro_risk = np.mean(macro_risks) if macro_risks else 0
    
    return analyzed, avg_sentiment, avg_macro_risk, commodity_articles

# =============================================================================
# 5. COMEX GOLD & SILVER ANALYSIS
# =============================================================================

@st.cache_data(ttl=1800)
def analyze_comex_metal(ticker):
    """
    Analyzes COMEX gold/silver futures with technical indicators
    """
    try:
        metal = yf.Ticker(ticker)
        df = metal.history(period="3mo", interval="1d")
        
        if df.empty:
            return None
        
        # Current data
        current_price = df['Close'].iloc[-1]
        prev_close = df['Close'].iloc[-2]
        change = ((current_price - prev_close) / prev_close) * 100
        
        # Volume analysis
        avg_volume = df['Volume'].mean()
        current_volume = df['Volume'].iloc[-1]
        volume_ratio = (current_volume / avg_volume) if avg_volume > 0 else 1
        
        # Technical Indicators
        df['RSI'] = ta.momentum.RSIIndicator(df['Close'], window=14).rsi()
        macd = ta.trend.MACD(df['Close'])
        df['MACD'] = macd.macd()
        df['MACD_Signal'] = macd.macd_signal()
        
        # Bollinger Bands
        bb = ta.volatility.BollingerBands(df['Close'], window=20)
        df['BB_Upper'] = bb.bollinger_hband()
        df['BB_Lower'] = bb.bollinger_lband()
        df['BB_Mid'] = bb.bollinger_mavg()
        
        # Support & Resistance
        recent_high = df['High'].tail(50).max()
        recent_low = df['Low'].tail(50).min()
        
        # Trend strength
        df['SMA_20'] = df['Close'].rolling(20).mean()
        df['SMA_50'] = df['Close'].rolling(50).mean()
        
        if current_price > df['SMA_20'].iloc[-1] > df['SMA_50'].iloc[-1]:
            trend = "STRONG_BULLISH"
        elif current_price > df['SMA_20'].iloc[-1]:
            trend = "BULLISH"
        elif current_price < df['SMA_20'].iloc[-1] < df['SMA_50'].iloc[-1]:
            trend = "STRONG_BEARISH"
        elif current_price < df['SMA_20'].iloc[-1]:
            trend = "BEARISH"
        else:
            trend = "NEUTRAL"
        
        current_rsi = df['RSI'].iloc[-1]
        current_macd = df['MACD'].iloc[-1]
        current_macd_signal = df['MACD_Signal'].iloc[-1]
        
        return {
            'ticker': ticker,
            'name': COMEX_METALS[ticker]['name'],
            'current_price': current_price,
            'change': change,
            'volume': current_volume,
            'volume_ratio': volume_ratio,
            'rsi': current_rsi,
            'macd': current_macd,
            'macd_signal': current_macd_signal,
            'resistance': recent_high,
            'support': recent_low,
            'trend': trend,
            'df': df
        }
    except Exception as e:
        st.error(f"Error analyzing COMEX: {e}")
        return None

# =============================================================================
# 6. NEXT-DAY PRICE APPROXIMATION (PROBABILISTIC)
# =============================================================================

def estimate_next_day_price(df, metal_data):
    """
    Estimates next-day price range using technical analysis and ML
    DISCLAIMER: This is probabilistic estimation, not exact prediction
    """
    try:
        # Use last 30 days for modeling
        recent = df.tail(30).copy()
        
        # Features: RSI, MACD, Volume, Price momentum
        X = []
        y = []
        
        for i in range(10, len(recent)-1):
            features = [
                recent['RSI'].iloc[i] if 'RSI' in recent.columns else 50,
                recent['MACD'].iloc[i] if 'MACD' in recent.columns else 0,
                recent['Volume'].iloc[i] / recent['Volume'].mean(),
                (recent['Close'].iloc[i] - recent['Close'].iloc[i-5]) / recent['Close'].iloc[i-5]
            ]
            X.append(features)
            y.append(recent['Close'].iloc[i+1])
        
        if len(X) < 5:
            # Fallback: simple momentum-based estimate
            momentum = (df['Close'].iloc[-1] - df['Close'].iloc[-5]) / df['Close'].iloc[-5]
            estimated_price = df['Close'].iloc[-1] * (1 + momentum * 0.3)
            
            return {
                'estimated_price': estimated_price,
                'price_range_low': estimated_price * 0.98,
                'price_range_high': estimated_price * 1.02,
                'expected_change': (estimated_price - df['Close'].iloc[-1]) / df['Close'].iloc[-1] * 100,
                'confidence': 'LOW',
                'method': 'Momentum-based'
            }
        
        # Train simple linear regression
        model = LinearRegression()
        model.fit(X, y)
        
        # Predict next day
        last_features = [
            recent['RSI'].iloc[-1] if 'RSI' in recent.columns else 50,
            recent['MACD'].iloc[-1] if 'MACD' in recent.columns else 0,
            recent['Volume'].iloc[-1] / recent['Volume'].mean(),
            (recent['Close'].iloc[-1] - recent['Close'].iloc[-6]) / recent['Close'].iloc[-6]
        ]
        
        predicted_price = model.predict([last_features])[0]
        
        # Calculate uncertainty range (based on historical volatility)
        volatility = df['Close'].pct_change().std()
        price_range_low = predicted_price * (1 - volatility * 1.5)
        price_range_high = predicted_price * (1 + volatility * 1.5)
        
        expected_change = ((predicted_price - df['Close'].iloc[-1]) / df['Close'].iloc[-1]) * 100
        
        # Determine probability
        if expected_change > 1:
            probability = "BULLISH"
        elif expected_change < -1:
            probability = "BEARISH"
        else:
            probability = "NEUTRAL"
        
        return {
            'estimated_price': predicted_price,
            'price_range_low': price_range_low,
            'price_range_high': price_range_high,
            'expected_change': expected_change,
            'probability': probability,
            'confidence': 'MEDIUM',
            'method': 'ML Linear Regression'
        }
        
    except Exception as e:
        # Fallback
        return {
            'estimated_price': df['Close'].iloc[-1],
            'price_range_low': df['Close'].iloc[-1] * 0.98,
            'price_range_high': df['Close'].iloc[-1] * 1.02,
            'expected_change': 0,
            'probability': 'NEUTRAL',
            'confidence': 'VERY_LOW',
            'method': 'Fallback'
        }

# =============================================================================
# 7. MARKET CRASH DETECTION ENGINE
# =============================================================================

def detect_market_crash_risk(etf_data, news_sentiment, macro_risk):
    """
    Detects potential market crash risk based on multiple factors
    """
    risk_score = 0
    risk_factors = []
    
    # Factor 1: Volatility Spike
    if etf_data and etf_data['volatility'] > 30:
        risk_score += 25
        risk_factors.append(f"High volatility: {etf_data['volatility']:.1f}%")
    
    # Factor 2: Severe Drawdown
    if etf_data and etf_data['max_drawdown'] < -15:
        risk_score += 20
        risk_factors.append(f"Significant drawdown: {etf_data['max_drawdown']:.1f}%")
    
    # Factor 3: Negative Sentiment
    if news_sentiment < 35:
        risk_score += 20
        risk_factors.append(f"Negative news sentiment: {news_sentiment:.0f}/100")
    
    # Factor 4: Macro Risk
    if macro_risk > 40:
        risk_score += 25
        risk_factors.append(f"High macro risk detected: {macro_risk:.0f}/100")
    
    # Factor 5: Technical Breakdown
    if etf_data and etf_data['trend'] == "DOWNTREND":
        risk_score += 10
        risk_factors.append("Technical downtrend confirmed")
    
    # Classify risk
    if risk_score >= 60:
        risk_level = "HIGH"
        color = "🔴"
    elif risk_score >= 35:
        risk_level = "MEDIUM"
        color = "🟠"
    else:
        risk_level = "LOW"
        color = "🟢"
    
    return {
        'risk_level': risk_level,
        'risk_score': min(risk_score, 100),
        'risk_factors': risk_factors,
        'color': color
    }

# =============================================================================
# 8. AI INSIGHT GENERATOR (OPENAI)
# =============================================================================

def generate_ai_market_insights(etf_ticker, etf_data, metals_data, news_articles, sentiment, api_key):
    """
    Generates AI-powered market insights using OpenAI (if available)
    """
    
    # Prepare context
    context = f"""
    Market Analysis Context:
    
    ETF: {etf_ticker}
    Current Price: ${etf_data['current_price']:.2f}
    Total Return: {etf_data['total_return']:.2f}%
    Trend: {etf_data['trend']}
    Volatility: {etf_data['volatility']:.2f}%
    
    COMEX Gold: ${metals_data['GC=F']['current_price']:.2f} ({metals_data['GC=F']['trend']})
    COMEX Silver: ${metals_data['SI=F']['current_price']:.2f} ({metals_data['SI=F']['trend']})
    
    News Sentiment: {sentiment:.1f}/100
    
    Recent Headlines:
    """
    
    for i, article in enumerate(news_articles[:5], 1):
        context += f"\n{i}. [{article['sentiment']['sentiment']}] {article['title']}"
    
    insights = {
        'summary': '',
        'key_points': [],
        'outlook': 'NEUTRAL',
        'risks': [],
        'opportunities': [],
        'confidence': 'MEDIUM'
    }
    
    # Try OpenAI if API key provided
    if api_key and len(api_key) > 20:
        try:
            import openai
            openai.api_key = api_key
            
            prompt = f"""You are a senior financial analyst. Analyze this market data:

{context}

Provide:
1. Executive summary (2 sentences)
2. 3 key insights
3. Market outlook (BULLISH/NEUTRAL/BEARISH)
4. 2 risks and 2 opportunities

Be professional and concise."""

            response = openai.ChatCompletion.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "You are a professional financial market analyst."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=600,
                temperature=0.7
            )
            
            ai_text = response.choices[0].message.content
            insights['summary'] = ai_text[:400]
            insights['key_points'] = [line.strip() for line in ai_text.split('\n') if line.strip().startswith(('-', '•', '1.', '2.', '3.'))][:3]
            
            if 'bullish' in ai_text.lower():
                insights['outlook'] = 'BULLISH'
            elif 'bearish' in ai_text.lower():
                insights['outlook'] = 'BEARISH'
            
            insights['confidence'] = 'HIGH'
            return insights
            
        except Exception as e:
            st.warning(f"OpenAI API error: {e}. Using rule-based analysis.")
    
    # Rule-based insights (fallback)
    insights['summary'] = f"{etf_ticker} shows {etf_data['trend'].lower()} trend with {etf_data['volatility']:.1f}% volatility. "
    
    if sentiment > 65:
        insights['summary'] += "Strong positive news sentiment supports bullish outlook."
        insights['outlook'] = 'BULLISH'
    elif sentiment < 35:
        insights['summary'] += "Negative news sentiment indicates caution."
        insights['outlook'] = 'BEARISH'
    else:
        insights['summary'] += "Mixed signals suggest neutral positioning."
    
    # Key points
    insights['key_points'] = [
        f"Trend direction: {etf_data['trend']}",
        f"News sentiment: {sentiment:.0f}/100 ({['Negative', 'Neutral', 'Positive'][int(sentiment/35)]})",
        f"Gold {metals_data['GC=F']['trend'].lower()}, Silver {metals_data['SI=F']['trend'].lower()}"
    ]
    
    # Risks
    insights['risks'] = [
        f"Volatility at {etf_data['volatility']:.1f}%",
        "Global macro uncertainty"
    ]
    
    # Opportunities
    insights['opportunities'] = [
        "Metals showing strength" if metals_data['GC=F']['change'] > 0 else "Potential metals entry",
        "Diversification across asset classes"
    ]
    
    return insights

# =============================================================================
# 9. INVESTMENT RATING MODULE
# =============================================================================

def generate_investment_rating(metal_data, sentiment, news_commodity_focus):
    """
    Generates investment rating for metals
    """
    score = 50  # Start neutral
    
    # Technical factors
    if metal_data['trend'] in ['STRONG_BULLISH', 'BULLISH']:
        score += 20
    elif metal_data['trend'] in ['STRONG_BEARISH', 'BEARISH']:
        score -= 20
    
    # RSI
    if 30 < metal_data['rsi'] < 70:
        score += 10
    elif metal_data['rsi'] > 75:
        score -= 15
    elif metal_data['rsi'] < 25:
        score += 15
    
    # MACD
    if metal_data['macd'] > metal_data['macd_signal']:
        score += 10
    else:
        score -= 10
    
    # Sentiment
    if sentiment > 60:
        score += 15
    elif sentiment < 40:
        score -= 15
    
    # Commodity news focus
    if news_commodity_focus:
        score += 5
    
    # Volume
    if metal_data['volume_ratio'] > 1.5:
        score += 10
    
    # Classify
    if score >= 70:
        rating = "STRONG BUY"
        color = "🟢"
    elif score >= 55:
        rating = "BUY"
        color = "🟢"
    elif score >= 45:
        rating = "HOLD"
        color = "⚪"
    else:
        rating = "AVOID"
        color = "🔴"
    
    return {
        'rating': rating,
        'score': score,
        'color': color
    }

# =============================================================================
# MAIN STREAMLIT APP
# =============================================================================

st.title("🌍 AI-Powered ETF, Metals & Market Intelligence Platform")
st.caption("**India-Focused | COMEX Metals | Global News | AI Insights**")

# =============================================================================
# SIDEBAR CONFIGURATION
# =============================================================================

with st.sidebar:
    st.header("⚙️ Configuration")
    
    # OpenAI API Key
    st.subheader("🔑 AI Enhancement")
    openai_key = st.text_input(
        "OpenAI API Key (Optional)",
        type="password",
        value=st.session_state.openai_api_key
    )
    if openai_key:
        st.session_state.openai_api_key = openai_key
        st.success("✅ AI insights enabled")
    else:
        st.info("ℹ️ Rule-based analysis")
    
    st.markdown("---")
    
    # Market filters
    st.subheader("🌐 Market Filters")
    market_filter = st.radio(
        "Select Market",
        ["All Markets", "India Only", "Global Only", "Commodities Only"]
    )
    
    st.markdown("---")
    st.caption("**Data Sources:**")
    st.caption("• Yahoo Finance")
    st.caption("• COMEX")
    st.caption("• Global News Feeds")
    st.caption("• TextBlob + OpenAI")

# =============================================================================
# 1. ETF SEARCH BAR
# =============================================================================

st.markdown("---")
st.subheader("🔍 ETF Search & Discovery")

col1, col2 = st.columns([3, 1])

with col1:
    search_query = st.text_input(
        "Search by Name, Symbol, Category, or Country",
        placeholder="e.g., Gold, SPY, India, Technology",
        help="Type to search across all ETFs"
    )

with col2:
    st.write("")
    st.write("")
    search_button = st.button("🔍 SEARCH", use_container_width=True)

# Display search results or popular ETFs
if search_query or search_button:
    results = search_etfs(search_query if search_query else "")
    
    if results:
        st.success(f"Found {len(results)} ETFs")
        
        # Display as table
        results_df = pd.DataFrame(results)
        st.dataframe(results_df, use_container_width=True)
        
        # Select ETF for analysis
        selected_ticker = st.selectbox(
            "Select ETF to Analyze",
            options=[r['ticker'] for r in results],
            format_func=lambda x: f"{x} - {next(r['name'] for r in results if r['ticker'] == x)}"
        )
    else:
        st.warning("No ETFs found. Try different keywords.")
        selected_ticker = "SPY"
else:
    st.info("💡 Popular ETFs: SPY, QQQ, GLD, SLV, NIFTYBEES.NS, GOLDBEES.NS")
    
    # Show popular ETFs by category
    with st.expander("📌 Browse Popular ETFs"):
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Indian ETFs:**")
            for ticker, info in list(INDIAN_ETFS.items())[:5]:
                st.write(f"• {ticker} - {info['name']}")
        
        with col2:
            st.write("**Global ETFs:**")
            for ticker, info in list(GLOBAL_ETFS.items())[:5]:
                st.write(f"• {ticker} - {info['name']}")
    
    selected_ticker = st.selectbox(
        "Quick Select Popular ETF",
        options=list(ALL_ETFS.keys()),
        format_func=lambda x: f"{x} - {ALL_ETFS[x]['name']}"
    )

# =============================================================================
# MAIN ANALYSIS
# =============================================================================

if st.button("⚡ ANALYZE MARKET", type="primary", use_container_width=True):
    
    with st.spinner("🔍 Analyzing markets, metals, and news..."):
        
        # Fetch all data
        etf_data = get_etf_data(selected_ticker)
        global_news = get_global_news()
        
        # COMEX metals
        gold_data = analyze_comex_metal("GC=F")
        silver_data = analyze_comex_metal("SI=F")
        metals_data = {
            'GC=F': gold_data,
            'SI=F': silver_data
        }
        
        if not etf_data:
            st.error(f"Unable to fetch data for {selected_ticker}")
            st.stop()
        
        # Analyze news sentiment
        analyzed_news, avg_sentiment, macro_risk, commodity_news = analyze_news_sentiment_bulk(global_news)
        
        # Market crash detection
        crash_risk = detect_market_crash_risk(etf_data, avg_sentiment, macro_risk)
        
        # AI Insights
        ai_insights = generate_ai_market_insights(
            selected_ticker,
            etf_data,
            metals_data,
            analyzed_news,
            avg_sentiment,
            st.session_state.openai_api_key
        )
        
        # Investment ratings for metals
        gold_rating = generate_investment_rating(gold_data, avg_sentiment, len(commodity_news) > 5)
        silver_rating = generate_investment_rating(silver_data, avg_sentiment, len(commodity_news) > 5)
    
    # =============================================================================
    # DISPLAY: HEADER & METRICS
    # =============================================================================
    
    st.markdown("---")
    st.title(f"{selected_ticker}")
    st.caption(ALL_ETFS[selected_ticker]['name'])
    
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric("Price", f"${etf_data['current_price']:.2f}")
    
    with col2:
        st.metric("Return", f"{etf_data['total_return']:.2f}%")
    
    with col3:
        st.metric("Volatility", f"{etf_data['volatility']:.1f}%")
    
    with col4:
        st.metric("Trend", etf_data['trend'])
    
    with col5:
        outlook_emoji = {"BULLISH": "🟢", "BEARISH": "🔴", "NEUTRAL": "⚪"}
        st.metric("AI Outlook", f"{outlook_emoji.get(ai_insights['outlook'], '⚪')} {ai_insights['outlook']}")
    
    # =============================================================================
    # DISPLAY: MARKET CRASH ALERT
    # =============================================================================
    
    st.markdown("---")
    st.subheader("🚨 Market Crash Risk Alert")
    
    col1, col2 = st.columns([1, 3])
    
    with col1:
        st.metric("Risk Level", f"{crash_risk['color']} {crash_risk['risk_level']}")
        st.metric("Risk Score", f"{crash_risk['risk_score']}/100")
    
    with col2:
        if crash_risk['risk_factors']:
            st.warning("**Risk Factors Detected:**")
            for factor in crash_risk['risk_factors']:
                st.write(f"• {factor}")
        else:
            st.success("✅ No significant crash risk detected")
    
    # =============================================================================
    # DISPLAY: ETF PRICE CHART
    # =============================================================================
    
    st.markdown("---")
    st.subheader("📈 ETF Price Performance")
    
    fig_etf = go.Figure()
    
    fig_etf.add_trace(go.Candlestick(
        x=etf_data['df'].index,
        open=etf_data['df']['Open'],
        high=etf_data['df']['High'],
        low=etf_data['df']['Low'],
        close=etf_data['df']['Close'],
        name='Price'
    ))
    
    fig_etf.update_layout(
        title=f"{selected_ticker} Price Chart",
        yaxis_title="Price ($)",
        xaxis_title="Date",
        template="plotly_dark",
        height=500
    )
    
    st.plotly_chart(fig_etf, use_container_width=True)
    
    # =============================================================================
    # DISPLAY: COMEX METALS ANALYSIS
    # =============================================================================
    
    st.markdown("---")
    st.subheader("🥇 COMEX Gold & Silver Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("### Gold Futures (GC=F)")
        
        col_g1, col_g2, col_g3 = st.columns(3)
        with col_g1:
            st.metric("Price", f"${gold_data['current_price']:.2f}", f"{gold_data['change']:.2f}%")
        with col_g2:
            st.metric("RSI", f"{gold_data['rsi']:.1f}")
        with col_g3:
            st.metric("Trend", gold_data['trend'])
        
        st.write(f"**Support:** ${gold_data['support']:.2f} | **Resistance:** ${gold_data['resistance']:.2f}")
        
        # Gold next-day estimate
        gold_next_day = estimate_next_day_price(gold_data['df'], gold_data)
        
        st.info(f"""
        **📊 Next Day Approximation:**
        - Estimated Price: ${gold_next_day['estimated_price']:.2f}
        - Range: ${gold_next_day['price_range_low']:.2f} - ${gold_next_day['price_range_high']:.2f}
        - Expected Change: {gold_next_day['expected_change']:.2f}%
        - Probability: {gold_next_day.get('probability', 'N/A')}
        
        ⚠️ This is probabilistic estimation, not guaranteed prediction
        """)
        
        # Investment Rating
        st.success(f"""
        **Investment Rating: {gold_rating['color']} {gold_rating['rating']}**
        Score: {gold_rating['score']}/100
        """)
    
    with col2:
        st.write("### Silver Futures (SI=F)")
        
        col_s1, col_s2, col_s3 = st.columns(3)
        with col_s1:
            st.metric("Price", f"${silver_data['current_price']:.2f}", f"{silver_data['change']:.2f}%")
        with col_s2:
            st.metric("RSI", f"{silver_data['rsi']:.1f}")
        with col_s3:
            st.metric("Trend", silver_data['trend'])
        
        st.write(f"**Support:** ${silver_data['support']:.2f} | **Resistance:** ${silver_data['resistance']:.2f}")
        
        # Silver next-day estimate
        silver_next_day = estimate_next_day_price(silver_data['df'], silver_data)
        
        st.info(f"""
        **📊 Next Day Approximation:**
        - Estimated Price: ${silver_next_day['estimated_price']:.2f}
        - Range: ${silver_next_day['price_range_low']:.2f} - ${silver_next_day['price_range_high']:.2f}
        - Expected Change: {silver_next_day['expected_change']:.2f}%
        - Probability: {silver_next_day.get('probability', 'N/A')}
        
        ⚠️ This is probabilistic estimation, not guaranteed prediction
        """)
        
        # Investment Rating
        st.success(f"""
        **Investment Rating: {silver_rating['color']} {silver_rating['rating']}**
        Score: {silver_rating['score']}/100
        """)
    
    # Gold & Silver Charts
    col1, col2 = st.columns(2)
    
    with col1:
        fig_gold = go.Figure()
        fig_gold.add_trace(go.Candlestick(
            x=gold_data['df'].index,
            open=gold_data['df']['Open'],
            high=gold_data['df']['High'],
            low=gold_data['df']['Low'],
            close=gold_data['df']['Close'],
            name='Gold'
        ))
        fig_gold.update_layout(title="Gold Futures Chart", template="plotly_dark", height=400)
        st.plotly_chart(fig_gold, use_container_width=True)
    
    with col2:
        fig_silver = go.Figure()
        fig_silver.add_trace(go.Candlestick(
            x=silver_data['df'].index,
            open=silver_data['df']['Open'],
            high=silver_data['df']['High'],
            low=silver_data['df']['Low'],
            close=silver_data['df']['Close'],
            name='Silver'
        ))
        fig_silver.update_layout(title="Silver Futures Chart", template="plotly_dark", height=400)
        st.plotly_chart(fig_silver, use_container_width=True)
    
    # =============================================================================
    # DISPLAY: AI INSIGHTS
    # =============================================================================
    
    st.markdown("---")
    st.subheader("🧠 AI-Generated Market Insights")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.info(f"**Executive Summary:**\n\n{ai_insights['summary']}")
        
        if ai_insights['key_points']:
            st.write("**Key Insights:**")
            for point in ai_insights['key_points']:
                st.write(f"• {point}")
    
    with col2:
        outlook_colors = {
            'BULLISH': '#28a745',
            'BEARISH': '#dc3545',
            'NEUTRAL': '#6c757d'
        }
        
        st.markdown(f"""
        <div style="background-color: {outlook_colors.get(ai_insights['outlook'], '#6c757d')}; 
                    padding: 30px; 
                    border-radius: 15px; 
                    text-align: center;">
            <h1 style="color: white; margin: 0;">{ai_insights['outlook']}</h1>
            <p style="color: white; margin: 10px 0;">Confidence: {ai_insights['confidence']}</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.write("")
        
        with st.expander("⚠️ Risks"):
            for risk in ai_insights['risks']:
                st.write(f"• {risk}")
        
        with st.expander("✅ Opportunities"):
            for opp in ai_insights['opportunities']:
                st.write(f"• {opp}")
    
    # =============================================================================
    # DISPLAY: GLOBAL NEWS & SENTIMENT
    # =============================================================================
    
    st.markdown("---")
    st.subheader("📰 Global Financial & Political News")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        sentiment_emoji = "🟢" if avg_sentiment > 60 else "🔴" if avg_sentiment < 40 else "⚪"
        st.metric("Avg Sentiment", f"{sentiment_emoji} {avg_sentiment:.0f}/100")
    
    with col2:
        risk_emoji = "🔴" if macro_risk > 60 else "🟠" if macro_risk > 30 else "🟢"
        st.metric("Macro Risk", f"{risk_emoji} {macro_risk:.0f}/100")
    
    with col3:
        st.metric("Commodity Focus", f"{len(commodity_news)} articles")
    
    # Sentiment Distribution
    sentiment_counts = {
        'Positive': len([a for a in analyzed_news if a['sentiment']['sentiment'] == 'POSITIVE']),
        'Neutral': len([a for a in analyzed_news if a['sentiment']['sentiment'] == 'NEUTRAL']),
        'Negative': len([a for a in analyzed_news if a['sentiment']['sentiment'] == 'NEGATIVE'])
    }
    
    fig_sent = go.Figure(data=[go.Pie(
        labels=list(sentiment_counts.keys()),
        values=list(sentiment_counts.values()),
        marker=dict(colors=['#28a745', '#6c757d', '#dc3545']),
        hole=0.4
    )])
    fig_sent.update_layout(title="News Sentiment Distribution", template="plotly_dark", height=300)
    st.plotly_chart(fig_sent, use_container_width=True)
    
    # News Feed
    st.markdown("---")
    st.subheader("📑 Latest News Articles")
    
    tab1, tab2, tab3 = st.tabs(["All News", "Commodity Focus", "High Risk"])
    
    with tab1:
        for i, article in enumerate(analyzed_news[:20], 1):
            with st.container():
                col1, col2 = st.columns([4, 1])
                
                with col1:
                    st.markdown(f"**{i}. {article['title']}**")
                    st.caption(f"📰 {article['source']} | 📅 {article.get('published', 'N/A')}")
                
                with col2:
                    st.metric("Sentiment", f"{article['sentiment']['emoji']} {article['sentiment']['score']:.0f}")
                
                if article.get('summary'):
                    with st.expander("Read more"):
                        st.write(article['summary'])
                
                st.markdown("---")
    
    with tab2:
        if commodity_news:
            for i, article in enumerate(commodity_news[:10], 1):
                st.markdown(f"**{i}. {article['title']}**")
                st.caption(f"📰 {article['source']} | Sentiment: {article['sentiment']['emoji']} {article['sentiment']['score']:.0f}")
                st.markdown("---")
        else:
            st.info("No commodity-focused news found")
    
    with tab3:
        high_risk_news = [a for a in analyzed_news if a['sentiment']['macro_risk_score'] > 40]
        if high_risk_news:
            for i, article in enumerate(high_risk_news[:10], 1):
                st.markdown(f"**{i}. {article['title']}**")
                st.caption(f"📰 {article['source']} | Risk: 🔴 {article['sentiment']['macro_risk_score']}")
                st.markdown("---")
        else:
            st.success("✅ No high-risk news detected")

# =============================================================================
# FOOTER
# =============================================================================

st.markdown("---")
st.markdown("""
### 🌍 Platform Features

**✅ ETF Intelligence:**
- Search by name, symbol, category, country
- India + Global coverage
- Price, returns, volatility, trend analysis

**✅ COMEX Metals:**
- Gold & Silver futures tracking
- Technical indicators (RSI, MACD, BB)
- Next-day price approximation (probabilistic)
- Investment ratings

**✅ Global News Engine:**
- Multi-source RSS feeds (Reuters, CNBC, Bloomberg, ET)
- Financial + Political news
- Real-time updates

**✅ Sentiment & Risk:**
- Financial sentiment scoring
- Macro risk detection
- Commodity impact analysis
- Market crash risk alerts

**✅ AI Insights:**
- OpenAI-powered analysis (optional)
- Rule-based fallback
- Confidence-weighted outlook
- Risk/opportunity identification

---

**Disclaimer:** This platform provides analytical tools and probabilistic estimates. It is NOT financial advice. 
Next-day price approximations are for research purposes only and do not guarantee actual outcomes.

**Data Sources:** Yahoo Finance, COMEX, Global News Feeds, TextBlob, OpenAI
""")

st.caption("🛠️ Built with Streamlit, yfinance, ta, TextBlob, and OpenAI")
