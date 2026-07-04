"""
🧠 AI-Powered ETF News Reader & Analyzer
========================================

REQUIRED PACKAGES:
pip install streamlit yfinance stocknews pandas numpy plotly openai requests textblob

NOTE: For OpenAI insights, you need an API key. Set it in the sidebar or use free sentiment analysis.
"""

import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import requests
from textblob import TextBlob
import json

st.set_page_config(page_title="AI ETF News Analyzer", page_icon="🧠", layout="wide")

# =============================================================================
# SESSION STATE INITIALIZATION
# =============================================================================

if 'analyzed_etfs' not in st.session_state:
    st.session_state.analyzed_etfs = []

if 'news_cache' not in st.session_state:
    st.session_state.news_cache = {}

if 'openai_api_key' not in st.session_state:
    st.session_state.openai_api_key = ""

# =============================================================================
# POPULAR ETF UNIVERSE
# =============================================================================

POPULAR_ETFS = {
    "Broad Market": ["SPY", "VOO", "IVV", "QQQ", "DIA", "IWM"],
    "Technology": ["XLK", "VGT", "ARKK", "SOXX", "IGV"],
    "Financial": ["XLF", "VFH", "KRE", "IAI"],
    "Healthcare": ["XLV", "VHT", "IBB", "IHI"],
    "Energy": ["XLE", "VDE", "IYE", "XOP"],
    "Consumer": ["XLY", "XLP", "VCR", "VDC"],
    "Materials": ["XLB", "VAW", "IYM"],
    "Industrials": ["XLI", "VIS", "IYJ"],
    "Real Estate": ["XLRE", "VNQ", "IYR"],
    "Utilities": ["XLU", "VPU", "IDU"],
    "International": ["EFA", "VEA", "EEM", "VWO", "FXI"],
    "Bonds": ["AGG", "BND", "TLT", "IEF", "HYG"],
    "Gold/Commodities": ["GLD", "SLV", "USO", "DBC"],
    "Thematic": ["ARKQ", "ARKG", "ARKF", "TAN", "ICLN", "LIT"]
}

# =============================================================================
# 1. ETF DATA MODULE
# =============================================================================

@st.cache_data(ttl=3600)
def get_etf_data(ticker, period="1y"):
    """
    Fetches ETF price data and calculates performance metrics
    Returns: dict with price data, returns, volatility, and dataframe
    """
    try:
        etf = yf.Ticker(ticker)
        
        # Get historical data
        df = etf.history(period=period)
        
        if df.empty:
            return None
        
        # Calculate metrics
        current_price = df['Close'].iloc[-1]
        start_price = df['Close'].iloc[0]
        total_return = ((current_price - start_price) / start_price) * 100
        
        # Daily returns
        df['Daily_Return'] = df['Close'].pct_change()
        avg_daily_return = df['Daily_Return'].mean() * 100
        volatility = df['Daily_Return'].std() * np.sqrt(252) * 100  # Annualized
        
        # Sharpe Ratio (simplified, assuming 0% risk-free rate)
        sharpe = (df['Daily_Return'].mean() / df['Daily_Return'].std()) * np.sqrt(252) if df['Daily_Return'].std() > 0 else 0
        
        # Max Drawdown
        cumulative = (1 + df['Daily_Return']).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        max_drawdown = drawdown.min() * 100
        
        # Get ETF info
        info = etf.info
        
        return {
            'ticker': ticker,
            'name': info.get('longName', ticker),
            'current_price': current_price,
            'total_return': total_return,
            'avg_daily_return': avg_daily_return,
            'volatility': volatility,
            'sharpe_ratio': sharpe,
            'max_drawdown': max_drawdown,
            'volume': df['Volume'].iloc[-1],
            'avg_volume': df['Volume'].mean(),
            'df': df,
            'info': info
        }
        
    except Exception as e:
        st.error(f"Error fetching ETF data: {e}")
        return None

# =============================================================================
# 2. ETF METADATA & HOLDINGS ANALYZER
# =============================================================================

def get_etf_holdings(ticker):
    """
    Attempts to fetch ETF holdings and sector allocation
    Returns: dict with holdings and sectors
    """
    try:
        etf = yf.Ticker(ticker)
        info = etf.info
        
        # Try to get sector weights (not all ETFs have this)
        holdings_data = {
            'category': info.get('category', 'N/A'),
            'fund_family': info.get('fundFamily', 'N/A'),
            'total_assets': info.get('totalAssets', 0),
            'ytd_return': info.get('ytdReturn', 0),
            'expense_ratio': info.get('annualReportExpenseRatio', 0),
            'sectors': {},
            'top_holdings': []
        }
        
        # Extract sector weights if available
        sector_keys = ['sectorWeightings', 'holdings']
        for key in sector_keys:
            if key in info and info[key]:
                holdings_data['sectors'] = info[key]
                break
        
        return holdings_data
        
    except Exception as e:
        return {
            'category': 'N/A',
            'fund_family': 'N/A',
            'total_assets': 0,
            'ytd_return': 0,
            'expense_ratio': 0,
            'sectors': {},
            'top_holdings': []
        }

# =============================================================================
# 3. NEWS READER MODULE
# =============================================================================

@st.cache_data(ttl=1800)  # Cache for 30 minutes
def get_etf_news(ticker):
    """
    Fetches financial news related to ETF using multiple sources
    Returns: list of news articles
    """
    news_articles = []
    
    try:
        # Method 1: Yahoo Finance News
        etf = yf.Ticker(ticker)
        yf_news = etf.news
        
        for article in yf_news[:15]:  # Top 15 articles
            news_articles.append({
                'title': article.get('title', ''),
                'publisher': article.get('publisher', 'Unknown'),
                'link': article.get('link', ''),
                'published': datetime.fromtimestamp(article.get('providerPublishTime', 0)),
                'summary': article.get('summary', ''),
                'source': 'Yahoo Finance'
            })
    except Exception as e:
        st.warning(f"Yahoo Finance news unavailable: {e}")
    
    try:
        # Method 2: NewsAPI (requires API key - optional)
        # This is a placeholder for NewsAPI integration
        # You would need to sign up at https://newsapi.org/
        pass
    except:
        pass
    
    # If no news found, add a default message
    if not news_articles:
        news_articles.append({
            'title': f'No recent news found for {ticker}',
            'publisher': 'System',
            'link': '',
            'published': datetime.now(),
            'summary': 'Consider checking major financial news sites manually.',
            'source': 'System'
        })
    
    return news_articles

# =============================================================================
# 4. SENTIMENT ANALYSIS ENGINE
# =============================================================================

def analyze_sentiment(text):
    """
    Analyzes sentiment of text using TextBlob (financial context)
    Returns: dict with sentiment score, polarity, and classification
    """
    try:
        blob = TextBlob(text)
        polarity = blob.sentiment.polarity  # -1 to 1
        
        # Classify sentiment
        if polarity > 0.1:
            sentiment = "POSITIVE"
            emoji = "🟢"
        elif polarity < -0.1:
            sentiment = "NEGATIVE"
            emoji = "🔴"
        else:
            sentiment = "NEUTRAL"
            emoji = "⚪"
        
        # Convert to 0-100 scale
        score = ((polarity + 1) / 2) * 100
        
        return {
            'sentiment': sentiment,
            'polarity': polarity,
            'score': score,
            'emoji': emoji,
            'confidence': abs(polarity)
        }
    except Exception as e:
        return {
            'sentiment': 'UNKNOWN',
            'polarity': 0,
            'score': 50,
            'emoji': '⚪',
            'confidence': 0
        }

def analyze_news_sentiment(news_articles):
    """
    Analyzes sentiment for all news articles
    Returns: list of articles with sentiment + aggregate metrics
    """
    analyzed_articles = []
    sentiment_scores = []
    
    for article in news_articles:
        # Analyze title + summary
        text = f"{article['title']} {article.get('summary', '')}"
        sentiment = analyze_sentiment(text)
        
        article['sentiment'] = sentiment
        analyzed_articles.append(article)
        sentiment_scores.append(sentiment['score'])
    
    # Calculate aggregate sentiment
    if sentiment_scores:
        avg_sentiment = np.mean(sentiment_scores)
        sentiment_distribution = {
            'positive': len([s for s in sentiment_scores if s > 60]),
            'neutral': len([s for s in sentiment_scores if 40 <= s <= 60]),
            'negative': len([s for s in sentiment_scores if s < 40])
        }
    else:
        avg_sentiment = 50
        sentiment_distribution = {'positive': 0, 'neutral': 0, 'negative': 0}
    
    return analyzed_articles, avg_sentiment, sentiment_distribution

# =============================================================================
# 5. AI INSIGHT GENERATOR (LLM)
# =============================================================================

def generate_ai_insights(ticker, etf_data, news_articles, avg_sentiment, api_key=None):
    """
    Generates AI-powered insights using OpenAI API (if available)
    Otherwise, generates rule-based insights
    Returns: dict with insights and outlook
    """
    
    # Prepare context
    context = f"""
    ETF: {ticker} ({etf_data['name']})
    Current Price: ${etf_data['current_price']:.2f}
    Total Return ({etf_data['df'].index[0].strftime('%Y-%m-%d')} to now): {etf_data['total_return']:.2f}%
    Volatility (Annualized): {etf_data['volatility']:.2f}%
    Sharpe Ratio: {etf_data['sharpe_ratio']:.2f}
    Max Drawdown: {etf_data['max_drawdown']:.2f}%
    
    Recent News Sentiment: {avg_sentiment:.1f}/100
    
    Top 5 Headlines:
    """
    
    for i, article in enumerate(news_articles[:5], 1):
        sentiment_label = article['sentiment']['sentiment']
        context += f"\n{i}. [{sentiment_label}] {article['title']}"
    
    insights = {
        'summary': '',
        'key_points': [],
        'outlook': 'NEUTRAL',
        'confidence': 'MEDIUM',
        'risks': [],
        'opportunities': []
    }
    
    # Check if OpenAI API is available
    if api_key and len(api_key) > 20:
        try:
            import openai
            openai.api_key = api_key
            
            prompt = f"""You are a senior financial analyst. Analyze the following ETF data and news sentiment:

{context}

Provide a professional analysis with:
1. A 2-sentence executive summary
2. 3 key insights (bullet points)
3. Market outlook (BULLISH/NEUTRAL/BEARISH)
4. 2 risks and 2 opportunities

Be concise and actionable."""

            response = openai.ChatCompletion.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "You are a professional financial analyst specializing in ETF analysis."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=500,
                temperature=0.7
            )
            
            ai_response = response.choices[0].message.content
            
            # Parse response (simplified)
            insights['summary'] = ai_response[:300]
            insights['key_points'] = [line for line in ai_response.split('\n') if line.strip().startswith(('-', '•', '1.', '2.', '3.'))][:3]
            
            # Determine outlook from response
            if 'bullish' in ai_response.lower():
                insights['outlook'] = 'BULLISH'
            elif 'bearish' in ai_response.lower():
                insights['outlook'] = 'BEARISH'
            
            insights['confidence'] = 'HIGH'
            
        except Exception as e:
            st.warning(f"OpenAI API error: {e}. Using rule-based analysis.")
            api_key = None
    
    # Rule-based insights (fallback or default)
    if not api_key or len(api_key) < 20:
        # Generate rule-based insights
        insights['summary'] = f"{ticker} shows {etf_data['total_return']:.1f}% return with {etf_data['volatility']:.1f}% volatility. "
        
        if avg_sentiment > 65:
            insights['summary'] += "News sentiment is strongly positive, suggesting favorable market perception."
            insights['outlook'] = 'BULLISH'
        elif avg_sentiment < 35:
            insights['summary'] += "News sentiment is negative, indicating market concerns."
            insights['outlook'] = 'BEARISH'
        else:
            insights['summary'] += "News sentiment is neutral, suggesting market indecision."
            insights['outlook'] = 'NEUTRAL'
        
        # Key points
        insights['key_points'] = []
        
        if etf_data['sharpe_ratio'] > 1.5:
            insights['key_points'].append(f"Strong risk-adjusted returns (Sharpe: {etf_data['sharpe_ratio']:.2f})")
        elif etf_data['sharpe_ratio'] < 0.5:
            insights['key_points'].append(f"Weak risk-adjusted returns (Sharpe: {etf_data['sharpe_ratio']:.2f})")
        
        if etf_data['volatility'] > 25:
            insights['key_points'].append(f"High volatility ({etf_data['volatility']:.1f}%) - suitable for risk-tolerant investors")
        elif etf_data['volatility'] < 15:
            insights['key_points'].append(f"Low volatility ({etf_data['volatility']:.1f}%) - defensive characteristics")
        
        if etf_data['max_drawdown'] < -20:
            insights['key_points'].append(f"Significant drawdown risk ({etf_data['max_drawdown']:.1f}%)")
        
        if avg_sentiment > 60:
            insights['key_points'].append("Positive news momentum may support prices")
        elif avg_sentiment < 40:
            insights['key_points'].append("Negative news sentiment may pressure prices")
        
        # Risks
        insights['risks'] = [
            f"Historical max drawdown: {etf_data['max_drawdown']:.1f}%",
            f"Volatility: {etf_data['volatility']:.1f}% annualized"
        ]
        
        # Opportunities
        if etf_data['total_return'] > 10:
            insights['opportunities'] = [
                "Strong momentum trend",
                "Positive sentiment environment"
            ]
        else:
            insights['opportunities'] = [
                "Potential value entry point",
                "Contrarian opportunity if fundamentals strong"
            ]
        
        insights['confidence'] = 'MEDIUM'
    
    return insights

# =============================================================================
# MAIN STREAMLIT APP
# =============================================================================

st.title("🧠 AI-Powered ETF News Reader & Analyzer")
st.caption("**Quantitative Analysis + Real-Time News + AI Sentiment Intelligence**")

# =============================================================================
# SIDEBAR CONFIGURATION
# =============================================================================

with st.sidebar:
    st.header("⚙️ Configuration")
    
    # OpenAI API Key (optional)
    st.subheader("🔑 AI Enhancement (Optional)")
    openai_key = st.text_input(
        "OpenAI API Key", 
        type="password",
        value=st.session_state.openai_api_key,
        help="Enter your OpenAI API key for enhanced AI insights. Leave blank for rule-based analysis."
    )
    if openai_key:
        st.session_state.openai_api_key = openai_key
        st.success("✅ AI insights enabled")
    else:
        st.info("ℹ️ Using rule-based analysis")
    
    st.markdown("---")
    
    # Analysis period
    st.subheader("📊 Analysis Settings")
    period = st.selectbox(
        "Historical Data Period",
        ["1mo", "3mo", "6mo", "1y", "2y", "5y"],
        index=3,
        help="Period for price history and performance metrics"
    )
    
    show_raw_news = st.checkbox("Show Full Articles", value=False)
    show_technical = st.checkbox("Show Technical Indicators", value=True)
    
    st.markdown("---")
    st.caption("**Data Sources:**")
    st.caption("• Yahoo Finance (prices)")
    st.caption("• TextBlob (sentiment)")
    st.caption("• OpenAI (insights)")

# =============================================================================
# MAIN INTERFACE
# =============================================================================

# ETF Selector
st.markdown("---")
st.subheader("🎯 Select ETF to Analyze")

col1, col2 = st.columns([3, 1])

with col1:
    ticker_input = st.text_input(
        "Enter ETF Ticker",
        value="SPY",
        help="Enter any ETF ticker (e.g., SPY, QQQ, ARKK)"
    ).upper()

with col2:
    st.write("")
    st.write("")
    analyze_button = st.button("🔍 ANALYZE", type="primary", use_container_width=True)

# Popular ETF quick select
with st.expander("📌 Quick Select Popular ETFs"):
    for category, tickers in POPULAR_ETFS.items():
        st.write(f"**{category}:** {', '.join(tickers)}")

# =============================================================================
# ANALYSIS EXECUTION
# =============================================================================

if analyze_button or ticker_input:
    
    ticker = ticker_input.strip()
    
    if not ticker:
        st.warning("⚠️ Please enter an ETF ticker")
        st.stop()
    
    with st.spinner(f"🔍 Analyzing {ticker}..."):
        
        # 1. Fetch ETF Data
        etf_data = get_etf_data(ticker, period=period)
        
        if not etf_data:
            st.error(f"❌ Unable to fetch data for {ticker}. Please check the ticker symbol.")
            st.stop()
        
        # 2. Fetch News
        news_articles = get_etf_news(ticker)
        
        # 3. Analyze Sentiment
        analyzed_news, avg_sentiment, sentiment_dist = analyze_news_sentiment(news_articles)
        
        # 4. Generate AI Insights
        ai_insights = generate_ai_insights(
            ticker, 
            etf_data, 
            analyzed_news, 
            avg_sentiment, 
            st.session_state.openai_api_key
        )
        
        # Store in session
        st.session_state.analyzed_etfs.append({
            'ticker': ticker,
            'timestamp': datetime.now(),
            'data': etf_data
        })
    
    # =============================================================================
    # DISPLAY: HEADER & KEY METRICS
    # =============================================================================
    
    st.markdown("---")
    
    col1, col2, col3 = st.columns([2, 1, 1])
    
    with col1:
        st.title(f"{ticker}")
        st.caption(etf_data['name'])
    
    with col2:
        outlook_color = {
            'BULLISH': '🟢',
            'BEARISH': '🔴',
            'NEUTRAL': '⚪'
        }
        st.metric("AI Outlook", f"{outlook_color.get(ai_insights['outlook'], '⚪')} {ai_insights['outlook']}")
    
    with col3:
        sentiment_emoji = "🟢" if avg_sentiment > 60 else "🔴" if avg_sentiment < 40 else "⚪"
        st.metric("News Sentiment", f"{sentiment_emoji} {avg_sentiment:.0f}/100")
    
    # Key Performance Metrics
    st.markdown("---")
    st.subheader("📊 Performance Metrics")
    
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric("Current Price", f"${etf_data['current_price']:.2f}")
    
    with col2:
        return_color = "normal" if etf_data['total_return'] >= 0 else "inverse"
        st.metric("Total Return", f"{etf_data['total_return']:.2f}%", delta=f"{etf_data['avg_daily_return']:.3f}% daily")
    
    with col3:
        vol_color = "inverse" if etf_data['volatility'] > 25 else "normal"
        st.metric("Volatility", f"{etf_data['volatility']:.2f}%")
    
    with col4:
        sharpe_color = "normal" if etf_data['sharpe_ratio'] > 1 else "inverse"
        st.metric("Sharpe Ratio", f"{etf_data['sharpe_ratio']:.2f}")
    
    with col5:
        st.metric("Max Drawdown", f"{etf_data['max_drawdown']:.2f}%")
    
    # =============================================================================
    # DISPLAY: AI INSIGHTS PANEL
    # =============================================================================
    
    st.markdown("---")
    st.subheader("🧠 AI-Generated Insights")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.info(f"**Executive Summary:**\n\n{ai_insights['summary']}")
        
        if ai_insights['key_points']:
            st.write("**Key Insights:**")
            for point in ai_insights['key_points']:
                st.write(f"• {point}")
    
    with col2:
        # Outlook badge
        outlook_colors = {
            'BULLISH': '#28a745',
            'BEARISH': '#dc3545',
            'NEUTRAL': '#6c757d'
        }
        
        st.markdown(f"""
        <div style="background-color: {outlook_colors.get(ai_insights['outlook'], '#6c757d')}; 
                    padding: 20px; 
                    border-radius: 10px; 
                    text-align: center;">
            <h2 style="color: white; margin: 0;">{ai_insights['outlook']}</h2>
            <p style="color: white; margin: 5px 0;">Confidence: {ai_insights['confidence']}</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.write("")
        
        # Risks & Opportunities
        with st.expander("⚠️ Risks"):
            for risk in ai_insights['risks']:
                st.write(f"• {risk}")
        
        with st.expander("✅ Opportunities"):
            for opp in ai_insights['opportunities']:
                st.write(f"• {opp}")
    
    # =============================================================================
    # DISPLAY: PRICE CHART
    # =============================================================================
    
    st.markdown("---")
    st.subheader("📈 Price History & Performance")
    
    # Create price chart
    fig = go.Figure()
    
    # Price line
    fig.add_trace(go.Scatter(
        x=etf_data['df'].index,
        y=etf_data['df']['Close'],
        mode='lines',
        name='Close Price',
        line=dict(color='#00d4ff', width=2),
        fill='tozeroy',
        fillcolor='rgba(0, 212, 255, 0.1)'
    ))
    
    # Volume bars (secondary axis)
    fig.add_trace(go.Bar(
        x=etf_data['df'].index,
        y=etf_data['df']['Volume'],
        name='Volume',
        yaxis='y2',
        marker=dict(color='rgba(128, 128, 128, 0.3)'),
        showlegend=False
    ))
    
    fig.update_layout(
        title=f"{ticker} Price Chart",
        yaxis=dict(title="Price ($)"),
        yaxis2=dict(title="Volume", overlaying='y', side='right', showgrid=False),
        xaxis=dict(title="Date"),
        template="plotly_dark",
        height=500,
        hovermode='x unified'
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Additional Technical Indicators
    if show_technical:
        with st.expander("📊 Technical Indicators"):
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Daily Returns Distribution
                fig_returns = go.Figure()
                fig_returns.add_trace(go.Histogram(
                    x=etf_data['df']['Daily_Return'] * 100,
                    nbinsx=50,
                    name='Daily Returns',
                    marker=dict(color='#00d4ff')
                ))
                fig_returns.update_layout(
                    title="Daily Returns Distribution",
                    xaxis_title="Return (%)",
                    yaxis_title="Frequency",
                    template="plotly_dark",
                    height=300
                )
                st.plotly_chart(fig_returns, use_container_width=True)
            
            with col2:
                # Rolling Volatility
                rolling_vol = etf_data['df']['Daily_Return'].rolling(window=20).std() * np.sqrt(252) * 100
                
                fig_vol = go.Figure()
                fig_vol.add_trace(go.Scatter(
                    x=etf_data['df'].index,
                    y=rolling_vol,
                    mode='lines',
                    name='20-Day Rolling Volatility',
                    line=dict(color='#ff6b6b', width=2)
                ))
                fig_vol.update_layout(
                    title="Rolling Volatility (20-Day)",
                    xaxis_title="Date",
                    yaxis_title="Volatility (%)",
                    template="plotly_dark",
                    height=300
                )
                st.plotly_chart(fig_vol, use_container_width=True)
    
    # =============================================================================
    # DISPLAY: ETF COMPOSITION
    # =============================================================================
    
    st.markdown("---")
    st.subheader("📊 ETF Composition & Metadata")
    
    holdings = get_etf_holdings(ticker)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Category", holdings['category'])
    
    with col2:
        if holdings['total_assets'] > 0:
            st.metric("Total Assets", f"${holdings['total_assets']/1e9:.2f}B")
        else:
            st.metric("Total Assets", "N/A")
    
    with col3:
        if holdings['expense_ratio']:
            st.metric("Expense Ratio", f"{holdings['expense_ratio']*100:.2f}%")
        else:
            st.metric("Expense Ratio", "N/A")
    
    # Sector allocation (if available)
    if holdings['sectors']:
        with st.expander("🗂️ Sector Allocation"):
            st.write(holdings['sectors'])
    
    # =============================================================================
    # DISPLAY: NEWS FEED & SENTIMENT
    # =============================================================================
    
    st.markdown("---")
    st.subheader("📰 News Feed & Sentiment Analysis")
    
    # Sentiment Distribution
    col1, col2 = st.columns([1, 2])
    
    with col1:
        # Pie chart
        fig_sent_dist = go.Figure(data=[go.Pie(
            labels=['Positive', 'Neutral', 'Negative'],
            values=[sentiment_dist['positive'], sentiment_dist['neutral'], sentiment_dist['negative']],
            marker=dict(colors=['#28a745', '#6c757d', '#dc3545']),
            hole=0.4
        )])
        fig_sent_dist.update_layout(
            title="Sentiment Distribution",
            template="plotly_dark",
            height=300,
            showlegend=True
        )
        st.plotly_chart(fig_sent_dist, use_container_width=True)
    
    with col2:
        # Sentiment timeline
        sentiment_timeline = pd.DataFrame([
            {
                'date': article['published'],
                'sentiment': article['sentiment']['score'],
                'title': article['title']
            }
            for article in analyzed_news
        ]).sort_values('date')
        
        fig_timeline = go.Figure()
        fig_timeline.add_trace(go.Scatter(
            x=sentiment_timeline['date'],
            y=sentiment_timeline['sentiment'],
            mode='lines+markers',
            name='Sentiment Score',
            line=dict(color='#00d4ff', width=2),
            marker=dict(size=8),
            text=sentiment_timeline['title'],
            hovertemplate='<b>%{text}</b><br>Score: %{y:.1f}<extra></extra>'
        ))
        fig_timeline.add_hline(y=60, line_dash="dash", line_color="green", annotation_text="Positive Threshold")
        fig_timeline.add_hline(y=40, line_dash="dash", line_color="red", annotation_text="Negative Threshold")
        fig_timeline.update_layout(
            title="Sentiment Timeline",
            xaxis_title="Date",
            yaxis_title="Sentiment Score",
            yaxis_range=[0, 100],
            template="plotly_dark",
            height=300
        )
        st.plotly_chart(fig_timeline, use_container_width=True)
    
    # News Articles
    st.markdown("---")
    st.subheader(f"📑 Latest News Articles ({len(analyzed_news)})")
    
    for i, article in enumerate(analyzed_news[:20], 1):  # Show top 20
        sentiment = article['sentiment']
        
        with st.container():
            col1, col2 = st.columns([4, 1])
            
            with col1:
                st.markdown(f"**{i}. {article['title']}**")
                st.caption(f"🏢 {article['publisher']} | 📅 {article['published'].strftime('%Y-%m-%d %H:%M')}")
            
            with col2:
                st.metric(
                    "Sentiment",
                    f"{sentiment['emoji']} {sentiment['sentiment']}",
                    f"{sentiment['score']:.0f}/100"
                )
            
            if show_raw_news and article.get('summary'):
                st.info(article['summary'])
            
            if article.get('link'):
                st.markdown(f"[🔗 Read Full Article]({article['link']})")
            
            st.markdown("---")
    
    # =============================================================================
    # DISPLAY: ANALYSIS HISTORY
    # =============================================================================
    
    if len(st.session_state.analyzed_etfs) > 1:
        st.markdown("---")
        st.subheader("📜 Analysis History")
        
        history_df = pd.DataFrame([
            {
                'Ticker': item['ticker'],
                'Time': item['timestamp'].strftime('%H:%M:%S'),
                'Price': f"${item['data']['current_price']:.2f}",
                'Return': f"{item['data']['total_return']:.2f}%"
            }
            for item in st.session_state.analyzed_etfs[-5:]
        ])
        
        st.dataframe(history_df, use_container_width=True)

# =============================================================================
# FOOTER
# =============================================================================

st.markdown("---")
st.markdown("""
### 🧠 AI ETF Analyzer Features

**✅ Quantitative Analysis:**
- Price history & technical indicators
- Performance metrics (returns, volatility, Sharpe ratio)
- Drawdown analysis

**✅ News Intelligence:**
- Real-time financial news aggregation
- Multi-source integration
- Article-level sentiment scoring

**✅ AI Insights:**
- LLM-powered market analysis (with OpenAI API)
- Rule-based fundamental insights
- Risk/opportunity identification
- Confidence-weighted outlook

**✅ Visualization:**
- Interactive price charts
- Sentiment distribution & timeline
- Technical indicator overlays
- Portfolio composition (where available)

---

**Data Sources:** Yahoo Finance, TextBlob, OpenAI | **Update Frequency:** Real-time (with caching)

**Note:** This is an analytical tool. Not financial advice. Always do your own research.
""")

st.caption("🛠️ Built with Streamlit, yfinance, TextBlob, and OpenAI")
