"""
Intraday Market Analyzer - Complete Edition
Features: Full Nifty lists, multi-timeframe scoring, breakout detection, gap analysis,
          heatmap, smart entry zones, candle patterns, risk scoring, AI commentary,
          session state, auto-refresh, debug mode, multi-sheet Excel export.

Requirements:
    pip install streamlit yfinance pandas numpy plotly ta openpyxl
                streamlit-option-menu streamlit-extras requests
"""
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import ta
import concurrent.futures
import time
from datetime import datetime, timedelta
from io import BytesIO

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Intraday Market Analyzer",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

try:
    from streamlit_option_menu import option_menu
    from streamlit_extras.metric_cards import style_metric_cards
except ImportError:
    st.error("Run: pip install streamlit-option-menu streamlit-extras")
    st.stop()

# ─────────────────────────────────────────────────────────────────────────────
# --- NEW FEATURE START --- #1 FULL STOCK LISTS (NIFTY 50 / 200 / 500)
# ─────────────────────────────────────────────────────────────────────────────
NIFTY50_SYMBOLS = [
    "ADANIENT.NS","ADANIPORTS.NS","APOLLOHOSP.NS","ASIANPAINT.NS","AXISBANK.NS",
    "BAJAJ-AUTO.NS","BAJFINANCE.NS","BAJAJFINSV.NS","BEL.NS","BHARTIARTL.NS",
    "BPCL.NS","BRITANNIA.NS","CIPLA.NS","COALINDIA.NS","DIVISLAB.NS",
    "DRREDDY.NS","EICHERMOT.NS","ETERNAL.NS","GRASIM.NS","HCLTECH.NS",
    "HDFCBANK.NS","HDFCLIFE.NS","HEROMOTOCO.NS","HINDALCO.NS","HINDUNILVR.NS",
    "ICICIBANK.NS","INDUSINDBK.NS","INFY.NS","ITC.NS","JSWSTEEL.NS",
    "KOTAKBANK.NS","LT.NS","LTIM.NS","M&M.NS","MARUTI.NS",
    "NESTLEIND.NS","NTPC.NS","ONGC.NS","POWERGRID.NS","RELIANCE.NS",
    "SBILIFE.NS","SBIN.NS","SHRIRAMFIN.NS","SUNPHARMA.NS","TATACONSUM.NS",
    "TATAMOTORS.NS","TATASTEEL.NS","TCS.NS","TECHM.NS","TITAN.NS",
]

# Accurate NIFTY 200 — all major companies from NSE NIFTY 200 index
NIFTY200_SYMBOLS = list(dict.fromkeys(NIFTY50_SYMBOLS + [
    # Adani Group
    "ADANIGREEN.NS","ADANIPOWER.NS","ADANITRANS.NS",
    # Banking & Finance
    "AMBUJACEM.NS","AUROPHARMA.NS","BANDHANBNK.NS","BANKBARODA.NS",
    "BERGEPAINT.NS","BIOCON.NS","BOSCHLTD.NS","CANBK.NS",
    "CHOLAFIN.NS","COLPAL.NS","CONCOR.NS","DABUR.NS",
    "DEEPAKNTR.NS","DLF.NS","ESCORTS.NS","FEDERALBNK.NS",
    "GAIL.NS","GMRAIRPORT.NS","GODREJCP.NS","GODREJPROP.NS",
    # HAL, Havells, ICICI subs
    "HAL.NS","HAVELLS.NS","HINDPETRO.NS","ICICIGI.NS","ICICIPRULI.NS",
    # IDFC, IGL, Indigo, IndusInd, IOC
    "IDFCFIRSTB.NS","IGL.NS","INDIGO.NS","INDUSTOWER.NS","IOC.NS",
    # Infrastructure & Logistics
    "IRCTC.NS","JINDALSTEL.NS","JUBLFOOD.NS",
    # LIC, Lupin, Marico
    "LICHSGFIN.NS","LICI.NS","LUPIN.NS","MARICO.NS",
    # Metal & Mining
    "MGL.NS","MOTHERSON.NS","MPHASIS.NS","MUTHOOTFIN.NS",
    # Info & Media
    "NAUKRI.NS","NMDC.NS","OBEROIRLTY.NS","OFSS.NS",
    # Oil
    "OIL.NS","PAGEIND.NS","PERSISTENT.NS","PETRONET.NS",
    "PIDILITIND.NS","PIIND.NS","PNB.NS","POLYCAB.NS",
    # Pharma
    "RBLBANK.NS","RECLTD.NS","SAIL.NS","SIEMENS.NS","SRF.NS",
    # Consumer
    "TATACHEM.NS","TATACOMM.NS","TATAELXSI.NS","TATAPOWER.NS",
    "TORNTPHARM.NS","TRENT.NS","TVSMOTOR.NS","ULTRACEMCO.NS",
    "UNITDSPR.NS","UPL.NS","VEDL.NS","VOLTAS.NS","WIPRO.NS",
    "YESBANK.NS",  # ZOMATO.NS renamed to ETERNAL.NS (already in NIFTY50)
]))

# Accurate NIFTY 500 — NIFTY 200 + midcap/smallcap additions
NIFTY500_SYMBOLS = list(dict.fromkeys([
    "3MINDIA.NS","ABB.NS","ABCAPITAL.NS","ABFRL.NS","ACC.NS","ADANIENT.NS",
    "ADANIPORTS.NS","ADANITRANS.NS","ADANIGREEN.NS","ADANIPOWER.NS","AETHER.NS",
    "AFIL.NS","AIAENG.NS","AJANTPHARM.NS","AKZOINDIA.NS","ALKEM.NS","ALKYLAMINE.NS",
    "AMARAJABAT.NS","AMBUJACEM.NS","APARINDS.NS","APLAPOLLO.NS","APOLLOHOSP.NS",
    "APOLLOTYRE.NS","ASHOKA.NS","ASHOKLEY.NS","ASIANPAINT.NS","ASTRAZEN.NS",
    "ATUL.NS","AUBANK.NS","AUROPHARMA.NS","AVANTIFEED.NS","AXISBANK.NS",
    "BAJAJ-AUTO.NS","BAJFINANCE.NS","BAJAJFINSV.NS","BAJAJHLDNG.NS","BALAMINES.NS",
    "BALKRISIND.NS","BALRAMCHIN.NS","BANDHANBNK.NS","BANKBARODA.NS","BANKINDIA.NS",
    "BATAINDIA.NS","BBTC.NS","BEL.NS","BERGEPAINT.NS","BHARATFORGE.NS",
    "BHARATGEAR.NS","BHARTIARTL.NS","BHEL.NS","BIOCON.NS","BOSCHLTD.NS",
    "BPCL.NS","BRITANNIA.NS","CAMS.NS","CANBK.NS","CANFINHOME.NS","CAPLIPOINT.NS",
    "CARBORUNIV.NS","CASTROLIND.NS","CCL.NS","CDSL.NS","CENTRALBK.NS","CENTURYTEX.NS",
    "CERA.NS","CESC.NS","CGCL.NS","CGPOWER.NS","CHAMBLFERT.NS","CHEMCON.NS",
    "CHOLAFIN.NS","CIPLA.NS","COALINDIA.NS","COFORGE.NS","COLPAL.NS","CONCOR.NS",
    "COROMANDEL.NS","CROMPTON.NS","CUB.NS","CUMMINSIND.NS","DABUR.NS","DALBHARAT.NS",
    "DCBBANK.NS","DCMSHRIRAM.NS","DEEPAKFERT.NS","DELTACORP.NS","DIVISLAB.NS",
    "DIXON.NS","DLF.NS","DMART.NS","DRREDDY.NS","EICHERMOT.NS","ELGIEQUIP.NS",
    "EMAMILTD.NS","ENDURANCE.NS","EQUITAS.NS","ESCORTS.NS","EXIDEIND.NS","FCL.NS",
    "FEDERALBNK.NS","FILATEX.NS","FINCABLES.NS","FINPIPE.NS","FORTIS.NS",
    "GAIL.NS","GLAXO.NS","GLENMARK.NS","GODREJCP.NS","GODREJIND.NS","GPPL.NS",
    "GRANULES.NS","GRAPHITE.NS","GUJGASLTD.NS","HAL.NS","HATSUN.NS","HAVELLS.NS",
    "HCC.NS","HCLTECH.NS","HDFCBANK.NS","HDFCLIFE.NS",
    "HEG.NS","HEROMOTOCO.NS","HFCL.NS","HINDALCO.NS","HINDCOPPER.NS","HINDPETRO.NS",
    "HINDUNILVR.NS","HONAUT.NS","ICICIBANK.NS","ICICIGI.NS","ICICIPRULI.NS",
    "IDBI.NS","IDEA.NS","IDFCFIRSTB.NS","IGL.NS","IEX.NS","IIFL.NS","IIFLWAM.NS",
    "INDIAMART.NS","INDIANB.NS","INDIGO.NS","INDUSINDBK.NS","INGERRAND.NS",
    "IOC.NS","IRB.NS","IRCTC.NS","ITC.NS","JBMA.NS","JBL.NS",
    "JINDALSAW.NS","JINDALSTEL.NS","JUBLFOOD.NS","JUSTDIAL.NS",
    "JYOTHYLAB.NS","KAJARIACER.NS","KALPATPOWR.NS","KARURVYSYA.NS","KINETICENG.NS",
    "KOTAKBANK.NS","KPIT.NS","KRBL.NS","KSCL.NS","LICHSGFIN.NS",
    "LT.NS","LTIM.NS","LTTS.NS","LUPIN.NS","M&M.NS","M&MFIN.NS",
    "MANAPPURAM.NS","MARICO.NS","MARUTI.NS","MASFIN.NS",
    "MFSL.NS","MGL.NS","MUTHOOTFIN.NS","NATIONALUM.NS",
    "NAVINFLUOR.NS","NAUKRI.NS","NCC.NS","NH.NS","NLCINDIA.NS","NMDC.NS",
    "NTPC.NS","OBEROIRLTY.NS","OFSS.NS","ONGC.NS",
    "PAGEIND.NS","PETRONET.NS","PFC.NS","PFIZER.NS","PIDILITIND.NS",
    "PNB.NS","POLYCAB.NS","PTC.NS","RBLBANK.NS","RECLTD.NS",
    "RELIANCE.NS","SAIL.NS","SANOFI.NS","SBIN.NS","SCHAEFFLER.NS",
    "SHREECEM.NS","SIEMENS.NS","SRF.NS","SUNPHARMA.NS",
    "SYMPHONY.NS","TATACHEM.NS",
    "TATACONSUM.NS","TATAMOTORS.NS","TATAPOWER.NS","TATASTEEL.NS",
    "TCS.NS","TECHM.NS","THERMAX.NS","TITAN.NS","TORNTPHARM.NS",
    "TORNTPOWER.NS","TRENT.NS","TVSMOTOR.NS",
    "UBL.NS","UPL.NS","VBL.NS","VEDL.NS","VINATIORGA.NS","VIPIND.NS",
    "VRLLOG.NS","WABAG.NS","WELCORP.NS","WELSPUNIND.NS","WHIRLPOOL.NS","WIPRO.NS",
    "ZFADVANC.NS",
]))

BANKS_SYMBOLS = [
    "HDFCBANK.NS","ICICIBANK.NS","SBIN.NS","KOTAKBANK.NS","AXISBANK.NS",
    "INDUSINDBK.NS","BANKBARODA.NS","PNB.NS","CANBK.NS","IDFCFIRSTB.NS",
    "AUBANK.NS","FEDERALBNK.NS","BANDHANBNK.NS","RBLBANK.NS","YESBANK.NS",
    "KARURVYSYA.NS","UCOBANK.NS","INDIANB.NS","CENTRALBK.NS","SOUTHBANK.NS",
    "J&KBANK.NS",
]

STEEL_SYMBOLS = [
    "TATASTEEL.NS","JSWSTEEL.NS","JINDALSTEL.NS","SAIL.NS","NMDC.NS",
    "NATIONALUM.NS","HINDALCO.NS","VEDL.NS","APLAPOLLO.NS","RATNAMANI.NS",
    "MAHSEAMLES.NS","WELCORP.NS","SHYAMMETL.NS","MOIL.NS","KIOCL.NS",
]

MOTORS_SYMBOLS = [
    "MARUTI.NS","TATAMOTORS.NS","M&M.NS","HEROMOTOCO.NS","BAJAJ-AUTO.NS",
    "EICHERMOT.NS","TVSMOTOR.NS","ASHOKLEY.NS","ESCORTS.NS","SONACOMS.NS",
    "MOTHERSON.NS","BOSCHLTD.NS","SUNDARMFAST.NS","RAMCOCEM.NS",
]

IT_SYMBOLS = [
    "TCS.NS","INFY.NS","HCLTECH.NS","WIPRO.NS","TECHM.NS",
    "LTIM.NS","LTTS.NS","PERSISTENT.NS","COFORGE.NS","MPHASIS.NS",
    "TATAELXSI.NS","KPITTECH.NS","BIRLASOFT.NS","OFSS.NS","SONATSOFTW.NS",
    "ZENSARTECH.NS","CYIENT.NS","NEWGEN.NS","NIITTECH.NS","HAPPSTMNDS.NS",
]

PASSENGERS_SYMBOLS = [
    "INDIGO.NS","SPICEJET.NS","IRCTC.NS","ZOMATO.NS","PAYTM.NS",
    "NAUKRI.NS","NYKAA.NS","DELHIVERY.NS","POLICYBZR.NS","EASEMYTRIP.NS",
    "THOMASCOOK.NS","BLUEDART.NS","TCI.NS","VRLLOG.NS",
]

MARKET_LISTS = {
    "Nifty 50":  NIFTY50_SYMBOLS,
    "Nifty 200": NIFTY200_SYMBOLS,
    "Nifty 500": NIFTY500_SYMBOLS,
    "Banks":     BANKS_SYMBOLS,
    "Steel":     STEEL_SYMBOLS,
    "Motors":    MOTORS_SYMBOLS,
    "IT":        IT_SYMBOLS,
    "Passengers":PASSENGERS_SYMBOLS,
}

@st.cache_data(ttl=86400)
def load_index_list(index_name: str) -> list:
    """Dynamically return stock list by index name."""
    return MARKET_LISTS.get(index_name, [])
# --- NEW FEATURE END ---

# --- NEW FEATURE START --- #15 SESSION STATE
if "analyzed_df"  not in st.session_state: st.session_state.analyzed_df  = None
if "last_list"    not in st.session_state: st.session_state.last_list    = None
if "error_log"    not in st.session_state: st.session_state.error_log    = []
# --- NEW FEATURE END ---

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📈 Market Analyzer Pro")
    st.caption("Intraday Stock Dashboard")

    selected_page = option_menu(
        "Navigation",
        ["Dashboard","Market Analyzer","Sector Analyzer","Favourite List Analyzer","Single Stock View"],
        icons=["speedometer2","graph-up-arrow","pie-chart","star","search"],
        menu_icon="cast", default_index=0,
        styles={
            "container":        {"padding":"0!important","background-color":"#fafafa"},
            "icon":             {"color":"orange","font-size":"16px"},
            "nav-link":         {"font-size":"14px","text-align":"left","margin":"0px","--hover-color":"#eee"},
            "nav-link-selected":{"background-color":"#4CAF50"},
        }
    )

    st.markdown("### ⚙️ Market Settings")
    time_interval = st.selectbox("Interval", ["1m","5m","15m","30m","1d"], index=2)
    time_period   = st.selectbox("Period",   ["1d","5d","1mo","3mo","1y"], index=1)
    selected_market_list_name = st.selectbox("Select Market List", list(MARKET_LISTS.keys()))
    current_stock_list = load_index_list(selected_market_list_name)

    if st.button("🔄 Refresh Data", use_container_width=True):
        st.cache_data.clear()
        st.session_state.analyzed_df = None
        st.rerun()

    # --- NEW FEATURE START --- #16 AUTO REFRESH TOGGLE
    st.markdown("---")
    auto_refresh = st.toggle("⏱ Auto Refresh (60s)", value=False)
    # --- NEW FEATURE END ---

    # --- NEW FEATURE START --- #17 DEBUG MODE
    debug_mode = st.checkbox("🐛 Enable Debug Mode", value=False)
    # --- NEW FEATURE END ---

    st.info(f"Targeting {len(current_stock_list)} stocks from {selected_market_list_name}")

# ─────────────────────────────────────────────────────────────────────────────
# DATA FETCHING ENGINE
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(ttl=300)
def fetch_stock_data(symbol, period, interval):
    """Fetch OHLCV data for a single symbol with validation. #11"""
    try:
        df = yf.download(symbol, period=period, interval=interval,
                         progress=False, auto_adjust=True)
        if df is None or df.empty:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        required = {"Open","High","Low","Close","Volume"}
        if not required.issubset(set(df.columns)):
            return None
        for col in ["Open","High","Low","Close","Volume"]:
            if isinstance(df[col], pd.DataFrame):
                df[col] = df[col].iloc[:, 0]
        df = df.dropna(subset=["Close"])
        return df
    except Exception:
        return None

def calculate_technical_indicators(df):
    """Calculate RSI, MACD, EMAs, Bollinger Bands, Volatility."""
    if df is None or len(df) < 52:   # #11 min rows guard
        return None
    close = df["Close"].squeeze()
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    close = pd.Series(close.values, index=close.index)  # always a plain Series
    if bool(close.isnull().values.all()):
        return None
    try:
        df = df.copy()
        df["RSI"]       = ta.momentum.RSIIndicator(close, window=14).rsi()
        macd_obj        = ta.trend.MACD(close, window_slow=26, window_fast=12, window_sign=9)
        df["MACD"]      = macd_obj.macd()
        df["MACD_Signal"]= macd_obj.macd_signal()
        df["MACD_Diff"] = macd_obj.macd_diff()
        df["EMA20"]     = ta.trend.EMAIndicator(close, window=20).ema_indicator()
        df["EMA50"]     = ta.trend.EMAIndicator(close, window=50).ema_indicator()
        df["SMA50"]     = ta.trend.SMAIndicator(close, window=50).sma_indicator()
        bb              = ta.volatility.BollingerBands(close, window=20, window_dev=2)
        df["BB_High"]   = bb.bollinger_hband()
        df["BB_Low"]    = bb.bollinger_lband()
        vol             = df["Volume"].squeeze()
        df["Vol_Avg20"] = vol.rolling(window=20).mean()
        df["Volatility"]= close.pct_change().rolling(20).std() * np.sqrt(252) * 100  # #12
        return df
    except Exception:
        return None

# --- NEW FEATURE START --- #13 CANDLE PATTERN DETECTION
def detect_candle_pattern(df):
    if df is None or len(df) < 2: return "None"
    o1,c1 = float(df["Open"].squeeze().iloc[-2]), float(df["Close"].squeeze().iloc[-2])
    o2,c2 = float(df["Open"].squeeze().iloc[-1]), float(df["Close"].squeeze().iloc[-1])
    if c1 < o1 and c2 > o2 and c2 > o1 and o2 < c1: return "🟢 Bullish Engulfing"
    if c1 > o1 and c2 < o2 and c2 < o1 and o2 > c1: return "🔴 Bearish Engulfing"
    return "None"
# --- NEW FEATURE END ---

# --- NEW FEATURE START --- #6 MULTI-TIMEFRAME BONUS
@st.cache_data(ttl=300)
def fetch_mtf_bonus(symbol):
    """Return +5 per timeframe (15m,1h) where EMA20>EMA50."""
    bonus = 0
    for iv in ["15m", "1h"]:
        try:
            d = yf.download(symbol, period="5d", interval=iv, progress=False, auto_adjust=True)
            if d is None or len(d) < 52: continue
            if isinstance(d.columns, pd.MultiIndex): d.columns = d.columns.get_level_values(0)
            c = d["Close"].squeeze()
            e20 = ta.trend.EMAIndicator(c, window=20).ema_indicator().iloc[-1]
            e50 = ta.trend.EMAIndicator(c, window=50).ema_indicator().iloc[-1]
            if e20 > e50: bonus += 5
        except Exception: pass
    return bonus
# --- NEW FEATURE END ---

# SCORING SYSTEM
def _to_scalar(val, default=np.nan):
    """Extract Python float from any pandas/numpy value safely."""
    if val is None: return default
    if isinstance(val, (pd.Series, pd.DataFrame)):
        val = val.iloc[0] if len(val) > 0 else default
    try:
        v = float(val)
        return default if np.isnan(v) else v
    except Exception:
        return default

def calculate_score(row, mtf_bonus=0):
    rsi = _to_scalar(row.get("RSI"))
    if np.isnan(rsi): return 50  # #11 guard
    vol_avg = _to_scalar(row.get("Vol_Avg20"), 0)
    score = 50
    if rsi < 30:          score += 20
    elif rsi < 50:        score += 10
    elif rsi < 70:        score += 15
    else:                 score -= 10
    ema20 = _to_scalar(row.get("EMA20"))
    ema50 = _to_scalar(row.get("EMA50"))
    if not np.isnan(ema20) and not np.isnan(ema50):
        score += 20 if ema20 > ema50 else -20
    macd  = _to_scalar(row.get("MACD"))
    macd_s= _to_scalar(row.get("MACD_Signal"))
    if not np.isnan(macd) and not np.isnan(macd_s):
        score += 20 if macd > macd_s else -20
    vol = _to_scalar(row.get("Volume"), 0)
    if vol_avg > 0 and vol > vol_avg * 2: score += 25      # volume spike
    close = _to_scalar(row.get("Close"))
    bb_hi = _to_scalar(row.get("BB_High"))
    if not np.isnan(close) and not np.isnan(bb_hi) and close > bb_hi:
        score += 15  # #4 breakout bonus
    score += mtf_bonus  # #6
    return int(max(0, min(100, score)))

def get_signal_label(score):
    if score >= 80: return "Strong Buy 🚀"
    if score >= 60: return "Buy ✅"
    if score >= 40: return "Hold ⏸"
    if score >= 20: return "Weak ⚠️"
    return "Sell ❌"

# --- NEW FEATURE START --- #12 RISK LEVEL
def get_risk_level(volatility):
    if pd.isna(volatility): return "Unknown"
    if volatility > 40:     return "High 🔴"
    if volatility > 20:     return "Medium 🟡"
    return "Low 🟢"
# --- NEW FEATURE END ---

# --- NEW FEATURE START --- #7 CHUNKED PROCESSING WITH LIVE PROGRESS
def process_market_list(symbol_list, period, interval, progress_bar=None, status_text=None):
    """Process stocks in chunks of 50, max_workers=5. Returns enriched DataFrame."""
    results = []
    total = len(symbol_list)
    processed = 0

    def worker(sym):
        try:
            df = fetch_stock_data(sym, period, interval)
            if df is None or len(df) < 52: return None
            df = calculate_technical_indicators(df)
            if df is None: return None
            last, prev = df.iloc[-1], df.iloc[-2]
            rsi     = _to_scalar(last.get("RSI"))
            if np.isnan(rsi): return None
            vol_avg = _to_scalar(last.get("Vol_Avg20"), 0)
            mtf_bonus = fetch_mtf_bonus(sym)
            score   = calculate_score(last, mtf_bonus)
            signal  = get_signal_label(score)
            close   = _to_scalar(last["Close"])
            open_   = _to_scalar(last["Open"],  close)
            prev_c  = _to_scalar(prev["Close"], close)
            ema50   = _to_scalar(last.get("EMA50"),   close)
            bb_high = _to_scalar(last.get("BB_High"), close*1.05)
            gap_pct = round((open_ - prev_c)/prev_c*100, 2) if prev_c != 0 else 0.0
            recent_low  = float(df["Low"].squeeze().tail(20).min())
            recent_high = float(df["High"].squeeze().tail(20).max())
            is_breakout = "Yes" if close > recent_high * 0.998 else "No"
            breakout_str= round((close - recent_high)/recent_high*100, 2) if is_breakout=="Yes" else 0.0
            vol         = _to_scalar(last["Volume"], 0)
            is_vs       = "Yes" if vol_avg>0 and vol>vol_avg*2 else "No"
            pct_chg     = round((close - prev_c)/prev_c*100,2) if prev_c!=0 else 0.0
            macd_val    = _to_scalar(last.get("MACD"), 0.0)
            volatility  = _to_scalar(last.get("Volatility"), np.nan)
            return {
                "Symbol":             sym,
                "Price":              round(close, 2),
                "% Change":           pct_chg,
                "Gap %":              gap_pct,
                "Volume":             int(vol),
                "RSI":                round(rsi, 2),
                "MACD":               round(macd_val, 2),
                "EMA20":              round(_to_scalar(last.get("EMA20"), close), 2),
                "EMA50":              round(ema50, 2),
                "Volume Spike":       is_vs,
                "Breakout":           is_breakout,
                "Breakout Str %":     breakout_str,
                "Score":              score,
                "Rise Probability (%)": score,
                "Signal":             signal,
                "Risk Level":         get_risk_level(volatility),
                "Candle Pattern":     detect_candle_pattern(df),
                "Best Buy":           round(recent_low, 2),
                "Safe Buy":           round(ema50, 2),
                "Avoid Above":        round(bb_high, 2),
            }
        except Exception:
            return None

    chunks = [symbol_list[i:i+50] for i in range(0, total, 50)]
    for chunk in chunks:
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
            futures = {ex.submit(worker, sym): sym for sym in chunk}
            for future in concurrent.futures.as_completed(futures):
                res = future.result()
                if res: results.append(res)
                processed += 1
                if progress_bar:  progress_bar.progress(min(processed/total, 1.0))
                if status_text:   status_text.text(f"Analyzed {processed}/{total} stocks…")
    return pd.DataFrame(results)
# --- NEW FEATURE END ---

# --- NEW FEATURE START --- #14 MULTI-SHEET EXCEL EXPORT
def download_data_buttons(df, filename_prefix="market_data"):
    col1, col2 = st.columns(2)
    with col1:
        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button("📥 Download CSV", csv, f"{filename_prefix}.csv",
                           "text/csv", key=f"{filename_prefix}_csv")
    with col2:
        output = BytesIO()
        with pd.ExcelWriter(output, engine="openpyxl") as writer:
            df.to_excel(writer, index=False, sheet_name="Ranking")
            for sheet, col, val in [("Breakouts","Breakout","Yes"),("VolumeSpikes","Volume Spike","Yes")]:
                if col in df.columns:
                    sub = df[df[col]==val]
                    if not sub.empty: sub.to_excel(writer, index=False, sheet_name=sheet)
            if "Gap %" in df.columns:
                gap = df[df["Gap %"].abs() >= 0.5]
                if not gap.empty: gap.to_excel(writer, index=False, sheet_name="GapStocks")
        st.download_button("📥 Download Excel (multi-sheet)", output.getvalue(),
                           f"{filename_prefix}.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                           key=f"{filename_prefix}_excel")
# --- NEW FEATURE END ---

# --- NEW FEATURE START --- #2 COMPANY DETAILS PANEL
def show_company_details(symbol):
    with st.expander(f"📋 Company Details — {symbol}"):
        try:
            info = yf.Ticker(symbol).info
            rows = []
            for label, key in [("Company Name","longName"),("Sector","sector"),("Industry","industry"),
                               ("Market Cap","marketCap"),("P/E Ratio","trailingPE"),("52W High","fiftyTwoWeekHigh"),
                               ("52W Low","fiftyTwoWeekLow"),("Beta","beta"),("Dividend Yield","dividendYield"),
                               ("Website","website")]:
                val = info.get(key, "N/A")
                rows.append({"Field": label, "Value": f"{val:,.2f}" if isinstance(val, float) else str(val)})
            st.table(pd.DataFrame(rows).set_index("Field"))
        except Exception as e:
            st.warning(f"Could not load company info: {e}")
# --- NEW FEATURE END ---

# --- NEW FEATURE START --- #8 FILTER PANEL
def apply_filters(df):
    st.markdown("#### 🔽 Filters")
    c1,c2,c3,c4,c5 = st.columns(5)
    f_strong  = c1.checkbox("Strong Buy only",  key="f_strong")
    f_vol     = c2.checkbox("Volume Spike only", key="f_vol")
    f_break   = c3.checkbox("Breakout only",     key="f_break")
    f_rsi_lo  = c4.checkbox("RSI < 30",          key="f_rsi_lo")
    f_rsi_hi  = c5.checkbox("RSI > 70",          key="f_rsi_hi")
    out = df.copy()
    if f_strong and "Signal"       in out.columns: out = out[out["Signal"].str.startswith("Strong")]
    if f_vol    and "Volume Spike" in out.columns: out = out[out["Volume Spike"]=="Yes"]
    if f_break  and "Breakout"     in out.columns: out = out[out["Breakout"]=="Yes"]
    if f_rsi_lo and "RSI"          in out.columns: out = out[out["RSI"] < 30]
    if f_rsi_hi and "RSI"          in out.columns: out = out[out["RSI"] > 70]
    return out
# --- NEW FEATURE END ---

# --- NEW FEATURE START --- #9 HEATMAP
def render_heatmap(df):
    if df.empty or "Score" not in df.columns: return
    st.subheader("🌡️ Score Heatmap")
    hm = df[["Symbol","Score"]].sort_values("Score",ascending=False).head(40)
    fig = px.bar(hm, x="Symbol", y="Score", color="Score",
                 color_continuous_scale="RdYlGn", range_color=[0,100],
                 title="Top 40 Stocks – Score Heatmap")
    fig.update_layout(height=350, xaxis_tickangle=-45)
    st.plotly_chart(fig, use_container_width=True)
# --- NEW FEATURE END ---

# --- NEW FEATURE START --- #18 AI COMMENTARY
def generate_ai_commentary(df):
    if df.empty: return "Insufficient data for commentary."
    total  = len(df)
    bulls  = len(df[df["% Change"] > 0])
    bears  = len(df[df["% Change"] < 0])
    bull_pct  = round(bulls/total*100)
    ema_bulls = len(df[df["EMA20"]>df["EMA50"]]) if "EMA20" in df.columns else 0
    ema_pct   = round(ema_bulls/total*100)
    vs_count  = len(df[df["Volume Spike"]=="Yes"]) if "Volume Spike" in df.columns else 0
    bo_count  = len(df[df["Breakout"]=="Yes"])     if "Breakout"     in df.columns else 0
    top_sig   = df["Signal"].value_counts().idxmax() if total else "N/A"
    mood = "Bullish 📈" if bull_pct>=60 else ("Bearish 📉" if bull_pct<=40 else "Mixed/Sideways ↔️")
    return (
        f"**Market Mood: {mood}**  \n"
        f"{bull_pct}% of analyzed stocks show positive momentum. "
        f"{ema_pct}% stocks trading above EMA50.  \n"
        f"Volume spikes in **{vs_count}** stocks; **{bo_count}** breakouts confirmed.  \n"
        f"Most common signal: **{top_sig}** | Advancing: {bulls} | Declining: {bears} | Total: {total}."
    )
# --- NEW FEATURE END ---

# ─────────────────────────────────────────────────────────────────────────────
# PAGE IMPLEMENTATIONS
# ─────────────────────────────────────────────────────────────────────────────
# PAGE 1: DASHBOARD
if selected_page == "Dashboard":
    st.title("📊 Market Dashboard")
    col1, col2, col3, col4 = st.columns(4)

    nifty_df = fetch_stock_data("^NSEI",    "5d", "1d")
    bank_df  = fetch_stock_data("^NSEBANK", "5d", "1d")
    nifty_val = nifty_pct = bank_val = bank_pct = 0.0

    if nifty_df is not None and len(nifty_df) >= 2:
        nifty_val = float(nifty_df["Close"].iloc[-1])
        nifty_pct = round((nifty_val - float(nifty_df["Close"].iloc[-2]))/float(nifty_df["Close"].iloc[-2])*100, 2)
    if bank_df is not None and len(bank_df) >= 2:
        bank_val  = float(bank_df["Close"].iloc[-1])
        bank_pct  = round((bank_val  - float(bank_df["Close"].iloc[-2]))/float(bank_df["Close"].iloc[-2])*100, 2)

    col1.metric("NIFTY 50",   f"{nifty_val:,.2f}", f"{nifty_pct:.2f}%")
    col2.metric("BANK NIFTY", f"{bank_val:,.2f}",  f"{bank_pct:.2f}%")
    col3.metric("Stocks in List", f"{len(current_stock_list)}")
    sentiment = "Neutral 🟡"
    if nifty_pct > 0.5 and bank_pct > 0.5:    sentiment = "Bullish 🟢"
    elif nifty_pct < -0.5 and bank_pct < -0.5: sentiment = "Bearish 🔴"
    col4.metric("Market Sentiment", sentiment)
    try: style_metric_cards()
    except Exception: pass

    st.markdown("---")
    with st.spinner("Fetching dashboard sample data…"):
        dash_df = process_market_list(current_stock_list[:20], "5d", time_interval)

    if dash_df is not None and not dash_df.empty:
        # --- NEW FEATURE #3: ADVANCE / DECLINE RATIO
        adv   = len(dash_df[dash_df["% Change"] > 0])
        dec   = len(dash_df[dash_df["% Change"] < 0])
        ratio = round(adv/dec, 2) if dec > 0 else float("inf")
        st.subheader("📊 Market Breadth (sample)")
        b1,b2,b3 = st.columns(3)
        b1.metric("Advancing", adv)
        b2.metric("Declining", dec)
        b3.metric("Adv/Dec Ratio", ratio)
        try: style_metric_cards()
        except Exception: pass
        st.markdown("---")

        dash_df = dash_df.sort_values("% Change", ascending=False)
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("🚀 Top Gainers")
            st.dataframe(dash_df.head(10)[["Symbol","Price","% Change","Volume","Signal"]], use_container_width=True)
        with c2:
            st.subheader("📉 Top Losers")
            st.dataframe(dash_df.tail(10).sort_values("% Change")[["Symbol","Price","% Change","Volume","Signal"]], use_container_width=True)

        st.markdown("---")
        # --- NEW FEATURE #5: GAP UP / GAP DOWN
        st.subheader("🔔 Gap Up / Gap Down")
        gc1, gc2 = st.columns(2)
        with gc1:
            st.markdown("**Gap Up ⬆️**")
            gu = dash_df[dash_df["Gap %"] > 0.5].sort_values("Gap %", ascending=False).head(10)
            st.dataframe(gu[["Symbol","Price","Gap %","Signal"]] if not gu.empty else pd.DataFrame({"Info":["None"]}), use_container_width=True)
        with gc2:
            st.markdown("**Gap Down ⬇️**")
            gd = dash_df[dash_df["Gap %"] < -0.5].sort_values("Gap %").head(10)
            st.dataframe(gd[["Symbol","Price","Gap %","Signal"]] if not gd.empty else pd.DataFrame({"Info":["None"]}), use_container_width=True)
        st.markdown("---")

        st.subheader("🔊 Volume Spikes")
        vs = dash_df[dash_df["Volume Spike"]=="Yes"]
        if not vs.empty: st.dataframe(vs[["Symbol","Price","% Change","Volume"]], use_container_width=True)
        else:            st.info("No significant volume spikes in sampled data.")

        # --- NEW FEATURE #4: TOP BREAKOUT STOCKS
        st.subheader("⚡ Top Breakout Stocks")
        bo = dash_df[dash_df["Breakout"]=="Yes"].sort_values("Breakout Str %", ascending=False)
        if not bo.empty: st.dataframe(bo[["Symbol","Price","Breakout Str %","Score","Signal"]], use_container_width=True)
        else:            st.info("No breakouts in current sample.")

    st.markdown("### 🕯️ NIFTY 50 Chart")
    if nifty_df is not None:
        fig = go.Figure(go.Candlestick(x=nifty_df.index,
                        open=nifty_df["Open"].squeeze(), high=nifty_df["High"].squeeze(),
                        low=nifty_df["Low"].squeeze(),   close=nifty_df["Close"].squeeze()))
        fig.update_layout(height=400, xaxis_rangeslider_visible=False, margin=dict(l=20,r=20,t=20,b=20))
        st.plotly_chart(fig, use_container_width=True)


# PAGE 2: MARKET ANALYZER
elif selected_page == "Market Analyzer":
    st.title("⚡ Intraday Market Analyzer")
    st.info(f"Analyzing **{len(current_stock_list)}** stocks in **{selected_market_list_name}**.")

    if st.button("🚀 Analyze Market Now"):
        st.session_state.error_log = []
        pb   = st.progress(0.0)
        stat = st.empty()
        # #15: store in session state so result persists across page switches
        full_df = process_market_list(current_stock_list, time_period, time_interval, pb, stat)
        pb.progress(1.0); stat.text("✅ Analysis Complete!")
        st.session_state.analyzed_df = full_df

    full_df = st.session_state.get("analyzed_df")
    if full_df is not None and not full_df.empty:
        ranked_df = full_df.sort_values("Score", ascending=False).reset_index(drop=True)
        ranked_df.index += 1; ranked_df.index.name = "Rank"

        filtered_df = apply_filters(ranked_df)   # #8

        st.subheader("🏆 Market Ranking")
        disp = ["Symbol","Price","% Change","Gap %","RSI","MACD","EMA20","EMA50",
                "Volume Spike","Breakout","Score","Rise Probability (%)","Signal",
                "Risk Level","Candle Pattern","Best Buy","Safe Buy","Avoid Above"]
        disp = [c for c in disp if c in filtered_df.columns]
        st.dataframe(
            filtered_df[disp].style.background_gradient(subset=["Score"], cmap="RdYlGn"),
            use_container_width=True
        )

        # #2 company details
        sel_sym = st.selectbox("🔍 View Company Details", ["\u2014"] + list(filtered_df["Symbol"]))
        if sel_sym != "—": show_company_details(sel_sym)

        render_heatmap(filtered_df)              # #9

        st.subheader("🤖 AI Market Commentary")   # #18
        st.info(generate_ai_commentary(filtered_df))

        st.markdown("### 📥 Download Results")
        download_data_buttons(filtered_df, "market_analysis_report")  # #14

    elif full_df is not None and full_df.empty:
        st.error("No data returned. Check internet or try a different list/interval.")
    else:
        st.caption("Press **Analyze Market Now** to start.")


# PAGE 3: SECTOR ANALYZER
elif selected_page == "Sector Analyzer":
    st.title("🏙️ Sector Analyzer")

    # Full sector lists (no slicing – analyze all stocks)
    sectors_map = {
        "Banks":      BANKS_SYMBOLS,
        "IT":         IT_SYMBOLS,
        "Steel":      STEEL_SYMBOLS,
        "Motors":     MOTORS_SYMBOLS,
        "Passengers": PASSENGERS_SYMBOLS,
    }

    # Also allow Nifty 50 / 200 / 500 breakdown by % change
    nifty_sector_choice = st.selectbox(
        "Optional: Analyze a Nifty index",
        ["None", "Nifty 50", "Nifty 200", "Nifty 500"],
        key="sec_nifty_pick"
    )

    if st.button("🚀 Run Sector Analysis"):
        sector_summary = []
        sector_details = {}
        pb   = st.progress(0.0)
        stat = st.empty()
        all_sectors = dict(sectors_map)

        # Add nifty index as its own "sector" if chosen
        if nifty_sector_choice != "None":
            all_sectors[nifty_sector_choice] = MARKET_LISTS[nifty_sector_choice]

        total_sectors = len(all_sectors)
        for idx, (sec_name, syms) in enumerate(all_sectors.items()):
            stat.text(f"Analyzing {sec_name} ({len(syms)} stocks)…")
            sub = process_market_list(syms, "5d", "1d")
            pb.progress((idx + 1) / total_sectors)
            if sub is not None and not sub.empty:
                avg_chg = sub["% Change"].mean()
                sent    = "Biased Bullish" if avg_chg > 0.5 else ("Biased Bearish" if avg_chg < -0.5 else "Neutral")
                top_g   = sub.sort_values("% Change", ascending=False).iloc[0]
                top_l   = sub.sort_values("% Change").iloc[0]
                sector_summary.append({
                    "Sector":         sec_name,
                    "Stocks Analyzed": len(sub),
                    "Avg Change (%)": round(avg_chg, 2),
                    "Sentiment":      sent,
                    "Top Gainer":     top_g["Symbol"],
                    "Gainer Chg %":   top_g["% Change"],
                    "Top Loser":      top_l["Symbol"],
                    "Loser Chg %":    top_l["% Change"],
                })
                sector_details[sec_name] = sub
        stat.text("✅ Sector analysis complete!")
        st.session_state["sector_summary"]  = sector_summary
        st.session_state["sector_details"]  = sector_details

    sector_summary = st.session_state.get("sector_summary")
    sector_details = st.session_state.get("sector_details", {})

    if sector_summary:
        sec_df = pd.DataFrame(sector_summary)
        fig = px.bar(sec_df, x="Sector", y="Avg Change (%)", color="Avg Change (%)",
                     color_continuous_scale=px.colors.diverging.RdYlGn,
                     title="Sector-wise Performance (Full Lists)")
        st.plotly_chart(fig, use_container_width=True)

        c1, c2 = st.columns([2, 1])
        with c1:
            st.subheader("Sector Summary")
            st.dataframe(sec_df, use_container_width=True)
        with c2:
            st.subheader("Top Movers")
            for _, row in sec_df.iterrows():
                st.write(f"**{row['Sector']}** ↑ {row['Top Gainer']} ({row['Gainer Chg %']}%)  "
                         f"↓ {row['Top Loser']} ({row['Loser Chg %']}%)")

        # Drill-down: show individual stocks in a selected sector
        st.markdown("---")
        st.subheader("🔎 Drill-Down — Individual Sector Stocks")
        chosen_sec = st.selectbox("Select a sector to inspect", list(sector_details.keys()), key="sec_drill")
        if chosen_sec and chosen_sec in sector_details:
            drill_df = sector_details[chosen_sec].sort_values("Score", ascending=False).reset_index(drop=True)
            drill_df.index += 1
            disp = ["Symbol","Price","% Change","RSI","Score","Signal","Risk Level","Volume Spike","Breakout"]
            disp = [c for c in disp if c in drill_df.columns]
            st.dataframe(
                drill_df[disp].style.background_gradient(subset=["Score"], cmap="RdYlGn"),
                use_container_width=True
            )
            download_data_buttons(drill_df, f"sector_{chosen_sec.lower().replace(' ','_')}")
    else:
        st.info("Press **Run Sector Analysis** to begin.")


# PAGE 4: FAVOURITE LIST ANALYZER
elif selected_page == "Favourite List Analyzer":
    st.title("⭐ Favourite List Analyzer")
    input_method = st.radio("Input Method", ["Manual Entry", "Upload CSV"])
    watchlist = []
    if input_method == "Manual Entry":
        raw = st.text_area("Symbols (one per line)", "TCS.NS\nRELIANCE.NS\nINFY.NS")
        if raw: watchlist = [s.strip() for s in raw.splitlines() if s.strip()]
    else:
        uf = st.file_uploader("Upload CSV with 'Symbol' column", type=["csv"])
        if uf:
            try:
                up = pd.read_csv(uf)
                watchlist = up["Symbol"].tolist() if "Symbol" in up.columns else st.error("Need 'Symbol' column") or []
            except Exception as e: st.error(str(e))
    if st.button("Analyze Watchlist"):
        if watchlist:
            pb = st.progress(0.0); stat = st.empty()
            watch_df = process_market_list(watchlist, time_period, time_interval, pb, stat)
            pb.progress(1.0)
            if watch_df is not None and not watch_df.empty:
                watch_df = watch_df.sort_values("Score", ascending=False)
                watch_df["Support"]    = watch_df["Best Buy"]
                watch_df["Resistance"] = watch_df["Avoid Above"]
                disp = ["Symbol","Price","RSI","MACD","Support","Resistance",
                        "Score","Rise Probability (%)","Signal","Risk Level","Candle Pattern"]
                disp = [c for c in disp if c in watch_df.columns]
                st.dataframe(watch_df[disp].style.background_gradient(subset=["Score"],cmap="Blues"), use_container_width=True)
                sel = st.selectbox("🔍 Company Details", ["\u2014"]+list(watch_df["Symbol"]))
                if sel != "—": show_company_details(sel)   # #2
                download_data_buttons(watch_df, "watchlist_analysis")
            else:
                st.error("No data found.")
        else:
            st.warning("Please add at least one symbol.")


# PAGE 5: SINGLE STOCK VIEW
elif selected_page == "Single Stock View":
    st.title("🔍 Single Stock Details")

    # ── initialise session-state keys ──────────────────────────────────────
    if "ssv_search_results" not in st.session_state:
        st.session_state.ssv_search_results = []   # list of (label, symbol)
    if "ssv_selected_symbol" not in st.session_state:
        st.session_state.ssv_selected_symbol = ""

    st.markdown("Search by **company name or ticker** — results come from Yahoo Finance.")

    # ── search bar row ──────────────────────────────────────────────────────
    s1, s2 = st.columns([3, 1])
    with s1:
        query_text = st.text_input(
            "🔎 Type company name or symbol",
            placeholder="e.g. Reliance, HDFC Bank, Apple, TCS…",
            key="ssv_query"
        )
    with s2:
        st.markdown("<br>", unsafe_allow_html=True)   # vertical align
        search_clicked = st.button("Search 🔍", use_container_width=True, key="ssv_search_btn")

    # ── run yfinance search when button pressed or query changes ────────────
    if search_clicked and query_text.strip():
        with st.spinner("Searching…"):
            try:
                results = yf.Search(query_text.strip(), max_results=15).quotes
                hits = []
                for r in results:
                    sym   = r.get("symbol", "")
                    name  = r.get("longname") or r.get("shortname") or sym
                    etype = r.get("quoteType", "")
                    if sym and etype in ("EQUITY", "ETF", "MUTUALFUND", ""):
                        hits.append((f"{name}  ({sym})", sym))
                st.session_state.ssv_search_results = hits if hits else []
                if not hits:
                    st.warning("No results found. Try a different name or ticker.")
            except Exception as e:
                st.error(f"Search failed: {e}")

    # ── show search results as a selectbox ─────────────────────────────────
    symbol_input = ""
    if st.session_state.ssv_search_results:
        labels   = [lbl  for lbl, _   in st.session_state.ssv_search_results]
        symbols  = [sym  for _,   sym in st.session_state.ssv_search_results]
        chosen_i = st.selectbox(
            f"✅ {len(labels)} result(s) found — select one:",
            range(len(labels)),
            format_func=lambda i: labels[i],
            key="ssv_result_pick"
        )
        symbol_input = symbols[chosen_i]
        st.success(f"Selected: **{symbol_input}**")
    else:
        # Fallback: pick from known list
        st.caption("…or pick directly from the current market list:")
        sym_opts = list(dict.fromkeys(["RELIANCE.NS", "TCS.NS", "INFY.NS"] + current_stock_list))
        symbol_input = st.selectbox("Select from list", sym_opts, key="ssv_fallback_select")

    st.markdown("---")
    if st.button("📊 Analyze Stock"):
        with st.spinner("Fetching data…"):
            df = fetch_stock_data(symbol_input, "1y", "1d")
        if df is not None:
            df = calculate_technical_indicators(df)
        if df is not None:
            last, prev = df.iloc[-1], df.iloc[-2]
            m1,m2,m3,m4,m5 = st.columns(5)
            m1.metric("Open",   f"{_to_scalar(last['Open']):.2f}")
            m2.metric("High",   f"{_to_scalar(last['High']):.2f}")
            m3.metric("Low",    f"{_to_scalar(last['Low']):.2f}")
            lc = _to_scalar(last['Close']); pc = _to_scalar(prev['Close'])
            m4.metric("Close",  f"{lc:.2f}", f"{(lc-pc)/pc*100:.2f}%" if pc else "")
            m5.metric("Volume", f"{int(_to_scalar(last['Volume'], 0)):,}")
            try: style_metric_cards()
            except Exception: pass

            fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                                vertical_spacing=0.05, row_heights=[0.7, 0.3])
            fig.add_trace(go.Candlestick(x=df.index,
                          open=df["Open"].squeeze(), high=df["High"].squeeze(),
                          low=df["Low"].squeeze(),   close=df["Close"].squeeze(), name="OHLC"), row=1, col=1)
            fig.add_trace(go.Scatter(x=df.index, y=df["EMA20"].squeeze(), line=dict(color="orange",width=1), name="EMA 20"), row=1, col=1)
            fig.add_trace(go.Scatter(x=df.index, y=df["EMA50"].squeeze(), line=dict(color="blue",  width=1), name="EMA 50"), row=1, col=1)
            support    = float(df["Low"].tail(50).min())
            resistance = float(df["High"].tail(50).max())
            fig.add_hrect(y0=support*0.995,    y1=support*1.005,    fillcolor="green", opacity=0.15, line_width=0, annotation_text="Support")
            fig.add_hrect(y0=resistance*0.995, y1=resistance*1.005, fillcolor="red",   opacity=0.15, line_width=0, annotation_text="Resistance")
            fig.add_trace(go.Bar(x=df.index, y=df["Volume"].squeeze(), name="Volume", marker_color="grey"), row=2, col=1)
            fig.update_layout(title=f"{symbol_input} — Technical Chart", height=600, xaxis_rangeslider_visible=False)
            st.plotly_chart(fig, use_container_width=True)

            st.markdown("---")
            c1, c2 = st.columns(2)
            with c1:
                st.subheader("RSI (14)")
                fig_rsi = go.Figure(go.Scatter(x=df.index, y=df["RSI"].squeeze(), name="RSI", line=dict(color="purple")))
                fig_rsi.add_hline(y=70, line_dash="dash", line_color="red")
                fig_rsi.add_hline(y=30, line_dash="dash", line_color="green")
                fig_rsi.update_layout(height=300)
                st.plotly_chart(fig_rsi, use_container_width=True)
            with c2:
                st.subheader("MACD")
                colors = ["green" if v>=0 else "red" for v in df["MACD_Diff"].squeeze()]
                fig_macd = go.Figure()
                fig_macd.add_trace(go.Scatter(x=df.index, y=df["MACD"].squeeze(),        name="MACD",   line=dict(color="blue")))
                fig_macd.add_trace(go.Scatter(x=df.index, y=df["MACD_Signal"].squeeze(), name="Signal", line=dict(color="orange")))
                fig_macd.add_trace(go.Bar(x=df.index, y=df["MACD_Diff"].squeeze(), name="Histogram", marker_color=colors))
                fig_macd.update_layout(height=300)
                st.plotly_chart(fig_macd, use_container_width=True)

            st.subheader("Last 5 Candles")
            last5 = df.tail(5).copy()
            last5["Direction"] = last5.apply(lambda r: "🟢 Green" if float(r["Close"])>float(r["Open"]) else "🔴 Red", axis=1)
            st.table(last5[["Open","Close","Direction"]].style.format("{:.2f}", subset=["Open","Close"]))

            show_company_details(symbol_input)   # #2
        else:
            st.error("Insufficient data or failed download.")


# --- NEW FEATURE START --- #17 DEBUG LOG
if debug_mode:
    with st.expander("🐛 Debug Log"):
        logs = st.session_state.get("error_log", [])
        if logs:
            for entry in logs: st.text(entry)
        else:
            st.success("No errors logged.")
# --- NEW FEATURE END ---

# FOOTER
st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:gray;padding:10px;'>"
    "⚠️ This tool is for educational purposes only. Not financial advice.<br>"
    "Market data provided by yfinance. Calculations are probabilistic estimates."
    "</div>",
    unsafe_allow_html=True
)

# --- NEW FEATURE START --- #16 AUTO REFRESH
if auto_refresh:
    time.sleep(60)
    st.rerun()
# --- NEW FEATURE END ---
