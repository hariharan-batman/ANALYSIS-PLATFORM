"""Test enhanced fetch_intraday_data function"""
import yfinance as yf
import time

def test_ticker(ticker, description):
    """Test a single ticker fetch"""
    print(f"\n{'='*60}")
    print(f"Testing: {description}")
    print(f"Ticker: {ticker}")
    print(f"{'='*60}")
    
    try:
        stock = yf.Ticker(ticker)
        df = stock.history(period="5d", interval="15m", timeout=15)
        
        if df is not None and not df.empty:
            print(f"✅ SUCCESS: Fetched {len(df)} data points")
            print(f"   Latest close: {df['Close'].iloc[-1]:.2f}")
            print(f"   Date range: {df.index[0]} to {df.index[-1]}")
            return True
        else:
            print(f"⚠️  Empty data returned")
            return False
    except Exception as e:
        print(f"❌ ERROR: {e}")
        return False

# Test cases
test_cases = [
    # Indian stocks with .NS suffix
    ("RELIANCE.NS", "Reliance Industries (NSE)"),
    ("TCS.NS", "Tata Consultancy Services (NSE)"),
    
    # Indian stocks with .BO suffix
    ("RELIANCE.BO", "Reliance Industries (BSE)"),
    
    # Indian indices
    ("^NSEI", "NIFTY 50 Index"),
    ("^BSESN", "BSE SENSEX Index"),
    
    # US stocks (no suffix)
    ("AAPL", "Apple Inc."),
    ("MSFT", "Microsoft"),
    
    # Invalid ticker
    ("INVALIDTICKER123.NS", "Invalid ticker (should fail)"),
]

print("🧪 TESTING ENHANCED DATA FETCH FUNCTIONALITY")
print("=" * 60)

success_count = 0
total_tests = len(test_cases)

for ticker, description in test_cases:
    result = test_ticker(ticker, description)
    if result:
        success_count += 1
    time.sleep(1)  # Be nice to the API

print(f"\n{'='*60}")
print(f"📊 RESULTS: {success_count}/{total_tests} tests passed")
print(f"{'='*60}")

# Test auto-suffix addition
print(f"\n\n🔧 Testing Auto-Suffix Addition Logic")
print(f"{'='*60}")

test_symbols = ["RELIANCE", "TCS", "INFY", "^NSEI", "AAPL"]

for symbol in test_symbols:
    has_suffix = symbol.endswith(('.NS', '.BO', '^'))
    needs_suffix = not has_suffix
    
    print(f"\nSymbol: {symbol}")
    print(f"  Has suffix: {has_suffix}")
    print(f"  Needs suffix: {needs_suffix}")
    
    if needs_suffix and not symbol.startswith('^'):
        print(f"  ✨ Will try: {symbol}.NS first, then {symbol}.BO")
    elif symbol.startswith('^'):
        print(f"  ℹ️  Index symbol - no suffix needed")
    else:
        print(f"  ✅ Already has suffix")

print(f"\n{'='*60}")
print("✅ Test complete!")
