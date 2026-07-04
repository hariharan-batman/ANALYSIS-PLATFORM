"""Test ^NSEI data fetching"""
import yfinance as yf
import time

print("Testing ^NSEI data fetch...")
print("=" * 50)

# Test 1: Basic fetch
try:
    print("\n1. Testing basic yfinance fetch for ^NSEI")
    nifty = yf.Ticker("^NSEI")
    nifty_data = nifty.history(period="2d", interval="15m", timeout=10)
    
    if not nifty_data.empty:
        print(f"   ✅ SUCCESS: Fetched {len(nifty_data)} data points")
        print(f"   Last close: {nifty_data['Close'].iloc[-1]:.2f}")
    else:
        print("   ⚠️  WARNING: Data is empty")
except Exception as e:
    print(f"   ❌ ERROR: {e}")

# Test 2: Retry mechanism
print("\n2. Testing retry mechanism...")
for attempt in range(2):
    try:
        print(f"   Attempt {attempt + 1}...")
        nifty = yf.Ticker("^NSEI")
        nifty_data = nifty.history(period="2d", interval="15m", timeout=10)
        if not nifty_data.empty:
            print(f"   ✅ SUCCESS on attempt {attempt + 1}")
            break
        else:
            if attempt < 1:
                time.sleep(1)
                continue
    except Exception as e:
        print(f"   Attempt {attempt + 1} failed: {e}")
        if attempt < 1:
            time.sleep(1)
            continue
else:
    print("   ⚠️  All attempts failed, using fallback")

# Test 3: VIX fetch
try:
    print("\n3. Testing India VIX fetch...")
    vix = yf.Ticker("^INDIAVIX")
    vix_data = vix.history(period="1d", interval="15m", timeout=10)
    if not vix_data.empty:
        print(f"   ✅ SUCCESS: VIX = {vix_data['Close'].iloc[-1]:.2f}")
    else:
        print("   ⚠️  WARNING: Using default VIX value (15)")
except Exception as e:
    print(f"   ⚠️  VIX fetch failed, using default: {e}")

print("\n" + "=" * 50)
print("Test complete!")
