"""
Trading Portfolio Dashboard & Risk Manager
Comprehensive view of positions, P&L tracking, and risk management
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import numpy as np

st.set_page_config(page_title="Portfolio Dashboard", page_icon="💼", layout="wide")

# Custom CSS
st.markdown("""
    <style>
    .stMetric { background-color: rgba(128, 128, 128, 0.1); padding: 15px; border-radius: 10px; }
    h1 { color: #4CAF50; }
    .profit-card { background-color: rgba(76, 175, 80, 0.15); padding: 15px; border-radius: 10px; border-left: 5px solid #4CAF50; }
    .loss-card { background-color: rgba(244, 67, 54, 0.15); padding: 15px; border-radius: 10px; border-left: 5px solid #f44336; }
    .warning-card { background-color: rgba(255, 193, 7, 0.15); padding: 15px; border-radius: 10px; border-left: 5px solid #FFC107; }
    </style>
""", unsafe_allow_html=True)

# Initialize session state for portfolio tracking
if 'portfolio_positions' not in st.session_state:
    st.session_state.portfolio_positions = []
if 'portfolio_history' not in st.session_state:
    st.session_state.portfolio_history = []
if 'account_balance' not in st.session_state:
    st.session_state.account_balance = 100000.0  # Starting capital

st.title("💼 Trading Portfolio Dashboard")
st.markdown("### Track your positions, analyze P&L, and manage risk")

# Sidebar controls
with st.sidebar:
    st.header("Portfolio Controls")
    
    # Account settings
    st.subheader("Account Settings")
    starting_capital = st.number_input(
        "Starting Capital (₹)", 
        min_value=10000, 
        value=int(st.session_state.account_balance),
        step=10000
    )
    
    if st.button("Reset Account"):
        st.session_state.account_balance = starting_capital
        st.session_state.portfolio_positions = []
        st.session_state.portfolio_history = []
        st.success("Account reset!")
        st.rerun()
    
    st.divider()
    
    # Add position
    st.subheader("Add New Position")
    
    position_type = st.selectbox("Type", ["BUY", "SELL"])
    ticker = st.text_input("Ticker", placeholder="RELIANCE.NS")
    quantity = st.number_input("Quantity", min_value=1, value=1)
    entry_price = st.number_input("Entry Price", min_value=0.01, value=100.0, step=0.01)
    
    if st.button("Add Position"):
        if ticker:
            position = {
                'ticker': ticker.upper(),
                'type': position_type,
                'quantity': quantity,
                'entry_price': entry_price,
                'entry_time': datetime.now(),
                'current_price': entry_price,  # Will be updated
                'pnl': 0.0
            }
            st.session_state.portfolio_positions.append(position)
            st.success(f"Added {position_type} position for {ticker}")
            st.rerun()
        else:
            st.error("Please enter a ticker symbol")

# Main dashboard
tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview", "💹 Positions", "📈 P&L Analysis", "⚠️ Risk Management"])

with tab1:
    # Portfolio overview metrics
    st.header("Portfolio Overview")
    
    total_pnl = sum([pos['pnl'] for pos in st.session_state.portfolio_positions])
    total_positions = len(st.session_state.portfolio_positions)
    current_value = st.session_state.account_balance + total_pnl
    pnl_percentage = (total_pnl / st.session_state.account_balance * 100) if st.session_state.account_balance > 0 else 0
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "Account Value",
            f"₹{current_value:,.2f}",
            delta=f"₹{total_pnl:,.2f}"
        )
    
    with col2:
        st.metric(
            "Total P&L",
            f"₹{total_pnl:,.2f}",
            delta=f"{pnl_percentage:.2f}%"
        )
    
    with col3:
        st.metric(
            "Active Positions",
            total_positions
        )
    
    with col4:
        win_rate = 0
        if st.session_state.portfolio_history:
            wins = sum(1 for trade in st.session_state.portfolio_history if trade.get('pnl', 0) > 0)
            win_rate = (wins / len(st.session_state.portfolio_history)) * 100
        st.metric(
            "Win Rate",
            f"{win_rate:.1f}%"
        )
    
    st.divider()
    
    # Portfolio composition
    if st.session_state.portfolio_positions:
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Position Type Distribution")
            type_df = pd.DataFrame(st.session_state.portfolio_positions)
            type_counts = type_df['type'].value_counts()
            
            fig = go.Figure(data=[go.Pie(
                labels=type_counts.index,
                values=type_counts.values,
                hole=0.3,
                marker=dict(colors=['#4CAF50', '#f44336'])
            )])
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("P&L by Position")
            positions_df = pd.DataFrame(st.session_state.portfolio_positions)
            
            fig = go.Figure(data=[go.Bar(
                x=positions_df['ticker'],
                y=positions_df['pnl'],
                marker=dict(color=positions_df['pnl'], colorscale='RdYlGn')
            )])
            fig.update_layout(
                xaxis_title="Ticker",
                yaxis_title="P&L (₹)",
                height=300
            )
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No active positions. Add a position from the sidebar to get started.")

with tab2:
    st.header("Active Positions")
    
    if st.session_state.portfolio_positions:
        # Simulate price updates (in real app, fetch live prices)
        for pos in st.session_state.portfolio_positions:
            # Add small random variation to simulate price movement
            price_change = np.random.uniform(-0.02, 0.02)
            pos['current_price'] = pos['entry_price'] * (1 + price_change)
            
            if pos['type'] == 'BUY':
                pos['pnl'] = (pos['current_price'] - pos['entry_price']) * pos['quantity']
            else:  # SELL
                pos['pnl'] = (pos['entry_price'] - pos['current_price']) * pos['quantity']
        
        # Display positions table
        positions_df = pd.DataFrame(st.session_state.portfolio_positions)
        positions_df['entry_time'] = pd.to_datetime(positions_df['entry_time']).dt.strftime('%Y-%m-%d %H:%M')
        positions_df['pnl_pct'] = ((positions_df['current_price'] - positions_df['entry_price']) / positions_df['entry_price'] * 100)
        
        # Format for display
        display_df = positions_df[['ticker', 'type', 'quantity', 'entry_price', 'current_price', 'pnl', 'pnl_pct', 'entry_time']]
        display_df.columns = ['Ticker', 'Type', 'Qty', 'Entry Price', 'Current Price', 'P&L (₹)', 'P&L %', 'Entry Time']
        
        # Style the dataframe
        def highlight_pnl(row):
            if row['P&L (₹)'] > 0:
                return ['background-color: rgba(76, 175, 80, 0.2)'] * len(row)
            elif row['P&L (₹)'] < 0:
                return ['background-color: rgba(244, 67, 54, 0.2)'] * len(row)
            return [''] * len(row)
        
        styled_df = display_df.style.apply(highlight_pnl, axis=1).format({
            'Entry Price': '₹{:.2f}',
            'Current Price': '₹{:.2f}',
            'P&L (₹)': '₹{:.2f}',
            'P&L %': '{:.2f}%'
        })
        
        st.dataframe(styled_df, use_container_width=True, hide_index=True)
        
        # Close position functionality
        st.divider()
        st.subheader("Close Position")
        
        position_to_close = st.selectbox(
            "Select position to close",
            range(len(st.session_state.portfolio_positions)),
            format_func=lambda i: f"{st.session_state.portfolio_positions[i]['ticker']} - {st.session_state.portfolio_positions[i]['type']}"
        )
        
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Close Selected Position", type="primary"):
                closed_position = st.session_state.portfolio_positions.pop(position_to_close)
                closed_position['exit_time'] = datetime.now()
                closed_position['exit_price'] = closed_position['current_price']
                
                # Add to history
                st.session_state.portfolio_history.append(closed_position)
                
                # Update account balance
                st.session_state.account_balance += closed_position['pnl']
                
                st.success(f"Closed position: {closed_position['ticker']} with P&L: ₹{closed_position['pnl']:.2f}")
                st.rerun()
        
        with col2:
            if st.button("Close All Positions", type="secondary"):
                total_closed_pnl = sum([pos['pnl'] for pos in st.session_state.portfolio_positions])
                
                for pos in st.session_state.portfolio_positions:
                    pos['exit_time'] = datetime.now()
                    pos['exit_price'] = pos['current_price']
                    st.session_state.portfolio_history.append(pos)
                
                st.session_state.account_balance += total_closed_pnl
                st.session_state.portfolio_positions = []
                
                st.success(f"Closed all positions. Total P&L: ₹{total_closed_pnl:.2f}")
                st.rerun()
    else:
        st.info("No active positions")

with tab3:
    st.header("P&L Analysis")
    
    if st.session_state.portfolio_history:
        history_df = pd.DataFrame(st.session_state.portfolio_history)
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            total_trades = len(history_df)
            st.metric("Total Trades", total_trades)
        
        with col2:
            winning_trades = len(history_df[history_df['pnl'] > 0])
            win_rate = (winning_trades / total_trades * 100) if total_trades > 0 else 0
            st.metric("Winning Trades", f"{winning_trades}", delta=f"{win_rate:.1f}%")
        
        with col3:
            losing_trades = len(history_df[history_df['pnl'] < 0])
            st.metric("Losing Trades", losing_trades)
        
        st.divider()
        
        # P&L timeline
        st.subheader("Cumulative P&L Timeline")
        history_df['exit_time'] = pd.to_datetime(history_df['exit_time'])
        history_df = history_df.sort_values('exit_time')
        history_df['cumulative_pnl'] = history_df['pnl'].cumsum()
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=history_df['exit_time'],
            y=history_df['cumulative_pnl'],
            mode='lines+markers',
            name='Cumulative P&L',
            line=dict(width=2),
            marker=dict(size=8, color=history_df['pnl'], colorscale='RdYlGn')
        ))
        fig.update_layout(
            xaxis_title="Date/Time",
            yaxis_title="Cumulative P&L (₹)",
            height=400,
            hovermode='x unified'
        )
        st.plotly_chart(fig, use_container_width=True)
        
        st.divider()
        
        # Trade statistics
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Trade Statistics")
            avg_win = history_df[history_df['pnl'] > 0]['pnl'].mean() if len(history_df[history_df['pnl'] > 0]) > 0 else 0
            avg_loss = history_df[history_df['pnl'] < 0]['pnl'].mean() if len(history_df[history_df['pnl'] < 0]) > 0 else 0
            
            stats_data = {
                'Metric': ['Average Win', 'Average Loss', 'Best Trade', 'Worst Trade', 'Total P&L'],
                'Value': [
                    f"₹{avg_win:.2f}",
                    f"₹{avg_loss:.2f}",
                    f"₹{history_df['pnl'].max():.2f}",
                    f"₹{history_df['pnl'].min():.2f}",
                    f"₹{history_df['pnl'].sum():.2f}"
                ]
            }
            st.dataframe(pd.DataFrame(stats_data), use_container_width=True, hide_index=True)
        
        with col2:
            st.subheader("P&L Distribution")
            fig = go.Figure(data=[go.Histogram(
                x=history_df['pnl'],
                nbinsx=20,
                marker=dict(color=history_df['pnl'], colorscale='RdYlGn')
            )])
            fig.update_layout(
                xaxis_title="P&L (₹)",
                yaxis_title="Frequency",
                height=300
            )
            st.plotly_chart(fig, use_container_width=True)
        
        st.divider()
        
        # Trade history table
        st.subheader("Trade History")
        history_display = history_df[['ticker', 'type', 'quantity', 'entry_price', 'exit_price', 'pnl', 'entry_time', 'exit_time']].copy()
        history_display['entry_time'] = history_display['entry_time'].dt.strftime('%Y-%m-%d %H:%M')
        history_display['exit_time'] = history_display['exit_time'].dt.strftime('%Y-%m-%d %H:%M')
        history_display.columns = ['Ticker', 'Type', 'Qty', 'Entry', 'Exit', 'P&L', 'Entry Time', 'Exit Time']
        
        st.dataframe(
            history_display.style.format({
                'Entry': '₹{:.2f}',
                'Exit': '₹{:.2f}',
                'P&L': '₹{:.2f}'
            }),
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info("No trade history yet. Close some positions to see analysis.")

with tab4:
    st.header("Risk Management")
    
    # Risk metrics
    col1, col2, col3 = st.columns(3)
    
    with col1:
        max_position_size = st.number_input(
            "Max Position Size (₹)",
            min_value=1000,
            value=10000,
            step=1000
        )
    
    with col2:
        max_risk_per_trade = st.slider(
            "Max Risk Per Trade (%)",
            min_value=0.5,
            max_value=5.0,
            value=2.0,
            step=0.5
        )
    
    with col3:
        daily_loss_limit = st.number_input(
            "Daily Loss Limit (₹)",
            min_value=1000,
            value=5000,
            step=500
        )
    
    st.divider()
    
    # Current risk assessment
    st.subheader("Current Risk Assessment")
    
    if st.session_state.portfolio_positions:
        total_exposure = sum([abs(pos['entry_price'] * pos['quantity']) for pos in st.session_state.portfolio_positions])
        total_risk = abs(sum([pos['pnl'] for pos in st.session_state.portfolio_positions if pos['pnl'] < 0]))
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("Total Exposure", f"₹{total_exposure:,.2f}")
            exposure_pct = (total_exposure / st.session_state.account_balance * 100) if st.session_state.account_balance > 0 else 0
            
            if exposure_pct > 100:
                st.error(f"⚠️ Over-leveraged: {exposure_pct:.1f}% of account")
            elif exposure_pct > 75:
                st.warning(f"⚠️ High exposure: {exposure_pct:.1f}% of account")
            else:
                st.success(f"✅ Exposure: {exposure_pct:.1f}% of account")
        
        with col2:
            st.metric("Current Unrealized Risk", f"₹{total_risk:,.2f}")
            risk_pct = (total_risk / st.session_state.account_balance * 100) if st.session_state.account_balance > 0 else 0
            
            if risk_pct > max_risk_per_trade:
                st.error(f"⚠️ Risk exceeds limit: {risk_pct:.2f}%")
            else:
                st.success(f"✅ Risk within limit: {risk_pct:.2f}%")
        
        st.divider()
        
        # Position-level risk
        st.subheader("Position Risk Analysis")
        
        for i, pos in enumerate(st.session_state.portfolio_positions):
            position_value = abs(pos['entry_price'] * pos['quantity'])
            position_risk_pct = abs(pos['pnl'] / position_value * 100) if position_value > 0 else 0
            
            with st.expander(f"{pos['ticker']} - {pos['type']}"):
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Position Value", f"₹{position_value:,.2f}")
                
                with col2:
                    st.metric("Current P&L", f"₹{pos['pnl']:.2f}")
                
                with col3:
                    st.metric("P&L %", f"{position_risk_pct:.2f}%")
                
                # Risk warning
                if position_value > max_position_size:
                    st.warning(f"⚠️ Position size (₹{position_value:,.2f}) exceeds limit (₹{max_position_size:,.2f})")
                
                if abs(position_risk_pct) > max_risk_per_trade:
                    st.error(f"⚠️ Position risk ({position_risk_pct:.2f}%) exceeds limit ({max_risk_per_trade}%)")
    else:
        st.info("No active positions to assess risk")
    
    st.divider()
    
    # Risk recommendations
    st.subheader("Risk Management Tips")
    st.markdown("""
    - **Position Sizing**: Never risk more than 1-2% of your account on a single trade
    - **Stop Loss**: Always use stop losses to limit downside
    - **Diversification**: Don't put all capital in one position or sector
    - **Daily Limits**: Set daily loss limits and stick to them
    - **Review**: Review your trades regularly to identify patterns
    - **Psychology**: Take breaks after consecutive losses
    """)

# Auto-refresh option
st.sidebar.divider()
auto_refresh = st.sidebar.checkbox("Auto-refresh (simulate live prices)", value=False)
if auto_refresh:
    import time
    time.sleep(2)
    st.rerun()
