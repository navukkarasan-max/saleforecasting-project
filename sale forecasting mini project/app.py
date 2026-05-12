import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from xgboost import XGBRegressor
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="Corporate BI Sales Dashboard", layout="wide")
st.title("🏢 Corporate BI Sales Forecasting Dashboard")

# -----------------------------
# Load & Cache Data
# -----------------------------
@st.cache_data
def load_data(file=None):
    if file:
        df = pd.read_csv(file)
    else:
        df = pd.read_csv("multi_item_sales_with_features.csv")
    df['date'] = pd.to_datetime(df['date'])
    df.sort_values(['item', 'date'], inplace=True)
    return df

uploaded_file = st.file_uploader("Upload Sales CSV", type=["csv"])
df = load_data(uploaded_file)

items = df['item'].unique()
selected_item = st.sidebar.selectbox("Select Item", items)

# -----------------------------
# Feature Engineering (cached per item)
# -----------------------------
@st.cache_data
def prepare_item(df, item):
    idf = df[df['item'] == item].copy()
    idf['lag_1'] = idf['sales'].shift(1)
    idf['lag_7'] = idf['sales'].shift(7)
    idf['rolling_mean_7'] = idf['sales'].rolling(7).mean()
    idf['dayofweek'] = idf['date'].dt.dayofweek
    idf['month'] = idf['date'].dt.month
    idf['is_weekend'] = idf['dayofweek'].isin([5, 6]).astype(int)
    idf.dropna(inplace=True)
    return idf

item_df = prepare_item(df, selected_item)

# -----------------------------
# Train XGBoost (cached per item)
# -----------------------------
FEATURES = ['lag_1', 'lag_7', 'rolling_mean_7', 'dayofweek', 'month', 'is_weekend']

@st.cache_resource
def train_model(item):
    idf = prepare_item(df, item)
    X = idf[FEATURES]
    y = idf['sales']
    model = XGBRegressor(n_estimators=100, max_depth=5, learning_rate=0.1, n_jobs=-1)
    model.fit(X, y)
    return model

model = train_model(selected_item)

# -----------------------------
# Vectorized 2026 Forecast
# -----------------------------
@st.cache_data
def forecast_2026(item):
    idf = prepare_item(df, item)
    # Use a numpy rolling buffer — no DataFrame concat in loop
    sales_history = idf['sales'].values.tolist()

    future_dates = pd.date_range("2026-01-01", "2026-12-31")
    preds = []

    for date in future_dates:
        lag1 = sales_history[-1]
        lag7 = sales_history[-7]
        roll7 = np.mean(sales_history[-7:])
        dow = date.dayofweek
        mon = date.month
        is_we = 1 if dow in [5, 6] else 0

        pred = model.predict([[lag1, lag7, roll7, dow, mon, is_we]])[0]
        preds.append(pred)
        sales_history.append(pred)  # O(1) append, no copy

    forecast_df = pd.DataFrame({'date': future_dates, 'sales': preds})
    return forecast_df

# Trigger forecast only when button pressed OR auto-load
if st.sidebar.button("🚀 Run 2026 Forecast") or 'forecast_df' not in st.session_state:
    with st.spinner("Forecasting..."):
        forecast_df = forecast_2026(selected_item)
        st.session_state['forecast_df'] = forecast_df
        st.session_state['forecast_item'] = selected_item

# Use cached result if item unchanged
if 'forecast_df' in st.session_state:
    if st.session_state.get('forecast_item') != selected_item:
        with st.spinner("Forecasting for new item..."):
            forecast_df = forecast_2026(selected_item)
            st.session_state['forecast_df'] = forecast_df
            st.session_state['forecast_item'] = selected_item
    else:
        forecast_df = st.session_state['forecast_df']

    # -----------------------------
    # Monthly & Yearly Aggregation
    # -----------------------------
    forecast_df['month'] = forecast_df['date'].dt.month
    monthly = forecast_df.groupby('month')['sales'].sum().reset_index()
    yearly_2026 = forecast_df['sales'].sum()

    sales_2025 = item_df[item_df['date'].dt.year == 2025]['sales'].sum()
    growth = ((yearly_2026 - sales_2025) / sales_2025) * 100 if sales_2025 else 0

    best_month = monthly.loc[monthly['sales'].idxmax()]
    worst_month = monthly.loc[monthly['sales'].idxmin()]

    # -----------------------------
    # KPI Dashboard
    # -----------------------------
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("📅 Tomorrow Sales", f"{forecast_df.iloc[0]['sales']:,.0f}")
    col2.metric("📦 2026 Total Sales", f"{yearly_2026:,.0f}")
    col3.metric("📊 Growth vs 2025", f"{growth:.2f}%")
    col4.metric("🏆 Best Month", f"Month {int(best_month['month'])}")
    st.metric("📉 Worst Month", f"Month {int(worst_month['month'])}")

    # -----------------------------
    # Charts
    # -----------------------------
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=forecast_df['date'], y=forecast_df['sales'],
                             mode='lines', name='2026 Forecast'))
    fig.update_layout(title="📈 2026 Sales Forecast Trend",
                      xaxis_title="Date", yaxis_title="Sales",
                      template="plotly_white")
    st.plotly_chart(fig, use_container_width=True)

    fig2 = px.bar(monthly, x='month', y='sales',
                  title="📊 Monthly Sales Distribution 2026")
    st.plotly_chart(fig2, use_container_width=True)

    # -----------------------------
    # Download
    # -----------------------------
    csv = forecast_df.to_csv(index=False).encode("utf-8")
    st.download_button("📥 Download 2026 Forecast CSV", csv,
                       file_name="forecast_2026.csv", mime="text/csv")
