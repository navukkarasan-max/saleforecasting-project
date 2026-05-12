import streamlit as st
import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import plotly.graph_objects as go
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(page_title="Advanced Sales Forecasting", layout="wide")
st.title("📈 Advanced Multi-Item Sales Forecasting Dashboard")

# -------------------------------
# LOAD & CACHE DATA
# -------------------------------
@st.cache_data
def load_data(file=None):
    if file:
        df = pd.read_csv(file)
    else:
        df = pd.read_csv("multi_item_sales_with_features.csv")
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values(['item', 'date'])

    # Feature engineering — done once for all items
    df['prev_sales'] = df.groupby('item')['sales'].shift(1)
    df['lag_7'] = df.groupby('item')['sales'].shift(7)
    df['rolling_mean_7'] = df.groupby('item')['sales'].transform(
        lambda x: x.rolling(7).mean())
    df['rolling_mean_14'] = df.groupby('item')['sales'].transform(
        lambda x: x.rolling(14).mean())
    df['dayofweek'] = df['date'].dt.dayofweek
    df['weekofyear'] = df['date'].dt.isocalendar().week.astype(int)
    df['month'] = df['date'].dt.month
    df['is_weekend'] = df['dayofweek'].isin([5, 6]).astype(int)
    df.dropna(inplace=True)
    return df

uploaded_file = st.file_uploader("Upload multi_item_sales_with_features.csv", type=["csv"])
df = load_data(uploaded_file)

# -------------------------------
# SIDEBAR
# -------------------------------
items = df['item'].unique()
selected_item = st.sidebar.selectbox("Select Item", items)
forecast_days = st.sidebar.slider("Forecast Days", 7, 60, 30)

FEATURES = [
    'prev_sales', 'lag_7', 'rolling_mean_7', 'rolling_mean_14',
    'dayofweek', 'weekofyear', 'month', 'is_weekend'
]

# -------------------------------
# TRAIN MODEL (cached per item)
# -------------------------------
@st.cache_resource
def train_model(item):
    idf = df[df['item'] == item]
    X = idf[FEATURES]
    y = idf['sales']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False)
    model = XGBRegressor(
        n_estimators=100, learning_rate=0.1,
        max_depth=6, n_jobs=-1, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    std_dev = (y_test - y_pred).std()
    return model, X_test, y_test, y_pred, mae, std_dev

model, X_test, y_test, y_pred, mae, std_dev = train_model(selected_item)
item_df = df[df['item'] == selected_item].copy()

st.metric("Model MAE", f"{mae:.2f}")

# -------------------------------
# ACTUAL VS PREDICTED PLOT
# -------------------------------
st.subheader("📊 Actual vs Predicted Sales")

plot_df = item_df.loc[y_test.index].copy()
plot_df['Predicted'] = y_pred

fig = go.Figure()
fig.add_trace(go.Scatter(x=plot_df['date'], y=plot_df['sales'],
                         mode='lines', name='Actual Sales'))
fig.add_trace(go.Scatter(x=plot_df['date'], y=plot_df['Predicted'],
                         mode='lines', name='Predicted Sales'))
fig.update_layout(template="plotly_white", height=500)
st.plotly_chart(fig, use_container_width=True)

# -------------------------------
# MULTI-STEP FORECAST (vectorized buffer)
# -------------------------------
if st.button("🚀 Forecast Future Days"):

    last_row = item_df.iloc[-1]
    last_date = last_row['date']

    # Rolling buffer — avoid DataFrame concat in loop
    sales_buf = item_df['sales'].values.tolist()
    future_data = []

    for i in range(forecast_days):
        next_date = last_date + pd.Timedelta(days=i + 1)

        ps = sales_buf[-1]
        l7 = sales_buf[-7] if len(sales_buf) >= 7 else ps
        rm7 = np.mean(sales_buf[-7:])
        rm14 = np.mean(sales_buf[-14:]) if len(sales_buf) >= 14 else rm7
        dow = next_date.dayofweek
        woy = next_date.isocalendar().week
        mon = next_date.month
        is_we = 1 if dow in [5, 6] else 0

        pred = model.predict([[ps, l7, rm7, rm14, dow, woy, mon, is_we]])[0]
        lower = pred - 1.96 * std_dev
        upper = pred + 1.96 * std_dev

        future_data.append({
            "date": next_date,
            "predicted_sales": round(pred, 2),
            "lower_ci": round(lower, 2),
            "upper_ci": round(upper, 2)
        })
        sales_buf.append(pred)

    forecast_df = pd.DataFrame(future_data)

    st.subheader("📅 Future Forecast with Confidence Interval")
    st.dataframe(forecast_df)

    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=forecast_df['date'], y=forecast_df['predicted_sales'],
                              mode='lines+markers', name='Forecast'))
    fig2.add_trace(go.Scatter(x=forecast_df['date'], y=forecast_df['upper_ci'],
                              line=dict(width=0), showlegend=False))
    fig2.add_trace(go.Scatter(x=forecast_df['date'], y=forecast_df['lower_ci'],
                              fill='tonexty', name='95% Confidence Interval'))
    fig2.update_layout(template="plotly_white", height=500)
    st.plotly_chart(fig2, use_container_width=True)

    csv = forecast_df.to_csv(index=False).encode("utf-8")
    st.download_button("📥 Download Forecast CSV", csv,
                       file_name=f"{selected_item}_forecast.csv",
                       mime="text/csv")
