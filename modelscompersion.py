import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
from prophet import Prophet
from sklearn.metrics import mean_squared_error, mean_absolute_error
from xgboost import XGBRegressor
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(page_title="Forecasting Comparison App", layout="centered")
st.title("🔮 Forecasting Comparison: SARIMA vs Prophet vs XGBoost")

# Upload CSV
uploaded_file = st.file_uploader("📂 Upload your 'csv' file", type="csv")

# MAPE helper
def mean_absolute_percentage_error(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    return np.mean(np.abs((y_true - y_pred) / np.where(y_true == 0, 1, y_true))) * 100

# Lag features for XGBoost
def create_lag_features(series, n_lags=12):
    df = pd.DataFrame(series)
    for i in range(1, n_lags+1):
        df[f'lag_{i}'] = df.iloc[:,0].shift(i)
    df.dropna(inplace=True)
    return df

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    df['datum'] = pd.to_datetime(df['datum'])
    df.sort_values('datum', inplace=True)
    
    sales_columns = df.select_dtypes(include=[np.number]).columns.tolist()

    if not sales_columns:
        st.warning("No numeric columns found.")
    else:
        selected_col = st.selectbox("📊 Select a column to forecast", sales_columns)
        
        ts_df = df[['datum', selected_col]].copy()
        ts_df = ts_df.set_index('datum').resample('MS').mean()
        ts_df.fillna(method='ffill', inplace=True)
        forecast_horizon = 12
        
        train = ts_df.iloc[:-forecast_horizon]
        test = ts_df.iloc[-forecast_horizon:]
        test_index = test.index

        ####=================== SARIMA ===================####
        sarima_model = SARIMAX(train, order=(1, 1, 1), seasonal_order=(1, 1, 1, 12))
        sarima_result = sarima_model.fit(disp=False)
        sarima_forecast = sarima_result.forecast(steps=forecast_horizon)

        ####=================== Prophet ===================####
        prophet_df = ts_df.reset_index().rename(columns={'datum': 'ds', selected_col: 'y'})
        prophet_train = prophet_df[:-forecast_horizon]
        prophet_model = Prophet()
        prophet_model.fit(prophet_train)
        future = prophet_model.make_future_dataframe(periods=forecast_horizon, freq='MS')
        forecast_prophet = prophet_model.predict(future)
        prophet_forecast = forecast_prophet.set_index('ds')[['yhat']].iloc[-forecast_horizon:]

        ####=================== XGBoost ===================####
        lagged_df = create_lag_features(ts_df[selected_col], n_lags=12)
        xgb_train = lagged_df.iloc[:-forecast_horizon]
        xgb_test = lagged_df.iloc[-forecast_horizon:]

        X_train, y_train = xgb_train.drop(columns=[selected_col]), xgb_train[selected_col]
        X_test, y_test = xgb_test.drop(columns=[selected_col]), xgb_test[selected_col]

        xgb_model = XGBRegressor(n_estimators=100)
        xgb_model.fit(X_train, y_train)
        xgb_forecast = xgb_model.predict(X_test)

        ####=================== Metrics ===================####
        metrics = []

        for name, pred, actual in [
            ("SARIMA", sarima_forecast, test[selected_col]),
            ("Prophet", prophet_forecast['yhat'].values, test[selected_col]),
            ("XGBoost", xgb_forecast, y_test)
        ]:
            rmse = np.sqrt(mean_squared_error(actual, pred))
            mae = mean_absolute_error(actual, pred)
            mape = mean_absolute_percentage_error(actual, pred)
            accuracy = 100 - mape
            metrics.append({
                "Model": name,
                "RMSE": round(rmse, 2),
                "MAE": round(mae, 2),
                "MAPE (%)": round(mape, 2),
                "Accuracy (%)": round(accuracy, 2)
            })

        results_df = pd.DataFrame(metrics)
        st.subheader("📋 Forecast Accuracy Comparison")
        st.dataframe(results_df)

        ####=================== Plot ===================####
        st.subheader(f"📈 Forecast Plot for: {selected_col}")
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.plot(train.index, train[selected_col], label='Train', color='blue')
        ax.plot(test.index, test[selected_col], label='Test', color='black', linestyle='-')

        ax.plot(test_index, sarima_forecast, label='SARIMA', color='red', linestyle='--')
        ax.plot(test_index, prophet_forecast['yhat'], label='Prophet', color='green', linestyle='--')
        ax.plot(test_index, xgb_forecast, label='XGBoost', color='orange', linestyle='--')

        ax.set_title(f"Forecast Comparison for {selected_col}")
        ax.set_xlabel("Date")
        ax.set_ylabel("Sales")
        ax.legend()
        ax.grid(True)
        st.pyplot(fig)

        if st.checkbox("📋 Show forecast vs actual table"):
            comparison_df = pd.DataFrame({
                'Actual': test[selected_col].values,
                'SARIMA': sarima_forecast.values,
                'Prophet': prophet_forecast['yhat'].values,
                'XGBoost': xgb_forecast
            }, index=test_index)
            st.dataframe(comparison_df)

        csv = results_df.to_csv(index=False).encode('utf-8')
        st.download_button("⬇️ Download Comparison CSV", data=csv, file_name="forecast_comparison_metrics.csv", mime='text/csv')
else:
    st.info("📂 Please upload a CSV file with a 'datum' column and numeric sales data.")
