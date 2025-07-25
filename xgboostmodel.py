import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
import os
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(page_title="XGBoost Forecast App", layout="centered")
st.title("📊 XGBoost Forecasting for Sales Data")

uploaded_file = st.file_uploader("Upload your 'salesmonthly.csv' file", type="csv")

def mean_absolute_percentage_error(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    return np.mean(np.abs((y_true - y_pred) / np.where(y_true == 0, 1, y_true))) * 100

# Function to create lag features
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
        st.warning("No numeric sales columns found.")
    else:
        st.success("✅ File loaded successfully!")
        selected_col = st.selectbox("📊 Select a column to forecast", sales_columns)

        ts_df = df[['datum', selected_col]].copy()
        ts_df.set_index('datum', inplace=True)
        ts_df = ts_df.resample('MS').mean()
        ts_df = ts_df.fillna(method='ffill')

        # Create lagged dataset
        lags = 12
        lagged_df = create_lag_features(ts_df[selected_col], n_lags=lags)

        # Train/test split
        train = lagged_df.iloc[:-12]
        test = lagged_df.iloc[-12:]

        X_train, y_train = train.drop(columns=[selected_col]), train[selected_col]
        X_test, y_test = test.drop(columns=[selected_col]), test[selected_col]

        model = XGBRegressor(n_estimators=100)
        model.fit(X_train, y_train)
        forecast = model.predict(X_test)

        test_index = ts_df.index[-12:]

        # Evaluation
        rmse = np.sqrt(mean_squared_error(y_test, forecast))
        mae = mean_absolute_error(y_test, forecast)
        mape = mean_absolute_percentage_error(y_test, forecast)
        accuracy = 100 - mape

        st.subheader(f"📈 Forecast Plot for: {selected_col}")
        fig, ax = plt.subplots(figsize=(15, 5))
        ax.plot(ts_df.index[:-12], ts_df[selected_col].iloc[:-12], label='Train', color='blue')
        ax.plot(test_index, y_test, label='Test', color='orange')
        ax.plot(test_index, forecast, label='Forecast', color='green', linestyle='--')
        ax.set_title(f"XGBoost Forecast for {selected_col}")
        ax.set_xlabel("Date")
        ax.set_ylabel("Sales")
        ax.legend()
        ax.grid(True)
        st.pyplot(fig)

        st.success(f"✅ RMSE: {rmse:.2f}")
        st.success(f"✅ MAE: {mae:.2f}")
        st.success(f"✅ MAPE: {mape:.2f}%")
        st.success(f"✅ Forecast Accuracy: {accuracy:.2f}%")

        if st.checkbox("📋 Show forecast vs actual table"):
            comparison_df = pd.DataFrame({
                "Actual": y_test.values,
                "Forecast": forecast
            }, index=test_index)
            st.dataframe(comparison_df)

        # Batch forecast
        if st.button("Run Forecast for All Columns"):
            st.info("Running forecasts for all columns. Please wait...")
            os.makedirs("xgb_forecasts", exist_ok=True)
            results = []

            progress_bar = st.progress(0)
            for i, col in enumerate(sales_columns):
                ts_df = df[['datum', col]].copy()
                ts_df.set_index('datum', inplace=True)
                ts_df = ts_df.resample('MS').mean()
                ts_df = ts_df.fillna(method='ffill')

                try:
                    lagged_df = create_lag_features(ts_df[col], n_lags=lags)
                    train = lagged_df.iloc[:-12]
                    test = lagged_df.iloc[-12:]

                    X_train, y_train = train.drop(columns=[col]), train[col]
                    X_test, y_test = test.drop(columns=[col]), test[col]

                    model = XGBRegressor(n_estimators=100)
                    model.fit(X_train, y_train)
                    forecast = model.predict(X_test)
                    test_index = ts_df.index[-12:]

                    rmse = np.sqrt(mean_squared_error(y_test, forecast))
                    mae = mean_absolute_error(y_test, forecast)
                    mape = mean_absolute_percentage_error(y_test, forecast)
                    accuracy = 100 - mape

                    results.append({
                        "Column": col,
                        "RMSE": round(rmse, 2),
                        "MAE": round(mae, 2),
                        "MAPE (%)": round(mape, 2),
                        "Accuracy (%)": round(accuracy, 2)
                    })

                    fig, ax = plt.subplots(figsize=(8, 4))
                    ax.plot(ts_df.index[:-12], ts_df[col].iloc[:-12], label='Train', color='blue')
                    ax.plot(test_index, y_test, label='Test', color='orange')
                    ax.plot(test_index, forecast, label='Forecast', color='green', linestyle='--')
                    ax.set_title(f"{col} Forecast")
                    ax.legend()
                    ax.grid(True)
                    plt.tight_layout()
                    plt.savefig(f"xgb_forecasts/{col}_forecast.png")
                    plt.close()

                except Exception as e:
                    results.append({
                        "Column": col,
                        "RMSE": "Error",
                        "MAE": "Error",
                        "MAPE (%)": "Error",
                        "Accuracy (%)": "Error"
                    })
                    st.warning(f"⚠️ Forecast failed for {col}: {e}")

                progress_bar.progress((i + 1) / len(sales_columns))

            results_df = pd.DataFrame(results)
            st.subheader("📋 Forecast Accuracy Summary")
            st.dataframe(results_df)

            csv = results_df.to_csv(index=False).encode('utf-8')
            st.download_button("⬇️ Download Forecast Metrics CSV", data=csv, file_name="xgb_metrics_summary.csv", mime='text/csv')

else:
    st.info("📂 Please upload a CSV file with a 'datum' column and numeric sales data.")
