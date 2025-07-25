import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_squared_error, mean_absolute_error
import os
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(page_title="SARIMA Forecast App", layout="centered")
st.title("📊 SARIMA Forecasting for Sales Data")

# Upload CSV
uploaded_file = st.file_uploader("Upload your 'salesmonthly.csv' file", type="csv")

# MAPE function
def mean_absolute_percentage_error(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    return np.mean(np.abs((y_true - y_pred) / np.where(y_true == 0, 1, y_true))) * 100

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    df['datum'] = pd.to_datetime(df['datum'])
    df.sort_values('datum', inplace=True)

    # Get numeric columns
    sales_columns = df.select_dtypes(include=[np.number]).columns.tolist()

    if not sales_columns:
        st.warning("No numeric sales columns found in the uploaded file.")
    else:
        st.success("✅ File loaded successfully!")
        selected_col = st.selectbox("📊 Select a column to forecast", sales_columns)

        # Preprocess for SARIMA
        ts_df = df[['datum', selected_col]].copy()
        ts_df.set_index('datum', inplace=True)
        ts_df = ts_df.resample('MS').mean()
        ts_df = ts_df.fillna(method='ffill')

        train = ts_df.iloc[:-12]
        test = ts_df.iloc[-12:]

        # SARIMA model configuration
        order = (1, 1, 1)
        seasonal_order = (1, 1, 1, 12)

        model = SARIMAX(train, order=order, seasonal_order=seasonal_order)
        result = model.fit(disp=False)

        forecast = result.forecast(steps=12)
        forecast.index = test.index

        # Metrics
        rmse = np.sqrt(mean_squared_error(test[selected_col], forecast))
        mae = mean_absolute_error(test[selected_col], forecast)
        mape = mean_absolute_percentage_error(test[selected_col], forecast)
        accuracy = 100 - mape

        st.subheader(f"📈 Forecast Plot for: {selected_col}")
        fig, ax = plt.subplots(figsize=(15, 5))
        ax.plot(train.index, train[selected_col], label='Train', color='blue')
        ax.plot(test.index, test[selected_col], label='Test', color='orange')
        ax.plot(forecast.index, forecast, label='Forecast', color='green', linestyle='--')
        ax.set_title(f"SARIMA Forecast for {selected_col}")
        ax.set_xlabel("Date")
        ax.set_ylabel("Sales")
        ax.legend()
        ax.grid(True)
        st.pyplot(fig)

        # Display metrics
        st.success(f"✅ RMSE for {selected_col}: {rmse:.2f}")
        st.success(f"✅ MAE for {selected_col}: {mae:.2f}")
        st.success(f"✅ MAPE for {selected_col}: {mape:.2f}%")
        st.success(f"✅ Forecast Accuracy for {selected_col}: {accuracy:.2f}%")

        if st.checkbox("📋 Show forecast vs actual table"):
            comparison_df = test.copy()
            comparison_df['Forecast'] = forecast.values
            st.dataframe(comparison_df.rename(columns={selected_col: 'Actual'}))

        # Batch forecasting
        if st.button("Run Forecast for All Columns"):
            st.info("Running forecasts for all columns. Please wait...")
            os.makedirs("sarima_forecasts", exist_ok=True)
            results = []

            progress_bar = st.progress(0)
            for i, col in enumerate(sales_columns):
                ts_df = df[['datum', col]].copy()
                ts_df.set_index('datum', inplace=True)
                ts_df = ts_df.resample('MS').mean()
                ts_df = ts_df.fillna(method='ffill')

                train = ts_df.iloc[:-12]
                test = ts_df.iloc[-12:]

                try:
                    model = SARIMAX(train, order=order, seasonal_order=seasonal_order)
                    result = model.fit(disp=False)
                    forecast = result.forecast(steps=12)
                    forecast.index = test.index

                    rmse = np.sqrt(mean_squared_error(test[col], forecast))
                    mae = mean_absolute_error(test[col], forecast)
                    mape = mean_absolute_percentage_error(test[col], forecast)
                    accuracy = 100 - mape

                    results.append({
                        "Column": col,
                        "RMSE": round(rmse, 2),
                        "MAE": round(mae, 2),
                        "MAPE (%)": round(mape, 2),
                        "Accuracy (%)": round(accuracy, 2)
                    })

                    # Save plot
                    fig, ax = plt.subplots(figsize=(8, 4))
                    ax.plot(train.index, train[col], label='Train', color='blue')
                    ax.plot(test.index, test[col], label='Test', color='orange')
                    ax.plot(forecast.index, forecast, label='Forecast', color='green', linestyle='--')
                    ax.set_title(f"{col} Forecast")
                    ax.legend()
                    ax.grid(True)
                    plt.tight_layout()
                    plt.savefig(f'sarima_forecasts/{col}_forecast.png')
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
            st.download_button("⬇️ Download Forecast Metrics CSV", data=csv, file_name="sarima_metrics_summary.csv", mime='text/csv')

else:
    st.info("📂 Please upload a CSV file with a 'datum' column and numeric sales data.")
