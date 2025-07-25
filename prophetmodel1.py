import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from prophet import Prophet
from sklearn.metrics import mean_squared_error, mean_absolute_error
import numpy as np
import os

st.set_page_config(page_title="Prophet Forecast App", layout="centered")
st.title("🔮 Prophet Forecasting for Sales Data")

# MAPE helper function
def mean_absolute_percentage_error(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    return np.mean(np.abs((y_true - y_pred) / np.where(y_true == 0, 1, y_true))) * 100

# Upload CSV file
uploaded_file = st.file_uploader("Upload your 'salesmonthly.csv' file", type="csv")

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

        prophet_df = df[['datum', selected_col]].rename(columns={'datum': 'ds', selected_col: 'y'})
        train_df = prophet_df.iloc[:-12]
        test_df = prophet_df.iloc[-12:].copy()

        model = Prophet()
        with st.spinner(f"Training Prophet model for {selected_col}..."):
            model.fit(train_df)

        future = model.make_future_dataframe(periods=12, freq='M')
        forecast = model.predict(future)

        forecast_df = forecast[['ds', 'yhat']].set_index('ds')
        test_df.set_index('ds', inplace=True)
        combined = test_df.join(forecast_df, how='left')

        # Calculate metrics
        rmse = np.sqrt(mean_squared_error(combined['y'], combined['yhat']))
        mae = mean_absolute_error(combined['y'], combined['yhat'])
        mape = mean_absolute_percentage_error(combined['y'], combined['yhat'])
        accuracy = 100 - mape

        # Plot
        st.subheader(f"📈 Forecast Plot for: {selected_col}")
        fig, ax = plt.subplots(figsize=(15, 5))
        ax.plot(train_df['ds'], train_df['y'], label='Train', color='blue')
        ax.plot(test_df.index, test_df['y'], label='Test', color='orange')
        ax.plot(forecast_df.index[-12:], forecast_df['yhat'][-12:], label='Forecast', color='green', linestyle='--')
        ax.set_title(f"Prophet Forecast for {selected_col}")
        ax.set_xlabel("Date")
        ax.set_ylabel("Sales")
        ax.legend()
        ax.grid(True)
        st.pyplot(fig)

        # Display metrics
        st.success(f"✅ RMSE: {rmse:.2f}")
        st.success(f"✅ MAE: {mae:.2f}")
        st.success(f"✅ MAPE: {mape:.2f}%")
        st.success(f"✅ Accuracy: {accuracy:.2f}%")

        if st.checkbox("📋 Show forecast vs actual table"):
            st.dataframe(combined.rename(columns={'y': 'Actual', 'yhat': 'Forecast'}))

        # Batch forecasting
        if st.button("Run Forecast for All Columns"):
            st.info("Running forecasts for all columns. This may take a moment...")
            os.makedirs("prophet_forecasts", exist_ok=True)
            results = []

            progress_bar = st.progress(0)
            for i, col in enumerate(sales_columns):
                prophet_df = df[['datum', col]].rename(columns={'datum': 'ds', col: 'y'})
                train_df = prophet_df.iloc[:-12]
                test_df = prophet_df.iloc[-12:].copy()

                try:
                    model = Prophet()
                    model.fit(train_df)

                    future = model.make_future_dataframe(periods=12, freq='M')
                    forecast = model.predict(future)

                    forecast_df = forecast[['ds', 'yhat']].set_index('ds')
                    test_df.set_index('ds', inplace=True)
                    combined = test_df.join(forecast_df, how='left')

                    rmse = np.sqrt(mean_squared_error(combined['y'], combined['yhat']))
                    mae = mean_absolute_error(combined['y'], combined['yhat'])
                    mape = mean_absolute_percentage_error(combined['y'], combined['yhat'])
                    accuracy = 100 - mape

                    results.append({
                        "Column": col,
                        "RMSE": round(rmse, 2),
                        "MAE": round(mae, 2),
                        "MAPE (%)": round(mape, 2),
                        "Accuracy (%)": round(accuracy, 2)
                    })

                    # Save forecast plot
                    fig, ax = plt.subplots(figsize=(8, 4))
                    ax.plot(train_df['ds'], train_df['y'], label='Train', color='blue')
                    ax.plot(test_df.index, test_df['y'], label='Test', color='orange')
                    ax.plot(forecast_df.index[-12:], forecast_df['yhat'][-12:], label='Forecast', color='green', linestyle='--')
                    ax.set_title(f"{col} Forecast")
                    ax.legend()
                    ax.grid(True)
                    plt.tight_layout()
                    plt.savefig(f'prophet_forecasts/{col}_forecast.png')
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

            # Download button
            csv = results_df.to_csv(index=False).encode('utf-8')
            st.download_button("⬇️ Download Metrics CSV", data=csv, file_name="prophet_metrics_summary.csv", mime='text/csv')

else:
    st.info("📂 Please upload a CSV file with a 'datum' column and numeric sales data.")
