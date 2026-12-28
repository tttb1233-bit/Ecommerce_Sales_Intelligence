
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from io import BytesIO
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

# ==========================================
# 1. WEBSITE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="E-commerce Sales Intelligence",
    page_icon="📊",
    layout="wide"
)

st.title("📊 E-commerce Sales Intelligence")
st.markdown("### Sales Analysis and Business Intelligence Platform")
st.write("Analyze sales, products, customers and business performance.")
st.divider()

# ==========================================
# 2. SIDEBAR
# ==========================================

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Choose a section",
    [
        "Executive Dashboard",
        "Product Analysis",
        "Regional Analysis",
        "Customer Analysis",
        "Customer Segmentation"
    ]
)
page = st.sidebar.radio(
    "Choose a section",
    [
        "Executive Dashboard",
        "Product Analysis",
        "Regional Analysis",
        "Customer Analysis",
        "Customer Segmentation",
        "Sales Forecasting"
    ]
)

st.sidebar.divider()
st.sidebar.subheader("Upload Sales Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Upload CSV or Excel file",
    type=["csv", "xlsx"]
)

# ==========================================
# 3. DATA UPLOAD
# ==========================================

if uploaded_file is None:

    st.info("Upload your Online Retail dataset using the sidebar.")

    st.subheader("Website Features")

    col1, col2, col3 = st.columns(3)

    col1.metric("Sales Analytics", "Available")
    col2.metric("Customer Analysis", "Available")
    col3.metric("Machine Learning", "New")

    st.markdown("""
    **Available features:**

    - Business performance dashboard
    - Product sales analysis
    - Regional sales analysis
    - Customer spending analysis
    - RFM customer segmentation
    - K-Means clustering
    - Downloadable sales data
    """)

else:

    try:

        # ==================================
        # 4. READ DATASET
        # ==================================

        if uploaded_file.name.lower().endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)

        df.columns = df.columns.astype(str).str.strip()

        st.success("Dataset uploaded successfully!")

        # ==================================
        # 5. CHECK REQUIRED COLUMNS
        # ==================================

        required_columns = [
            "InvoiceNo",
            "Quantity",
            "InvoiceDate",
            "UnitPrice"
        ]

        missing_columns = [
            col for col in required_columns
            if col not in df.columns
        ]

        if missing_columns:
            st.error(
                "Missing columns: " + ", ".join(missing_columns)
            )
            st.stop()

        "Customer Segmentation",
        "Sales Forecasting",
        "Business Insights"
                # ==================================
        # BUSINESS INSIGHTS
        # ==================================

        elif page == "Business Insights":

            st.header("Business Insights")

            st.write(
                "Automatically generated insights from your sales data."
            )

            # --------------------------------
            # 1. Best-performing product
            # --------------------------------

            st.subheader("Top Performing Product")

            product_data = (
                df.dropna(subset=["Description"])
                .groupby("Description")["Revenue"]
                .sum()
                .sort_values(ascending=False)
            )

            if not product_data.empty:

                best_product = product_data.index[0]
                best_product_revenue = product_data.iloc[0]

                st.success(
                    f"Your highest-revenue product is "
                    f"{best_product}, generating "
                    f"£{best_product_revenue:,.2f}."
                )

            else:
                st.info("Product information is unavailable.")

            # --------------------------------
            # 2. Best-performing country
            # --------------------------------

            st.subheader("Top Performing Country")

            country_data = (
                df.groupby("Country")["Revenue"]
                .sum()
                .sort_values(ascending=False)
            )

            if not country_data.empty:

                best_country = country_data.index[0]
                country_revenue = country_data.iloc[0]

                st.success(
                    f"{best_country} generates the highest "
                    f"revenue: £{country_revenue:,.2f}."
                )

            # --------------------------------
            # 3. Sales by weekday
            # --------------------------------

            st.subheader("Sales by Day of the Week")

            weekday_order = [
                "Monday",
                "Tuesday",
                "Wednesday",
                "Thursday",
                "Friday",
                "Saturday",
                "Sunday"
            ]

            weekday_data = df.copy()

            weekday_data["Day"] = (
                weekday_data["InvoiceDate"].dt.day_name()
            )

            weekday_sales = (
                weekday_data.groupby("Day")["Revenue"]
                .sum()
                .reindex(weekday_order, fill_value=0)
                .reset_index()
            )

            fig_weekday = px.bar(
                weekday_sales,
                x="Day",
                y="Revenue",
                title="Revenue by Day of the Week"
            )

            st.plotly_chart(
                fig_weekday,
                use_container_width=True
            )

            if weekday_sales["Revenue"].sum() > 0:

                best_day = weekday_sales.loc[
                    weekday_sales["Revenue"].idxmax(),
                    "Day"
                ]

                st.info(
                    f"Your strongest sales day in the selected "
                    f"period is {best_day}."
                )

            # --------------------------------
            # 4. Monthly revenue trend
            # --------------------------------

            st.subheader("Monthly Revenue Trend")

            monthly_data = (
                df.set_index("InvoiceDate")
                .resample("MS")["Revenue"]
                .sum()
                .reset_index()
            )

            if len(monthly_data) >= 2:

                fig_monthly = px.line(
                    monthly_data,
                    x="InvoiceDate",
                    y="Revenue",
                    markers=True,
                    title="Monthly Revenue Trend"
                )

                st.plotly_chart(
                    fig_monthly,
                    use_container_width=True
                )

                first_revenue = monthly_data[
                    "Revenue"
                ].iloc[0]

                latest_revenue = monthly_data[
                    "Revenue"
                ].iloc[-1]

                if first_revenue > 0:

                    percentage_change = (
                        (latest_revenue - first_revenue)
                        / first_revenue
                    ) * 100

                    if percentage_change > 0:

                        st.success(
                            f"Revenue increased by "
                            f"{percentage_change:.2f}% "
                            f"between the first and last "
                            f"months in the selected period."
                        )

                    elif percentage_change < 0:

                        st.warning(
                            f"Revenue decreased by "
                            f"{abs(percentage_change):.2f}% "
                            f"between the first and last "
                            f"months in the selected period."
                        )

                    else:

                        st.info(
                            "Revenue was unchanged between "
                            "the first and last months."
                        )

                else:

                    st.info(
                        "Percentage change cannot be calculated "
                        "because the first month's revenue is zero."
                    )

            else:

                st.info(
                    "At least two months of sales data are "
                    "required to display a monthly trend."
                )

            # --------------------------------
            # 5. Business summary
            # --------------------------------

            st.subheader("Business Summary")

            total_revenue = df["Revenue"].sum()

            total_orders = df["InvoiceNo"].nunique()

            total_customers = df["CustomerID"].nunique()

            average_order_value = (
                total_revenue / total_orders
                if total_orders > 0 else 0
            )

            col1, col2 = st.columns(2)

            col1.metric(
                "Total Revenue",
                f"£{total_revenue:,.2f}"
            )

            col2.metric(
                "Total Orders",
                f"{total_orders:,}"
            )

            col3, col4 = st.columns(2)

            col3.metric(
                "Total Customers",
                f"{total_customers:,}"
            )

            col4.metric(
                "Average Order Value",
                f"£{average_order_value:,.2f}"
            )
        # ==================================
        # 6. DATA CLEANING
        # ==================================

        df["InvoiceDate"] = pd.to_datetime(
            df["InvoiceDate"],
            errors="coerce",
            dayfirst=True
        )

        df["Quantity"] = pd.to_numeric(
            df["Quantity"],
            errors="coerce"
        )

        df["UnitPrice"] = pd.to_numeric(
            df["UnitPrice"],
            errors="coerce"
        )

        df["InvoiceNo"] = df["InvoiceNo"].astype(str).str.strip()

        df = df.drop_duplicates()

        df = df.dropna(
            subset=[
                "InvoiceNo",
                "InvoiceDate",
                "Quantity",
                "UnitPrice"
            ]
        )

        df = df[
            ~df["InvoiceNo"].str.upper().str.startswith("C")
        ]

        df = df[
            (df["Quantity"] > 0) &
            (df["UnitPrice"] > 0)
        ].copy()

        df["Revenue"] = df["Quantity"] * df["UnitPrice"]

                # ==================================
        # INTERACTIVE DATE FILTERS
        # ==================================

        st.sidebar.header("Sales Date Filters")

        min_date = df["InvoiceDate"].min().date()
        max_date = df["InvoiceDate"].max().date()

        start_date = st.sidebar.date_input(
            "Start Date",
            value=min_date,
            min_value=min_date,
            max_value=max_date
        )

        end_date = st.sidebar.date_input(
            "End Date",
            value=max_date,
            min_value=min_date,
            max_value=max_date
        )

        if start_date > end_date:
            st.error("Start Date cannot be after End Date.")
            st.stop()

        # Apply selected date range

        df = df[
            (df["InvoiceDate"].dt.date >= start_date) &
            (df["InvoiceDate"].dt.date <= end_date)
        ].copy()

        if df.empty:
            st.warning("No sales records found for this date range.")
            st.stop()

        st.sidebar.success("Date filter applied successfully!")
        if df.empty:
            st.error("No valid sales records remain after cleaning.")
            st.stop()

                # ==================================
        # EXCEL BUSINESS REPORT
        # ==================================

        st.sidebar.divider()
        st.sidebar.subheader("Business Reports")

        # Create report summaries

        product_report = (
            df.groupby("Description", as_index=False)
            .agg(
                Total_Quantity=("Quantity", "sum"),
                Total_Revenue=("Revenue", "sum")
            )
            .sort_values("Total_Revenue", ascending=False)
        )

        country_report = (
            df.groupby("Country", as_index=False)
            .agg(
                Total_Revenue=("Revenue", "sum"),
                Total_Orders=("InvoiceNo", "nunique")
            )
            .sort_values("Total_Revenue", ascending=False)
        )

        customer_report = (
            df.groupby("CustomerID", as_index=False)
            .agg(
                Total_Spending=("Revenue", "sum"),
                Total_Orders=("InvoiceNo", "nunique")
            )
            .sort_values("Total_Spending", ascending=False)
        )

        # Create Excel workbook in memory

        excel_buffer = BytesIO()

        with pd.ExcelWriter(
            excel_buffer,
            engine="xlsxwriter"
        ) as writer:

            df.to_excel(
                writer,
                sheet_name="Sales Data",
                index=False
            )

            product_report.to_excel(
                writer,
                sheet_name="Product Report",
                index=False
            )

            country_report.to_excel(
                writer,
                sheet_name="Country Report",
                index=False
            )

            customer_report.to_excel(
                writer,
                sheet_name="Customer Report",
                index=False
            )

        excel_buffer.seek(0)

        st.sidebar.download_button(
            label="Download Complete Excel Report",
            data=excel_buffer.getvalue(),
            file_name="ecommerce_business_report.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )
        # ==================================
        # 7. BUSINESS KPIs
        # ==================================

        total_revenue = df["Revenue"].sum()
        total_orders = df["InvoiceNo"].nunique()
        total_quantity = df["Quantity"].sum()

        if "CustomerID" in df.columns:
            total_customers = df["CustomerID"].nunique()
        else:
            total_customers = 0

        average_order_value = (
            total_revenue / total_orders
            if total_orders > 0 else 0
        )

        st.sidebar.success("Data ready for analysis")

        # ==================================
        # 8. EXECUTIVE DASHBOARD
        # ==================================

        if page == "Executive Dashboard":

            st.header("Executive Dashboard")

            c1, c2, c3, c4 = st.columns(4)

            c1.metric("Total Revenue", f"£{total_revenue:,.2f}")
            c2.metric("Total Orders", f"{total_orders:,}")
            c3.metric("Total Customers", f"{total_customers:,}")
            c4.metric("Average Order Value", f"£{average_order_value:,.2f}")

            st.subheader("Monthly Revenue")

            monthly_sales = (
                df.set_index("InvoiceDate")
                .resample("MS")["Revenue"]
                .sum()
                .reset_index()
            )

            fig = px.line(
                monthly_sales,
                x="InvoiceDate",
                y="Revenue",
                markers=True,
                title="Monthly Sales Performance"
            )

            st.plotly_chart(fig, use_container_width=True)

            st.subheader("Sales Data Preview")
            st.dataframe(df.head(20), use_container_width=True)

        # ==================================
        # 9. PRODUCT ANALYSIS
        # ==================================

        elif page == "Product Analysis":

            st.header("Product Analysis")

            if "Description" not in df.columns:
                st.warning("Product Description column is missing.")

            else:

                products = (
                    df.groupby("Description")
                    .agg(
                        Revenue=("Revenue", "sum"),
                        Quantity=("Quantity", "sum")
                    )
                    .reset_index()
                    .sort_values("Revenue", ascending=False)
                    .head(10)
                )

                fig = px.bar(
                    products,
                    x="Revenue",
                    y="Description",
                    orientation="h",
                    title="Top 10 Products by Revenue"
                )

                fig.update_layout(
                    yaxis={"categoryorder": "total ascending"}
                )

                st.plotly_chart(fig, use_container_width=True)
                st.dataframe(products, use_container_width=True)

        # ==================================
        # 10. REGIONAL ANALYSIS
        # ==================================

        elif page == "Regional Analysis":

            st.header("Regional Sales Analysis")

            if "Country" not in df.columns:
                st.warning("Country column is missing.")

            else:

                countries = (
                    df.groupby("Country")
                    .agg(
                        Revenue=("Revenue", "sum"),
                        Orders=("InvoiceNo", "nunique")
                    )
                    .reset_index()
                    .sort_values("Revenue", ascending=False)
                )

                fig = px.bar(
                    countries.head(10),
                    x="Country",
                    y="Revenue",
                    title="Top 10 Countries by Revenue"
                )

                st.plotly_chart(fig, use_container_width=True)
                st.dataframe(countries, use_container_width=True)

        # ==================================
        # 11. CUSTOMER ANALYSIS
        # ==================================

        elif page == "Customer Analysis":

            st.header("Customer Analysis")

            if "CustomerID" not in df.columns:
                st.warning("CustomerID column is missing.")

            else:

                customer_df = df.dropna(
                    subset=["CustomerID"]
                ).copy()

                customer_data = (
                    customer_df.groupby("CustomerID")
                    .agg(
                        Total_Spending=("Revenue", "sum"),
                        Total_Orders=("InvoiceNo", "nunique")
                    )
                    .reset_index()
                    .sort_values("Total_Spending", ascending=False)
                )

                st.subheader("Top 10 Customers")

                st.dataframe(
                    customer_data.head(10),
                    use_container_width=True
                )

                fig = px.histogram(
                    customer_data,
                    x="Total_Spending",
                    nbins=40,
                    title="Customer Spending Distribution"
                )

                st.plotly_chart(fig, use_container_width=True)

        # ==================================
        # 12. RFM CUSTOMER SEGMENTATION
        # ==================================

        elif page == "Customer Segmentation":

            st.header("Customer Segmentation")
            st.write(
                "Understand customer purchasing behaviour "
                "using RFM analysis and K-Means clustering."
            )

            if "CustomerID" not in df.columns:

                st.warning(
                    "CustomerID is required for customer segmentation."
                )

            else:

                customer_df = df.dropna(
                    subset=["CustomerID"]
                ).copy()

                if customer_df.empty:
                    st.warning("No valid customer records found.")

                else:

                    # Calculate RFM values

                    reference_date = (
                        customer_df["InvoiceDate"].max()
                        + pd.Timedelta(days=1)
                    )

                    rfm = (
                        customer_df.groupby("CustomerID")
                        .agg(
                            Recency=(
                                "InvoiceDate",
                                lambda x: (reference_date - x.max()).days
                            ),
                            Frequency=("InvoiceNo", "nunique"),
                            Monetary=("Revenue", "sum")
                        )
                        .reset_index()
                    )

                    st.subheader("RFM Customer Analysis")

                    st.caption(
                        "Recency is measured in days. "
                        "Frequency counts distinct orders. "
                        "Monetary represents total customer revenue."
                    )

                    a, b, c = st.columns(3)

                    a.metric(
                        "Customers Analysed",
                        f"{len(rfm):,}"
                    )

                    b.metric(
                        "Average Orders",
                        f"{rfm['Frequency'].mean():.1f}"
                    )

                    c.metric(
                        "Average Customer Spending",
                        f"£{rfm['Monetary'].mean():,.2f}"
                    )

                    st.subheader("RFM Data")

                    st.dataframe(
                        rfm.sort_values(
                            "Monetary",
                            ascending=False
                        ),
                        use_container_width=True
                    )

                    # K-Means clustering

                    st.subheader("K-Means Customer Clustering")

                    if len(rfm) < 3:

                        st.warning(
                            "At least 3 customers are required "
                            "for this three-cluster analysis."
                        )

                    else:

                        rfm_features = rfm[
                            ["Recency", "Frequency", "Monetary"]
                        ].copy()

                        # Reduce extreme-value effects

                        rfm_features["Recency"] = np.log1p(
                            rfm_features["Recency"]
                        )

                        rfm_features["Frequency"] = np.log1p(
                            rfm_features["Frequency"]
                        )

                        rfm_features["Monetary"] = np.log1p(
                            rfm_features["Monetary"]
                        )

                        scaler = StandardScaler()

                        scaled_data = scaler.fit_transform(
                            rfm_features
                        )

                        # Avoid more clusters than distinct profiles

                        distinct_profiles = np.unique(
                            scaled_data,
                            axis=0
                        ).shape[0]

                        if distinct_profiles < 3:

                            st.warning(
                                "There are fewer than 3 distinct "
                                "customer profiles. K-Means clustering "
                                "cannot create three meaningful groups."
                            )

                        else:

                            model = KMeans(
                                n_clusters=3,
                                random_state=42,
                                n_init=10
                            )

                            rfm["Cluster"] = model.fit_predict(
                                scaled_data
                            )

                            # Give clusters understandable names

                            cluster_summary = (
                                rfm.groupby("Cluster")
                                .agg(
                                    Avg_Recency=("Recency", "mean"),
                                    Avg_Frequency=("Frequency", "mean"),
                                    Avg_Monetary=("Monetary", "mean"),
                                    Customers=("CustomerID", "count")
                                )
                                .reset_index()
                            )

                            # Higher spending and frequency,
                            # together with lower recency, score better.

                            cluster_summary["Score"] = (
                                cluster_summary["Avg_Monetary"].rank()
                                + cluster_summary["Avg_Frequency"].rank()
                                - cluster_summary["Avg_Recency"].rank()
                            )

                            ranked_clusters = (
                                cluster_summary.sort_values(
                                    "Score",
                                    ascending=False
                                )["Cluster"].tolist()
                            )

                            segment_names = {
                                ranked_clusters[0]: "High Value",
                                ranked_clusters[1]: "Regular",
                                ranked_clusters[2]: "Needs Attention"
                            }

                            rfm["Customer_Segment"] = (
                                rfm["Cluster"].map(segment_names)
                            )

                            st.subheader("Customer Segment Summary")

                            summary = (
                                rfm.groupby("Customer_Segment")
                                .agg(
                                    Customers=("CustomerID", "count"),
                                    Average_Spending=("Monetary", "mean"),
                                    Average_Orders=("Frequency", "mean"),
                                    Average_Recency=("Recency", "mean")
                                )
                                .reset_index()
                            )

                            st.dataframe(
                                summary,
                                use_container_width=True
                            )

                            fig = px.pie(
                                summary,
                                names="Customer_Segment",
                                values="Customers",
                                title="Customer Distribution by Segment"
                            )

                            st.plotly_chart(
                                fig,
                                use_container_width=True
                            )

                            fig2 = px.scatter(
                                rfm,
                                x="Frequency",
                                y="Monetary",
                                color="Customer_Segment",
                                hover_data=["CustomerID", "Recency"],
                                title="Customer Segmentation"
                            )

                            st.plotly_chart(
                                fig2,
                                use_container_width=True
                            )

                            st.subheader("Customer-Level Segmentation Results")

                            st.dataframe(
                                rfm.sort_values(
                                    "Monetary",
                                    ascending=False
                                ),
                                use_container_width=True
                            )

                            segment_csv = rfm.to_csv(
                                index=False
                            ).encode("utf-8")

                            st.download_button(
                                "Download Customer Segmentation CSV",
                                data=segment_csv,
                                file_name="customer_segmentation.csv",
                                mime="text/csv"
                            )

        # ==================================
        # 13. SALES FORECASTING
        # ==================================

        elif page == "Sales Forecasting":

            st.header("Sales Forecasting")

            st.write(
                "Predict future monthly revenue using "
                "a Linear Regression machine learning model."
            )

            # Prepare monthly sales data

            monthly_sales = (
                df.set_index("InvoiceDate")
                .resample("MS")["Revenue"]
                .sum()
                .reset_index()
            )

            if len(monthly_sales) < 3:

                st.warning(
                    "At least 3 months of sales data are "
                    "required for this basic forecasting model."
                )

            else:

                # Create time-based numerical feature

                monthly_sales["Month_Number"] = np.arange(
                    len(monthly_sales)
                )

                X = monthly_sales[
                    ["Month_Number"]
                ]

                y = monthly_sales["Revenue"]

                # --------------------------------
                # Evaluate using the latest months
                # --------------------------------

                split_point = max(
                    2,
                    int(len(monthly_sales) * 0.8)
                )

                if split_point >= len(monthly_sales):
                    split_point = len(monthly_sales) - 1

                X_train = X.iloc[:split_point]
                X_test = X.iloc[split_point:]

                y_train = y.iloc[:split_point]
                y_test = y.iloc[split_point:]

                evaluation_model = LinearRegression()

                evaluation_model.fit(X_train, y_train)

                test_predictions = evaluation_model.predict(
                    X_test
                )

                mae = np.mean(
                    np.abs(y_test.values - test_predictions)
                )

                st.subheader("Model Evaluation")

                col1, col2 = st.columns(2)

                col1.metric(
                    "Mean Absolute Error (MAE)",
                    f"£{mae:,.2f}"
                )

                if len(y_test) >= 2:

                    r2 = evaluation_model.score(
                        X_test,
                        y_test
                    )

                    col2.metric(
                        "R² Score",
                        f"{r2:.3f}"
                    )

                else:

                    col2.metric(
                        "R² Score",
                        "Not available"
                    )

                st.caption(
                    "MAE measures average prediction error. "
                    "R² is shown only when the test period has "
                    "enough observations. A small test dataset "
                    "can make both metrics unstable."
                )

                # --------------------------------
                # Train final model on all data
                # --------------------------------

                final_model = LinearRegression()

                final_model.fit(X, y)

                # --------------------------------
                # Predict next six months
                # --------------------------------

                future_month_numbers = np.arange(
                    len(monthly_sales),
                    len(monthly_sales) + 6
                )

                future_predictions = final_model.predict(
                    future_month_numbers.reshape(-1, 1)
                )

                # Revenue cannot be negative

                future_predictions = np.maximum(
                    future_predictions,
                    0
                )

                last_month = monthly_sales[
                    "InvoiceDate"
                ].max()

                future_dates = pd.date_range(
                    start=last_month + pd.offsets.MonthBegin(1),
                    periods=6,
                    freq="MS"
                )

                forecast_df = pd.DataFrame({
                    "InvoiceDate": future_dates,
                    "Predicted_Revenue": future_predictions
                })

                st.subheader("Next Six Months Sales Forecast")

                st.dataframe(
                    forecast_df,
                    use_container_width=True
                )

                # --------------------------------
                # Actual vs predicted chart
                # --------------------------------

                actual_chart = pd.DataFrame({
                    "Month": monthly_sales["InvoiceDate"],
                    "Revenue": monthly_sales["Revenue"],
                    "Type": "Historical Sales"
                })

                forecast_chart = pd.DataFrame({
                    "Month": forecast_df["InvoiceDate"],
                    "Revenue": forecast_df["Predicted_Revenue"],
                    "Type": "Forecast Sales"
                })

                combined_chart = pd.concat(
                    [actual_chart, forecast_chart],
                    ignore_index=True
                )

                fig = px.line(
                    combined_chart,
                    x="Month",
                    y="Revenue",
                    color="Type",
                    markers=True,
                    title="Historical Sales and Future Forecast"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                # --------------------------------
                # Download forecast
                # --------------------------------

                forecast_csv = forecast_df.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    label="Download Sales Forecast CSV",
                    data=forecast_csv,
                    file_name="sales_forecast.csv",
                    mime="text/csv"
                )

                st.info(
                    "This is a basic trend-based forecast. "
                    "It does not yet account for seasonality, "
                    "holidays, promotions or other business factors."
                )

        # ==================================
        # 13. DOWNLOAD CLEANED DATA
        # ==================================

        st.divider()

        st.subheader("Download Cleaned Sales Data")

        csv_data = df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="Download Cleaned CSV",
            data=csv_data,
            file_name="cleaned_sales_data.csv",
            mime="text/csv"
        )

        st.success("Sales analysis completed successfully!")

    except Exception as e:

        st.error(
            f"An error occurred while processing the dataset: {e}"
        )

        st.info(
            "Check that you uploaded a valid CSV or Excel file."
        )

# ==========================================
# 14. FOOTER
# ==========================================

st.divider()

st.caption(
    "E-commerce Sales Intelligence | "
    "Python | Streamlit | Machine Learning"
)
