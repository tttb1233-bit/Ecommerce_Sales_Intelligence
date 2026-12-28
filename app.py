
# ============================================================
# E-COMMERCE SALES INTELLIGENCE
# Complete Streamlit Application
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from io import BytesIO
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression


# ============================================================
# 1. WEBSITE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="E-commerce Sales Intelligence",
    page_icon="📊",
    layout="wide"
)


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def money(value):
    return f"£{value:,.2f}"


def create_excel_report(data):
    product_report = (
        data.dropna(subset=["Description"])
        .groupby("Description", as_index=False)
        .agg(
            Total_Quantity=("Quantity", "sum"),
            Total_Revenue=("Revenue", "sum")
        )
        .sort_values("Total_Revenue", ascending=False)
    )

    country_report = (
        data.groupby("Country", as_index=False)
        .agg(
            Total_Revenue=("Revenue", "sum"),
            Total_Orders=("InvoiceNo", "nunique")
        )
        .sort_values("Total_Revenue", ascending=False)
    ) if "Country" in data.columns else pd.DataFrame()

    customer_report = (
        data.dropna(subset=["CustomerID"])
        .groupby("CustomerID", as_index=False)
        .agg(
            Total_Spending=("Revenue", "sum"),
            Total_Orders=("InvoiceNo", "nunique")
        )
        .sort_values("Total_Spending", ascending=False)
    ) if "CustomerID" in data.columns else pd.DataFrame()

    buffer = BytesIO()

    with pd.ExcelWriter(buffer, engine="xlsxwriter") as writer:
        data.to_excel(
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

    buffer.seek(0)
    return buffer.getvalue()


# ============================================================
# 3. WEBSITE HEADER
# ============================================================

st.title("📊 E-commerce Sales Intelligence")

st.subheader(
    "Sales Analytics, Customer Intelligence and Forecasting"
)

st.write(
    "An interactive business intelligence platform "
    "for understanding e-commerce performance."
)

st.divider()


# ============================================================
# 4. SIDEBAR NAVIGATION
# ============================================================

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Choose a section",
    [
        "Executive Dashboard",
        "Product Analysis",
        "Regional Analysis",
        "Customer Analysis",
        "Customer Segmentation",
        "Sales Forecasting",
        "Business Insights"
    ]
)

st.sidebar.divider()

st.sidebar.subheader("Upload Sales Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Upload CSV or Excel file",
    type=["csv", "xlsx"]
)

st.sidebar.caption(
    "Supported dataset: Online Retail CSV or Excel."
)


# ============================================================
# 5. UPLOAD INSTRUCTIONS
# ============================================================

if uploaded_file is None:

    st.info(
        "Upload your sales dataset using the sidebar "
        "to start analysing your business."
    )

    st.subheader("Available Website Features")

    col1, col2, col3 = st.columns(3)

    col1.metric("Sales Analytics", "Available")
    col2.metric("Customer Segmentation", "Available")
    col3.metric("Sales Forecasting", "Available")

    st.markdown(
        """
        ### What this platform can do

        - Analyse total revenue and orders.
        - Identify top-performing products.
        - Compare sales across countries.
        - Analyse customer purchasing behaviour.
        - Segment customers using RFM and K-Means.
        - Forecast the next six months of revenue.
        - Generate automatic business insights.
        - Download CSV and Excel reports.
        """
    )


# ============================================================
# 6. PROCESS UPLOADED DATA
# ============================================================

else:

    try:

        # Read CSV or Excel file

        if uploaded_file.name.lower().endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)

        # Clean column names

        df.columns = df.columns.astype(str).str.strip()

        # Check required columns

        required_columns = [
            "InvoiceNo",
            "Quantity",
            "InvoiceDate",
            "UnitPrice"
        ]

        missing_columns = [
            column for column in required_columns
            if column not in df.columns
        ]

        if missing_columns:
            st.error(
                "Missing required columns: "
                + ", ".join(missing_columns)
            )
            st.stop()

        # Convert data types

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

        if "CustomerID" in df.columns:
            df["CustomerID"] = pd.to_numeric(
                df["CustomerID"],
                errors="coerce"
            )

        # Remove duplicates and invalid rows

        df = df.drop_duplicates()

        df = df.dropna(
            subset=[
                "InvoiceNo",
                "InvoiceDate",
                "Quantity",
                "UnitPrice"
            ]
        )

        # Exclude cancelled orders

        df = df[
            ~df["InvoiceNo"].str.upper().str.startswith("C")
        ].copy()

        # Keep positive sales

        df = df[
            (df["Quantity"] > 0) &
            (df["UnitPrice"] > 0)
        ].copy()

        # Calculate revenue

        df["Revenue"] = (
            df["Quantity"] * df["UnitPrice"]
        )

        if df.empty:
            st.warning(
                "No valid sales records remain after cleaning."
            )
            st.stop()

        st.success(
            f"Dataset loaded successfully: {len(df):,} sales records."
        )


        # ====================================================
        # 7. INTERACTIVE DATE FILTERS
        # ====================================================

        st.sidebar.divider()
        st.sidebar.subheader("Sales Date Filters")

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
            st.error(
                "Start Date cannot be later than End Date."
            )
            st.stop()

        df = df[
            (df["InvoiceDate"].dt.date >= start_date) &
            (df["InvoiceDate"].dt.date <= end_date)
        ].copy()

        if df.empty:
            st.warning(
                "No sales records found in the selected date range."
            )
            st.stop()

        st.sidebar.success("Date filter applied")


        # ====================================================
        # 8. BUSINESS KPIs
        # ====================================================

        total_revenue = df["Revenue"].sum()

        total_orders = df["InvoiceNo"].nunique()

        total_quantity = df["Quantity"].sum()

        total_customers = (
            df["CustomerID"].nunique()
            if "CustomerID" in df.columns else 0
        )

        average_order_value = (
            total_revenue / total_orders
            if total_orders > 0 else 0
        )


        # ====================================================
        # 9. EXCEL REPORT DOWNLOAD
        # ====================================================

        st.sidebar.divider()
        st.sidebar.subheader("Business Reports")

        excel_data = create_excel_report(df)

        st.sidebar.download_button(
            label="Download Complete Excel Report",
            data=excel_data,
            file_name="ecommerce_business_report.xlsx",
            mime=(
                "application/vnd.openxmlformats-officedocument."
                "spreadsheetml.sheet"
            )
        )


        # ====================================================
        # 10. EXECUTIVE DASHBOARD
        # ====================================================

        if page == "Executive Dashboard":

            st.header("Executive Dashboard")

            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "Total Revenue",
                money(total_revenue)
            )

            c2.metric(
                "Total Orders",
                f"{total_orders:,}"
            )

            c3.metric(
                "Total Customers",
                f"{total_customers:,}"
            )

            c4.metric(
                "Average Order Value",
                money(average_order_value)
            )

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

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.subheader("Sales Data Preview")

            st.dataframe(
                df.head(20),
                use_container_width=True
            )


        # ====================================================
        # 11. PRODUCT ANALYSIS
        # ====================================================

        elif page == "Product Analysis":

            st.header("Product Analysis")

            if "Description" not in df.columns:

                st.warning(
                    "The Description column is missing."
                )

            else:

                products = (
                    df.dropna(subset=["Description"])
                    .groupby("Description", as_index=False)
                    .agg(
                        Revenue=("Revenue", "sum"),
                        Quantity=("Quantity", "sum")
                    )
                    .sort_values(
                        "Revenue",
                        ascending=False
                    )
                    .head(10)
                )

                st.subheader("Top 10 Products by Revenue")

                if products.empty:
                    st.info("No product descriptions available.")
                else:

                    fig = px.bar(
                        products,
                        x="Revenue",
                        y="Description",
                        orientation="h",
                        title="Top Products by Revenue"
                    )

                    fig.update_layout(
                        yaxis={"categoryorder": "total ascending"}
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

                    st.dataframe(
                        products,
                        use_container_width=True
                    )


        # ====================================================
        # 12. REGIONAL ANALYSIS
        # ====================================================

        elif page == "Regional Analysis":

            st.header("Regional Sales Analysis")

            if "Country" not in df.columns:

                st.warning("Country column is missing.")

            else:

                countries = (
                    df.groupby("Country", as_index=False)
                    .agg(
                        Revenue=("Revenue", "sum"),
                        Orders=("InvoiceNo", "nunique")
                    )
                    .sort_values(
                        "Revenue",
                        ascending=False
                    )
                )

                st.subheader("Top 10 Countries")

                fig = px.bar(
                    countries.head(10),
                    x="Country",
                    y="Revenue",
                    title="Revenue by Country"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                st.dataframe(
                    countries,
                    use_container_width=True
                )


        # ====================================================
        # 13. CUSTOMER ANALYSIS
        # ====================================================

        elif page == "Customer Analysis":

            st.header("Customer Analysis")

            if "CustomerID" not in df.columns:

                st.warning("CustomerID column is missing.")

            else:

                customer_data = (
                    df.dropna(subset=["CustomerID"])
                    .groupby("CustomerID", as_index=False)
                    .agg(
                        Total_Spending=("Revenue", "sum"),
                        Total_Orders=("InvoiceNo", "nunique")
                    )
                    .sort_values(
                        "Total_Spending",
                        ascending=False
                    )
                )

                st.subheader("Top 10 Customers")

                st.dataframe(
                    customer_data.head(10),
                    use_container_width=True
                )

                if not customer_data.empty:

                    fig = px.histogram(
                        customer_data,
                        x="Total_Spending",
                        nbins=40,
                        title="Customer Spending Distribution"
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )


        # ====================================================
        # 14. CUSTOMER SEGMENTATION: RFM + K-MEANS
        # ====================================================

        elif page == "Customer Segmentation":

            st.header("Customer Segmentation")

            st.write(
                "Group customers using Recency, Frequency "
                "and Monetary value."
            )

            if "CustomerID" not in df.columns:

                st.warning(
                    "CustomerID is required for segmentation."
                )

            else:

                customer_transactions = df.dropna(
                    subset=["CustomerID"]
                ).copy()

                if customer_transactions.empty:

                    st.warning(
                        "No valid customer records available."
                    )

                else:

                    reference_date = (
                        customer_transactions["InvoiceDate"].max()
                        + pd.Timedelta(days=1)
                    )

                    rfm = (
                        customer_transactions
                        .groupby("CustomerID")
                        .agg(
                            Recency=(
                                "InvoiceDate",
                                lambda x: (
                                    reference_date - x.max()
                                ).days
                            ),
                            Frequency=(
                                "InvoiceNo",
                                "nunique"
                            ),
                            Monetary=(
                                "Revenue",
                                "sum"
                            )
                        )
                        .reset_index()
                    )

                    if len(rfm) < 3:

                        st.warning(
                            "At least three customers are required "
                            "for three-group K-Means segmentation."
                        )

                    else:

                        # Transform skewed values

                        rfm_features = rfm[
                            ["Recency", "Frequency", "Monetary"]
                        ].copy()

                        rfm_features = np.log1p(
                            rfm_features.clip(lower=0)
                        )

                        # Standardise features

                        scaler = StandardScaler()

                        scaled_features = scaler.fit_transform(
                            rfm_features
                        )

                        # K-Means model

                        model = KMeans(
                            n_clusters=3,
                            random_state=42,
                            n_init=10
                        )

                        rfm["Cluster"] = model.fit_predict(
                            scaled_features
                        )

                        # Rank clusters:
                        # lower recency and higher frequency/monetary
                        # indicate stronger customer value.

                        cluster_summary = (
                            rfm.groupby("Cluster")
                            .agg(
                                Recency=("Recency", "mean"),
                                Frequency=("Frequency", "mean"),
                                Monetary=("Monetary", "mean")
                            )
                        )

                        cluster_summary["ValueScore"] = (
                            -cluster_summary["Recency"].rank(
                                ascending=True
                            )
                            + cluster_summary["Frequency"].rank(
                                ascending=True
                            )
                            + cluster_summary["Monetary"].rank(
                                ascending=True
                            )
                        )

                        ranked_clusters = (
                            cluster_summary["ValueScore"]
                            .sort_values(ascending=False)
                            .index.tolist()
                        )

                        cluster_names = {
                            ranked_clusters[0]: "High Value",
                            ranked_clusters[1]: "Regular",
                            ranked_clusters[2]: "Needs Attention"
                        }

                        rfm["Segment"] = (
                            rfm["Cluster"].map(cluster_names)
                        )

                        st.subheader("Customer Segment Summary")

                        segment_summary = (
                            rfm.groupby("Segment")
                            .agg(
                                Customers=("CustomerID", "count"),
                                Average_Recency=("Recency", "mean"),
                                Average_Frequency=("Frequency", "mean"),
                                Average_Monetary=("Monetary", "mean")
                            )
                            .reset_index()
                        )

                        st.dataframe(
                            segment_summary,
                            use_container_width=True
                        )

                        st.subheader("Customer Segment Distribution")

                        segment_counts = (
                            rfm["Segment"].value_counts()
                            .rename_axis("Segment")
                            .reset_index(name="Customers")
                        )

                        fig = px.pie(
                            segment_counts,
                            names="Segment",
                            values="Customers",
                            title="Customer Segments"
                        )

                        st.plotly_chart(
                            fig,
                            use_container_width=True
                        )

                        st.subheader("Customer Value Map")

                        fig = px.scatter(
                            rfm,
                            x="Frequency",
                            y="Monetary",
                            color="Segment",
                            hover_data=["CustomerID", "Recency"],
                            title="Customer Frequency vs Spending"
                        )

                        st.plotly_chart(
                            fig,
                            use_container_width=True
                        )

                        st.subheader("Customer-Level Segmentation")

                        st.dataframe(
                            rfm.sort_values(
                                "Monetary",
                                ascending=False
                            ),
                            use_container_width=True
                        )

                        segmentation_csv = rfm.to_csv(
                            index=False
                        ).encode("utf-8")

                        st.download_button(
                            "Download Customer Segmentation CSV",
                            data=segmentation_csv,
                            file_name="customer_segmentation.csv",
                            mime="text/csv"
                        )

                        st.caption(
                            "Segment names are heuristic labels based "
                            "on relative RFM cluster averages."
                        )


        # ====================================================
        # 15. SALES FORECASTING
        # ====================================================

        elif page == "Sales Forecasting":

            st.header("Sales Forecasting")

            st.write(
                "A basic Linear Regression model estimates "
                "the next six months of revenue."
            )

            monthly_sales = (
                df.set_index("InvoiceDate")
                .resample("MS")["Revenue"]
                .sum()
                .reset_index()
            )

            if len(monthly_sales) < 3:

                st.warning(
                    "At least three months of sales data are "
                    "required for this forecasting model."
                )

            else:

                monthly_sales["Month_Number"] = np.arange(
                    len(monthly_sales)
                )

                X = monthly_sales[
                    ["Month_Number"]
                ]

                y = monthly_sales["Revenue"]

                # Evaluate on the latest observations

                split_point = max(
                    2,
                    int(len(monthly_sales) * 0.8)
                )

                split_point = min(
                    split_point,
                    len(monthly_sales) - 1
                )

                X_train = X.iloc[:split_point]
                X_test = X.iloc[split_point:]

                y_train = y.iloc[:split_point]
                y_test = y.iloc[split_point:]

                evaluation_model = LinearRegression()

                evaluation_model.fit(
                    X_train,
                    y_train
                )

                test_predictions = evaluation_model.predict(
                    X_test
                )

                mae = np.mean(
                    np.abs(
                        y_test.to_numpy() - test_predictions
                    )
                )

                st.subheader("Model Evaluation")

                col1, col2 = st.columns(2)

                col1.metric(
                    "Mean Absolute Error",
                    money(mae)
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
                    "This is a simple trend model. Evaluation scores "
                    "may be unstable with a small test dataset."
                )

                # Train final model using all historical data

                final_model = LinearRegression()

                final_model.fit(X, y)

                future_month_numbers = pd.DataFrame({
                    "Month_Number": np.arange(
                        len(monthly_sales),
                        len(monthly_sales) + 6
                    )
                })

                future_predictions = final_model.predict(
                    future_month_numbers
                )

                future_predictions = np.maximum(
                    future_predictions,
                    0
                )

                last_month = monthly_sales[
                    "InvoiceDate"
                ].max()

                future_dates = pd.date_range(
                    start=(
                        last_month + pd.offsets.MonthBegin(1)
                    ),
                    periods=6,
                    freq="MS"
                )

                forecast_df = pd.DataFrame({
                    "InvoiceDate": future_dates,
                    "Predicted_Revenue": future_predictions
                })

                st.subheader("Next Six Months Forecast")

                st.dataframe(
                    forecast_df,
                    use_container_width=True
                )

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
                    title="Historical Sales and Forecast"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                forecast_csv = forecast_df.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    "Download Sales Forecast CSV",
                    data=forecast_csv,
                    file_name="sales_forecast.csv",
                    mime="text/csv"
                )

                st.info(
                    "This basic model does not account for "
                    "seasonality, holidays, promotions or market changes."
                )


        # ====================================================
        # 16. BUSINESS INSIGHTS
        # ====================================================

        elif page == "Business Insights":

            st.header("Business Insights")

            st.write(
                "Automatically generated observations "
                "from your selected sales data."
            )

            # Top product

            st.subheader("Top Performing Product")

            if "Description" in df.columns:

                product_data = (
                    df.dropna(subset=["Description"])
                    .groupby("Description")["Revenue"]
                    .sum()
                    .sort_values(ascending=False)
                )

                if not product_data.empty:

                    st.success(
                        f"{product_data.index[0]} generated "
                        f"{money(product_data.iloc[0])} in revenue."
                    )

                else:
                    st.info("No product descriptions available.")

            # Top country

            st.subheader("Top Performing Country")

            if "Country" in df.columns:

                country_data = (
                    df.groupby("Country")["Revenue"]
                    .sum()
                    .sort_values(ascending=False)
                )

                if not country_data.empty:

                    st.success(
                        f"{country_data.index[0]} generated "
                        f"{money(country_data.iloc[0])} in revenue."
                    )

            # Weekday analysis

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

            fig = px.bar(
                weekday_sales,
                x="Day",
                y="Revenue",
                title="Revenue by Day of the Week"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            if weekday_sales["Revenue"].sum() > 0:

                best_day = weekday_sales.loc[
                    weekday_sales["Revenue"].idxmax(),
                    "Day"
                ]

                st.info(
                    f"Your strongest sales day in this period "
                    f"is {best_day}."
                )

            # Monthly trend

            st.subheader("Monthly Revenue Trend")

            monthly_data = (
                df.set_index("InvoiceDate")
                .resample("MS")["Revenue"]
                .sum()
                .reset_index()
            )

            if len(monthly_data) >= 2:

                fig = px.line(
                    monthly_data,
                    x="InvoiceDate",
                    y="Revenue",
                    markers=True,
                    title="Monthly Revenue"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                first_revenue = monthly_data[
                    "Revenue"
                ].iloc[0]

                latest_revenue = monthly_data[
                    "Revenue"
                ].iloc[-1]

                if first_revenue > 0:

                    change = (
                        (latest_revenue - first_revenue)
                        / first_revenue
                    ) * 100

                    if change > 0:

                        st.success(
                            f"Revenue increased by {change:.2f}% "
                            "between the first and last months."
                        )

                    elif change < 0:

                        st.warning(
                            f"Revenue decreased by {abs(change):.2f}% "
                            "between the first and last months."
                        )

                    else:

                        st.info(
                            "Revenue was unchanged between "
                            "the first and last months."
                        )

            else:

                st.info(
                    "At least two months are needed for a "
                    "monthly revenue comparison."
                )

            # Business summary

            st.subheader("Business Summary")

            c1, c2 = st.columns(2)

            c1.metric(
                "Total Revenue",
                money(total_revenue)
            )

            c2.metric(
                "Total Orders",
                f"{total_orders:,}"
            )

            c3, c4 = st.columns(2)

            c3.metric(
                "Total Customers",
                f"{total_customers:,}"
            )

            c4.metric(
                "Average Order Value",
                money(average_order_value)
            )


        # ====================================================
        # 17. DOWNLOAD CLEANED CSV
        # ====================================================

        st.divider()

        st.subheader("Download Cleaned Sales Data")

        csv_data = df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="Download Cleaned Sales CSV",
            data=csv_data,
            file_name="cleaned_sales_data.csv",
            mime="text/csv"
        )

        st.success(
            "Sales analysis completed successfully."
        )


    except Exception as e:

        st.error(
            f"An error occurred while processing your dataset: {e}"
        )

        st.info(
            "Check your dataset columns and file format. "
            "If the problem continues, share the complete error."
        )


# ============================================================
# 18. FOOTER
# ============================================================

st.divider()

st.caption(
    "E-commerce Sales Intelligence | "
    "Python | Streamlit | Machine Learning"
)
