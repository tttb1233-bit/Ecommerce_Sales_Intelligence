
# ==========================================
# E-COMMERCE SALES INTELLIGENCE WEBSITE
# VERSION 1.0
# ==========================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

# ------------------------------------------
# 1. WEBSITE CONFIGURATION
# ------------------------------------------

st.set_page_config(
    page_title="E-commerce Sales Intelligence",
    page_icon="📊",
    layout="wide"
)

# ------------------------------------------
# 2. WEBSITE HEADER
# ------------------------------------------

st.title("📊 E-commerce Sales Intelligence")

st.markdown(
    "### Sales Analysis and Business Intelligence Platform"
)

st.markdown(
    "Analyze sales, products, customers and business performance."
)

st.divider()

# ------------------------------------------
# 3. SIDEBAR
# ------------------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Choose a section",
    [
        "Executive Dashboard",
        "Product Analysis",
        "Regional Analysis",
        "Customer Analysis"
    ]
)

st.sidebar.divider()

st.sidebar.subheader("Upload Sales Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Upload CSV or Excel file",
    type=["csv", "xlsx"]
)

st.sidebar.info(
    "Upload your online retail sales dataset "
    "to start the analysis."
)

# ------------------------------------------
# 4. DATA UPLOAD
# ------------------------------------------

if uploaded_file is None:

    st.info(
        "Please upload your Online Retail dataset "
        "using the sidebar to begin."
    )

    st.subheader("What this website offers")

    col1, col2, col3 = st.columns(3)

    col1.metric("Sales Analytics", "Available soon")

    col2.metric("Customer Analysis", "Available soon")

    col3.metric("Sales Forecasting", "Available soon")

    st.markdown(
        """
        **Our upcoming features:**

        - Monthly and yearly revenue analysis
        - Best-selling product identification
        - Customer purchasing behavior
        - Regional sales comparisons
        - RFM customer segmentation
        - K-Means clustering
        - Sales forecasting
        - Downloadable business reports
        """
    )

else:

    # --------------------------------------
    # 5. READ UPLOADED DATA
    # --------------------------------------

    try:

        if uploaded_file.name.endswith(".csv"):

            df = pd.read_csv(uploaded_file)

        else:

            df = pd.read_excel(uploaded_file)

        df.columns = df.columns.str.strip()

        st.success("Dataset uploaded successfully!")

        # ----------------------------------
        # 6. CHECK REQUIRED COLUMNS
        # ----------------------------------

        required_columns = [
            "InvoiceNo",
            "Quantity",
            "InvoiceDate",
            "UnitPrice"
        ]

        missing_columns = [
            column
            for column in required_columns
            if column not in df.columns
        ]

        if missing_columns:

            st.error(
                "Missing required columns: "
                + ", ".join(missing_columns)
            )

            st.stop()

        # ----------------------------------
        # 7. CLEAN DATA
        # ----------------------------------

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

        df["InvoiceNo"] = df["InvoiceNo"].astype(str)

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

        df["Revenue"] = (
            df["Quantity"] * df["UnitPrice"]
        )

        # ----------------------------------
        # 8. BASIC BUSINESS KPIs
        # ----------------------------------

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

        st.divider()

        # ----------------------------------
        # 9. DISPLAY NAVIGATION PAGES
        # ----------------------------------

        if page == "Executive Dashboard":

            st.header("Executive Dashboard")

            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "Total Revenue",
                f"£{total_revenue:,.2f}"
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
                f"£{average_order_value:,.2f}"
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

        elif page == "Product Analysis":

            st.header("Product Analysis")

            if "Description" not in df.columns:

                st.warning(
                    "Product Description column is missing."
                )

            else:

                products = (
                    df.groupby("Description")
                      .agg(
                          Revenue=("Revenue", "sum"),
                          Quantity=("Quantity", "sum")
                      )
                      .reset_index()
                      .sort_values(
                          "Revenue",
                          ascending=False
                      )
                      .head(10)
                )

                st.subheader("Top 10 Products")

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

        elif page == "Regional Analysis":

            st.header("Regional Sales Analysis")

            if "Country" not in df.columns:

                st.warning(
                    "Country column is missing."
                )

            else:

                countries = (
                    df.groupby("Country")
                      .agg(
                          Revenue=("Revenue", "sum"),
                          Orders=("InvoiceNo", "nunique")
                      )
                      .reset_index()
                      .sort_values(
                          "Revenue",
                          ascending=False
                      )
                )

                fig = px.bar(
                    countries.head(10),
                    x="Country",
                    y="Revenue",
                    title="Top 10 Countries by Revenue"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                st.dataframe(
                    countries,
                    use_container_width=True
                )

        elif page == "Customer Analysis":

            st.header("Customer Analysis")

            if "CustomerID" not in df.columns:

                st.warning(
                    "CustomerID column is missing."
                )

            else:

                customer_data = (
                    df.dropna(subset=["CustomerID"])
                      .groupby("CustomerID")
                      .agg(
                          Total_Spending=("Revenue", "sum"),
                          Total_Orders=("InvoiceNo", "nunique")
                      )
                      .reset_index()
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

        # ----------------------------------
        # 10. DOWNLOAD CLEANED DATA
        # ----------------------------------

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

        st.success(
            "Sales analysis completed successfully!"
        )

    except Exception as e:

        st.error(
            f"An error occurred while processing the dataset: {e}"
        )

        st.info(
            "Check that you uploaded a valid CSV or Excel file."
        )

# ------------------------------------------
# 11. FOOTER
# ------------------------------------------

st.divider()

st.caption(
    "E-commerce Sales Intelligence | "
    "Python | Streamlit | Machine Learning"
)
  
