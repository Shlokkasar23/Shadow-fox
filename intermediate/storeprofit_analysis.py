import pandas as pd
import streamlit as st
import plotly.express as px

# Load dataset
df = pd.read_csv("superstore.csv", encoding='latin1')

# Convert 'Order Date' to datetime
df['Order Date'] = pd.to_datetime(df['Order Date'])
df.dropna(inplace=True)

# ----------------------------------------
# Handle Outliers (IQR Method)
for col in ['Sales', 'Profit']:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    df = df[(df[col] >= lower) & (df[col] <= upper)]

# ----------------------------------------
# Streamlit Dashboard UI
st.set_page_config(page_title="Superstore Sales & Profit Dashboard", layout="wide")

# ✅ Fixed title color (visible on dark background)
st.markdown(
    "<h1 style='text-align: center; color: #f5f5f5;'>📊 Superstore Sales & Profit Dashboard</h1>",
    unsafe_allow_html=True
)

# Sidebar filters
col1, col2, col3 = st.columns(3)

with col1:
    year = st.selectbox("📅 Select Year", sorted(df['Order Date'].dt.year.unique()))

with col2:
    category = st.selectbox("📦 Select Category", df['Category'].unique())

with col3:
    region = st.selectbox("🌍 Select Region", df['Region'].unique())

# Filter data
filtered_df = df[
    (df['Order Date'].dt.year == year) &
    (df['Category'] == category) &
    (df['Region'] == region)
]

# KPIs
total_sales = filtered_df['Sales'].sum()
total_profit = filtered_df['Profit'].sum()

st.markdown("### 📈 Key Metrics")
kpi1, kpi2 = st.columns(2)

with kpi1:
    st.metric("💰 Total Sales", f"${total_sales:,.2f}")

with kpi2:
    st.metric("🏆 Total Profit", f"${total_profit:,.2f}")

# Charts
st.markdown("### 📊 Visualizations")

col1, col2, col3 = st.columns(3)

# 1. Sales & Profit by Year
with col1:
    yearly = filtered_df.groupby(filtered_df['Order Date'].dt.year)[['Sales','Profit']].sum().reset_index()
    fig1 = px.bar(yearly, x='Order Date', y=['Sales','Profit'], barmode='group', title="Sales & Profit by Year")
    st.plotly_chart(fig1, use_container_width=True)

# 2. Profit by Sub-Category
with col2:
    sub_profit = filtered_df.groupby('Sub-Category')['Profit'].sum().reset_index()
    fig2 = px.bar(sub_profit, x='Sub-Category', y='Profit', color='Profit', title="Profit by Sub-Category")
    st.plotly_chart(fig2, use_container_width=True)

# 3. Sales & Profit by Region
with col3:
    region_sales = filtered_df.groupby('Region')[['Sales','Profit']].sum().reset_index()
    fig3 = px.bar(region_sales, x='Region', y=['Sales','Profit'], barmode='group', title="Sales & Profit by Region")
    st.plotly_chart(fig3, use_container_width=True)

st.success("✅ Dashboard Updated Successfully")