from pathlib import Path

import pandas as pd
import streamlit as st

from predictions import membership_page, order_amount_page


ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="電商營運儀表板", layout="wide")


def read_table(filename, columns):
    return pd.read_csv(ROOT / filename, usecols=columns, encoding="utf-8-sig")


def load_sales():
    items = read_table("detail.csv", ["order_item_id", "order_id", "product_id",
                                      "quantity", "subtotal", "gross_profit"])
    orders = read_table("order.csv", ["order_id", "order_date", "customer_id",
                                      "order_status", "payment_status"])
    products = read_table("product.csv", ["product_id", "product_name", "category"])
    customers = read_table("客戶.csv", ["customer_id", "membership_level", "gender"])
    sales = items.merge(orders, on="order_id", how="left", validate="many_to_one")
    sales = sales.merge(products, on="product_id", how="left", validate="many_to_one")
    sales = sales.merge(customers, on="customer_id", how="left", validate="many_to_one")
    local_time = pd.to_datetime(sales["order_date"], format="ISO8601", utc=True)
    sales["日期"] = local_time.dt.tz_convert("Asia/Taipei").dt.date
    return sales


def revenue_overview():
    st.title("年度營收總覽")
    try:
        sales = load_sales()
    except (OSError, ValueError) as error:
        st.error(f"無法讀取電商 CSV，請確認檔案、欄位與編碼。{error}")
        st.stop()

    if sales.empty or sales["日期"].isna().all():
        st.info("沒有可分析的訂單明細。")
        st.stop()

    st.sidebar.header("篩選條件")
    first, last = sales["日期"].dropna().agg(["min", "max"])
    period = st.sidebar.date_input("訂單日期（台北時間）", (first, last),
                                   min_value=first, max_value=last)
    if len(period) != 2:
        st.info("請選擇起始與結束日期。")
        st.stop()

    selected = sales.loc[sales["日期"].between(*period)]
    for column, label in [("payment_status", "付款狀態"), ("category", "商品類別"),
                          ("membership_level", "會員等級")]:
        options = ["全部", *sorted(sales[column].dropna().unique())]
        default = options.index("已付款") if column == "payment_status" and "已付款" in options else 0
        choice = st.sidebar.selectbox(label, options, index=default)
        if choice != "全部":
            selected = selected.loc[selected[column] == choice]

    if selected.empty:
        st.info("這組篩選條件沒有訂單明細，請調整日期或篩選條件。")
        st.stop()

    st.caption("依台北時間的訂單日期及目前篩選條件統計。預設只計已付款商品的折扣後金額，不含運費。若選取退款資料，金額以原始小計呈現。")
    dates = pd.to_datetime(selected["日期"])
    annual = selected.groupby(dates.dt.year).agg(
        總營收=("subtotal", "sum"), 訂單數=("order_id", "nunique")
    ).reindex(range(period[0].year, period[1].year + 1), fill_value=0)
    annual["每單平均營收"] = annual["總營收"].div(annual["訂單數"].replace(0, float("nan")))
    annual.index = annual.index.astype(str)
    st.subheader("年度指標")
    st.dataframe(annual.rename_axis("年度").reset_index(), hide_index=True, column_config={
        name: st.column_config.NumberColumn(name, format="%.2f")
        for name in ["總營收", "每單平均營收"]
    })

    st.subheader("每月營收趨勢")
    months = pd.period_range(*period, freq="M")
    monthly = selected.groupby(dates.dt.to_period("M"))["subtotal"].sum().reindex(months, fill_value=0)
    monthly.index = monthly.index.to_timestamp()
    st.line_chart(monthly.rename_axis("月份").rename("營收"), color="#087E80")

    for panel, column, label in zip(st.columns(2), ["gender", "category"], ["性別", "商品分類"]):
        with panel:
            st.subheader(f"依{label}區分營收")
            revenue = selected.groupby(selected[column].fillna("未提供"))["subtotal"].sum()
            st.bar_chart(revenue.rename_axis(label).rename("營收"), horizontal=True,
                         color="#087E80")


page = st.navigation([
    st.Page(revenue_overview, title="年度營收總覽", default=True),
    st.Page(membership_page, title="銀卡會員分類預測", url_path="page-2"),
    st.Page(order_amount_page, title="訂單金額預測", url_path="page-3"),
])
page.run()

