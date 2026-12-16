from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parent


def paid_items():
    orders = pd.read_csv(ROOT / "order.csv", usecols=["order_id", "customer_id", "payment_status"])
    items = pd.read_csv(ROOT / "detail.csv", usecols=["order_id", "quantity", "unit_price", "subtotal"])
    return items.merge(orders.loc[orders.payment_status.eq("已付款")], on="order_id", validate="many_to_one")


@st.cache_data
def fit_membership(customers, purchases):
    totals = purchases.groupby("customer_id")[["subtotal", "quantity"]].sum()
    data = customers.join(totals, on="customer_id").dropna(subset=["membership_level"]).copy()
    data[["subtotal", "quantity"]] = data[["subtotal", "quantity"]].fillna(0)
    data["registered"] = pd.to_datetime(data.registration_date).map(pd.Timestamp.toordinal)
    numeric = ["registered", "age", "subtotal", "quantity"]
    features = data[["gender", *numeric]]
    target = data.membership_level.eq("銀卡會員")
    transform = ColumnTransformer([
        ("gender", OneHotEncoder(handle_unknown="ignore"), ["gender"]),
        ("numeric", StandardScaler(), numeric),
    ])
    model = make_pipeline(transform, LogisticRegression(class_weight="balanced"))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    score = cross_val_score(model, features, target, scoring="balanced_accuracy", cv=folds).mean()
    return model.fit(features, target), score


def membership_page():
    st.title("銀卡會員分類預測")
    st.caption("依客戶目前的會員等級訓練模型，估計輸入資料較接近銀卡或其他會員。資料僅含目前等級，無法驗證未來升等。")
    customers = pd.read_csv(ROOT / "客戶.csv", usecols=[
        "customer_id", "gender", "age", "registration_date", "membership_level",
    ])
    with st.form("membership"):
        gender = st.selectbox("性別", sorted(customers.gender.dropna().unique()))
        registered = st.date_input("註冊日期", min_value=date(1900, 1, 1), max_value=date.today())
        age = st.number_input("年齡", min_value=0, max_value=120, value=30)
        amount = st.number_input("曾購買的金額總數", min_value=0.0, help="累計已付款商品的折扣後金額，不含運費。")
        quantity = st.number_input("曾購買的數量", min_value=0, help="累計已付款商品的件數。")
        submitted = st.form_submit_button("預測會員分類")
    if submitted:
        model, score = fit_membership(customers, paid_items())
        sample = pd.DataFrame([dict(gender=gender, registered=registered.toordinal(),
                                    age=age, subtotal=amount, quantity=quantity)])
        label = "銀卡會員" if model.predict(sample)[0] else "其他會員"
        st.metric("預測分類", label)
        st.caption(f"五折交叉驗證的平衡準確率為 {score:.1%}（銀卡與其他會員辨識率的平均值）。")


def order_amount_page():
    st.title("訂單金額預測")
    st.caption("選擇商品與件數，以歷史已付款訂單估計折扣後的商品總額，不含運費。")
    products = pd.read_csv(ROOT / "product.csv").set_index("product_id")
    chosen = st.multiselect("訂單商品", products.index.tolist(),
                            format_func=lambda key: f"{products.at[key, 'product_name']}（編號 {key}）")
    with st.form("order_amount"):
        gross = 0.0
        for key in chosen:
            price = products.at[key, "unit_price"]
            count = st.number_input(f"{products.at[key, 'product_name']} 件數（單價 {price:,.2f}）",
                                    min_value=1, key=f"quantity_{key}")
            gross += price * count
        submitted = st.form_submit_button("預測訂單金額", disabled=not chosen)
    if submitted:
        items = paid_items()
        items["gross"] = items.quantity * items.unit_price
        orders = items.groupby("order_id")[["gross", "subtotal"]].sum()
        model = LinearRegression(fit_intercept=False).fit(orders[["gross"]], orders.subtotal)
        estimate = model.predict(pd.DataFrame({"gross": [gross]}))[0]
        st.metric("預測折扣後金額", f"{estimate:,.2f}")
        st.caption(f"本單折扣前合計 {gross:,.2f}。模型依 {len(orders)} 筆歷史訂單的折扣前後金額進行線性迴歸。")
