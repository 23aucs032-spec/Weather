import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_squared_error,
    r2_score
)

from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.cluster import KMeans

st.set_page_config(page_title="ML Unified App", layout="wide")
st.title("🌤️ Unified ML Platform — Classification | Regression | Clustering")
st.write("Choose your dataset, select label & features, and predict!")

# ------------------------ FILE UPLOAD ------------------------
uploaded = st.file_uploader("📄 Upload CSV File", type=["csv"])

if uploaded:
    df = pd.read_csv(uploaded)
    st.subheader("🔍 Dataset Preview")
    st.dataframe(df)

    st.markdown("---")
    st.subheader("⚙️ Choose ML Task")
    ml_task = st.radio("Select ML type", ["Classification", "Regression", "Clustering"])

    # ------------------------ LABEL AND FEATURES ------------------------
    if ml_task != "Clustering":
        st.subheader("🎯 Select Label Column (Target)")
        label_col = st.selectbox("Choose the target column", df.columns)
    else:
        label_col = None

    st.subheader("🧩 Select Feature Columns")
    if ml_task == "Clustering":
        numeric_cols = df.select_dtypes(include=["int64","float64"]).columns.tolist()
        feature_cols = st.multiselect(
            "Choose numeric input features (required for clustering)",
            numeric_cols
        )
        if len(feature_cols) == 0:
            st.warning("Clustering requires at least one numeric feature.")
            st.stop()
    else:
        feature_cols = st.multiselect(
            "Choose features for prediction",
            [col for col in df.columns if col != label_col],
        )

        if len(feature_cols) == 0:
            st.warning("Please select at least one feature.")
            st.stop()

    st.write("### 📌 Your Selection")
    if ml_task != "Clustering":
        st.write(f"**Label (Target):** {label_col}")
    st.write(f"**Features:** {', '.join(feature_cols)}")

    X = df[feature_cols].copy()

    # ------------------------ ENCODE NON-NUMERIC FEATURES ------------------------
    for col in feature_cols:
        if X[col].dtype == "object":
            lbl = LabelEncoder()
            X[col] = lbl.fit_transform(X[col])

    # ------------------------ USER INPUT ------------------------
    st.subheader("✏️ Enter Values for Prediction")
    user_inputs = {}
    for col in feature_cols:
        default_val = float(df[col].mean()) if np.issubdtype(df[col].dtype, np.number) else 0
        val = st.number_input(f"Enter {col}", value=default_val)
        user_inputs[col] = val
    user_input_df = pd.DataFrame([user_inputs])
    st.write("### 🌾 User Input Summary")
    st.table(user_input_df)

    st.markdown("---")
    st.subheader("🤖 Choose Algorithm")

    # ------------------------ CLASSIFICATION ------------------------
    if ml_task == "Classification":
        algo = st.selectbox(
            "Select Classification Algorithm",
            ["Logistic Regression", "Decision Tree Classifier", "Random Forest Classifier"]
        )

        if st.button("Train & Predict Classification"):
            le = None
            y = df[label_col]
            if df[label_col].dtype == "object":
                le = LabelEncoder()
                y = le.fit_transform(y)

            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

            if algo == "Logistic Regression":
                model = LogisticRegression(max_iter=2000)
            elif algo == "Decision Tree Classifier":
                model = DecisionTreeClassifier()
            else:
                model = RandomForestClassifier()

            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            acc = accuracy_score(y_test, y_pred)
            st.subheader("📊 Model Performance")
            st.write(f"**Accuracy:** {acc:.2f}")
            st.text("Classification Report:")
            st.code(classification_report(y_test, y_pred))
            st.text("Confusion Matrix:")
            st.write(confusion_matrix(y_test, y_pred))

            # Predict user input
            user_pred = model.predict(user_input_df)[0]
            if le is not None:
                user_pred = le.inverse_transform([user_pred])[0]
            st.success(f"🌈 Predicted Label: **{user_pred}**")

    # ------------------------ REGRESSION ------------------------
    elif ml_task == "Regression":
        algo = st.selectbox(
            "Select Regression Algorithm",
            ["Linear Regression", "Decision Tree Regressor", "Random Forest Regressor"]
        )

        if st.button("Train & Predict Regression"):
            y = df[label_col]
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

            if algo == "Linear Regression":
                model = LinearRegression()
            elif algo == "Decision Tree Regressor":
                model = DecisionTreeRegressor()
            else:
                model = RandomForestRegressor()

            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            mse = mean_squared_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            st.subheader("📊 Model Performance")
            st.write(f"**MSE:** {mse:.2f}")
            st.write(f"**R² Score:** {r2:.2f}")

            # Predict user input
            user_pred = model.predict(user_input_df)[0]
            st.success(f"📉 Predicted Value: **{user_pred}**")

    # ------------------------ CLUSTERING ------------------------
    else:
        algo = st.selectbox("Select Clustering Algorithm", ["K-Means"])
        if st.button("Run Clustering"):
            k = st.slider("Number of Clusters (K)", 2, 10, 3)
            model = KMeans(n_clusters=k, random_state=42)
            model.fit(X)

            cluster_label = model.predict(user_input_df)[0]
            st.success(f"🌀 User Input belongs to Cluster: **{cluster_label}**")

            df["Cluster"] = model.labels_
            st.subheader("📍 Dataset with Cluster Labels")
            st.dataframe(df)

else:
    st.info("Please upload a CSV file to begin.")
