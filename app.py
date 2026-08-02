import streamlit as st
import pandas as pd
import plotly.express as px

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)



# -------------------------
# PAGE CONFIG
# -------------------------
st.set_page_config(
    page_title="DataSense AI",
    page_icon="📊",
    layout="wide"
)

# -------------------------
# TITLE
# -------------------------
st.title("📊 DataSense AI")
st.subheader("AI-Powered Data Science & Analytics Platform")

st.markdown("---")

st.write("Welcome to **DataSense AI**.")

st.markdown("""
<style>

.main {
    background-color: #0E1117;
}

h1, h2, h3 {
    color: white;
}

div.stButton > button {
    width: 100%;
    border-radius: 10px;
    background-color: #4CAF50;
    color: white;
    font-weight: bold;
}

div.stDownloadButton > button {
    width: 100%;
    border-radius: 10px;
    background-color: #2196F3;
    color: white;
    font-weight: bold;
}

.css-1d391kg {
    background-color: #161b22;
}

</style>
""", unsafe_allow_html=True)

st.markdown("---")
# -------------------------
# FILE UPLOAD
# -------------------------
st.header("📂 Upload Dataset")

uploaded_file = st.file_uploader(
    "Choose a CSV or Excel file",
    type=["csv", "xlsx"]
)

# -------------------------
# ONLY RUN AFTER FILE UPLOAD
# -------------------------
if uploaded_file is not None:

    # Read File
    if uploaded_file.name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_excel(uploaded_file)

# Remove duplicate columns
        df = df.loc[:, ~df.columns.duplicated()]

# Remove columns ending with .1, .2, .3 ...
    df = df.loc[:, ~df.columns.str.contains(r"\.\d+$")]
    st.success("✅ Dataset Uploaded Successfully")
    st.write("Columns in Dataset:")
    st.write(df.columns.tolist())

    # -------------------------
    # PREVIEW
    # -------------------------
    st.header("📋 Dataset Preview")

    st.caption(f"Showing first {min(len(df), 10)} rows of the uploaded dataset")

    st.dataframe(
    df.head(10),
    use_container_width=True,
    height=350
    )

    st.markdown("---")

    # -------------------------
    # DATASET INFO
    # -------------------------
    st.header("📊 Dataset Information")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("📊 Rows", df.shape[0])
    with col2:
        st.metric("📁 Columns", df.shape[1])
    with col3:
        st.metric("❌ Missing", df.isnull().sum().sum())
    with col4:
        st.metric("📋 Duplicates", df.duplicated().sum())

    st.subheader("Column Names")

    for col in df.columns:
        st.write("✅", col)

    st.markdown("---")

    # -------------------------
    # DATA TYPES
    # -------------------------
    st.subheader("Data Types")

    datatype_df = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str)
    })

    st.dataframe(datatype_df, use_container_width=True)
    # st.plotly_chart(fig, width="stretch")
    st.markdown("---")

    # -------------------------
    # MISSING VALUES
    # -------------------------
    st.subheader("Missing Values")

    missing_df = pd.DataFrame({
        "Column": df.columns,
        "Missing Values": df.isnull().sum()
    })

    st.dataframe(missing_df, use_container_width=True)
    # st.plotly_chart(fig, width="stretch")
    st.markdown("---")

    # -------------------------
    # SUMMARY
    # -------------------------
    st.subheader("Summary Statistics")

    st.dataframe(
        df.describe(include="all"),
        use_container_width=True
    )
    st.markdown("---")
    st.header("🧹 Data Cleaning")

    # Remove Duplicates
    if st.button("Remove Duplicate Rows"):
        before = len(df)
        df = df.drop_duplicates()
        after = len(df)

        st.success(f"✅ Removed {before-after} duplicate rows.")
        st.dataframe(df, use_container_width=True)
        # st.plotly_chart(fig, width="stretch")

    # Fill Missing Values
    if st.button("Fill Missing Values"):

        numeric_cols = df.select_dtypes(include="number").columns

        for col in numeric_cols:
            df[col] = df[col].fillna(df[col].mean())

        object_cols = df.select_dtypes(include="object").columns

        for col in object_cols:
            if not df[col].mode().empty:
                df[col] = df[col].fillna(df[col].mode()[0])

        st.success("✅ Missing values filled successfully!")
        st.dataframe(df, use_container_width=True)
        # st.plotly_chart(fig, width="stretch")
    # Remove Missing Rows
    if st.button("Remove Missing Rows"):

        before = len(df)

        df = df.dropna()

        after = len(df)

        st.success(f"✅ Removed {before-after} rows containing missing values.")

        st.dataframe(df, use_container_width=True)
        # st.plotly_chart(fig, width="stretch")

        st.markdown("---")
    st.header("📊 Data Visualization")

    # Get numeric columns
    numeric_cols = df.select_dtypes(include="number").columns

    if len(numeric_cols) > 0:

        chart_type = st.selectbox(
            "Select Chart Type",
            ["Histogram","Box Plot","Scatter Plot","Bar Chart","Line Chart","Pie Chart","Correlation Heatmap"]
        )

        if chart_type == "Histogram":
            column = st.selectbox("Select Column", numeric_cols)
            fig = px.histogram(df, x=column)
            #st.plotly_chart(fig, use_container_width=True)
            st.plotly_chart(fig, width="stretch")
        elif chart_type == "Box Plot":
            column = st.selectbox("Select Column", numeric_cols)
            fig = px.box(df, y=column)
            # st.plotly_chart(fig, use_container_width=True)
            st.plotly_chart(fig, width="stretch")
        elif chart_type == "Scatter Plot":
            x_col = st.selectbox("X-Axis", numeric_cols)
            y_col = st.selectbox("Y-Axis", numeric_cols)
            fig = px.scatter(df, x=x_col, y=y_col)
            #st.plotly_chart(fig, use_container_width=True)
            st.plotly_chart(fig, width="stretch")
        elif chart_type == "Bar Chart":
            x_col = st.selectbox("Select X-Axis", df.columns)
            y_col = st.selectbox("Select Y-Axis", numeric_cols)
            fig = px.bar(
                df,
                x=x_col,
                y=y_col,
                color=x_col
                )
        elif chart_type == "Line Chart":
            x_col = st.selectbox("Select X-Axis", df.columns)
            y_col = st.selectbox("Select Y-Axis", numeric_cols)
            fig = px.line(df, x=x_col, y=y_col)
            #st.plotly_chart(fig, use_container_width=True)
            st.plotly_chart(fig, width="stretch")
        elif chart_type == "Pie Chart":
            column = st.selectbox("Select Column", df.columns)
            pie_data = df[column].value_counts().reset_index()
            pie_data.columns = [column, "Count"]
            fig = px.pie(
                pie_data,
                names=column,
                values="Count"
                )
            #st.plotly_chart(fig, use_container_width=True)
            st.plotly_chart(fig, width="stretch")
        elif chart_type == "Correlation Heatmap":
            corr = df[numeric_cols].corr()
            fig = px.imshow(
                corr,
                text_auto=True,
                aspect="auto",
                color_continuous_scale="RdBu_r"
                )
            #st.plotly_chart(fig, use_container_width=True)
            st.plotly_chart(fig, width="stretch")
    else:
        st.warning("No numeric columns found for visualization.")
    st.markdown("---")
    st.header("🤖 Machine Learning")

    target = st.selectbox("Select Target Column", df.columns)
    model_name = st.selectbox(
    "Choose Machine Learning Model",
    [
        "Random Forest",
        "Decision Tree",
        "Logistic Regression",
        "KNN",
        "SVM"
    ]
    )
    if st.button("Train Model"):

        ml_df = df.copy()

        le = LabelEncoder()

        for col in ml_df.select_dtypes(include="object").columns:
            ml_df[col] = le.fit_transform(ml_df[col].astype(str))

        X = ml_df.drop(columns=[target])
        y = ml_df[target]

        if y.dtype == "object":
            y = le.fit_transform(y)


        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42
            )
        st.info(f"📚 Training Samples: {len(X_train)}")
        st.info(f"🧪 Testing Samples: {len(X_test)}")
        model = None

        if model_name == "Random Forest":
            model = RandomForestClassifier(random_state=42)

        elif model_name == "Decision Tree":
            model = DecisionTreeClassifier(random_state=42)

        elif model_name == "Logistic Regression":
            model = LogisticRegression(max_iter=1000)

        elif model_name == "KNN":
            model = KNeighborsClassifier()

        elif model_name == "SVM":
            model = SVC()

        model.fit(X_train, y_train)
        comparison = {}
        models = {
            "Random Forest": RandomForestClassifier(random_state=42),
            "Decision Tree": DecisionTreeClassifier(random_state=42),
            "Logistic Regression": LogisticRegression(max_iter=1000),
            "KNN": KNeighborsClassifier(),"SVM": SVC()
            }
        for name, m in models.items():
            m.fit(X_train, y_train)
            pred = m.predict(X_test)
            comparison[name] = accuracy_score(y_test, pred)
            prediction = model.predict(X_test)
            prediction_df = pd.DataFrame({
            "Actual": y_test,
            "Predicted": prediction
            })

        st.download_button(
        label="📥 Download Predictions CSV",
        data=prediction_df.to_csv(index=False),
        file_name="predictions.csv",
        mime="text/csv"
        )
        accuracy = accuracy_score(y_test, prediction)
        class_counts = y.value_counts()
        min_class = class_counts.min()
        if min_class >= 5:
            cv = 5
        elif min_class >= 2:
            cv = 2
        else:
            cv = 1
        if cv > 1:
                cv_scores = cross_val_score(model, X, y, cv=cv)
                cv_accuracy = cv_scores.mean()
        else:
            cv_accuracy = None
        st.markdown("---")
        st.subheader("📊 Model Comparison")
        comparison_df = pd.DataFrame({
        "Model": comparison.keys(),
        "Accuracy": comparison.values()
        })

        st.dataframe(comparison_df)

        best_model = comparison_df.loc[
        comparison_df["Accuracy"].idxmax()
        ]

        st.success(
        f"🏆 Best Model: {best_model['Model']} "
        f"({best_model['Accuracy']*100:.2f}%)"
        )
    
        fig = px.bar(
        comparison_df,
        x="Model",
        y="Accuracy",
        color="Accuracy",
        text="Accuracy"
        )

        #st.plotly_chart(fig, use_container_width=True)
        st.plotly_chart(fig, width="stretch")
        st.subheader("📈 Model Results")
        st.metric(
        "🎯 Model Accuracy",
        f"{accuracy*100:.2f}%"
        )
        if cv_accuracy is not None:
            st.metric(
                "✅ Cross Validation",
                f"{cv_accuracy*100:.2f}%"
                )
        else:
            st.warning("Cross Validation skipped (Not enough samples)")
            st.subheader("📋 Classification Report")
            report = classification_report(
            y_test,
            prediction,
            output_dict=True
            )
        st.dataframe(pd.DataFrame(report).transpose())
        st.subheader("🧩 Confusion Matrix")
        cm = confusion_matrix(y_test, prediction)
        fig = px.imshow(
            cm,
            text_auto=True,
            color_continuous_scale="Blues",
            labels=dict(x="Predicted", y="Actual")
            )
        if model_name in ["Random Forest", "Decision Tree"]:
            st.subheader("⭐ Feature Importance")
            importance = pd.DataFrame({
                "Feature": X.columns,
                "Importance": model.feature_importances_
                })

        importance = importance.sort_values(
        by="Importance",
        ascending=False
        )

        fig = px.bar(
            importance,
            x="Importance",
            y="Feature",
            orientation="h",
            color="Importance"
            )

        #st.plotly_chart(fig, use_container_width=True)
        st.plotly_chart(fig, width="stretch")

        st.dataframe(importance)
        st.markdown("---")
        st.subheader("🔮 Predict New Data")

        user_input = {}

        col1, col2 = st.columns(2)

        for i, feature in enumerate(X.columns):
            if i % 2 == 0:
                with col1:
                    user_input[feature] = st.number_input(
                        feature,
                        value=float(X[feature].mean())
                    )
            else:
                with col2:
                    user_input[feature] = st.number_input(
                        feature,
                        value=float(X[feature].mean())
                    )

        if st.button("🔮 Predict"):
            input_df = pd.DataFrame([user_input])
            prediction = model.predict(input_df)
            st.balloons()
            st.success(f"🎯 Prediction Result: {prediction[0]}")

        st.markdown("---")

        st.subheader("📋 Model Information")
        col1, col2 = st.columns(2)

        with col1:
            st.metric("Selected Model", model_name)
        with col2:
            st.metric("Features Used", len(X.columns))

        params = model.get_params()

        model_df = pd.DataFrame({
            "Parameter": list(params.keys()),
            "Value": list(params.values())
            })

        st.dataframe(model_df, width="stretch")

        st.header("💡 AI Insights")

        col1, col2 = st.columns(2)

        with col1:
            st.metric("📊 Total Rows", df.shape[0])
            st.metric(
                "📂 Numeric Columns",
                len(df.select_dtypes(include="number").columns)
            )

        with col2:
            st.metric("📋 Total Columns", df.shape[1])
            st.metric(
                "🔤 Categorical Columns",
                len(df.select_dtypes(exclude="number").columns)
            )

        col3, col4 = st.columns(2)

        with col3:
            st.metric(
                "❌ Missing Values",
                df.isnull().sum().sum()
            )

        with col4:
            st.metric(
                "🗑 Duplicate Rows",
                df.duplicated().sum()
            )

        st.markdown("---")

        st.subheader("📈 Statistical Summary")
        st.dataframe(df.describe(), width="stretch")

        st.markdown("---")
        st.header("📥 Download Cleaned Dataset")

        csv = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="📥 Download Cleaned CSV",
            data=csv,
            file_name="cleaned_dataset.csv",
            mime="text/csv"
        )
        st.sidebar.title("📊 DataSense AI")

        st.sidebar.markdown("---")

        st.sidebar.success("Project Features")

        st.sidebar.write("✅ Upload Dataset")
        st.sidebar.write("✅ Dataset Preview")
        st.sidebar.write("✅ Data Cleaning")
        st.sidebar.write("✅ Data Visualization")
        st.sidebar.write("✅ Machine Learning")
        st.sidebar.write("✅ AI Insights")
        st.sidebar.write("✅ Download Dataset")


        st.sidebar.markdown("---")
    st.sidebar.markdown("---")

    st.sidebar.success("👨‍💻 Developer Profile")

    st.sidebar.markdown("""
    **Lokesh**

    🎓 B.Tech Computer Science & Engineering (Data Science)

    🚀 AI • Data Analytics • Machine Learning

    📧 **methukulokeshsai253@gmail.com**

    🐙 **github.com/methukulokesh**

    ---

    **Core Technologies**

    • Python  
    • SQL  
    • Pandas  
    • NumPy  
    • Scikit-learn  
    • Streamlit  
    • Plotly  
    • Power BI

    ---

    ⭐ **DataSense AI v1.0**
    """)