
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import json
import os

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Pipeline Intelligence System",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 2. PROFESSIONAL DESIGN
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #081525;
    color: #F1F5F9;
}

[data-testid="stSidebar"] {
    background-color: #10243B;
}

[data-testid="stMetric"] {
    background-color: #142B45;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #24415F;
}

h1, h2, h3 {
    color: #60A5FA !important;
}

p, label, li {
    color: #D8E2EE;
}

div.stButton > button {
    background-color: #2563EB;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 10px 20px;
    font-weight: bold;
}

div.stButton > button:hover {
    background-color: #1D4ED8;
    color: white;
}

[data-testid="stForm"] {
    background-color: #10243B;
    padding: 20px;
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# 3. LOAD PROJECT FILES
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_data
def load_data():

    return pd.read_csv(
        os.path.join(BASE_DIR, "pipeline_cleaned_data.csv")
    )

@st.cache_resource
def load_models():

    classification = joblib.load(
        os.path.join(BASE_DIR, "classification_models.pkl")
    )

    financial = joblib.load(
        os.path.join(BASE_DIR, "financial_loss_model.pkl")
    )

    material = joblib.load(
        os.path.join(BASE_DIR, "material_loss_model.pkl")
    )

    return classification, financial, material

@st.cache_data
def load_results():

    classification_results = pd.read_csv(
        os.path.join(BASE_DIR, "classification_model_results.csv")
    )

    regression_results = pd.read_csv(
        os.path.join(BASE_DIR, "regression_model_results.csv")
    )

    return classification_results, regression_results

df = load_data()

classification_models, financial_model, material_model = load_models()

classification_results, regression_results = load_results()

with open(
    os.path.join(BASE_DIR, "model_information.json"),
    "r"
) as f:

    model_info = json.load(f)

FEATURES = model_info["input_columns"]

CATEGORICAL_FEATURES = [
    col for col in FEATURES
    if col != "Accident Year"
]

# ==========================================
# 4. HELPER FUNCTIONS
# ==========================================

def format_number(value):

    if pd.isna(value):
        return "Not available"

    return f"{value:,.2f}"

def make_input(year, state, pipeline, liquid):

    values = {
        "Accident Year": year,
        "Accident State": state,
        "Liquid Type": liquid
    }

    for col in FEATURES:

        if col not in values:

            if "Pipeline" in col:
                values[col] = pipeline

            else:
                values[col] = "Unknown"

    return pd.DataFrame(
        [[values[col] for col in FEATURES]],
        columns=FEATURES
    )

# ==========================================
# 5. SIDEBAR NAVIGATION
# ==========================================

st.sidebar.markdown("# 🏭 PIPELINE")
st.sidebar.markdown("### INTELLIGENCE SYSTEM")

st.sidebar.markdown("---")

page = st.sidebar.radio(

    "NAVIGATION",

    [
        "Dashboard",
        "Project Objectives",
        "Accident Analysis",
        "Cause Analysis",
        "Financial Analysis",
        "Material Analysis",
        "ML Performance",
        "Cause Prediction",
        "Financial Prediction",
        "Material Prediction",
        "Prevention Analysis"
    ]

)

st.sidebar.markdown("---")

st.sidebar.caption(
    "Pipeline Intelligence System | Academic Project"
)

st.sidebar.caption(
    "Historical Accident Data Analysis"
)

# ==========================================
# 6. MAIN HEADER
# ==========================================

st.title("PIPELINE INTELLIGENCE SYSTEM")

st.caption(
    "Oil and Gas Pipeline Accident Analysis and Equipment Failure Detection"
)

st.markdown("---")

# ==========================================
# 7. DASHBOARD
# ==========================================

if page == "Dashboard":

    st.subheader("System Overview")

    total_accidents = len(df)

    total_states = (
        df["Accident State"].nunique()
        if "Accident State" in df else 0
    )

    total_causes = (
        df["Cause Category"].nunique()
        if "Cause Category" in df else 0
    )

    total_cost = (
        pd.to_numeric(df["All Costs"], errors="coerce").sum()
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Accident Records", f"{total_accidents:,}")

    c2.metric("States", f"{total_states:,}")

    c3.metric("Cause Categories", f"{total_causes:,}")

    c4.metric("Recorded Financial Cost", format_number(total_cost))

    st.markdown("---")

    left, right = st.columns(2)

    with left:

        st.markdown("### Accident Trend")

        yearly = (
            df.groupby("Accident Year")
            .size()
            .reset_index(name="Accidents")
        )

        fig = px.line(
            yearly,
            x="Accident Year",
            y="Accidents",
            markers=True,
            template="plotly_dark"
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:

        st.markdown("### Accident Causes")

        causes = (
            df["Cause Category"]
            .value_counts()
            .reset_index()
        )

        causes.columns = ["Cause", "Count"]

        fig = px.pie(
            causes,
            names="Cause",
            values="Count",
            hole=0.45,
            template="plotly_dark"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Recent Accident Records")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )

# ==========================================
# 8. PROJECT OBJECTIVES
# ==========================================

elif page == "Project Objectives":

    st.subheader("Project Objectives")

    objectives = [

        "Analyse historical oil and gas pipeline accident records.",

        "Identify major accident causes and failure patterns.",

        "Study accident frequency across years and locations.",

        "Evaluate financial losses and material losses.",

        "Apply machine learning algorithms for accident cause classification.",

        "Estimate financial and material losses using Linear Regression.",

        "Compare the performance of different machine learning algorithms.",

        "Explore hypothetical accident prevention and loss reduction scenarios."

    ]

    for i, objective in enumerate(objectives, 1):

        st.markdown(f"**{i}.** {objective}")

    st.markdown("---")

    st.subheader("Algorithms Used")

    st.write(
        "Linear Regression, Decision Tree, Random Forest, "
        "K-Nearest Neighbors and Logistic Regression."
    )

    st.info(
        "This application analyses historical accident data. "
        "Its predictions are statistical estimates and are not "
        "a real-time leak detection or emergency warning system."
    )

# ==========================================
# 9. ACCIDENT ANALYSIS
# ==========================================

elif page == "Accident Analysis":

    st.subheader("Historical Accident Analysis")

    years = sorted(
        df["Accident Year"].dropna().unique()
    )

    selected_years = st.multiselect(
        "Select accident years",
        years,
        default=years
    )

    filtered = df[
        df["Accident Year"].isin(selected_years)
    ]

    st.metric(
        "Filtered Accident Records",
        f"{len(filtered):,}"
    )

    state_data = (
        filtered["Accident State"]
        .value_counts()
        .head(15)
        .reset_index()
    )

    state_data.columns = ["State", "Accidents"]

    fig = px.bar(
        state_data,
        x="Accidents",
        y="State",
        orientation="h",
        template="plotly_dark",
        title="Accidents by State"
    )

    st.plotly_chart(fig, use_container_width=True)

    city_data = (
        filtered["Accident City"]
        .fillna("Unknown")
        .value_counts()
        .head(15)
        .reset_index()
    )

    city_data.columns = ["City", "Accidents"]

    fig = px.bar(
        city_data,
        x="Accidents",
        y="City",
        orientation="h",
        template="plotly_dark",
        title="Accidents by City"
    )

    st.plotly_chart(fig, use_container_width=True)

# ==========================================
# 10. CAUSE ANALYSIS
# ==========================================

elif page == "Cause Analysis":

    st.subheader("Accident Cause Analysis")

    cause_data = (
        df["Cause Category"]
        .value_counts()
        .reset_index()
    )

    cause_data.columns = ["Cause", "Accidents"]

    fig = px.bar(
        cause_data,
        x="Accidents",
        y="Cause",
        orientation="h",
        color="Accidents",
        color_continuous_scale="Blues",
        template="plotly_dark",
        title="Accidents by Cause"
    )

    st.plotly_chart(fig, use_container_width=True)

    fig = px.pie(
        cause_data,
        names="Cause",
        values="Accidents",
        hole=0.4,
        template="plotly_dark",
        title="Cause Percentage Distribution"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        cause_data,
        use_container_width=True
    )

# ==========================================
# 11. FINANCIAL ANALYSIS
# ==========================================

elif page == "Financial Analysis":

    st.subheader("Financial Loss Analysis")

    if "All Costs" in df:

        cost = pd.to_numeric(
            df["All Costs"],
            errors="coerce"
        )

        st.metric(
            "Total Recorded Financial Cost",
            format_number(cost.sum())
        )

        financial_columns = [

            "Property Damage Costs",
            "Lost Commodity Costs",
            "Public/Private Property Damage Costs",
            "Emergency Response Costs",
            "Environmental Remediation Costs",
            "Other Costs"

        ]

        available = [
            col for col in financial_columns
            if col in df.columns
        ]

        cost_data = df[available].apply(
            pd.to_numeric,
            errors="coerce"
        ).sum().reset_index()

        cost_data.columns = [
            "Cost Category",
            "Total Cost"
        ]

        fig = px.bar(
            cost_data,
            x="Total Cost",
            y="Cost Category",
            orientation="h",
            template="plotly_dark",
            title="Financial Cost Categories"
        )

        st.plotly_chart(fig, use_container_width=True)

        financial_data = df.copy()

        financial_data["All Costs"] = pd.to_numeric(
            financial_data["All Costs"],
            errors="coerce"
        )

        yearly_cost = financial_data.groupby(
            "Accident Year"
        )["All Costs"].sum().reset_index()

        fig = px.line(
            yearly_cost,
            x="Accident Year",
            y="All Costs",
            markers=True,
            template="plotly_dark",
            title="Year-wise Financial Loss"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "Financial amounts are shown in the original dataset's currency units."
    )

# ==========================================
# 12. MATERIAL ANALYSIS
# ==========================================

elif page == "Material Analysis":

    st.subheader("Material Loss Analysis")

    material_columns = [

        "Unintentional Release (Barrels)",
        "Intentional Release (Barrels)",
        "Liquid Recovery (Barrels)",
        "Net Loss (Barrels)"

    ]

    available = [
        col for col in material_columns
        if col in df.columns
    ]

    material_totals = df[available].apply(
        pd.to_numeric,
        errors="coerce"
    ).sum()

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Unintentional Release",
        format_number(material_totals.get(
            "Unintentional Release (Barrels)", 0
        )) + " barrels"
    )

    c2.metric(
        "Liquid Recovered",
        format_number(material_totals.get(
            "Liquid Recovery (Barrels)", 0
        )) + " barrels"
    )

    c3.metric(
        "Recorded Net Loss",
        format_number(material_totals.get(
            "Net Loss (Barrels)", 0
        )) + " barrels"
    )

    material_data = material_totals.reset_index()

    material_data.columns = [
        "Material Category",
        "Quantity"
    ]

    fig = px.bar(
        material_data,
        x="Material Category",
        y="Quantity",
        template="plotly_dark",
        title="Material Release and Recovery"
    )

    st.plotly_chart(fig, use_container_width=True)

    material_data = df.copy()

    material_data["Net Loss (Barrels)"] = pd.to_numeric(
        material_data["Net Loss (Barrels)"],
        errors="coerce"
    )

    cause_loss = material_data.groupby(
        "Cause Category"
    )["Net Loss (Barrels)"].sum().reset_index()

    fig = px.bar(
        cause_loss,
        x="Net Loss (Barrels)",
        y="Cause Category",
        orientation="h",
        template="plotly_dark",
        title="Net Material Loss by Accident Cause"
    )

    st.plotly_chart(fig, use_container_width=True)

# ==========================================
# 13. MACHINE LEARNING PERFORMANCE
# ==========================================

elif page == "ML Performance":

    st.subheader("Machine Learning Performance")

    st.markdown("### Classification Models")

    st.dataframe(
        classification_results,
        use_container_width=True
    )

    fig = px.bar(
        classification_results,
        x="Algorithm",
        y="F1 Score (%)",
        color="Algorithm",
        template="plotly_dark",
        title="Classification Model F1 Score Comparison"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Regression Models")

    st.dataframe(
        regression_results,
        use_container_width=True
    )

    st.caption(
        "Regression errors are measured in different units for "
        "financial loss and material loss."
    )

# ==========================================
# 14. ACCIDENT CAUSE PREDICTION
# ==========================================

elif page == "Cause Prediction":

    st.subheader("Accident Cause Classification")

    st.write(
        "Enter accident information to obtain a predicted cause category."
    )

    states = sorted(
        df["Accident State"].dropna().astype(str).unique()
    )

    pipelines = sorted(
        df[model_info["pipeline_columns"][0]]
        .dropna().astype(str).unique()
    ) if model_info["pipeline_columns"] else ["Unknown"]

    liquids = sorted(
        df["Liquid Type"].dropna().astype(str).unique()
    )

    with st.form("cause_form"):

        year = st.number_input(
            "Accident Year",
            min_value=1900,
            max_value=2100,
            value=2026
        )

        state = st.selectbox(
            "Accident State",
            states
        )

        pipeline = st.selectbox(
            "Pipeline Type",
            pipelines
        )

        liquid = st.selectbox(
            "Liquid Type",
            liquids
        )

        algorithm = st.selectbox(
            "Select Algorithm",
            list(classification_models.keys())
        )

        submitted = st.form_submit_button(
            "Predict Accident Cause"
        )

    if submitted:

        input_data = make_input(
            year,
            state,
            pipeline,
            liquid
        )

        selected_model = classification_models[algorithm]

        prediction = selected_model.predict(
            input_data
        )[0]

        st.success(
            f"Predicted Accident Cause: {prediction}"
        )

        st.caption(
            "This is a model-based classification estimate, "
            "not a confirmed cause or a real-time warning."
        )

        if hasattr(selected_model, "predict_proba"):

            probabilities = selected_model.predict_proba(
                input_data
            )[0]

            probability_data = pd.DataFrame({

                "Cause": selected_model.classes_,

                "Probability (%)": probabilities * 100

            }).sort_values(
                "Probability (%)",
                ascending=False
            )

            fig = px.bar(
                probability_data,
                x="Probability (%)",
                y="Cause",
                orientation="h",
                template="plotly_dark",
                title="Predicted Cause Probabilities"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

# ==========================================
# 15. FINANCIAL LOSS PREDICTION
# ==========================================

elif page == "Financial Prediction":

    st.subheader("Financial Loss Estimation")

    states = sorted(
        df["Accident State"].dropna().astype(str).unique()
    )

    pipelines = sorted(
        df[model_info["pipeline_columns"][0]]
        .dropna().astype(str).unique()
    ) if model_info["pipeline_columns"] else ["Unknown"]

    liquids = sorted(
        df["Liquid Type"].dropna().astype(str).unique()
    )

    with st.form("financial_form"):

        year = st.number_input(
            "Accident Year",
            min_value=1900,
            max_value=2100,
            value=2026
        )

        state = st.selectbox(
            "State",
            states,
            key="fin_state"
        )

        pipeline = st.selectbox(
            "Pipeline Type",
            pipelines,
            key="fin_pipeline"
        )

        liquid = st.selectbox(
            "Liquid Type",
            liquids,
            key="fin_liquid"
        )

        submitted = st.form_submit_button(
            "Estimate Financial Loss"
        )

    if submitted:

        input_data = make_input(
            year,
            state,
            pipeline,
            liquid
        )

        prediction = float(
            financial_model.predict(input_data)[0]
        )

        st.metric(
            "Estimated Financial Loss",
            format_number(max(0, prediction))
        )

        st.caption(
            "Statistical estimate in the dataset's original currency units."
        )

# ==========================================
# 16. MATERIAL LOSS PREDICTION
# ==========================================

elif page == "Material Prediction":

    st.subheader("Material Loss Estimation")

    states = sorted(
        df["Accident State"].dropna().astype(str).unique()
    )

    pipelines = sorted(
        df[model_info["pipeline_columns"][0]]
        .dropna().astype(str).unique()
    ) if model_info["pipeline_columns"] else ["Unknown"]

    liquids = sorted(
        df["Liquid Type"].dropna().astype(str).unique()
    )

    with st.form("material_form"):

        year = st.number_input(
            "Accident Year",
            min_value=1900,
            max_value=2100,
            value=2026,
            key="mat_year"
        )

        state = st.selectbox(
            "State",
            states,
            key="mat_state"
        )

        pipeline = st.selectbox(
            "Pipeline Type",
            pipelines,
            key="mat_pipeline"
        )

        liquid = st.selectbox(
            "Liquid Type",
            liquids,
            key="mat_liquid"
        )

        submitted = st.form_submit_button(
            "Estimate Material Loss"
        )

    if submitted:

        input_data = make_input(
            year,
            state,
            pipeline,
            liquid
        )

        prediction = float(
            material_model.predict(input_data)[0]
        )

        st.metric(
            "Estimated Net Material Loss",
            format_number(max(0, prediction)) + " barrels"
        )

        st.caption(
            "Statistical estimate, not an actual measurement of a leak."
        )

# ==========================================
# 17. PREVENTION AND SAVINGS ANALYSIS
# ==========================================

elif page == "Prevention Analysis":

    st.subheader("Accident Prevention Scenario Analysis")

    st.write(
        "Explore how hypothetical reductions in accident-related "
        "losses could affect recorded financial and material losses."
    )

    total_cost = pd.to_numeric(
        df["All Costs"],
        errors="coerce"
    ).sum()

    total_material = pd.to_numeric(
        df["Net Loss (Barrels)"],
        errors="coerce"
    ).sum()

    reduction = st.slider(
        "Assumed loss reduction percentage",
        min_value=0,
        max_value=90,
        value=20,
        step=5
    )

    estimated_savings = total_cost * reduction / 100

    estimated_material_saved = (
        total_material * reduction / 100
    )

    remaining_cost = total_cost - estimated_savings

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Hypothetical Financial Savings",
        format_number(estimated_savings)
    )

    c2.metric(
        "Hypothetical Material Preserved",
        format_number(estimated_material_saved) + " barrels"
    )

    c3.metric(
        "Remaining Financial Loss",
        format_number(remaining_cost)
    )

    scenario_data = pd.DataFrame({

        "Category": [
            "Original Loss",
            "Loss After Assumed Reduction"
        ],

        "Financial Loss": [
            total_cost,
            remaining_cost
        ]

    })

    fig = px.bar(
        scenario_data,
        x="Category",
        y="Financial Loss",
        template="plotly_dark",
        title="Hypothetical Financial Loss Reduction"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.info(
        "This is a hypothetical scenario calculation based on "
        "a user-selected reduction percentage. It is not a "
        "machine learning prediction or a guaranteed saving."
    )

# ==========================================
# 18. FOOTER
# ==========================================

st.markdown("---")

st.caption(
    "PIPELINE INTELLIGENCE SYSTEM | Academic Engineering Project"
)

st.caption(
    "Historical data analysis and machine learning-based estimation."
)
