
from pathlib import Path
from datetime import datetime
import sqlite3
import io
import json

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st



# ============================================================
# CHURNIQ — STREAMLIT CUSTOMER RETENTION INTELLIGENCE
# Uses the existing churn_model.pkl. No model retraining.
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "churn_model.pkl"
DB_PATH = BASE_DIR / "churniq_history.db"

FEATURES = [
    "Gender", "Senior Citizen", "Partner", "Dependents",
    "Tenure Months", "Phone Service", "Multiple Lines",
    "Internet Service", "Online Security", "Online Backup",
    "Device Protection", "Tech Support", "Streaming TV",
    "Streaming Movies", "Contract", "Paperless Billing",
    "Payment Method", "Monthly Charges", "Total Charges"
]

st.set_page_config(
    page_title="ChurnIQ | Customer Intelligence",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------- DESIGN ----------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');

:root {
    --navy: #101c2d;
    --navy2: #172b40;
    --teal: #0f9f91;
    --teal-light: #dff6f2;
    --ink: #18283b;
    --muted: #78889a;
    --line: #e5ebf1;
    --canvas: #f3f6fa;
}
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: var(--canvas); color: var(--ink); }
.block-container { max-width: 1480px; padding-top: 1.7rem; padding-bottom: 3rem; }
[data-testid="stSidebar"] { background: var(--navy); border-right: 1px solid #23364b; }
[data-testid="stSidebar"] * { color: #edf4fa; }
[data-testid="stSidebar"] [data-testid="stRadio"] label { padding: 4px 0; }
[data-testid="stSidebar"] hr { border-color: #304257; }
[data-testid="stSidebar"] small { color: #9fb0c1 !important; }
.hero {
    background: linear-gradient(115deg, #14253a 0%, #1b3b4d 62%, #12635d 100%);
    padding: 28px 32px; border-radius: 17px; color: white; margin-bottom: 22px;
}
.hero .eyebrow { color: #79e0d1; font-size: 11px; font-weight: 700; letter-spacing: 1.8px; }
.hero h1 { color: white; font-family: Manrope, sans-serif; font-size: 30px; margin: 7px 0 5px; }
.hero p { color: #d1e0e8; margin: 0; font-size: 14px; }
.page-heading { font-family: Manrope, sans-serif; color: #1a2b40; font-size: 21px; font-weight: 800; margin: 10px 0 4px; }
.page-subtitle { color: var(--muted); font-size: 13px; margin-bottom: 18px; }
.metric-card {
    background: #fff; border: 1px solid var(--line); border-radius: 13px;
    padding: 17px 19px; min-height: 116px; box-shadow: 0 2px 8px rgba(20,40,60,.025);
}
.metric-label { color: #78889a; font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: .8px; }
.metric-value { color: #172b40; font-family: Manrope, sans-serif; font-size: 27px; font-weight: 800; margin-top: 8px; }
.metric-note { color: #91a0ae; font-size: 11px; margin-top: 3px; }
.panel {
    background: white; border: 1px solid var(--line); border-radius: 14px;
    padding: 18px 20px; margin-bottom: 14px;
}
.panel-title { color: #1b2d42; font-family: Manrope, sans-serif; font-size: 15px; font-weight: 800; margin-bottom: 8px; }
div[data-testid="stForm"] { background: white; border: 1px solid var(--line); border-radius: 14px; padding: 18px; }
.stButton > button, .stFormSubmitButton > button, .stDownloadButton > button {
    background: var(--teal); color: white; border: 0; border-radius: 8px; font-weight: 700;
    min-height: 40px;
}
.stButton > button:hover, .stFormSubmitButton > button:hover, .stDownloadButton > button:hover {
    background: #0b8278; color: white; border: 0;
}
div[data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 10px; }
div[data-testid="stMetric"] { background: white; border: 1px solid var(--line); padding: 12px; border-radius: 10px; }
div[data-testid="stAlert"] { border-radius: 10px; }
.footer { text-align: center; color: #98a5b2; font-size: 11px; padding-top: 28px; letter-spacing: .6px; }
</style>
""", unsafe_allow_html=True)


# ---------------------------- DATABASE ----------------------------

def db_connection():
    return sqlite3.connect(DB_PATH, check_same_thread=False)



def initialize_database():
    with db_connection() as conn:

        # Create the table if it does not exist
        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL DEFAULT '',
                customer_ref TEXT NOT NULL DEFAULT 'Legacy record',
                predicted_class INTEGER NOT NULL DEFAULT 0,
                churn_probability REAL NOT NULL DEFAULT 0,
                risk_level TEXT NOT NULL DEFAULT 'Unknown',
                input_json TEXT NOT NULL DEFAULT '{}'
            )
        """)

        # Check which columns already exist
        cursor = conn.execute("PRAGMA table_info(predictions)")
        existing_columns = {
            row[1] for row in cursor.fetchall()
        }

        # Add missing columns without deleting existing records
        required_columns = {
            "created_at": "TEXT NOT NULL DEFAULT ''",
            "customer_ref": "TEXT NOT NULL DEFAULT 'Legacy record'",
            "predicted_class": "INTEGER NOT NULL DEFAULT 0",
            "churn_probability": "REAL NOT NULL DEFAULT 0",
            "risk_level": "TEXT NOT NULL DEFAULT 'Unknown'",
            "input_json": "TEXT NOT NULL DEFAULT '{}'"
        }

        for column, definition in required_columns.items():
            if column not in existing_columns:
                conn.execute(
                    f"ALTER TABLE predictions ADD COLUMN {column} {definition}"
                )

        conn.commit()



def read_history():
    initialize_database()
    with db_connection() as conn:
        return pd.read_sql_query(
            "SELECT id, created_at, customer_ref, predicted_class, "
            "churn_probability, risk_level, input_json "
            "FROM predictions ORDER BY id DESC", conn
        )


def save_prediction(customer_ref, predicted_class, probability, risk, input_data):
    import json
    with db_connection() as conn:
        conn.execute("""
            INSERT INTO predictions
            (created_at, customer_ref, predicted_class, churn_probability, risk_level, input_json)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            datetime.now().isoformat(timespec="seconds"),
            customer_ref,
            int(predicted_class),
            float(probability),
            risk,
            json.dumps(input_data, ensure_ascii=False),
        ))
        conn.commit()


# ---------------------------- MODEL ----------------------------

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


def model_prediction(model, input_data):
    # Explicit order protects the model from accidental column reordering.
    frame = pd.DataFrame([[input_data[name] for name in FEATURES]], columns=FEATURES)
    predicted_class = int(model.predict(frame)[0])

    if not hasattr(model, "predict_proba"):
        raise RuntimeError("The saved model does not provide predict_proba().")

    class_labels = list(model.classes_)
    if 1 not in class_labels:
        raise RuntimeError(f"Model classes are {class_labels}; churn class 1 was not found.")

    churn_column = class_labels.index(1)
    churn_probability = float(model.predict_proba(frame)[0][churn_column])
    return predicted_class, churn_probability


def risk_band(probability):
    # These are presentation thresholds, not learned/calibrated thresholds.
    if probability >= 0.70:
        return "High"
    if probability >= 0.40:
        return "Medium"
    return "Low"


# ---------------------------- RECOMMENDATIONS ----------------------------

def retention_actions(data, prediction, probability):
    actions = []
    if prediction != 1:
        return [
            "Continue normal customer engagement and monitor future service changes.",
            "Review account feedback during routine customer check-ins.",
        ]

    if data["Contract"] == "Month-to-month":
        actions.append("Offer a clear comparison of annual contract options; explain terms without pressure.")
    if data["Tenure Months"] <= 6:
        actions.append("Prioritise onboarding: contact the customer and check whether setup or service expectations are being met.")
    if data["Tech Support"] == "No" and data["Internet Service"] != "No":
        actions.append("Offer a support check-in and explain available technical support options.")
    if data["Online Security"] == "No" and data["Internet Service"] != "No":
        actions.append("Explain available online security options and let the customer decide whether they are useful.")
    if data["Payment Method"] == "Electronic check":
        actions.append("Check whether the current payment method is convenient; explain available alternatives.")
    if data["Monthly Charges"] >= 80:
        actions.append("Review the bill with the customer and identify any plan features they do not use.")
    if not actions:
        actions.append("Contact the customer to understand their experience before proposing a retention offer.")

    actions.insert(0, f"The model estimates {probability:.1%} churn probability. Treat this as a signal for review, not a certainty.")
    return actions


# ---------------------------- REUSABLE UI ----------------------------

def page_header(title, subtitle):
    st.markdown(f'<div class="page-heading">{title}</div><div class="page-subtitle">{subtitle}</div>', unsafe_allow_html=True)


def metric_card(label, value, note):
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>',
        unsafe_allow_html=True,
    )


def show_hero():
    st.markdown("""
    <div class="hero">
      <div class="eyebrow">CUSTOMER RETENTION INTELLIGENCE</div>
      <h1>Understand risk. Retain relationships.</h1>
      <p>Explore customer churn predictions, review risk signals and support better retention decisions.</p>
    </div>
    """, unsafe_allow_html=True)


def outcome_label(value):
    return "Likely to churn" if int(value) == 1 else "Likely to stay"


# ---------------------------- APP START ----------------------------

initialize_database()
model = load_model()

with st.sidebar:
    st.markdown(
        "<div style='font-family:Manrope;font-size:25px;font-weight:800'>Churn<span style='color:#50d4c4'>IQ</span> ✦</div>",
        unsafe_allow_html=True,
    )
    st.caption("CUSTOMER INTELLIGENCE")
    st.divider()
    selected_page = st.radio(
        "WORKSPACE",
        ["Overview", "Predict Churn", "Customers & History", "Analytics", "Retention Actions", "Model Insights"],
        label_visibility="visible",
    )
    st.divider()
    st.caption("STREAMLIT EDITION · LOCAL DATABASE")

show_hero()

if model is None:
    st.error("Model file not found. Place your existing churn_model.pkl in the same folder as app.py.")
    st.code("ChurnIQ/\n├── app.py\n├── churn_model.pkl\n└── requirements.txt")
    st.stop()

history = read_history()

# ============================ OVERVIEW ============================

if selected_page == "Overview":
    page_header("Executive overview", "A live summary of assessments saved in this ChurnIQ installation.")

    total = len(history)
    churn_count = int((history["predicted_class"] == 1).sum()) if total else 0
    stay_count = total - churn_count
    high_count = int((history["risk_level"] == "High").sum()) if total else 0

    columns = st.columns(4)
    cards = [
        ("TOTAL ASSESSMENTS", total, "Saved model assessments"),
        ("LIKELY TO CHURN", churn_count, "Model class: churn"),
        ("LIKELY TO STAY", stay_count, "Model class: stay"),
        ("HIGH RISK", high_count, "Probability at least 70%"),
    ]
    for col, (label, value, note) in zip(columns, cards):
        with col:
            metric_card(label, value, note)

    st.write("")
    left, right = st.columns([1.15, 1])
    with left:
        st.markdown('<div class="panel"><div class="panel-title">Prediction outcomes</div>', unsafe_allow_html=True)
        if total:
            chart_df = pd.DataFrame({
                "Outcome": ["Likely to churn", "Likely to stay"],
                "Assessments": [churn_count, stay_count],
            })
            fig = px.pie(
                chart_df, names="Outcome", values="Assessments", hole=0.68,
                color="Outcome",
                color_discrete_map={"Likely to churn": "#df776d", "Likely to stay": "#0f9f91"},
            )
            fig.update_layout(height=300, margin=dict(l=0, r=0, t=5, b=5), legend_title=None)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No assessments have been saved yet. Go to Predict Churn to create the first one.")
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="panel"><div class="panel-title">Risk segmentation</div>', unsafe_allow_html=True)
        if total:
            risk_counts = history["risk_level"].value_counts().reindex(["High", "Medium", "Low"], fill_value=0).reset_index()
            risk_counts.columns = ["Risk level", "Assessments"]
            fig = px.bar(
                risk_counts, x="Risk level", y="Assessments", color="Risk level",
                color_discrete_map={"High": "#df776d", "Medium": "#e6b85e", "Low": "#0f9f91"},
            )
            fig.update_layout(height=300, margin=dict(l=0, r=0, t=5, b=5), showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Risk analytics will appear after the first prediction.")
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="panel"><div class="panel-title">Recent assessments</div>', unsafe_allow_html=True)
    if total:
        recent = history.head(8).copy()
        recent["Outcome"] = recent["predicted_class"].map({0: "Likely to stay", 1: "Likely to churn"})
        recent["Churn probability"] = recent["churn_probability"].map(lambda x: f"{x:.1%}")
        st.dataframe(
            recent[["created_at", "customer_ref", "Outcome", "Churn probability", "risk_level"]],
            use_container_width=True, hide_index=True,
        )
    else:
        st.caption("Your latest customer assessments will be listed here.")
    st.markdown("</div>", unsafe_allow_html=True)


# ============================ PREDICTION ============================

elif selected_page == "Predict Churn":
    page_header("Customer risk assessment", "Enter the 19 input features expected by your saved Random Forest pipeline.")
    st.info("Use the exact category values expected by the model's training pipeline. If the model was trained with different labels, we must adjust these options to match it.")

    with st.form("customer_prediction_form", clear_on_submit=False):
        customer_ref = st.text_input("Customer reference / ID", placeholder="e.g. Customer 1042")

        st.markdown("**Customer profile**")
        p1, p2, p3 = st.columns(3)
        with p1:
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior = st.selectbox("Senior Citizen", ["No", "Yes"])
            partner = st.selectbox("Partner", ["No", "Yes"])
            dependents = st.selectbox("Dependents", ["No", "Yes"])
            tenure = st.number_input("Tenure Months", min_value=0, max_value=100, value=12, step=1)
            phone = st.selectbox("Phone Service", ["Yes", "No"])
            multiple = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
        with p2:
            internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
            security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
            backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
            protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
            support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
            tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
        with p3:
            movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            paperless = st.selectbox("Paperless Billing", ["No", "Yes"])
            payment = st.selectbox(
                "Payment Method",
                ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
            )
            monthly = st.number_input("Monthly Charges", min_value=0.0, max_value=10000.0, value=70.0, step=1.0)
            total_charges = st.number_input("Total Charges", min_value=0.0, max_value=100000.0, value=840.0, step=1.0)

        submitted = st.form_submit_button("Run churn assessment", use_container_width=True)

    if submitted:
        input_data = {
            "Gender": gender,
            "Senior Citizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "Tenure Months": int(tenure),
            "Phone Service": phone,
            "Multiple Lines": multiple,
            "Internet Service": internet,
            "Online Security": security,
            "Online Backup": backup,
            "Device Protection": protection,
            "Tech Support": support,
            "Streaming TV": tv,
            "Streaming Movies": movies,
            "Contract": contract,
            "Paperless Billing": paperless,
            "Payment Method": payment,
            "Monthly Charges": float(monthly),
            "Total Charges": float(total_charges),
        }

        try:
            predicted_class, probability = model_prediction(model, input_data)
            risk = risk_band(probability)
            customer_name = customer_ref.strip() or f"Customer assessment {datetime.now():%Y%m%d-%H%M%S}"
            save_prediction(customer_name, predicted_class, probability, risk, input_data)

            st.session_state["latest_result"] = {
                "customer": customer_name,
                "prediction": predicted_class,
                "probability": probability,
                "risk": risk,
                "input_data": input_data,
                "actions": retention_actions(input_data, predicted_class, probability),
            }
            st.success("Assessment completed and saved to prediction history.")
        except Exception as exc:
            st.error(f"Prediction could not be completed: {exc}")
            st.warning("This may be caused by a mismatch between the form's category labels and the saved model's training categories. Do not change the model blindly; inspect its preprocessing pipeline first.")

    result = st.session_state.get("latest_result")
    if result:
        st.divider()
        page_header("Assessment result", f"Customer: {result['customer']}")
        r1, r2, r3 = st.columns(3)
        with r1:
            metric_card("MODEL OUTCOME", outcome_label(result["prediction"]), "Existing Random Forest")
        with r2:
            metric_card("CHURN PROBABILITY", f"{result['probability']:.1%}", "Probability for class 1")
        with r3:
            metric_card("RISK BAND", result["risk"], "Provisional UI thresholds")
        if result["prediction"] == 1:
            st.warning("The model classifies this profile as likely to churn. This is a risk signal, not a guarantee.")
        else:
            st.success("The model classifies this profile as likely to stay. Continue normal customer engagement.")
        st.markdown("**Suggested retention review**")
        for action in result["actions"]:
            st.markdown(f"- {action}")
        st.caption("Risk bands are display thresholds (Low <40%, Medium 40–69.9%, High ≥70%). They are not calibrated business thresholds.")


# ============================ HISTORY / CUSTOMERS ============================

elif selected_page == "Customers & History":
    page_header("Customer assessments", "Search, filter and export predictions saved in the local SQLite database.")
    if history.empty:
        st.info("No customer assessments yet. Create one from Predict Churn.")
    else:
        q = st.text_input("Search by customer reference")
        risk_filter = st.multiselect("Filter by risk level", ["High", "Medium", "Low"], default=["High", "Medium", "Low"])
        filtered = history.copy()
        if q:
            filtered = filtered[filtered["customer_ref"].str.contains(q, case=False, na=False)]
        if risk_filter:
            filtered = filtered[filtered["risk_level"].isin(risk_filter)]
        elif not risk_filter:
            filtered = filtered.iloc[0:0]

        filtered["Outcome"] = filtered["predicted_class"].map({0: "Likely to stay", 1: "Likely to churn"})
        filtered["Churn probability"] = filtered["churn_probability"].map(lambda x: f"{x:.1%}")
        display = filtered[["id", "created_at", "customer_ref", "Outcome", "Churn probability", "risk_level"]]
        st.dataframe(display, use_container_width=True, hide_index=True)
        st.download_button(
            "Download filtered history (CSV)",
            data=display.to_csv(index=False).encode("utf-8"),
            file_name="churniq_prediction_history.csv",
            mime="text/csv",
        )
        selected_id = st.number_input("View saved customer inputs — enter assessment ID", min_value=1, step=1)
        selected_rows = history[history["id"] == selected_id]
        if not selected_rows.empty:
            import json
            with st.expander("View original inputs"):
                saved_inputs = json.loads(selected_rows.iloc[0]["input_json"])
                st.json(saved_inputs)


# ============================ ANALYTICS ============================

elif selected_page == "Analytics":
    page_header("Prediction analytics", "Charts are calculated only from assessments stored in this application's database.")
    if history.empty:
        st.info("Analytics will become available after you run customer assessments.")
    else:
        h = history.copy()
        h["created_at"] = pd.to_datetime(h["created_at"], errors="coerce")
        start_date = h["created_at"].min().date()
        end_date = h["created_at"].max().date()
        date_range = st.date_input("Assessment date range", value=(start_date, end_date))
        if isinstance(date_range, tuple) and len(date_range) == 2:
            h = h[(h["created_at"].dt.date >= date_range[0]) & (h["created_at"].dt.date <= date_range[1])]
        if h.empty:
            st.info("No assessments in this date range.")
        else:
            a, b = st.columns(2)
            with a:
                outcome = h["predicted_class"].map({0: "Likely to stay", 1: "Likely to churn"}).value_counts().reset_index()
                outcome.columns = ["Outcome", "Count"]
                fig = px.pie(outcome, names="Outcome", values="Count", hole=.6,
                             color="Outcome", color_discrete_map={"Likely to churn": "#df776d", "Likely to stay": "#0f9f91"})
                fig.update_layout(height=330, margin=dict(l=5, r=5, t=20, b=5))
                st.plotly_chart(fig, use_container_width=True)
            with b:
                risk = h["risk_level"].value_counts().reset_index()
                risk.columns = ["Risk", "Count"]
                fig = px.bar(risk, x="Risk", y="Count", color="Risk",
                             color_discrete_map={"High": "#df776d", "Medium": "#e6b85e", "Low": "#0f9f91"})
                fig.update_layout(height=330, margin=dict(l=5, r=5, t=20, b=5), showlegend=False)
                st.plotly_chart(fig, use_container_width=True)
            daily = h.assign(day=h["created_at"].dt.date).groupby("day").size().reset_index(name="Assessments")
            fig = px.line(daily, x="day", y="Assessments", markers=True)
            fig.update_traces(line_color="#0f9f91")
            fig.update_layout(height=300, margin=dict(l=5, r=5, t=20, b=5))
            st.markdown("**Assessment volume over time**")
            st.plotly_chart(fig, use_container_width=True)


# ============================ RETENTION ACTIONS ============================

elif selected_page == "Retention Actions":
    page_header("Retention intelligence", "Rule-based suggestions derived from saved customer inputs and model outcomes.")
    if history.empty:
        st.info("No saved predictions yet.")
    else:
        churn_rows = history[history["predicted_class"] == 1]
        st.metric("Saved assessments classified as likely to churn", len(churn_rows))
        if churn_rows.empty:
            st.success("No saved assessment is currently classified as likely to churn.")
        else:
            import json
            for _, row in churn_rows.head(30).iterrows():
                inputs = json.loads(row["input_json"])
                probability = float(row["churn_probability"])
                actions = retention_actions(inputs, 1, probability)
                with st.expander(f"{row['customer_ref']} · {probability:.1%} probability · {row['risk_level']} risk"):
                    for action in actions:
                        st.markdown(f"- {action}")
    st.caption("Suggestions are transparent rules, not generated predictions or guaranteed retention outcomes.")


# ============================ MODEL INSIGHTS ============================

elif selected_page == "Model Insights":
    page_header("Model performance", "Previously recorded held-out test-set results for the original Random Forest model.")
    metrics = [
        ("Accuracy", "76.19%"),
        ("Precision", "56.52%"),
        ("Recall", "45.19%"),
        ("F1 score", "50.22%"),
        ("ROC-AUC", "79.35%"),
    ]
    cols = st.columns(5)
    for col, (label, value) in zip(cols, metrics):
        with col:
            metric_card(label.upper(), value, "Recorded evaluation")
    st.warning(
        "Recall was 45.19%: the model detected fewer than half of the actual churn cases in the recorded test set. "
        "In that evaluation, 205 actual churn cases were false negatives. Predictions should support investigation, not replace judgement."
    )
    st.markdown('<div class="panel"><div class="panel-title">Confusion matrix</div>', unsafe_allow_html=True)
    matrix = pd.DataFrame(
        [[903, 130], [205, 169]],
        index=["Actual stay (0)", "Actual churn (1)"],
        columns=["Predicted stay (0)", "Predicted churn (1)"],
    )
    st.dataframe(matrix, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)
    st.markdown("""
    **Model integration**
    - ChurnIQ loads the existing `churn_model.pkl`.
    - The app does not retrain or replace the model.
    - Probability is taken from the model's class label `1`, rather than assuming a fixed probability-column position.
    - The evaluation figures above are fixed historical results, not recalculated from the current local prediction history.
    """)

st.markdown('<div class="footer">CHURNIQ · CUSTOMER RETENTION INTELLIGENCE · LOCAL STREAMLIT APPLICATION</div>', unsafe_allow_html=True)

