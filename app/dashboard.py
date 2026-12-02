from pathlib import Path
import sys, json, io
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from ml.data import FEATURES, validate_dataset, DataValidationError
from ml.train import ensure_model, train, METRICS_PATH, DATA_PATH
from ml.inference import predict, explain, what_if

st.set_page_config(page_title="DiaLens | Diabetes Risk Analyzer", page_icon="◉", layout="wide", initial_sidebar_state="expanded")

# Minimal custom styling: calm blue, neutral surfaces, readable spacing.
st.markdown("""
<style>
:root { --dl-blue: #1f5f8b; }
.block-container { padding-top: 1.7rem; padding-bottom: 2.5rem; max-width: 1450px; }
.hero { padding: 1.4rem 1.6rem; border: 1px solid #dce6ef; border-radius: 16px; background: linear-gradient(120deg,#f4f8fc,#ffffff); margin-bottom: 1rem; }
.hero h1 { margin: 0; color: #173c5a; font-size: 2.2rem; }
.hero p { color: #526579; margin: .35rem 0 0 0; font-size: 1rem; }
div[data-testid="stMetric"] { border: 1px solid #e4eaf0; border-radius: 12px; padding: 12px 14px; background: #fff; }
.small-note { color: #64748b; font-size: .85rem; }
</style>
""", unsafe_allow_html=True)

def load_metrics():
    try:
        return ensure_model()
    except Exception as e:
        st.error(f"Could not initialize model: {e}")
        st.stop()

with st.sidebar:
    st.markdown("## ◉ DiaLens")
    st.caption("Explainable ML • Educational prototype")
    page = st.radio("Workspace", ["Risk analysis", "Explain a prediction", "What-if simulator", "Model evaluation", "Dataset & limitations"])
    st.divider()
    st.markdown("### Model setup")
    st.caption("Use the Pima CSV for meaningful educational evaluation.")
    uploaded = st.file_uploader("Upload Pima CSV", type=["csv"], help="Expected 8 Pima features and a binary target column such as Outcome.")
    if uploaded is not None:
        try:
            raw = pd.read_csv(uploaded)
            df, report = validate_dataset(raw)
            DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(DATA_PATH, index=False)
            st.success(f"Validated {report['rows']} rows. Saved as data/diabetes.csv.")
            st.info("Click Train / refresh models to retrain.")
        except Exception as e:
            st.error(str(e))
    if st.button("Train / refresh models", use_container_width=True):
        with st.spinner("Training and evaluating candidate models…"):
            try:
                metrics = train()
                st.success("Models trained.")
                st.rerun()
            except Exception as e:
                st.error(f"Training failed: {e}")
    st.divider()
    st.caption("No patient history is stored by default.")

metrics = load_metrics()
demo = bool(metrics.get("demo_mode"))
st.markdown("""
<div class="hero">
  <h1>DiaLens</h1>
  <p>Explainable Diabetes Risk & Risk-Factor Analyzer</p>
</div>
""", unsafe_allow_html=True)

if demo:
    st.warning("DEMO MODE — No Pima dataset found. The app is using synthetic data so you can explore the interface. Predictions and metrics have no medical meaning. Upload the actual dataset in the sidebar and retrain.")
else:
    st.success(f"Trained on: {metrics.get('dataset_source', 'local CSV')} · Selected model: {metrics.get('selected_model', 'N/A')}")

st.info("Educational prototype only — not a diagnosis, medical advice, or a clinically validated tool.")

def input_form(prefix="main"):
    defaults = {
        "Pregnancies": 1, "Glucose": 120.0, "BloodPressure": 72.0,
        "SkinThickness": 25.0, "Insulin": 80.0, "BMI": 28.5,
        "DiabetesPedigreeFunction": 0.45, "Age": 35
    }
    labels = {
        "Pregnancies": "Pregnancies (count)", "Glucose": "Glucose (dataset units)",
        "BloodPressure": "Diastolic blood pressure (dataset units)",
        "SkinThickness": "Skin thickness (dataset units)", "Insulin": "Insulin (dataset units)",
        "BMI": "BMI (kg/m²)", "DiabetesPedigreeFunction": "Diabetes pedigree function (dataset score)",
        "Age": "Age (years)"
    }
    with st.form(prefix + "_form"):
        st.markdown("#### Enter available measurements")
        c1, c2, c3, c4 = st.columns(4)
        cols = [c1,c2,c3,c4,c1,c2,c3,c4]
        values = {}
        for i, feature in enumerate(FEATURES):
            with cols[i]:
                if feature in ["Pregnancies", "Age"]:
                    values[feature] = st.number_input(labels[feature], min_value=0 if feature=="Pregnancies" else 1, max_value=20 if feature=="Pregnancies" else 120, value=int(defaults[feature]), key=f"{prefix}_{feature}")
                else:
                    maxv = {"Insulin": 1500.0, "Glucose": 400.0, "BloodPressure": 250.0, "SkinThickness": 150.0, "BMI": 100.0}.get(feature, 10.0)
                    values[feature] = st.number_input(labels[feature], min_value=0.0, max_value=maxv, value=float(defaults[feature]), step=0.1, key=f"{prefix}_{feature}")
        submitted = st.form_submit_button("Analyze model output", type="primary", use_container_width=True)
    return values, submitted

def display_result(result):
    c1,c2,c3 = st.columns([1,1,1])
    c1.metric("Model score", f"{result['score']:.1%}")
    c2.metric("Model output", "Positive class" if result["score"] >= result["threshold"] else "Negative class")
    c3.metric("Model used", result["model_name"])
    st.caption("This percentage is the model's score, not a validated real-world probability or clinical risk category.")
    if result["warnings"]:
        for warning in result["warnings"]:
            st.warning(warning)
    st.markdown("**Entered measurements**")
    st.dataframe(pd.DataFrame([result["feature_values"]]), use_container_width=True, hide_index=True)
    st.caption(result["disclaimer"])

if page == "Risk analysis":
    st.markdown("### Risk analysis")
    st.write("Enter the dataset's supported measurements. Unknown measurements should not be guessed; this prototype requires numeric inputs.")
    values, submitted = input_form("risk")
    if submitted:
        try:
            result = predict(values)
            st.session_state["last_values"] = values
            st.session_state["last_result"] = result
            display_result(result)
        except Exception as e:
            st.error(str(e))
    elif "last_result" in st.session_state:
        display_result(st.session_state["last_result"])

elif page == "Explain a prediction":
    st.markdown("### Explain a prediction")
    st.write("Enter measurements to see which inputs influence the model output. Contributions describe model behavior, not causation.")
    values, submitted = input_form("explain")
    if submitted:
        try:
            result = predict(values)
            contributions = explain(values)
            st.session_state["last_values"] = values
            st.session_state["last_result"] = result
            display_result(result)
            exp = pd.DataFrame(contributions)
            exp["direction"] = np.where(exp["contribution"] >= 0, "Positive contribution", "Negative contribution")
            fig = px.bar(exp.sort_values("contribution"), x="contribution", y="feature", color="direction", orientation="h",
                         title="Feature contribution (approximate; see method)", labels={"contribution":"Contribution value","feature":"Input feature"})
            st.plotly_chart(fig, use_container_width=True)
            st.caption("The exact SHAP method is used when compatible; otherwise a missing-feature perturbation fallback is shown. These values are not causal effects.")
            st.dataframe(exp[["feature","contribution","method"]], use_container_width=True, hide_index=True)
        except Exception as e:
            st.error(str(e))

elif page == "What-if simulator":
    st.markdown("### What-if simulator")
    st.write("Compare a baseline with one hypothetical change. This does not forecast health outcomes or recommend changing a measurement.")
    base = st.session_state.get("last_values", {
        "Pregnancies":1, "Glucose":120.0, "BloodPressure":72.0, "SkinThickness":25.0,
        "Insulin":80.0, "BMI":28.5, "DiabetesPedigreeFunction":0.45, "Age":35
    })
    st.caption("Start with the most recent input if available, or the illustrative defaults.")
    feature = st.selectbox("Feature to change", FEATURES, index=1)
    new_value = st.number_input("Hypothetical value", min_value=0.0, max_value=1500.0, value=float(base[feature]), step=0.5)
    if st.button("Compare scenario", type="primary"):
        try:
            comp = what_if(base, feature, new_value)
            a,b,c = st.columns(3)
            a.metric("Baseline model score", f"{comp['baseline_score']:.1%}")
            b.metric("Scenario model score", f"{comp['scenario_score']:.1%}")
            c.metric("Difference", f"{comp['difference']:+.1%}")
            st.warning(comp["warning"])
            st.bar_chart(pd.DataFrame({"Model score":[comp["baseline_score"],comp["scenario_score"]]}, index=["Baseline","Hypothetical"]))
        except Exception as e:
            st.error(str(e))

elif page == "Model evaluation":
    st.markdown("### Model evaluation")
    st.write("All candidate models are evaluated on a held-out test split. Cross-validation scores guide selection; the held-out metrics are estimates, not clinical validation.")
    model_rows = []
    for name, row in metrics["models"].items():
        model_rows.append({"Model":name, "CV ROC-AUC mean":row.get("cv_roc_auc_mean"), "CV ROC-AUC std":row.get("cv_roc_auc_std"),
                           "Test ROC-AUC":row.get("roc_auc"), "PR-AUC":row.get("pr_auc"), "Recall / sensitivity":row.get("recall_sensitivity"),
                           "Specificity":row.get("specificity"), "Precision":row.get("precision"), "F1":row.get("f1"), "Accuracy":row.get("accuracy")})
    st.dataframe(pd.DataFrame(model_rows).sort_values("CV ROC-AUC mean", ascending=False), use_container_width=True, hide_index=True)
    selected = metrics["selected_test_metrics"]
    st.markdown(f"#### Selected model: {metrics['selected_model']}")
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("ROC-AUC", f"{selected['roc_auc']:.3f}" if selected["roc_auc"] is not None else "N/A")
    c2.metric("PR-AUC", f"{selected['pr_auc']:.3f}" if selected["pr_auc"] is not None else "N/A")
    c3.metric("Sensitivity", f"{selected['recall_sensitivity']:.3f}")
    c4.metric("Specificity", f"{selected['specificity']:.3f}")
    cm = np.array(selected["confusion_matrix"])
    fig = px.imshow(cm, text_auto=True, x=["Predicted 0","Predicted 1"], y=["Actual 0","Actual 1"],
                    labels=dict(x="Prediction", y="Actual", color="Count"), title="Confusion matrix")
    st.plotly_chart(fig, use_container_width=True)
    y = metrics["test"]["y_true"]; prob = metrics["test"]["y_prob"]
    try:
        fpr,tpr,_ = __import__("sklearn.metrics", fromlist=["roc_curve"]).roc_curve(y, prob)
        fig2 = go.Figure(); fig2.add_trace(go.Scatter(x=fpr,y=tpr,mode="lines",name="ROC")); fig2.add_trace(go.Scatter(x=[0,1],y=[0,1],mode="lines",name="Chance",line=dict(dash="dash")))
        fig2.update_layout(title="ROC curve", xaxis_title="False positive rate", yaxis_title="True positive rate")
        st.plotly_chart(fig2, use_container_width=True)
    except Exception:
        pass
    st.download_button("Download model evaluation JSON", data=json.dumps(metrics, indent=2), file_name="dialens_model_metrics.json", mime="application/json", use_container_width=True)

elif page == "Dataset & limitations":
    st.markdown("### Dataset & model notes")
    d = metrics.get("dataset", {})
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Rows", d.get("rows", "—"))
    c2.metric("Input features", d.get("features", "—"))
    c3.metric("Positive class", d.get("positive_count", "—"))
    c4.metric("Negative class", d.get("negative_count", "—"))
    st.markdown("#### Expected Pima inputs")
    st.dataframe(pd.DataFrame({"Feature":FEATURES}), use_container_width=True, hide_index=True)
    st.markdown("#### Important limitations")
    for note in metrics.get("limitations", []):
        st.warning(note)
    st.markdown("""
    - The Pima Indians Diabetes dataset represents a specific historical population and may not generalize.
    - Model score is not a calibrated real-world disease probability.
    - SHAP explains model behavior; it does not establish causality.
    - The zero-as-missing treatment is specific to common Pima dataset conventions.
    - This prototype has not been clinically validated.
    """)
    st.markdown("#### Download a PDF project summary")
    if st.button("Generate PDF summary"):
        try:
            from reportlab.lib.pagesizes import letter
            from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
            from reportlab.lib.styles import getSampleStyleSheet
            from reportlab.lib import colors
            buffer = io.BytesIO()
            doc = SimpleDocTemplate(buffer, pagesize=letter)
            styles = getSampleStyleSheet()
            story = [Paragraph("DiaLens — Model Summary", styles["Title"]), Spacer(1, 12),
                     Paragraph("Educational prototype only; not for diagnosis or treatment.", styles["BodyText"]), Spacer(1, 12),
                     Paragraph(f"Selected model: {metrics['selected_model']}", styles["Heading2"]),
                     Paragraph(f"Demo mode: {metrics['demo_mode']}", styles["BodyText"]),
                     Paragraph(f"Trained at (UTC): {metrics['trained_at_utc']}", styles["BodyText"]), Spacer(1, 12)]
            table_data = [["Model","ROC-AUC","Recall","Specificity","F1"]]
            for name, r in metrics["models"].items():
                table_data.append([name, str(round(r["roc_auc"],3)), str(round(r["recall_sensitivity"],3)), str(round(r["specificity"],3)), str(round(r["f1"],3))])
            table = Table(table_data, repeatRows=1)
            table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#e7eff7")),("GRID",(0,0),(-1,-1),0.4,colors.grey),("PADDING",(0,0),(-1,-1),6)]))
            story += [table, Spacer(1, 12), Paragraph("Limitations", styles["Heading2"])]
            story += [Paragraph("• " + n, styles["BodyText"]) for n in metrics.get("limitations", [])]
            doc.build(story)
            st.download_button("Download DiaLens PDF summary", data=buffer.getvalue(), file_name="dialens_summary.pdf", mime="application/pdf")
        except Exception as e:
            st.error(f"Could not generate PDF: {e}")
