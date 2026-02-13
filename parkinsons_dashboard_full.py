# Streamlit Dashboard — Full (All features + New-patient auto-prediction + Save)
# File: parkinsons_dashboard_full.py
# Run: streamlit run parkinsons_dashboard_full.py

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import glob
from io import BytesIO
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go
import networkx as nx

from sklearn.neighbors import NearestNeighbors, KNeighborsRegressor
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, r2_score
import xgboost as xgb

# lifelines for survival visual and CoxPH (optional)
from lifelines import KaplanMeierFitter, CoxPHFitter

st.set_page_config(page_title="Parkinson's Dashboard — Full", layout='wide')

# -------------------- User-config --------------------
ADMIN_PASSWORD = "pavi2025"
AUTO_LOAD_DATASET = True
AUTOMATIC_DATASET_FILENAME = "parkinsons_dataset1.txt"
MODEL_FILE = "stacking_model.pkl"
SCALER_FILE = "scaler.pkl"
SELECTED_FEAT_FILE = "selected_features.pkl"
COX_FILE = "phase4_expected_progression_subjects.csv"  # optional precomputed
PHASE4_SURVIVAL_CSV = "phase4_survival.csv"
SHAP_FAST = "shap_values_fast.csv"
SHAP_SUMMARY_IMG = "shap_summary_fast.png"
FEATURE_IMP_CSV = "phase5_feature_importance.csv"
PHASE6_SUMMARY = "phase6_project_summary.csv"
PHASE6_CHARTS = {
    'risk': 'phase6_risk_distribution.png',
    'hist': 'phase6_updrs_histogram.png',
    'cluster': 'phase6_cluster_distribution.png'
}
CORR_HEATMAP = "phase5_correlation_heatmap.png"
NEW_PATIENTS_FILE = "new_patients_full_predictions.csv"

ALL_FEATURES = [
    'age','sex','test_time','Jitter(%)','Jitter(Abs)','Jitter:RAP','Jitter:PPQ5','Jitter:DDP',
    'Shimmer','Shimmer(dB)','Shimmer:APQ3','Shimmer:APQ5','Shimmer:APQ11','Shimmer:DDA',
    'NHR','HNR','RPDE','DFA','PPE'
]

# -------------------- Utilities --------------------
@st.cache_data
def load_model_artifacts():
    out = {}
    out['model'] = joblib.load(MODEL_FILE) if os.path.exists(MODEL_FILE) else None
    out['scaler'] = joblib.load(SCALER_FILE) if os.path.exists(SCALER_FILE) else None
    if os.path.exists(SELECTED_FEAT_FILE):
        sel = joblib.load(SELECTED_FEAT_FILE)
        # normalize to indices
        if all(isinstance(s, str) for s in sel):
            sel_idx = [ALL_FEATURES.index(s) for s in sel if s in ALL_FEATURES]
            out['selected_features'] = sel_idx
        else:
            out['selected_features'] = [int(i) for i in sel]
    else:
        out['selected_features'] = None
    return out

@st.cache_data
def read_dataset():
    if AUTO_LOAD_DATASET and os.path.exists(AUTOMATIC_DATASET_FILENAME):
        try:
            return pd.read_csv(AUTOMATIC_DATASET_FILENAME, sep='\t')
        except Exception:
            return pd.read_csv(AUTOMATIC_DATASET_FILENAME)
    return None


def to_excel_bytes(df: pd.DataFrame) -> bytes:
    output = BytesIO()
    with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
        df.to_excel(writer, index=False, sheet_name='results')
    return output.getvalue()


# -------------------- Load artifacts --------------------
FILES = load_model_artifacts()
MODEL = FILES['model']
SCALER = FILES['scaler']
SELECTED_FEATURES = FILES['selected_features']

DATASET = read_dataset()

# -------------------- UI layout --------------------
st.title("🧠 Parkinson's Project — Final Dashboard (All Features)")

page = st.sidebar.radio("Navigate to", ["Overview","Dataset","Predict", "Predict (CSV Upload)", "Survival","SHAP & Features","Similarity & Network","Admin"])

# -------------------- Overview --------------------
if page == "Overview":
    st.header("Project Overview & Status")
    st.write("This dashboard shows training artifacts, evaluation, survival analysis, SHAP interpretations, similarity/network visualization, and lets clinicians add new patients and auto-save full project outputs for them.")
    cols = st.columns(3)
    cols[0].metric("Model loaded", "✅" if MODEL is not None else "❌")
    cols[1].metric("Scaler loaded", "✅" if SCALER is not None else "❌")
    cols[2].metric("Selected features", str(len(SELECTED_FEATURES)) if SELECTED_FEATURES else "All / not set")

    st.subheader("Available artifacts in folder")
    files = sorted([f for f in os.listdir('.') if os.path.isfile(f)])
    st.dataframe(pd.DataFrame(files, columns=['filename']))

    if DATASET is not None:
        st.success(f"Auto-loaded dataset: {AUTOMATIC_DATASET_FILENAME} — rows: {len(DATASET)}")
    else:
        st.info("No dataset auto-loaded. Upload via the Dataset page or place the file in app folder.")

# -------------------- Dataset viewer --------------------
elif page == "Dataset":
    st.header("Dataset Viewer & EDA")

    # Load dataset only from fixed file (no uploader)
    try:
        DATASET = pd.read_csv("parkinsons_dataset1.txt", sep='\t')
        st.success("Loaded dataset: parkinsons_dataset1.txt")
    except Exception as e:
        st.error(f"Failed to load dataset: {e}")
        st.stop()

    st.subheader("Preview")
    st.info("Patient ID column used in this dataset: subject#")

    # Show full dataset
    st.dataframe(DATASET)

    st.subheader("Quick stats")
    st.write(DATASET.describe().T)

    if 'subject#' in DATASET.columns:
        st.write("Unique subjects:", DATASET['subject#'].nunique())
        st.write("Rows per subject (summary):")
        st.write(DATASET['subject#'].value_counts().describe())
    else:
        st.warning("Column 'subject#' not found in dataset")

    st.subheader("Flagged rows (negative test_time)")
    if 'test_time' in DATASET.columns:
        neg = DATASET[DATASET['test_time'] < 0]
        st.write(f"Negative test_time rows: {len(neg)}")
        if len(neg) > 0:
            st.dataframe(neg)


# -------------------- Predict single patient --------------------
elif page == "Predict":
    st.header("Predict: Single patient (manual or lookup)")
    if MODEL is None or SCALER is None:
        st.warning("Model or scaler not loaded. Place stacking_model.pkl and scaler.pkl in app folder for full functionality.")

    # clinician user
    clinician = st.text_input("Clinician (user) name", value="default_user")

    # patient lookup or manual
    patient_id = st.text_input("Patient ID (subject#) — leave blank for manual entry").strip()
    defaults = {k:0.0 for k in ALL_FEATURES}
    defaults.update({'age':60,'sex':1,'test_time':0.0,'Jitter(%)':0.005,'Jitter:PPQ5':0.002,'Shimmer(dB)':0.2,'RPDE':0.45,'HNR':20.0,'PPE':0.2})

    if patient_id and DATASET is not None:
        found = DATASET[DATASET['subject#'].astype(str) == str(patient_id)]
        if not found.empty:
            st.success('Existing patient loaded from dataset — using first row as baseline')
            row = found.sort_values('test_time').iloc[0]
            for feat in ALL_FEATURES:
                if feat in row:
                    try:
                        defaults[feat] = float(row[feat])
                    except Exception:
                        pass

    # form inputs
    cols = st.columns(3)
    with st.form('single_form'):
        vals = {}
        for i, feat in enumerate(ALL_FEATURES):
            col = cols[i%3]
            if feat == 'sex':
                vals[feat] = col.selectbox('sex (1=Male,0=Female)', [1,0], index=0 if defaults.get('sex',1)==1 else 1)
            else:
                vals[feat] = float(col.number_input(feat, value=float(defaults.get(feat,0.0))))
        submitted = st.form_submit_button('Predict & Save')

    if submitted:
        # build dataframe
        X_df = pd.DataFrame([vals], columns=ALL_FEATURES)
        # scale
        if SCALER is not None:
            X_scaled_full = SCALER.transform(X_df)
        else:
            X_scaled_full = X_df.values

        if SELECTED_FEATURES is None:
            X_sel = X_scaled_full
        else:
            X_sel = X_scaled_full[:, SELECTED_FEATURES]

        if MODEL is None:
            st.error('Model not loaded — cannot predict')
        else:
            pred = float(MODEL.predict(X_sel)[0])
            st.success(f"Predicted total UPDRS: {pred:.2f}")
            # risk
            if pred < 20:
                risk = 'Low'
            elif pred < 40:
                risk = 'Medium'
            else:
                risk = 'High'
            st.info(f"Risk: {risk}")

            # ===================== CLINICAL INTERPRETATION (SAFE) =====================
            if pred < 20:
                severity = "Stage 1 – Mild"
                explanation = "Minimal motor impairment detected"
                recommendation = "Routine monitoring recommended"
                priority = "Low Priority – Annual follow-up"
            elif pred < 40:
                severity = "Stage 2 – Mild to Moderate"
                explanation = "Moderate motor symptoms observed"
                recommendation = "Neurological consultation advised"
                priority = "Medium Priority – 3–6 month follow-up"
            else:
                severity = "Stage 3 – Severe"
                explanation = "Severe motor impairment likely"
                recommendation = "Immediate clinical intervention required"
                priority = "High Priority – Immediate follow-up"

            st.subheader("🩺 Clinical Interpretation")
            st.write(f"**Severity Stage:** {severity}")
            st.write(f"**Risk Explanation:** {explanation}")
            st.write(f"**Clinical Recommendation:** {recommendation}")
            st.write(f"**Monitoring Priority:** {priority}")
            

            # additional phases: cluster, similarity, fall risk, uncertainty
            # For simplicity, we compute using model artifacts where possible
            # Cluster & similarity: use existing test outputs if available, else compute trivial clustering
            # Here we'll compute a small KMeans on the dataset's last available records if present

            extra = {}
            if DATASET is not None:
                # prepare last-record per subject
                try:
                    last = DATASET.sort_values(['subject#','test_time']).groupby('subject#').last().reset_index()
                    # keep only ALL_FEATURES
                    lastX = last[ALL_FEATURES].fillna(0)
                    # scale
                    if SCALER is not None:
                        lastX_scaled = SCALER.transform(lastX)
                    else:
                        lastX_scaled = lastX.values
                    # cluster
                    kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
                    lab = kmeans.fit_predict(lastX_scaled)
                    # find cluster for this new patient by predicting nearest cluster centroid
                    if SELECTED_FEATURES is not None:
                        new_scaled = X_scaled_full[0, SELECTED_FEATURES]
                        centroids = kmeans.cluster_centers_[:, SELECTED_FEATURES]
                    else:
                        new_scaled = X_scaled_full[0]
                        centroids = kmeans.cluster_centers_
                    dists = np.linalg.norm(centroids - new_scaled, axis=1)
                    new_cluster = int(np.argmin(dists))
                    extra['Cluster'] = new_cluster

                    # similarity: find top 5 closest last-record patients
                    nbrs = NearestNeighbors(n_neighbors=min(6, lastX_scaled.shape[0]), algorithm='auto').fit(lastX_scaled[:, SELECTED_FEATURES] if SELECTED_FEATURES is not None else lastX_scaled)
                    idxs = nbrs.kneighbors([new_scaled], return_distance=False)[0].tolist()
                    similar_subjects = last.iloc[idxs]['subject#'].tolist()
                    # remove self if present
                    extra['Similar_Patients'] = similar_subjects[1:6] if len(similar_subjects)>1 else similar_subjects
                except Exception:
                    extra['Cluster'] = None
                    extra['Similar_Patients'] = []
            else:
                extra['Cluster'] = None
                extra['Similar_Patients'] = []

            # Fall risk classifier (trained on your pipeline earlier) — fallback heuristic if not available
            try:
                clf = RandomForestClassifier(n_estimators=100, random_state=42)
                # use last records to train a simple mapping: risk label from predicted UPDRS
                if DATASET is not None:
                    last = DATASET.sort_values(['subject#','test_time']).groupby('subject#').last().reset_index()
                    X_train = last[ALL_FEATURES].fillna(0)
                    if SCALER is not None:
                        X_train_scaled = SCALER.transform(X_train)
                    else:
                        X_train_scaled = X_train.values
                    y_train = np.where(last['total_UPDRS']<20, 0, np.where(last['total_UPDRS']<40,1,2))
                    clf.fit(X_train_scaled[:, SELECTED_FEATURES] if SELECTED_FEATURES is not None else X_train_scaled, y_train)
                    fall_risk = clf.predict([new_scaled])[0]
                    extra['Predicted_Fall_Risk'] = ['Low','Medium','High'][int(fall_risk)]
                else:
                    extra['Predicted_Fall_Risk'] = 'Unknown'
            except Exception:
                extra['Predicted_Fall_Risk'] = 'Unknown'

            # uncertainty via residual std from training (if available)
            try:
                # load residual std if saved, else compute trivial
                residual_std = None
                if os.path.exists('residual_std.npy'):
                    residual_std = float(np.load('residual_std.npy'))
                else:
                    residual_std = 3.0
                extra['UPDRS_Lower_CI'] = pred - residual_std
                extra['UPDRS_Upper_CI'] = pred + residual_std
            except Exception:
                extra['UPDRS_Lower_CI'] = pred - 5
                extra['UPDRS_Upper_CI'] = pred + 5

            # SHAP: if shap csv exists, try to find closest row mapping
            shap_row = None
            if os.path.exists(SHAP_FAST):
                try:
                    sdf = pd.read_csv(SHAP_FAST)
                    # try to match by similar patients indices if present or take mean importance
                    shap_row = sdf.mean(numeric_only=True).to_dict()
                except Exception:
                    shap_row = None
            extra['SHAP_summary'] = shap_row

            # CoxPH expected progression — if precomputed, try to map by subject (if patient_id exists)
            expected_prog = None
            if os.path.exists(COX_FILE) and patient_id:
                try:
                    cp = pd.read_csv(COX_FILE)
                    rowp = cp[cp['subject#'].astype(str)==str(patient_id)]
                    if not rowp.empty:
                        expected_prog = rowp.iloc[0].to_dict()
                except Exception:
                    expected_prog = None
            extra['Expected_Progression'] = expected_prog

            # ---- Save full new-patient record with ALL outputs ----
            out_row = {
                'Timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'Clinician': clinician,
                'Patient_ID': patient_id if patient_id else 'manual_entry',
                'Predicted_UPDRS': round(pred,3),
                'Risk': risk,
                'Cluster': extra.get('Cluster'),
                'Similar_Patients': str(extra.get('Similar_Patients')),
                'Predicted_Fall_Risk': extra.get('Predicted_Fall_Risk'),
                'UPDRS_Lower_CI': extra.get('UPDRS_Lower_CI'),
                'UPDRS_Upper_CI': extra.get('UPDRS_Upper_CI')
            }
            # include raw input fields
            out_row.update(vals)

            # save/append to NEW_PATIENTS_FILE
            if os.path.exists(NEW_PATIENTS_FILE):
                df_old = pd.read_csv(NEW_PATIENTS_FILE)
                df_new = pd.DataFrame([out_row])
                df_concat = pd.concat([df_old, df_new], ignore_index=True)
                df_concat.to_csv(NEW_PATIENTS_FILE, index=False)
            else:
                pd.DataFrame([out_row]).to_csv(NEW_PATIENTS_FILE, index=False)

            st.success(f"Saved new patient prediction to {NEW_PATIENTS_FILE}")

elif page == "Predict (CSV Upload)":
    st.header("📂 Real-Time Prediction via CSV Upload")

    if MODEL is None or SCALER is None:
        st.error("Model or scaler not loaded")
        st.stop()

    uploaded = st.file_uploader(
        "Upload new patient CSV file",
        type=["csv"]
    )

    if uploaded is not None:
        try:
            df_new = pd.read_csv(uploaded)

            st.subheader("Uploaded Data")
            st.dataframe(df_new)

            # Check required columns
            missing = [f for f in ALL_FEATURES if f not in df_new.columns]
            if missing:
                st.error(f"Missing required columns: {missing}")
                st.stop()

            # Scale
            X_scaled = SCALER.transform(df_new[ALL_FEATURES])

            # Feature selection
            if SELECTED_FEATURES is not None:
                X_scaled = X_scaled[:, SELECTED_FEATURES]

            # Predict
            preds = MODEL.predict(X_scaled)
            df_new["Predicted_UPDRS"] = preds

            # Risk
            def risk_label(x):
                if x < 20:
                    return "Low"
                elif x < 40:
                    return "Medium"
                else:
                    return "High"

            df_new["Risk"] = df_new["Predicted_UPDRS"].apply(risk_label)

            st.subheader("🧠 Prediction Results")
            st.dataframe(df_new)

            st.success("✅ Real-time prediction completed")

            st.download_button(
                "Download Prediction Results",
                data=df_new.to_csv(index=False).encode("utf-8"),
                file_name="realtime_predictions.csv"
            )

        except Exception as e:
            st.error(f"Error processing file: {e}")


# -------------------- Survival tab --------------------
elif page == "Survival":
    st.header('Survival Analysis')
    # load survival csv
    if os.path.exists(PHASE4_SURVIVAL_CSV):
        surv = pd.read_csv(PHASE4_SURVIVAL_CSV)
        st.subheader('Kaplan–Meier survival CSV')
        st.dataframe(surv.head())
        # detect columns
        tcol = [c for c in surv.columns if 'time' in c.lower() or 'timeline' in c.lower()]
        scol = [c for c in surv.columns if 'surv' in c.lower() or 'prob' in c.lower()]
        if tcol and scol:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=surv[tcol[0]], y=surv[scol[0]], mode='lines', name='Overall'))
            fig.update_layout(title='Kaplan–Meier: time to UPDRS worsening', xaxis_title='Time', yaxis_title='Survival probability')
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info(f"No survival CSV found ({PHASE4_SURVIVAL_CSV}). If you have lifelines output, place it in the app folder.")

    # show Cox per-subject predictions if available
    if os.path.exists(COX_FILE):
        coxdf = pd.read_csv(COX_FILE)
        st.subheader('Expected progression per subject (CoxPH)')
        st.dataframe(coxdf.head())
        st.download_button('Download Cox expected progression CSV', data=coxdf.to_csv(index=False).encode('utf-8'), file_name='phase4_expected_progression_subjects.csv')
    else:
        st.info('CoxPH per-subject CSV not found. You can generate this offline and copy into app folder as phase4_expected_progression_subjects.csv')

# -------------------- SHAP & Features --------------------
elif page == "SHAP & Features":
    st.header('SHAP & Feature Importance')
    if os.path.exists(SHAP_SUMMARY_IMG):
        st.image(SHAP_SUMMARY_IMG, caption='SHAP summary (global)')
    elif os.path.exists(SHAP_FAST):
        sdf = pd.read_csv(SHAP_FAST)
        st.dataframe(sdf.head())
    else:
        st.info('No SHAP artifacts found')

    if os.path.exists(FEATURE_IMP_CSV):
        fid = pd.read_csv(FEATURE_IMP_CSV)
        st.subheader('Feature importance (Random Forest)')
        if 'feature' in fid.columns and 'importance' in fid.columns:
            fig = px.bar(fid.sort_values('importance').tail(30), x='importance', y='feature', orientation='h')
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.dataframe(fid.head())
    if os.path.exists(CORR_HEATMAP):
        st.image(CORR_HEATMAP, caption='Correlation heatmap')

# -------------------- Similarity & Network --------------------
elif page == "Similarity & Network":
    st.header('Patient Similarity & Network')
    if DATASET is None:
        st.info('Need dataset to compute similarity — upload it in Dataset tab')
        st.stop()
    # compute last-record features
    last = DATASET.sort_values(['subject#','test_time']).groupby('subject#').last().reset_index()
    lastX = last[ALL_FEATURES].fillna(0)
    if SCALER is not None:
        lastX_scaled = SCALER.transform(lastX)
    else:
        lastX_scaled = lastX.values
    nbrs = NearestNeighbors(n_neighbors=min(6,lastX_scaled.shape[0]), algorithm='auto').fit(lastX_scaled)
    patient_index = st.selectbox('Select subject#', options=last['subject#'].astype(str).tolist())
    if patient_index:
        idx = last[last['subject#'].astype(str)==patient_index].index[0]
        dists, inds = nbrs.kneighbors([lastX_scaled[idx]])
        similar = last.iloc[inds[0]]['subject#'].tolist()
        st.write('Top similar patients:', similar[1:6])

    # Build network for a small subset
    build_n = st.slider('Number of nodes to include in network (top N subjects by rows)', 10, min(200, len(last)), value=50)
    sample = last.head(build_n)
    sampleX = lastX_scaled[:build_n]
    sim = np.dot(sampleX, sampleX.T)
    # normalize
    G = nx.Graph()
    for i, pid in enumerate(sample['subject#']):
        G.add_node(str(pid))
    # add top-3 edges per node
    for i in range(sampleX.shape[0]):
        sims = sim[i]
        topk = np.argsort(-sims)[1:4]
        for j in topk:
            if i!=j:
                G.add_edge(str(sample['subject#'].iloc[i]), str(sample['subject#'].iloc[j]), weight=float(sims[j]))
    st.subheader('Network (static preview)')
    pos = nx.spring_layout(G, seed=42)
    edge_x = []
    edge_y = []
    for edge in G.edges():
        x0, y0 = pos[edge[0]]
        x1, y1 = pos[edge[1]]
        edge_x += [x0, x1, None]
        edge_y += [y0, y1, None]
    node_x = [pos[n][0] for n in G.nodes()]
    node_y = [pos[n][1] for n in G.nodes()]
    edge_trace = go.Scatter(x=edge_x, y=edge_y, mode='lines', line=dict(width=0.5), hoverinfo='none')
    node_trace = go.Scatter(x=node_x, y=node_y, mode='markers+text', text=list(G.nodes()), textposition='top center', marker=dict(size=8))
    fig = go.Figure(data=[edge_trace, node_trace])
    fig.update_layout(title='Patient similarity network (approximate)', showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

# -------------------- Admin --------------------
elif page == "Admin":
    st.header('Admin Dashboard')
    pwd = st.text_input('Admin password', type='password')
    if pwd != ADMIN_PASSWORD:
        st.info('Enter admin password to continue')
        st.stop()
    st.success('Admin authenticated')
    # list new patients file
    if os.path.exists(NEW_PATIENTS_FILE):
        npdf = pd.read_csv(NEW_PATIENTS_FILE)
        st.subheader('New patient predictions saved')
        st.dataframe(npdf.tail(200))
        st.download_button('Download new patients CSV', data=npdf.to_csv(index=False).encode('utf-8'), file_name=NEW_PATIENTS_FILE)
    else:
        st.info('No new patient predictions saved yet')
    # show artifacts
    st.subheader('Artifacts')
    st.write('Model file:', MODEL_FILE if os.path.exists(MODEL_FILE) else 'NOT FOUND')
    st.write('Scaler file:', SCALER_FILE if os.path.exists(SCALER_FILE) else 'NOT FOUND')
    # Map indexes to names for readability
if SELECTED_FEATURES:
    readable_feats = [ALL_FEATURES[i] for i in SELECTED_FEATURES]
    st.write('Selected features:', readable_feats)
else:
    st.write('Selected features:', 'NOT FOUND')

# -------------------- End --------------------
st.caption('Full dashboard — includes survival, SHAP, feature importance, similarity network, batch & single prediction, and saving new patient predictions into a separate file.')

