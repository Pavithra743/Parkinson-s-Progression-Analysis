"""
Streamlit Frontend v2 for Parkinson's Project
File: streamlit_frontend_parkinsons.py
...
(unchanged header text)
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from io import BytesIO
import os

st.set_page_config(page_title="Parkinson's Dashboard — Frontend v2", layout="wide")

# ---------------------- Helpful utilities ----------------------
@st.cache_data
def try_read(paths):
    for p in paths:
        try:
            df = pd.read_csv(p)
            return df, p
        except Exception:
            continue
    return None, None

@st.cache_data
def load_all_data():
    # try multiple likely filenames for robustness (main results)
    results_df, rpath = try_read(["phase3_results_full.csv","predictions_clusters_risk.csv","results.csv","phase3_results.csv"])
    predictions_df, ppath = try_read(["predictions.csv","predictions_full.csv"])  # optional

    # --- SURVIVAL CSV (Kaplan–Meier) ---
    # keep existing behavior for the KM survival CSV (we expect phase4_survival.csv)
    survival_df, spath = try_read(["phase4_survival.csv","km_survival.csv","survival.csv"])

    # --- FEATURE IMPORTANCE & SUMMARY & SHAP & MULTI ---
    feature_imp_df, fpath = try_read(["phase5_feature_importance.csv","feature_importance.csv"])
    summary_df, summpath = try_read(["phase6_project_summary.csv","project_summary.csv"])
    shap_df, shap_path = try_read(["shap_values_fast.csv","shap_values.csv","shap_values_full.csv"])
    multi_df, mpath = try_read(["phase3_multi_patient_similarity.csv","multi_patient_similarity.csv","similarity.csv"])

    # ---------------------------
    # STRICT: expected progression per SUBJECT (CoxPH)
    # Only accept this exact filename. Do NOT fallback to other similarly named files.
    expected_df = None
    expected_path = None
    expected_filename = "phase4_expected_progression_subjects.csv"
    if os.path.exists(expected_filename):
        try:
            expected_df = pd.read_csv(expected_filename)
            expected_path = expected_filename
        except Exception:
            expected_df = None
            expected_path = None
    else:
        # not found
        expected_df = None
        expected_path = None

    return {
        "results_df": results_df,
        "results_path": rpath,
        "predictions_df": predictions_df,
        "predictions_path": ppath,
        "survival_df": survival_df,
        "survival_path": spath,
        "feature_imp_df": feature_imp_df,
        "feature_imp_path": fpath,
        "summary_df": summary_df,
        "summary_path": summpath,
        "shap_df": shap_df,
        "shap_path": shap_path,
        "multi_df": multi_df,
        "multi_path": mpath,
        "expected_df": expected_df,
        "expected_path": expected_path
    }

# mapping columns (edit here if your column names differ)
def map_columns(df):
    # returns a dict with expected column names mapped to actual
    cols = {c.lower(): c for c in df.columns}
    def find(pref):
        for k,v in cols.items():
            if pref.lower() == k:
                return v
        # fuzzy matches
        for k,v in cols.items():
            if pref.lower() in k:
                return v
        return None

    mapping = {
        'patient_index': find('patient_index') or find('subject#') or find('index') or find('patient'),
        'predicted_updrs': find('predicted_updrs') or find('predicted_total_updrs') or find('predicted_updrs_total') or find('predicted'),
        'actual_updrs': find('actual_updrs') or find('total_updrs') or find('actual'),
        'cluster': find('cluster'),
        'risk': find('risk'),
        'fall_risk': find('fall_risk') or find('predicted_fall_risk'),
        'lower_ci': find('updrs_lower_ci') or find('lower_ci') or find('ci_lower'),
        'upper_ci': find('updrs_upper_ci') or find('upper_ci') or find('ci_upper'),
        'similar': find('top_5_similar') or find('similar_patients') or find('similar') or find('top_similar')
    }
    return mapping

# ---------------------- Load ----------------------
DATA = load_all_data()
results_df = DATA['results_df']
feature_imp_df = DATA['feature_imp_df']
survival_df = DATA['survival_df']
summary_df = DATA['summary_df']
shap_df = DATA['shap_df']
multi_df = DATA['multi_df']
expected_df = DATA.get('expected_df')        # per-subject Cox predictions (STRICT)
expected_path = DATA.get('expected_path')    # which file was loaded (or None)

# Defensive: ensure results_df exists
if results_df is None:
    st.error("Could not find your main results CSV. Please put phase3_results_full.csv or predictions_clusters_risk.csv in this folder.")
    st.stop()

colmap = map_columns(results_df)

# convenience: add 'Patient_Index' column if absent
if colmap['patient_index'] is None:
    results_df = results_df.reset_index().rename(columns={'index':'Patient_Index'})
    colmap['patient_index'] = 'Patient_Index'

# normalize column access
def get_col(df, name):
    key = colmap.get(name)
    if key and key in df.columns:
        return df[key]
    return None

# ---------------------- UI ----------------------
st.title("🧠 Parkinson's Project — Frontend v2")

tabs = st.tabs(["Overview","Patients","SHAP & Features","Survival","Export & Download"])

# ---------------------- Overview Tab ----------------------
with tabs[0]:
    st.header("Project Summary & Key Metrics")
    if summary_df is not None:
        try:
            # many summary CSVs are 1-row key-value style
            if summary_df.shape[0] == 1 and summary_df.shape[1] > 1:
                metrics = summary_df.iloc[0].to_dict()
            else:
                metrics = {str(r[0]): r[1] for r in summary_df.values}
        except Exception:
            metrics = {}
    else:
        metrics = {}

    # show metric cards
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("RMSE", metrics.get('RMSE', metrics.get('rmse', 'N/A')))
    c2.metric("R²", metrics.get('R2_Score', metrics.get('R2', metrics.get('r2', 'N/A'))))
    c3.metric("Median Survival Time", metrics.get('Median_Survival_Time', metrics.get('median_survival_time', 'N/A')))
    c4.metric("Test Set Size", len(results_df))

    st.subheader("Risk & Cluster Distribution")
    # distribution
    cluster_col = get_col(results_df,'cluster')
    risk_col = get_col(results_df,'risk')

    if risk_col is not None:
        risk_counts = results_df[risk_col].value_counts()
        fig = px.pie(values=risk_counts.values, names=risk_counts.index, title='Risk Distribution')
        st.plotly_chart(fig, use_container_width=True)

    if cluster_col is not None:
        cluster_counts = results_df[cluster_col].value_counts().sort_index()
        fig2 = px.bar(x=cluster_counts.index.astype(str), y=cluster_counts.values, labels={'x':'Cluster','y':'Count'}, title='Cluster Distribution')
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Predicted vs Actual UPDRS")
    pred_col = get_col(results_df,'predicted_updrs')
    act_col = get_col(results_df,'actual_updrs')
    if pred_col is not None and act_col is not None:
        fig3 = px.scatter(results_df, x=act_col, y=pred_col, hover_data=[colmap['patient_index'], cluster_col, risk_col], trendline='ols', labels={act_col:'Actual UPDRS', pred_col:'Predicted UPDRS'})
        st.plotly_chart(fig3, use_container_width=True)
    else:
        st.info('Predicted/Actual UPDRS columns not found for scatter.')

# ---------------------- Patients Tab ----------------------
with tabs[1]:
    st.header("Patient Explorer")

    # Filters
    left, right = st.columns([2,1])
    with left:
        unique_clusters = results_df[colmap['cluster']].unique().tolist() if colmap['cluster'] in results_df.columns else []
        selected_clusters = st.multiselect('Filter clusters', options=unique_clusters, default=unique_clusters)

        unique_risks = results_df[colmap['risk']].unique().tolist() if colmap['risk'] in results_df.columns else []
        selected_risks = st.multiselect('Filter risk levels', options=unique_risks, default=unique_risks)

        updrs_range = st.slider('Predicted UPDRS range', 0.0, float(results_df[get_col(results_df,'predicted_updrs')].max() if get_col(results_df,'predicted_updrs') is not None else 100.0), (0.0, float(results_df[get_col(results_df,'predicted_updrs')].max() if get_col(results_df,'predicted_updrs') is not None else 100.0)))

    with right:
        patient_index_input = st.number_input('Enter patient index to inspect', min_value=int(results_df[colmap['patient_index']].min()), max_value=int(results_df[colmap['patient_index']].max()), value=int(results_df[colmap['patient_index']].min()))
        inspect_btn = st.button('Show patient')

    # apply filters
    df_filtered = results_df.copy()
    if colmap['cluster'] in results_df.columns and selected_clusters:
        df_filtered = df_filtered[df_filtered[colmap['cluster']].isin(selected_clusters)]
    if colmap['risk'] in results_df.columns and selected_risks:
        df_filtered = df_filtered[df_filtered[colmap['risk']].isin(selected_risks)]
    if get_col(results_df,'predicted_updrs') is not None:
        df_filtered = df_filtered[(df_filtered[get_col(results_df,'predicted_updrs')] >= updrs_range[0]) & (df_filtered[get_col(results_df,'predicted_updrs')] <= updrs_range[1])]

    st.subheader(f"Filtered Patients — {len(df_filtered)} rows")
    st.dataframe(df_filtered.reset_index(drop=True))

    # Patient details
    if inspect_btn:
        patient_row = results_df[results_df[colmap['patient_index']] == patient_index_input]
        if patient_row.empty:
            st.warning('Patient index not found in results.')
        else:
            p = patient_row.iloc[0]
            st.markdown(f"### Patient {int(p[colmap['patient_index']])}")
            st.write(f"Cluster: {p[colmap['cluster']]}" if colmap['cluster'] in results_df.columns else '')
            st.write(f"Risk: {p[colmap['risk']]}" if colmap['risk'] in results_df.columns else '')
            st.write(f"Predicted UPDRS: {p[get_col(results_df,'predicted_updrs')]:.2f}" if get_col(results_df,'predicted_updrs') is not None else '')
            if get_col(results_df,'lower_ci') in results_df.columns and get_col(results_df,'upper_ci') in results_df.columns:
                st.write(f"UPDRS CI: [{p[get_col(results_df,'lower_ci')]:.2f}, {p[get_col(results_df,'upper_ci')]:.2f}]")
            if colmap['fall_risk'] and colmap['fall_risk'] in results_df.columns:
                st.write(f"Fall Risk: {p[colmap['fall_risk']]}")

            # similar patients
            sim_col = colmap.get('similar')
            if sim_col and sim_col in results_df.columns:
                st.subheader('Top similar patients')
                st.write(p[sim_col])

# ---------------------- SHAP & Features ----------------------
with tabs[2]:
    st.header("Feature Importance & SHAP")
    if feature_imp_df is not None:
        st.subheader('Global Feature Importance')
        # try to detect columns
        if 'feature' in feature_imp_df.columns and 'importance' in feature_imp_df.columns:
            fig = px.bar(feature_imp_df.sort_values('importance').tail(30), x='importance', y='feature', orientation='h', title='Top Features')
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.dataframe(feature_imp_df.head(50))

    st.subheader('Per-Patient SHAP (bar)')
    if shap_df is not None:
        # find patient index in shap
        shap_index_col = None
        for c in shap_df.columns:
            if 'patient' in c.lower() or 'subject' in c.lower() or 'index' in c.lower():
                shap_index_col = c
                break
        # let user choose patient
        patient_for_shap = st.number_input('Select patient (for SHAP)', min_value=int(results_df[colmap['patient_index']].min()), max_value=int(results_df[colmap['patient_index']].max()), value=int(results_df[colmap['patient_index']].min()))
        if shap_index_col is not None and shap_index_col in shap_df.columns:
            row = shap_df[shap_df[shap_index_col] == patient_for_shap]
            if not row.empty:
                # assume rest columns are feature SHAP values
                shap_values = row.drop(columns=[shap_index_col]).T
                shap_values.columns = ['shap']
                shap_values = shap_values.sort_values('shap')
                fig_shap = px.bar(shap_values, x='shap', y=shap_values.index, orientation='h', title=f'SHAP values for patient {patient_for_shap}')
                st.plotly_chart(fig_shap, use_container_width=True)
            else:
                st.info('No SHAP row for that patient index — check shap_values CSV mapping')
        else:
            st.info('SHAP file does not contain an obvious patient index column. Showing head instead:')
            st.dataframe(shap_df.head())
    else:
        st.info('SHAP CSV not found in the project folder.')

# ---------------------- Survival Tab ----------------------
with tabs[3]:
    st.header('Survival Analysis (Kaplan–Meier)')

    # Kaplan–Meier (KM) curve
    if survival_df is not None:
        # detect timeline & survival columns
        t_col = None
        s_col = None
        for c in survival_df.columns:
            if 'time' in c.lower() or 'timeline' in c.lower():
                t_col = c
            if 'surv' in c.lower() or 'prob' in c.lower():
                s_col = c
        if t_col and s_col:
            st.subheader('KM Curve')
            km_fig = go.Figure()
            km_fig.add_trace(go.Scatter(x=survival_df[t_col], y=survival_df[s_col], mode='lines', name='Overall'))
            km_fig.update_layout(xaxis_title='Time', yaxis_title='Survival Probability', title='Kaplan–Meier Curve')
            st.plotly_chart(km_fig, use_container_width=True)
        else:
            st.info('Survival CSV found but could not detect timeline/survival columns. Showing file head:')
            st.dataframe(survival_df.head())
    else:
        st.info('No survival CSV detected. If you have phase4_survival.csv place it in the app folder.')

    # Per-subject expected progression (STRICT) — show which file was loaded
    st.subheader('Expected progression per subject (CoxPH)')
    if expected_path is not None:
        st.write("Loaded expected progression file:", expected_path)
        if expected_df is not None:
            st.dataframe(expected_df)
            st.download_button('Download Cox expected progression CSV', data=expected_df.to_csv(index=False).encode('utf-8'), file_name=os.path.basename(expected_path))
        else:
            st.info('Expected progression file was found but could not be read properly. Please check file format.')
    else:
        st.info('Expected progression CSV not found. Please place phase4_expected_progression_subjects.csv in the app folder.')

# ---------------------- Export Tab ----------------------
with tabs[4]:
    st.header('Export / Download')
    st.write('Download the currently filtered patient table or the full results CSV.')

    def to_excel(df):
        output = BytesIO()
        with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
            df.to_excel(writer, index=False, sheet_name='results')
        processed_data = output.getvalue()
        return processed_data

    st.download_button('Download filtered results (Excel)', data=to_excel(df_filtered), file_name='filtered_results.xlsx')
    st.download_button('Download full results CSV', data=results_df.to_csv(index=False).encode('utf-8'), file_name='results_full.csv')

    st.markdown('---')
    st.write('If you want additional features (network graph of patient similarity, SHAP force plots, or a deployed-ready layout), reply and I will add them.')

# ---------------------- End ----------------------
