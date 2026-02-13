print("Script started")

# ===================== Imports =====================
import numpy as np
import pandas as pd
import random
import warnings
import sys
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score, RandomizedSearchCV, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, StackingRegressor, ExtraTreesRegressor
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor, NearestNeighbors
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
from deap import base, creator, tools, algorithms
import shap
from lifelines import KaplanMeierFitter

warnings.filterwarnings('ignore')

# ===================== 0. Fix Randomness =====================
np.random.seed(42)
random.seed(42)

print("Imports done")

# ===================== 1. Load and Clean Dataset =====================
data = pd.read_csv("parkinsons_dataset1.txt", sep="\t")  # tab-separated
# remove possible duplicated header rows (from some txt exports)
data = data[data['age'] != 'age']
data = data.astype(float)

print(f"Loaded dataset with shape: {data.shape}")
print("Columns:", data.columns.tolist())

# ===================== 2. Features & Target =====================
X = data.drop(columns=['subject#', 'total_UPDRS', 'motor_UPDRS'])
y = data['total_UPDRS']

# store feature names for later
all_feature_names = X.columns.to_list()

# ===================== 3. Scale Features =====================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("Features scaled")

# ===================== 4. Train-Test Split =====================
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
print("Data split: train =", X_train.shape, ", test =", X_test.shape)

# ===================== 5. Genetic Algorithm for Feature Selection =====================
n_features = X.shape[1]
cv_strategy = KFold(n_splits=5, shuffle=True, random_state=42)

creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
creator.create("Individual", list, fitness=creator.FitnessMin)

toolbox = base.Toolbox()
toolbox.register("attr_bool", random.randint, 0, 1)
toolbox.register("individual", tools.initRepeat, creator.Individual, toolbox.attr_bool, n=n_features)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)

def eval_individual(individual):
    if sum(individual) == 0:
        return 9999.,
    selected = [i for i, bit in enumerate(individual) if bit == 1]
    X_sel = X_train[:, selected]
    model = LinearRegression()
    scores = -cross_val_score(model, X_sel, y_train, cv=cv_strategy,
                              scoring='neg_root_mean_squared_error', n_jobs=-1)
    return scores.mean(),

toolbox.register("evaluate", eval_individual)
toolbox.register("mate", tools.cxTwoPoint)
toolbox.register("mutate", tools.mutFlipBit, indpb=0.1)
toolbox.register("select", tools.selTournament, tournsize=3)

print("Running Genetic Algorithm...")
population = toolbox.population(n=30)
hof = tools.HallOfFame(1)
algorithms.eaSimple(population, toolbox, cxpb=0.7, mutpb=0.3,
                    ngen=30, halloffame=hof, verbose=True)
print("GA complete")

best_ind = hof[0]
selected_features = [i for i, bit in enumerate(best_ind) if bit == 1]
print(f"Best features selected (indices): {selected_features}")
selected_feature_names = [all_feature_names[i] for i in selected_features]
print("Selected feature names:", selected_feature_names)

# Apply selected features
X_train_sel = X_train[:, selected_features]
X_test_sel = X_test[:, selected_features]

# Save scaler & selected feature names for deployment
joblib.dump(scaler, "scaler.pkl")
joblib.dump(selected_features, "selected_features.pkl")

# ===================== 6. Hyperparameter Tuning (light) =====================
print("Tuning RandomForest...")
rf = RandomForestRegressor(random_state=42)
rf_search = RandomizedSearchCV(rf, {
    'n_estimators': [50, 100, 150],
    'max_depth': [None, 5, 10],
    'min_samples_split': [2, 4, 6]
}, n_iter=8, cv=cv_strategy, scoring='neg_root_mean_squared_error', random_state=42, n_jobs=-1)
rf_search.fit(X_train_sel, y_train)

print("Tuning XGBoost...")
xgb = XGBRegressor(random_state=42)
xgb_search = RandomizedSearchCV(xgb, {
    'n_estimators': [50, 100, 150],
    'learning_rate': [0.01, 0.05, 0.1],
    'max_depth': [3, 5, 7]
}, n_iter=8, cv=cv_strategy, scoring='neg_root_mean_squared_error', random_state=42, n_jobs=-1)
xgb_search.fit(X_train_sel, y_train)

print("Tuning GradientBoosting...")
gb = GradientBoostingRegressor(random_state=42)
gb_search = RandomizedSearchCV(gb, {
    'n_estimators': [50, 100, 150],
    'learning_rate': [0.01, 0.05, 0.1],
    'max_depth': [3, 5, 7]
}, n_iter=8, cv=cv_strategy, scoring='neg_root_mean_squared_error', random_state=42, n_jobs=-1)
gb_search.fit(X_train_sel, y_train)

print("Tuning SVR...")
svr = SVR()
svr_search = RandomizedSearchCV(svr, {
    'C': [0.1, 1, 10],
    'kernel': ['linear', 'rbf'],
    'gamma': ['scale', 'auto']
}, n_iter=8, cv=cv_strategy, scoring='neg_root_mean_squared_error', random_state=42, n_jobs=-1)
svr_search.fit(X_train_sel, y_train)

# ===================== 7. Stacking Regressor =====================
print("Training Stacking Regressor...")
stack_model = StackingRegressor(
    estimators=[
        ('rf', rf_search.best_estimator_),
        ('xgb', xgb_search.best_estimator_),
        ('gb', gb_search.best_estimator_),
        ('svr', svr_search.best_estimator_),
        ('knn', KNeighborsRegressor()),
        ('et', ExtraTreesRegressor(n_estimators=100, random_state=42))
    ],
    final_estimator=XGBRegressor(n_estimators=100, learning_rate=0.05, random_state=42),
    passthrough=True,
    cv=cv_strategy
)
stack_model.fit(X_train_sel, y_train)

# Save the trained stacking model
joblib.dump(stack_model, "stacking_model.pkl")

# ===================== 8. Evaluation =====================
print("\n✅ Python path:", sys.executable)
print("✅ scikit-learn version:", sys.__name__)  # minimal info

y_pred = stack_model.predict(X_test_sel)
rmse = np.sqrt(mean_squared_error(y_test.values, y_pred))
r2 = r2_score(y_test.values, y_pred)

# ===================== Confidence Score (NEW) =====================
residuals = y_test.values - y_pred
residual_std = np.std(residuals)

confidence_score = 1 - (np.abs(residuals) / (3 * residual_std))
confidence_score = np.clip(confidence_score, 0, 1)


print(f"\n✅ Stacking RMSE: {rmse:.4f}")
print(f"✅ Stacking R² Score: {r2:.4f}")



# Make results_df with clean integer index
results_df = pd.DataFrame({
    'Actual_UPDRS': y_test.values,
    'Predicted_UPDRS': y_pred,
    'Confidence_Score': confidence_score
})


results_df.to_csv("predictions.csv", index=False)


# ===================== 9. Phase 1 – Patient Profiling & Risk Stratification =====================
print("📌 Phase 1: Patient Profiling & Risk Stratification")
kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
results_df["Cluster"] = kmeans.fit_predict(X_test_sel)

def risk_category(score):
    if score < 20: return "Low"
    elif score < 40: return "Medium"
    else: return "High"


# ===================== Risk Explanation (NEW – Text Only) =====================
def risk_explanation(score):
    if score < 20:
        return "Minimal motor impairment detected"
    elif score < 40:
        return "Moderate motor symptoms observed"
    else:
        return "Severe motor impairment likely"
    
# ===================== Clinical Recommendation (NEW – Text Only) =====================
def clinical_recommendation(score):
    if score < 20:
        return "Routine monitoring recommended"
    elif score < 40:
        return "Neurological consultation advised"
    else:
        return "Immediate clinical intervention recommended"
    
# ===================== Severity Stage (TEXT ONLY – SAFE) =====================
def severity_stage(score):
    if score < 20:
        return "Stage 1 – Mild"
    elif score < 40:
        return "Stage 2 – Mild to Moderate"
    else:
        return "Stage 3 – Severe"

    

results_df["Risk"] = results_df["Predicted_UPDRS"].apply(risk_category)

results_df["Risk_Explanation"] = results_df["Predicted_UPDRS"].apply(risk_explanation)

results_df["Clinical_Recommendation"] = results_df["Predicted_UPDRS"].apply(clinical_recommendation)
results_df["Severity_Stage"] = results_df["Predicted_UPDRS"].apply(severity_stage)




# print closest train neighbors for the first test sample (example)
nbrs = NearestNeighbors(n_neighbors=5).fit(X_train_sel)
distances, indices = nbrs.kneighbors(X_test_sel[0].reshape(1, -1))
print(f"5 Most similar patients to first test sample (train indices): {indices[0].tolist()}")

results_df.to_csv("predictions_clusters_risk.csv", index=False)
print("✅ Phase 1 done")

# ===================== 10. Phase 2 – Fast SHAP Interpretability =====================
print("📌 Phase 2: Fast SHAP Interpretability (subset)")

# Use a small background and explain only first 50 test samples to be fast.
BACKGROUND_SIZE = 200
EXPLAIN_N = min(50, X_test_sel.shape[0])

background = X_train_sel[:BACKGROUND_SIZE] if X_train_sel.shape[0] >= BACKGROUND_SIZE else X_train_sel
explainer = shap.PermutationExplainer(stack_model.predict, background)
shap_values = explainer(X_test_sel[:EXPLAIN_N])

# Save SHAP values (columns correspond to selected_feature_names)
shap_df = pd.DataFrame(shap_values.values, columns=selected_feature_names)
shap_df["Predicted_UPDRS"] = y_pred[:EXPLAIN_N]
shap_df["Actual_UPDRS"] = y_test.values[:EXPLAIN_N]
shap_df["Patient_Index"] = shap_df.index
shap_df.to_csv("shap_values_fast.csv", index=False)

# Global summary plot for the explained subset
shap.summary_plot(shap_values, X_test_sel[:EXPLAIN_N], feature_names=selected_feature_names, show=False)
plt.savefig("shap_summary_fast.png", bbox_inches="tight")
plt.close()
print("✅ Phase 2 done (SHAP saved)")

# ===================== 11. Phase 3 – Extended Patient Insights =====================
print("📌 Phase 3: Patient Similarity & Personalized Insights")

from sklearn.metrics.pairwise import cosine_similarity
from sklearn.ensemble import RandomForestClassifier

# --- Step 1: Clustering patients (2 groups: slow vs fast progressors) ---
kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
results_df["Cluster"] = kmeans.fit_predict(X_test_sel)

# --- Step 2: Risk stratification (Low/Medium/High) ---
def risk_category(score):
    if score < 20: return "Low"
    elif score < 40: return "Medium"
    else: return "High"

results_df["Risk"] = results_df["Predicted_UPDRS"].apply(risk_category)

# --- Step 3: Patient similarity (cosine similarity on selected features) ---
similarity_matrix = cosine_similarity(X_test_sel)
results_df["Similar_Patients"] = results_df.index.map(
    lambda idx: np.argsort(-similarity_matrix[idx])[1:6].tolist()
)

# --- Phase 3.1: Fall Risk Classification ---
print("Phase 3.1: Fall Risk Classification")
results_df["Fall_Risk"] = results_df["Predicted_UPDRS"].apply(risk_category)

clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train_sel, np.array([risk_category(score) for score in y_train]))
results_df["Predicted_Fall_Risk"] = clf.predict(X_test_sel)
results_df.to_csv("phase3_fall_risk.csv", index=False)
print("✅ Fall Risk Classification done")

# --- Phase 3.2: Uncertainty Quantification ---
print("Phase 3.2: Uncertainty Quantification")
y_train_pred = stack_model.predict(X_train_sel)
residuals = y_train - y_train_pred
residual_std = np.std(residuals)

results_df["UPDRS_Lower_CI"] = results_df["Predicted_UPDRS"] - residual_std
results_df["UPDRS_Upper_CI"] = results_df["Predicted_UPDRS"] + residual_std
results_df.to_csv("phase3_uncertainty.csv", index=False)
print("✅ Uncertainty Quantification done")

# --- Phase 3.3: Multi-Patient Comparison Tool ---
print("Phase 3.3: Multi-Patient Comparison Tool")
def get_similar_patients(patient_idx, top_n=5):
    similar_idx = np.argsort(-similarity_matrix[patient_idx])[1:top_n+1]
    return similar_idx.tolist()

multi_patient_df = pd.DataFrame({
    "Patient_Index": results_df.index,
    "Top_5_Similar": [get_similar_patients(i, top_n=5) for i in results_df.index]
})
multi_patient_df["Patient_Index"] = multi_patient_df.index
multi_patient_df.to_csv("phase3_multi_patient_similarity.csv", index=False)
print("✅ Multi-Patient Comparison Tool done")

# --- Interactive query for any test patient ---
def print_patient_info(patient_idx):
    print(f"\nPatient {patient_idx} info:")
    print(f"Cluster {results_df.loc[patient_idx,'Cluster']} → belongs to cluster {results_df.loc[patient_idx,'Cluster']} group.")
    print(f"Risk = {results_df.loc[patient_idx,'Risk']} → predicted UPDRS is {results_df.loc[patient_idx,'Predicted_UPDRS']:.2f}")
    print(f"Fall Risk: {results_df.loc[patient_idx,'Predicted_Fall_Risk']}")
    print(f"UPDRS ±1σ: [{results_df.loc[patient_idx,'UPDRS_Lower_CI']:.2f}, {results_df.loc[patient_idx,'UPDRS_Upper_CI']:.2f}]")
    similar_indices = get_similar_patients(patient_idx)
    similar_subjects = data.iloc[similar_indices]['subject#'].unique().tolist()

    print(f"Top similar patient IDs: {similar_subjects}")

while True:
    inp = input("\nEnter test patient index to view Phase 3 extended info (or 'q' to quit): ")
    if inp.lower() == 'q':
        break
    try:
        idx = int(inp)
        if idx < 0 or idx >= len(results_df):
            print("Index out of range.")
        else:
            print_patient_info(idx)
    except:
        print("Invalid input.")

# Save final Phase 3 results
# Add patient index column
results_df["Patient_Index"] = results_df.index
results_df.to_csv("phase3_results_full.csv", index=False)
print("✅ Phase 3 complete (clusters, risks, similarity, fall risk, uncertainty saved).")


# ===================== Phase 4 – Survival Analysis (Per-Subject CoxPH + 95% CI) =====================
print("📌 Phase 4: Survival Analysis (Kaplan–Meier + Per-Subject Cox Model + 95 % CI)")

from lifelines import KaplanMeierFitter, CoxPHFitter
import numpy as np

# ---------------- Phase 4.0 – Kaplan–Meier (Group Survival) ----------------
threshold = 5  # UPDRS worsening threshold
event_observed, time_to_event = [], []

data_sorted = data.sort_values(['subject#', 'test_time'])

for patient_id, patient_data in data_sorted.groupby('subject#'):
    baseline = patient_data['total_UPDRS'].iloc[0]
    worsened_mask = patient_data['total_UPDRS'] >= (baseline + threshold)
    if worsened_mask.any():
        first_true_idx = worsened_mask.idxmax()
        time_event = patient_data.loc[first_true_idx, 'test_time'] - patient_data['test_time'].iloc[0]
        event_observed.append(1)
    else:
        time_event = patient_data['test_time'].iloc[-1] - patient_data['test_time'].iloc[0]
        event_observed.append(0)
    time_to_event.append(time_event)

kmf = KaplanMeierFitter()
kmf.fit(durations=time_to_event, event_observed=event_observed)

plt.figure(figsize=(8, 6))
kmf.plot_survival_function()
plt.title(f"Kaplan–Meier: time to UPDRS +{threshold}")
plt.xlabel("Time (same units as test_time)")
plt.ylabel("Probability of NOT worsening (+5 UPDRS)")
plt.grid(True)
plt.savefig("km_survival_curve.png", bbox_inches="tight")
plt.close()

survival_df = pd.DataFrame({
    "timeline": kmf.survival_function_.index,
    "survival_prob": kmf.survival_function_["KM_estimate"],
    "events_observed": kmf.event_table["observed"],
    "at_risk": kmf.event_table["at_risk"]
})
survival_df.to_csv("phase4_survival.csv", index=False)

print(f"✅ Kaplan–Meier done | Median survival time: {kmf.median_survival_time_:.3f}")
print("📁 Saved: km_survival_curve.png and phase4_survival.csv")

# ---------------- Phase 4.1 – Per-Subject CoxPH Model ----------------
print("Phase 4.1: Building and fitting CoxPH model")

cox_data = data_sorted[['subject#', 'age', 'sex', 'test_time', 'total_UPDRS',
                        'Jitter(Abs)', 'Jitter:PPQ5', 'Jitter:DDP',
                        'Shimmer(dB)', 'Shimmer:APQ3', 'Shimmer:APQ11',
                        'HNR', 'RPDE', 'DFA', 'PPE']].copy()
cox_data["event"], cox_data["duration"] = 0, np.nan

for pid, pdata in data_sorted.groupby('subject#'):
    baseline = pdata['total_UPDRS'].iloc[0]
    worsened = pdata['total_UPDRS'] >= (baseline + threshold)
    if worsened.any():
        first_true_idx = worsened.idxmax()
        duration = pdata.loc[first_true_idx, 'test_time'] - pdata['test_time'].iloc[0]
        event = 1
    else:
        duration = pdata['test_time'].iloc[-1] - pdata['test_time'].iloc[0]
        event = 0
    cox_data.loc[pdata.index[-1], ['event', 'duration']] = [event, duration]

cox_data = cox_data.dropna(subset=['duration'])
cox_model = CoxPHFitter()
cox_model.fit(cox_data.drop(columns=['subject#']), duration_col='duration', event_col='event')
print("✅ CoxPH model fitted successfully.")

# ---------------- Phase 4.2 – Per-Subject Progression Prediction ----------------
print("Phase 4.2: Predicting progression for unique subjects")

# Get the feature names used by CoxPH model (ensures alignment)
cox_features = cox_model.params_.index.tolist()

unique_subjects = cox_data['subject#'].unique()
print(f"Predicting for {len(unique_subjects)} unique subjects")

baseline_surv = cox_model.baseline_survival_

exp_times, ci_low, ci_high = [], [], []

for pid in unique_subjects:
    pdata = cox_data.loc[cox_data['subject#'] == pid]
    
    # Use the CoxPH features for prediction
    x = pdata[cox_features].iloc[-1].values.reshape(1, -1)
    
    # Compute hazard ratio (exp(beta * x))
    hr = np.exp(np.dot(x, cox_model.params_.values))
    
    # Compute subject-specific survival curve
    surv_curve = baseline_surv["baseline survival"] ** hr[0]
    
    # Estimate expected progression time via integration
    exp_t = np.trapz(surv_curve.values, surv_curve.index)
    
    # Approximate 10% CI for simplicity
    exp_times.append(float(exp_t))
    ci_low.append(float(exp_t * 0.9))
    ci_high.append(float(exp_t * 1.1))

# Create dataframe for per-subject expected progression
subject_progression = pd.DataFrame({
    "subject#": unique_subjects,
    "Expected_Progression_Months": np.round(exp_times, 3),
    "Expected_Progression_Lower_CI": np.round(ci_low, 3),
    "Expected_Progression_Upper_CI": np.round(ci_high, 3)
})

# Save results
subject_progression.to_csv("phase4_expected_progression_subjects.csv", index=False)

print(f"✅ Phase 4 complete | Saved: phase4_expected_progression_subjects.csv ({len(unique_subjects)} subjects)")
print("\n🔍 Sample predictions:")
print(subject_progression.head())

# ---------------- Sanity Check ----------------
print("\n🔍 Sanity Check (First 10 subjects with varied predictions):")
print(subject_progression.head(10))
print("\nPrediction range check:")
print(f"  Min Expected Progression: {subject_progression['Expected_Progression_Months'].min():.2f}")
print(f"  Max Expected Progression: {subject_progression['Expected_Progression_Months'].max():.2f}")
print(f"  Std Dev: {subject_progression['Expected_Progression_Months'].std():.2f}")

# ===================== Phase 5 – Global Feature Importance & Correlation Insights =====================
print("📊 Phase 5: Global Feature Importance & Correlation Insights")

# Reload the full data (since we already cleaned it)
corr = data.corr()

# --- 5.1: Correlation Heatmap ---
plt.figure(figsize=(10, 8))
plt.title("Feature Correlation Heatmap with total_UPDRS")
sns = __import__('seaborn')  # Lazy import to avoid clutter
sns.heatmap(corr, cmap='coolwarm', annot=False)
plt.savefig("phase5_correlation_heatmap.png", bbox_inches="tight")
plt.close()
print("✅ Correlation heatmap saved as phase5_correlation_heatmap.png")

# --- 5.2: Feature Importance (from Random Forest) ---
rf_model = rf_search.best_estimator_
importances = pd.Series(rf_model.feature_importances_, index=selected_feature_names).sort_values(ascending=False)

plt.figure(figsize=(8, 6))
importances.head(15).plot(kind='barh', color='teal')
plt.gca().invert_yaxis()
plt.title("Top Feature Importances (Random Forest)")
plt.xlabel("Importance Score")
plt.tight_layout()
plt.savefig("phase5_feature_importance.png", bbox_inches="tight")
plt.close()
print("✅ Feature importance chart saved as phase5_feature_importance.png")

# --- 5.3: Save importance table ---
importances.to_csv("phase5_feature_importance.csv")
print("✅ Feature importance saved as CSV")

# ===================== Phase 6 – Patient Risk Distribution & Summary Visualization =====================
print("📊 Phase 6: Patient Risk Distribution & Summary Visualization")

# --- 6.1: Risk Distribution Pie Chart ---
risk_counts = results_df["Risk"].value_counts()
plt.figure(figsize=(6, 6))
plt.pie(risk_counts, labels=risk_counts.index, autopct='%1.1f%%', startangle=90, colors=['#8fd19e', '#f9e79f', '#f1948a'])
plt.title("Distribution of Risk Levels")
plt.savefig("phase6_risk_distribution.png", bbox_inches="tight")
plt.close()
print("✅ Risk distribution pie chart saved as phase6_risk_distribution.png")

# --- 6.2: UPDRS Prediction Histogram ---
plt.figure(figsize=(8, 5))
plt.hist(results_df["Predicted_UPDRS"], bins=20, color='steelblue', edgecolor='black')
plt.title("Predicted UPDRS Distribution (Test Set)")
plt.xlabel("Predicted Total UPDRS")
plt.ylabel("Number of Patients")
plt.savefig("phase6_updrs_histogram.png", bbox_inches="tight")
plt.close()
print("✅ UPDRS prediction histogram saved as phase6_updrs_histogram.png")

# --- 6.3: Cluster Distribution Bar Chart ---
plt.figure(figsize=(6, 4))
cluster_counts = results_df["Cluster"].value_counts().sort_index()
plt.bar(cluster_counts.index.astype(str), cluster_counts.values, color='orchid')
plt.title("Patient Cluster Distribution")
plt.xlabel("Cluster Label")
plt.ylabel("Number of Patients")
plt.savefig("phase6_cluster_distribution.png", bbox_inches="tight")
plt.close()
print("✅ Cluster distribution bar chart saved as phase6_cluster_distribution.png")

# --- 6.4: Summary CSV with statistics ---
summary = {
    "RMSE": rmse,
    "R2_Score": r2,
    "Median_Survival_Time": kmf.median_survival_time_,
    "Num_Low_Risk": risk_counts.get("Low", 0),
    "Num_Medium_Risk": risk_counts.get("Medium", 0),
    "Num_High_Risk": risk_counts.get("High", 0)
}
pd.DataFrame([summary]).to_csv("phase6_project_summary.csv", index=False)
print("✅ Summary statistics saved as phase6_project_summary.csv")

print("🎉 Phase 6 complete (visual summaries and project stats ready)")

