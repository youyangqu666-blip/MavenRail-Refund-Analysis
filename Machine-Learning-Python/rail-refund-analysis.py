"""
MavenRail Data Analysis - Full Machine Learning Pipeline
Statistics and Machine Learning 1 Coursework

Author: Qu Youyang
Date: 2024-11-24
Description: This script contains the complete logic for modeling, 
comparing, and selecting logistic regression models (A, B, and C).
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.metrics import accuracy_score
import warnings

# --- Global Configurations ---
warnings.filterwarnings('ignore')
pd.set_option('display.max_columns', None)
pd.set_option('display.float_format', '{:.4f}'.format)
sns.set_style("whitegrid")

# --- Visualization Color Palettes ---
PRICE_PALETTE = ['#94A7B8', '#78A9C9', '#5486B2', '#406488', '#D62728'] 
STATUS_COLORS = ['#3CAE59', '#D62728', '#808080'] 
STATUS_ORDER = ['On Time', 'Delayed', 'Cancelled']
REASON_COLORS = ['#FFBB78', '#AEC7E8', '#FF9896', '#C5B4E3', '#FFFFB3', '#A2E8B1']
COEF_POSITIVE_COLOR = '#3CAE59'
COEF_NEGATIVE_COLOR = '#D62728' 

# ============================================================
# 1. DATA PREPARATION (Task 1-3)
# ============================================================
print("=" * 80)
print("PHASE 1: DATA PREPROCESSING")
print("=" * 80)

# Load training dataset
try:
    df = pd.read_csv('MavenRail_cleaned2.csv')
except FileNotFoundError:
    print("Error: MavenRail_cleaned2.csv not found. Please ensure the data file is in the root directory.")
    exit()

df['Refund_Flag'] = df['Refund.Request'].map({'Yes': 1, 'No': 0})

# Datetime conversion and delay calculation
df['Departure'] = pd.to_datetime(df['Departure'])
df['Scheduled.Arrival'] = pd.to_datetime(df['Scheduled.Arrival'])
df['Actual.Arrival'] = pd.to_datetime(df['Actual.Arrival'])

delay_minutes = (df['Actual.Arrival'] - df['Scheduled.Arrival']).dt.total_seconds() / 60
df['DelayInMinutes'] = np.where(df['Journey.Status'] != 'On Time', delay_minutes, 0)
df.loc[df['DelayInMinutes'] < 0, 'DelayInMinutes'] = 0
df['DelayInMinutes'] = df['DelayInMinutes'].fillna(0)

# ============================================================
# 2. MODEL SELECTION & COMPARISON (Task 5)
# ============================================================
print("\n" + "=" * 80)
print("PHASE 2: MODEL RUNNING & COMPARISON (Model A, B, C)")
print("=" * 80)

y = df['Refund_Flag']

# --- Model A: Journey Status Only ---
print("\n[Running Model A: Baseline...]")
X_a = sm.add_constant(pd.get_dummies(df[['Journey.Status']], drop_first=True, dtype=int))
model_a = sm.Logit(y, X_a).fit(disp=0, method='bfgs', maxiter=1000)

# --- Model B: Full Model (including Price, Ticket Class, etc.) ---
print("[Running Model B: Full Feature Set...]")
cats_b = ['Payment.Method', 'Railcard', 'Ticket.Class', 'Ticket.Type', 'Journey.Status']
df_b = pd.get_dummies(df[cats_b], drop_first=True, dtype=int)
df_b['Price'] = df['Price']
df_b['DelayInMinutes'] = df['DelayInMinutes']
X_b = sm.add_constant(df_b)
model_b = sm.Logit(y, X_b).fit(disp=0, method='bfgs', maxiter=1000)

# --- Model C: Optimized Reduced Model (Selected) ---
print("[Running Model C: Optimized Reduced Set...]")
cats_c = ['Payment.Method', 'Railcard', 'Ticket.Type', 'Journey.Status']
df_c = pd.get_dummies(df[cats_c], drop_first=True, dtype=int)
df_c['DelayInMinutes'] = df['DelayInMinutes']
X_c = sm.add_constant(df_c)
model_c = sm.Logit(y, X_c).fit(disp=0, method='bfgs', maxiter=1000)

# --- Performance Metric Comparison ---
print("\n" + "-"*80)
print("MODEL PERFORMANCE COMPARISON TABLE")
print("-" * 80)

def get_metrics(m, X):
    y_pred = (m.predict(X) > 0.5).astype(int)
    return [accuracy_score(y, y_pred), m.prsquared, m.aic, m.bic, m.llf]

results = {
    'Metric': ['Accuracy', 'Pseudo R2', 'AIC', 'BIC', 'Log-Likelihood'],
    'Model A': get_metrics(model_a, X_a),
    'Model B': get_metrics(model_b, X_b),
    'Model C': get_metrics(model_c, X_c)
}
print(pd.DataFrame(results).to_string(index=False))

# --- Likelihood Ratio Test (LRT) ---
lr_stat = -2 * (model_c.llf - model_b.llf)
df_diff = model_b.df_model - model_c.df_model
p_val = stats.chi2.sf(lr_stat, df_diff)
print(f"\nLIKELIHOOD RATIO TEST (LRT): Model B vs C")
print(f"Chi2 Stat: {lr_stat:.4f}, DF: {int(df_diff)}, P-value: {p_val:.4f}")
print("Note: If P > 0.05, Model C is preferred for its parsimony.")

# ============================================================
# 3. PREDICTION ANALYSIS (Task 6)
# ============================================================
print("\n" + "=" * 80)
print("PHASE 3: PREDICTION ON TEST DATA")
print("=" * 80)

try:
    df_pred = pd.read_csv('ToPredict_with_refund.csv')
    df_pred_encoded = pd.get_dummies(df_pred[cats_c], drop_first=True, dtype=int)
    X_predict = pd.DataFrame(0, index=np.arange(len(df_pred)), columns=X_c.columns)
    for col in X_c.columns:
        if col == 'const': 
            X_predict[col] = 1
        elif col in df_pred_encoded.columns: 
            X_predict[col] = df_pred_encoded[col]
    
    # Using Model C's optimized feature logic for new data
    X_predict['DelayInMinutes'] = 15 # Example delay for prediction scenario

    df_pred['Prob'] = model_c.predict(X_predict)
    df_pred['Predict'] = ['Yes' if p > 0.5 else 'No' for p in df_pred['Prob']]
    df_pred.to_csv('ToPredict_predictions_ModelC.csv', index=False)
    print("Predictions successfully saved to: ToPredict_predictions_ModelC.csv")
except Exception as e:
    print(f"Error during prediction pipeline: {e}")

# ============================================================
# 4. VISUALIZATION APPENDIX (Figures 1-6)
# ============================================================
print("\n[Generating Model C Coefficient Plot...]")
coefs = model_c.params.drop('const').sort_values()
plt.figure(figsize=(10, 7))
coefs.plot(kind='barh', color=[COEF_POSITIVE_COLOR if x > 0 else COEF_NEGATIVE_COLOR for x in coefs])
plt.title('Feature Impact (Model C Coefficients)')
plt.xlabel('Log-Odds Coefficient')
plt.tight_layout()
plt.show()
