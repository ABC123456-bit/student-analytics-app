# app.py
"""
Student Analytics Dashboard
Single-file Streamlit app: upload CSV -> regression, classification, sentiment, dept analysis
Features:
 - auto-detect final grade (G3/Total/etc.)
 - fallbacks for missing columns
 - regression (predict final), classification (at-risk)
 - safe predict with ColumnTransformer (adds missing cols as NaN)
 - confusion matrix, classification report, regression metrics
 - department-wise analysis
 - sentiment analysis (auto-detect feedback column names)
 - download results CSVs
"""
import streamlit as st
import pandas as pd
import numpy as np
import io
import math
import joblib
import matplotlib.pyplot as plt
from pathlib import Path
from textwrap import shorten
import warnings
warnings.filterwarnings("ignore")

# sklearn
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline, Pipeline
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, classification_report, confusion_matrix, accuracy_score

# optional libs
try:
    import plotly.express as px
    import plotly.graph_objects as go
    PLOTLY_OK = True
except Exception:
    PLOTLY_OK = False

try:
    from textblob import TextBlob
    TEXTBLOB_OK = True
except Exception:
    TEXTBLOB_OK = False

try:
    from xgboost import XGBClassifier, XGBRegressor
    XGB_OK = True
except Exception:
    XGB_OK = False

st.set_page_config(page_title="Student Analytics Dashboard", layout="wide")
st.markdown(
    """
    <style>
      .header-gradient {
        background: linear-gradient(90deg, #06b6d4, #3b82f6);
        color: white;
        padding: 18px;
        border-radius: 10px;
        margin-bottom: 12px;
      }
      .card {
        border-radius: 8px;
        box-shadow: 0 6px 22px rgba(0,0,0,0.06);
        padding: 12px;
        background: white;
      }
    </style>
    """, unsafe_allow_html=True)
st.markdown("<div class='header-gradient'><h1>📚 Student Analytics — Prediction · Sentiment · Department</h1></div>", unsafe_allow_html=True)
st.write("Upload a CSV (columns like school,sex,age,G1,G2,G3,Department,Feedback,Attendance,Total help). Missing columns handled best-effort.")

# ---------- Utilities ----------
MODEL_PATH = Path("student_atrisk_pipeline.pkl")

POSSIBLE_FEEDBACK_COLS = [
    "Feedback","feedback","Comments","comments","Review","review","Remarks","remarks",
    "Student_Feedback","student_feedback","Notes","notes","Comment","comment","msg","Message","message","feedback_text"
]

def safe_onehot_kwargs():
    # sklearn versions differ
    try:
        return {"handle_unknown":"ignore", "sparse_output":False}
    except Exception:
        return {"handle_unknown":"ignore", "sparse":False}

def find_feedback_column(df):
    for c in POSSIBLE_FEEDBACK_COLS:
        if c in df.columns:
            return c
    # heuristic: object columns with average length > 20
    for c in df.columns:
        if df[c].dtype == object:
            vals = df[c].dropna().astype(str)
            if len(vals)>0:
                sample = vals.sample(min(20, len(vals)), random_state=1)
                if np.mean([len(s) for s in sample]) > 20:
                    return c
    return None

def detect_final_grade_column(df):
    # priority list
    for c in ["G3","final_grade","Final","Total","total","score","Score","final"]:
        if c in df.columns:
            return c
    # if math/reading/writing exist
    if all(x in df.columns for x in ['math score','reading score','writing score']):
        return None  # treat special-case externally
    return None

def build_preprocessor(df_sample):
    num_cols = df_sample.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df_sample.select_dtypes(include=['object','category']).columns.tolist()
    # remove target-like columns
    for t in ['G1','G2','G3','final_grade','at_risk_actual','at_risk','Total','total']:
        if t in num_cols:
            num_cols.remove(t)
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    ohe_kwargs = safe_onehot_kwargs()
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(**ohe_kwargs))
    ])
    preproc = ColumnTransformer(transformers=[
        ('num', numeric_transformer, num_cols),
        ('cat', categorical_transformer, cat_cols)
    ], remainder='drop')
    return preproc, num_cols, cat_cols

def safe_predict_with_preprocessor(pipeline, df):
    """
    Adds expected columns as NaN if missing, reindex and predict.
    Returns preds, proba(if any), debug dict.
    """
    debug = {}
    df2 = df.copy()
    expected_cols = None
    try:
        # assume first step is preprocessor
        names = list(pipeline.named_steps.keys())
        pre = pipeline.named_steps[names[0]]
        expected = []
        for nm, trans, cols in pre.transformers_:
            if isinstance(cols, (list, tuple, np.ndarray)):
                expected.extend(list(cols))
        seen = set()
        expected_cols = [c for c in expected if not (c in seen or seen.add(c))]
        if len(expected_cols)==0:
            expected_cols = None
        debug['expected_sample'] = expected_cols[:50] if expected_cols else None
    except Exception as e:
        debug['extract_error'] = str(e)
        expected_cols = None

    if expected_cols:
        missing = [c for c in expected_cols if c not in df2.columns]
        for m in missing:
            df2[m] = np.nan
        try:
            df2 = df2.reindex(columns=expected_cols)
            debug['reindex_ok'] = True
        except Exception as e:
            debug['reindex_ok'] = False
            debug['reindex_error'] = str(e)
    # predict
    try:
        preds = pipeline.predict(df2)
        probs = None
        # pipeline may not have predict_proba at top-level, try accessing final estimator
        try:
            if hasattr(pipeline, "predict_proba"):
                probs = pipeline.predict_proba(df2)[:,1]
        except Exception:
            probs = None
        debug['predict_ok'] = True
        return preds, probs, debug
    except Exception as e:
        debug['predict_ok'] = False
        debug['predict_error'] = str(e)
        raise RuntimeError(debug)

def compute_sentiment_label(text):
    if pd.isna(text) or str(text).strip()=="":
        return "neutral"
    if not TEXTBLOB_OK:
        return "neutral"
    try:
        pol = TextBlob(str(text)).sentiment.polarity
    except Exception:
        return "neutral"
    if pol > 0.1:
        return "positive"
    elif pol < -0.1:
        return "negative"
    else:
        return "neutral"

# ---------- UI: upload ----------
uploaded = st.file_uploader("Upload CSV file (student data)", type=['csv'])
use_sample = st.button("Use small demo CSV")

if uploaded is None and not use_sample:
    st.info("Upload a CSV to start, or click demo button for a small sample.")
    st.stop()

if use_sample and uploaded is None:
    sample_csv = """Student_Name,Department,Attendance,G1,G2,G3,Total,Feedback,school,sex,age
Aditi,CSE,88,12,14,15,78,Great course GP,F,18
Rohan,Pharmacy,73,10,9,8,52,Needs practice GP,M,17
Nisha,CSE,60,7,8,6,34,Not satisfied MS,F,16
Maya,CSE,95,15,16,17,90,Excellent GP,F,15
Karan,Pharmacy,50,8,7,6,38,Facilities need improvement GP,M,17
Priya,EE,85,13,14,13,80,Happy with guidance MS,F,16
"""
    uploaded = io.BytesIO(sample_csv.encode('utf-8'))

try:
    df_input = pd.read_csv(uploaded)
except Exception as e:
    st.error(f"Failed reading CSV: {e}")
    st.stop()

st.success(f"Loaded CSV — rows: {df_input.shape[0]}, columns: {df_input.shape[1]}")
st.dataframe(df_input.head(6))

# ---------- Preprocess & detect targets ----------
df = df_input.copy()

# detect final grade
final_col = detect_final_grade_column(df)
if final_col and final_col in df.columns:
    df['final_grade'] = pd.to_numeric(df[final_col], errors='coerce')
elif all(c in df.columns for c in ['math score','reading score','writing score']):
    df['final_grade'] = df[['math score','reading score','writing score']].mean(axis=1)
elif all(c in df.columns for c in ['G1','G2','G3']):
    # If G3 exists this would've been caught, but if only G1/G2/G3 present still compute mean
    df['final_grade'] = df[['G1','G2','G3']].mean(axis=1)
elif all(c in df.columns for c in ['G1','G2']) and 'G3' not in df.columns:
    df['final_grade'] = df[['G1','G2']].mean(axis=1)

if 'final_grade' in df.columns:
    try:
        thr = df['final_grade'].quantile(0.25)
        df['at_risk_actual'] = (pd.to_numeric(df['final_grade'], errors='coerce') < thr).astype(int)
        st.info(f"Actual at-risk created using 25% quantile threshold = {round(float(thr),3)}")
    except Exception:
        df['at_risk_actual'] = np.nan
else:
    df['at_risk_actual'] = np.nan

# ---------- Build preprocessor ----------
st.markdown("### Preparing preprocessor & quick models")
try:
    preproc, num_cols, cat_cols = build_preprocessor(df)
    st.write("Detected numeric:", num_cols)
    st.write("Detected categorical:", cat_cols)
except Exception as e:
    st.error("Preprocessor build failed: " + str(e))
    st.stop()

# choose estimators
reg_est = RandomForestRegressor(n_estimators=80, random_state=42)
clf_est = RandomForestClassifier(n_estimators=80, random_state=42)
if XGB_OK:
    try:
        reg_est = XGBRegressor(n_estimators=80, random_state=42, verbosity=0)
        clf_est = XGBClassifier(use_label_encoder=False, eval_metric='logloss', n_estimators=80, random_state=42)
    except Exception:
        pass

reg_pipe = make_pipeline(preproc, reg_est)
clf_pipe = make_pipeline(preproc, clf_est)

# ---------- Train fallback models if possible ----------
trained = {"reg":False, "clf":False}
# Regression training (final_grade)
if 'final_grade' in df.columns:
    y_reg = pd.to_numeric(df['final_grade'], errors='coerce')
    X_all = df[num_cols + cat_cols]
    mask_reg = y_reg.notna()
    if mask_reg.sum() >= 3:
        try:
            Xtr, Xte, ytr, yte = train_test_split(X_all[mask_reg], y_reg[mask_reg], test_size=0.2, random_state=42)
            reg_pipe.fit(Xtr, ytr)
            yte_pred = reg_pipe.predict(Xte)
            trained['reg'] = True
            st.success("Regression fallback trained.")
        except Exception as e:
            st.warning("Regression training failed: " + str(e))
    else:
        st.info("Not enough rows to train regression (need >=3).")
else:
    st.info("No final_grade found — skipping regression training.")

# Classification training (at_risk_actual)
if 'at_risk_actual' in df.columns and df['at_risk_actual'].notna().sum() > 1:
    y_clf = df['at_risk_actual'].astype(int)
    mask_clf = y_clf.notna()
    if mask_clf.sum() >= 5 and y_clf.nunique() > 1:
        try:
            Xc = df[num_cols + cat_cols]
            Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(Xc[mask_clf], y_clf[mask_clf], test_size=0.2, stratify=y_clf[mask_clf], random_state=42)
            clf_pipe.fit(Xc_tr, yc_tr)
            yclf_pred = clf_pipe.predict(Xc_te)
            try:
                yclf_proba = clf_pipe.predict_proba(Xc_te)[:,1]
            except Exception:
                yclf_proba = None
            trained['clf'] = True
            st.success("Classification fallback trained.")
        except Exception as e:
            st.warning("Classification training failed: " + str(e))
    else:
        st.info("Not enough rows or single-class for classification training.")
else:
    st.info("No at-risk actual labels available for classification training (needs final_grade or explicit at_risk).")

# ---------- Make predictions for all uploaded rows (safe) ----------
st.markdown("## Predictions")
pred_df = df.copy()
pred_df['pred_final'] = np.nan
pred_df['pred_at_risk'] = np.nan
pred_df['pred_prob'] = np.nan

if trained['reg']:
    try:
        preds_reg, _, dbg = safe_predict_with_preprocessor(reg_pipe, df)
        pred_df['pred_final'] = preds_reg
    except Exception as e:
        st.warning(f"Predict final failed: {e}")

if trained['clf']:
    try:
        preds_clf, proba_clf, dbg2 = safe_predict_with_preprocessor(clf_pipe, df)
        pred_df['pred_at_risk'] = preds_clf
        if proba_clf is not None:
            pred_df['pred_prob'] = proba_clf
    except Exception as e:
        st.warning(f"Predict at-risk failed: {e}")

st.subheader("Predictions sample")
cols_show = [c for c in ['Student_Name','Department','final_grade','pred_final','at_risk_actual','pred_at_risk','pred_prob'] if c in pred_df.columns]
st.dataframe(pred_df[cols_show].head(10))

st.download_button("Download predictions CSV", pred_df.to_csv(index=False).encode('utf-8'), "predictions.csv", "text/csv")

# ---------- Regression metrics ----------
st.markdown("## Regression metrics")
if trained['reg']:
    # try to compute on held-out test if exists, else on rows with both actual and predicted
    try:
        if 'yte' in locals() and 'yte_pred' in locals():
            y_true = np.asarray(yte, dtype=float)
            y_pred = np.asarray(yte_pred, dtype=float)
        else:
            mask = pred_df['final_grade'].notna() & pred_df['pred_final'].notna()
            y_true = pred_df.loc[mask, 'final_grade'].astype(float).to_numpy()
            y_pred = pred_df.loc[mask, 'pred_final'].astype(float).to_numpy()
        if y_true.size == 0:
            st.info("No pairs of actual & predicted final grade to compute regression metrics.")
        else:
            mse = mean_squared_error(y_true, y_pred)
            rmse = math.sqrt(mse)
            mae = mean_absolute_error(y_true, y_pred)
            r2 = r2_score(y_true, y_pred)
            st.write(f"RMSE: **{rmse:.3f}**  MAE: **{mae:.3f}**  R²: **{r2:.3f}**")
            # scatter
            fig, ax = plt.subplots(figsize=(5,4))
            ax.scatter(y_true, y_pred, alpha=0.6)
            mn = min(y_true.min(), y_pred.min())
            mx = max(y_true.max(), y_pred.max())
            ax.plot([mn,mx],[mn,mx], '--', color='gray')
            ax.set_xlabel("Actual final")
            ax.set_ylabel("Predicted final")
            st.pyplot(fig)
    except Exception as e:
        st.error("Regression metrics error:"); st.exception(e)
else:
    st.info("Regression model not trained.")

# ---------- Classification metrics ----------
st.markdown("## Classification metrics & Confusion Matrix")
if trained['clf']:
    try:
        # prefer held-out test, else align on pred_df
        if 'yc_te' in locals() and 'yclf_pred' in locals():
            y_true = np.asarray(yc_te, dtype=int)
            y_pred = np.asarray(yclf_pred, dtype=int)
            proba = yclf_proba if 'yclf_proba' in locals() else None
        else:
            mask = pred_df['at_risk_actual'].notna() & pred_df['pred_at_risk'].notna()
            y_true = pred_df.loc[mask, 'at_risk_actual'].astype(int).to_numpy()
            y_pred = pred_df.loc[mask, 'pred_at_risk'].astype(int).to_numpy()
            proba = pred_df.loc[mask, 'pred_prob'].to_numpy() if 'pred_prob' in pred_df.columns else None

        if y_true.size == 0:
            st.info("No actual at-risk labels available to compute classification metrics.")
        else:
            try:
                report = classification_report(y_true, y_pred, digits=4, output_dict=True)
                st.json(report)
            except Exception:
                st.write("Classification report could not be produced.")

            labels = np.unique(np.concatenate([y_true, y_pred])).tolist()
            cm = confusion_matrix(y_true, y_pred, labels=labels)
            cm_df = pd.DataFrame(cm, index=[f"actual_{l}" for l in labels], columns=[f"pred_{l}" for l in labels])
            st.write("Confusion matrix:")
            st.table(cm_df)
            try:
                acc = accuracy_score(y_true, y_pred)
                st.write(f"Accuracy: **{acc:.3f}**")
            except Exception:
                pass
            # ROC AUC if probs and binary
            if proba is not None and len(labels)==2:
                try:
                    from sklearn.metrics import roc_auc_score
                    auc = roc_auc_score(y_true, proba)
                    st.write(f"ROC AUC: **{auc:.3f}**")
                except Exception:
                    pass
    except Exception as e:
        st.error("Classification metrics error:"); st.exception(e)
else:
    st.info("Classification model not trained.")

# ---------- Department-wise analysis ----------
st.markdown("## Department-wise analysis")
if 'Department' in df.columns:
    try:
        dept = df.groupby('Department').agg(
            avg_final = pd.NamedAgg(column='final_grade', aggfunc=lambda s: round(pd.to_numeric(s, errors='coerce').mean(),2) if s.notna().sum()>0 else np.nan),
            count = pd.NamedAgg(column='final_grade', aggfunc='count')
        ).reset_index()
        st.table(dept)
        # bar
        if PLOTLY_OK:
            fig = px.bar(dept, x='Department', y='avg_final', title='Department average final grade')
            st.plotly_chart(fig, use_container_width=True)
        else:
            fig, ax = plt.subplots(figsize=(6,3))
            ax.bar(dept['Department'].astype(str), dept['avg_final'].fillna(0))
            ax.set_ylabel("avg_final")
            st.pyplot(fig)
    except Exception as e:
        st.error("Department analysis error: " + str(e))
else:
    st.info("No 'Department' column found.")

# ---------- Sentiment analysis (fancy) ----------
st.markdown("## Sentiment analysis (Feedback column auto-detect)")
fb_col = find_feedback_column(df)
if fb_col is None:
    st.info("No feedback column detected automatically. Add textual column named 'Feedback' or similar.")
else:
    st.success(f"Feedback column detected: `{fb_col}`")
    if not TEXTBLOB_OK:
        st.warning("TextBlob not installed. Install it to enable sentiment: `pip install textblob` + `python -m textblob.download_corpora`")
    else:
        try:
            fb_series = df[fb_col].astype(str).fillna("").replace("nan","")
            labels = [compute_sentiment_label(x) for x in fb_series]
            df['Sentiment'] = labels
            counts = pd.Series(labels).value_counts().reindex(['positive','neutral','negative']).fillna(0).astype(int)
            # cards
            c1,c2,c3,c4 = st.columns([1,1,1,2])
            c1.metric("Positive", int(counts.get('positive',0)))
            c2.metric("Neutral", int(counts.get('neutral',0)))
            c3.metric("Negative", int(counts.get('negative',0)))
            c4.write(f"Total feedback rows: {len(fb_series)}")

            # pie
            st.markdown("### Sentiment distribution")
            if counts.sum() == 0:
                st.info("No feedback text to analyze.")
            else:
                if PLOTLY_OK:
                    fig = px.pie(names=counts.index, values=counts.values,
                                 color=counts.index,
                                 color_discrete_map={"positive":"#16a34a","neutral":"#f59e0b","negative":"#ef4444"},
                                 hole=0.35)
                    fig.update_traces(textinfo='percent+label', textposition='inside')
                    fig.update_layout(height=350, margin=dict(l=0,r=0,t=0,b=0), showlegend=False)
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    fig, ax = plt.subplots(figsize=(4,4))
                    colors = ["#16a34a","#f59e0b","#ef4444"]
                    ax.pie(counts.values, labels=counts.index, autopct='%1.1f%%', colors=colors)
                    ax.axis('equal')
                    st.pyplot(fig)

            # department-wise sentiment if department present
            st.markdown("### Department-wise sentiment")
            if 'Department' in df.columns:
                dept_sent = df.groupby('Department')['Sentiment'].value_counts().unstack(fill_value=0)
                st.dataframe(dept_sent)
                try:
                    if PLOTLY_OK:
                        traces = []
                        for s in ['positive','neutral','negative']:
                            if s in dept_sent.columns:
                                traces.append(go.Bar(name=s, x=dept_sent.index, y=dept_sent[s]))
                        fig = go.Figure(data=traces)
                        fig.update_layout(barmode='stack', height=350)
                        st.plotly_chart(fig, use_container_width=True)
                    else:
                        st.bar_chart(dept_sent)
                except Exception:
                    st.write("Could not render department-wise chart, showing table above.")
            else:
                st.info("No Department column for department-wise sentiment.")

            # sample labelled feedback
            st.markdown("#### Sample labelled feedback")
            st.dataframe(df[[fb_col,'Sentiment']].head(10).reset_index(drop=True))
            st.download_button("Download labelled feedback CSV", df[[fb_col,'Sentiment']].to_csv(index=False).encode('utf-8'), "feedback_labelled.csv","text/csv")
        except Exception as e:
            st.error("Sentiment analysis error:"); st.exception(e)

st.markdown("---")
st.info("Notes: This demo trains small fallback models on your uploaded data when enough rows exist. For production, pre-train & save pipeline as joblib `student_atrisk_pipeline.pkl` and modify to load it.")
