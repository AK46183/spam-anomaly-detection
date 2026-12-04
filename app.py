import re, joblib, nltk
import pandas as pd
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

st.set_page_config(page_title="Spam Anomaly Detection", page_icon="🍃", layout="wide")
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)

CSS = """
<style>
.block-container {padding-top: 1.5rem; max-width: 1200px;}
#MainMenu, footer, header {visibility: hidden;}
.hero {
  background: linear-gradient(120deg, #1F6B52 0%, #2F7D5F 55%, #7A4A35 100%);
  border-radius: 28px; padding: 48px 44px; margin-bottom: 26px;
  box-shadow: 0 10px 30px rgba(0,0,0,.35);
}
.hero h1 {color: #F3E9D8; font-size: 2.6rem; margin: 0 0 8px 0; font-weight: 800;}
.hero p {color: #E4D5BC; font-size: 1.05rem; margin: 0; max-width: 680px;}
.pill {display:inline-block; background:#E9C9A0; color:#4A2E20; padding:6px 16px;
  border-radius:999px; font-weight:600; font-size:.85rem; margin-top:18px; margin-right:8px;}
.kpi {border-radius: 22px; padding: 22px 24px; box-shadow: 0 8px 20px rgba(0,0,0,.3); height: 100%;}
.kpi .t {font-size:.85rem; letter-spacing:.5px; text-transform:uppercase; opacity:.85;}
.kpi .v {font-size:2.2rem; font-weight:800; margin:6px 0 2px 0;}
.kpi .s {font-size:.9rem; opacity:.85;}
.k-green {background:#6E9B6A; color:#10261D;}
.k-brown {background:#7A4A35; color:#F3E9D8;}
.k-tan   {background:#E4CBA8; color:#3F2A1E;}
.k-dark  {background:#0F2A22; color:#F3E9D8; border:1px solid #2F6B55;}
.result {border-radius: 22px; padding: 26px 28px; box-shadow: 0 8px 20px rgba(0,0,0,.3);}
.result .t {font-size:.85rem; text-transform:uppercase; letter-spacing:.5px; opacity:.85;}
.result .v {font-size:1.9rem; font-weight:800; margin-top:4px;}
.r-ham  {background:#6E9B6A; color:#10261D;}
.r-spam {background:#8A4F38; color:#F8EBD6;}
.section {color:#E9C9A0; font-size:1.3rem; font-weight:700; margin: 8px 0 12px 0;}
.stTabs [data-baseweb="tab-list"] {gap: 8px;}
.stTabs [data-baseweb="tab"] {background:#1F5443; border-radius:999px; padding:8px 22px; color:#F3E9D8;}
.stTabs [aria-selected="true"] {background:#E9C9A0 !important; color:#4A2E20 !important; font-weight:700;}
.stButton>button {background:#E9C9A0; color:#4A2E20; border:none; border-radius:999px;
  padding:10px 32px; font-weight:700;}
.stButton>button:hover {background:#F3DDBB; color:#4A2E20;}
textarea {border-radius: 16px !important;}
img {border-radius: 18px;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

stop = set(stopwords.words("english"))
lem = WordNetLemmatizer()


def clean(t):
    t = re.sub(r"^subject:", "", t.lower().strip())
    t = re.sub(r"[^a-z\s]", " ", t)
    return " ".join(lem.lemmatize(w) for w in t.split() if w not in stop and len(w) > 2)


@st.cache_resource
def load():
    return joblib.load("models/pipeline.joblib")


def kpi(cls, title, value, sub):
    return (f'<div class="kpi {cls}"><div class="t">{title}</div>'
            f'<div class="v">{value}</div><div class="s">{sub}</div></div>')


P = load()
res = pd.read_csv("outputs/results.csv")
anom = res[res.Type == "Anomaly"].sort_values("F1").iloc[-1]
sup = res[res.Type != "Anomaly"].sort_values("F1").iloc[-1]

st.markdown("""
<div class="hero">
  <h1>Spam / Ham Email Anomaly Detection</h1>
  <p>Machine learning system that learns what a normal email looks like and flags
  unusual messages, compared against supervised spam classifiers.</p>
  <span class="pill">Isolation Forest</span><span class="pill">One-Class SVM</span><span class="pill">TF-IDF + SVD</span>
</div>
""", unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)
c1.markdown(kpi("k-green", "Best anomaly model", anom.Model, "trained on ham only"),
            unsafe_allow_html=True)
c2.markdown(kpi("k-brown", "Anomaly F1", f"{anom.F1:.3f}",
                f"Precision {anom.Precision:.2f} · Recall {anom.Recall:.2f}"),
            unsafe_allow_html=True)
c3.markdown(kpi("k-tan", "Anomaly ROC-AUC", f"{anom.ROC_AUC:.3f}", f"PR-AUC {anom.PR_AUC:.3f}"),
            unsafe_allow_html=True)
c4.markdown(kpi("k-dark", "Best baseline", sup.Model, f"F1 {sup.F1:.3f}"),
            unsafe_allow_html=True)
st.write("")

tab1, tab2, tab3, tab4 = st.tabs(
    ["Live Checker", "Model Results", "Data Exploration", "Anomaly Examples"])

with tab1:
    st.markdown('<div class="section">Check an email</div>', unsafe_allow_html=True)
    txt = st.text_area("Paste email text", height=190, label_visibility="collapsed",
                       placeholder="Paste the full email text here...")
    if st.button("Analyze email") and txt.strip():
        cl = clean(txt)
        z = P["norm"].transform(P["svd"].transform(P["tfidf"].transform([cl])))
        score = -P["model"].decision_function(z)[0]
        is_anom = P["model"].predict(z)[0] == -1
        nb = P["nb"].predict(P["tfidf"].transform([cl]))[0]
        a, b = st.columns(2)
        a.markdown(
            f'<div class="result {"r-spam" if is_anom else "r-ham"}">'
            f'<div class="t">{P["best"]} (anomaly)</div>'
            f'<div class="v">{"Anomaly / Spam" if is_anom else "Normal / Ham"}</div>'
            f'<div class="t">Anomaly score: {score:.4f}</div></div>',
            unsafe_allow_html=True)
        b.markdown(
            f'<div class="result {"r-spam" if nb == 1 else "r-ham"}">'
            f'<div class="t">Naive Bayes (baseline)</div>'
            f'<div class="v">{"Spam" if nb == 1 else "Ham"}</div>'
            f'<div class="t">Supervised classifier</div></div>',
            unsafe_allow_html=True)

with tab2:
    st.markdown('<div class="section">All models compared</div>', unsafe_allow_html=True)
    st.dataframe(res, width="stretch", hide_index=True)
    a, b = st.columns(2)
    a.image("outputs/roc_curves.png", caption="ROC curves")
    b.image("outputs/confusion_matrix.png", caption="Confusion matrix (best anomaly model)")

with tab3:
    st.markdown('<div class="section">Dataset overview</div>', unsafe_allow_html=True)
    a, b = st.columns(2)
    a.image("outputs/class_distribution.png", caption="Class distribution")
    b.image("outputs/length_boxplot.png", caption="Email length by class")

with tab4:
    st.markdown('<div class="section">Unusual emails found</div>', unsafe_allow_html=True)
    st.dataframe(pd.read_csv("outputs/anomalies_examples.csv"),
                 width="stretch", hide_index=True)