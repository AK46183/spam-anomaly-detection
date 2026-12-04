import glob, re, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib, nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import Normalizer
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.svm import OneClassSVM, LinearSVC
from sklearn.neighbors import LocalOutlierFactor
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score,
                             confusion_matrix, roc_curve)

os.makedirs("outputs", exist_ok=True)
os.makedirs("models", exist_ok=True)
for p in ["stopwords", "wordnet"]:
    nltk.download(p, quiet=True)

# ---------- 1. LOAD ----------
path = glob.glob("data/*.csv")[0]
df = pd.read_csv(path)
print("File:", path, "| Columns:", list(df.columns))
if "label_num" not in df.columns:
    df["label_num"] = (df["label"].str.lower() == "spam").astype(int)

# ---------- 2. EDA ----------
print("\nShape:", df.shape)
print("Missing:\n", df[["text", "label_num"]].isna().sum())
print("Duplicates:", df.duplicated(subset="text").sum())
print("Class distribution:\n", df["label_num"].value_counts())
df = df.dropna(subset=["text"]).drop_duplicates(subset="text").reset_index(drop=True)
df["length"] = df["text"].str.len()
print("Length stats:\n", df.groupby("label_num")["length"].describe())

sns.countplot(x="label_num", data=df); plt.title("Class distribution (0=ham, 1=spam)")
plt.savefig("outputs/class_distribution.png"); plt.clf()
sns.boxplot(x="label_num", y="length", data=df, showfliers=False)
plt.title("Email length by class"); plt.savefig("outputs/length_boxplot.png"); plt.clf()

# ---------- 3. PREPROCESSING ----------
stop = set(stopwords.words("english"))
lem = WordNetLemmatizer()
def clean(t):
    t = re.sub(r"^subject:", "", t.lower().strip())
    t = re.sub(r"[^a-z\s]", " ", t)
    return " ".join(lem.lemmatize(w) for w in t.split() if w not in stop and len(w) > 2)
df["clean"] = df["text"].apply(clean)

# ---------- 4. SPLIT + FEATURES ----------
X_tr_t, X_te_t, y_tr, y_te = train_test_split(
    df["clean"], df["label_num"], test_size=0.2, stratify=df["label_num"], random_state=42)
tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2)
Xtr = tfidf.fit_transform(X_tr_t); Xte = tfidf.transform(X_te_t)
svd = TruncatedSVD(100, random_state=42); norm = Normalizer()
Ztr = norm.fit_transform(svd.fit_transform(Xtr)); Zte = norm.transform(svd.transform(Xte))

# ---------- 5. ANOMALY DETECTION (train on HAM only, spam = anomaly) ----------
Zham = Ztr[(y_tr == 0).values]
anom = {
    "Isolation Forest": IsolationForest(n_estimators=300, contamination=0.1, random_state=42),
    "One-Class SVM": OneClassSVM(nu=0.1, kernel="rbf", gamma="scale"),
    "LOF": LocalOutlierFactor(n_neighbors=30, novelty=True, contamination=0.1),
}
rows, scores_store = [], {}
def metrics(name, kind, y, pred, score):
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    rows.append(dict(Model=name, Type=kind,
        Precision=precision_score(y, pred), Recall=recall_score(y, pred),
        F1=f1_score(y, pred), ROC_AUC=roc_auc_score(y, score),
        PR_AUC=average_precision_score(y, score), TP=tp, FP=fp, FN=fn, TN=tn))
    scores_store[name] = (pred, score)

for name, m in anom.items():
    m.fit(Zham)
    pred = (m.predict(Zte) == -1).astype(int)
    score = -m.decision_function(Zte)
    metrics(name, "Anomaly", y_te.values, pred, score)

# ---------- 6. BASELINE CLASSIFIERS ----------
base = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Linear SVM": LinearSVC(),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
}
for name, m in base.items():
    m.fit(Xtr, y_tr)
    pred = m.predict(Xte)
    score = m.decision_function(Xte) if hasattr(m, "decision_function") else m.predict_proba(Xte)[:, 1]
    metrics(name, "Supervised baseline", y_te.values, pred, score)

res = pd.DataFrame(rows).round(4)
res.to_csv("outputs/results.csv", index=False)
print("\n", res.to_string(index=False))

# ---------- 7. PLOTS ----------
plt.figure(figsize=(7, 5))
for n, (_, s) in scores_store.items():
    fpr, tpr, _ = roc_curve(y_te, s); plt.plot(fpr, tpr, label=n)
plt.plot([0, 1], [0, 1], "k--"); plt.legend(); plt.xlabel("FPR"); plt.ylabel("TPR")
plt.title("ROC curves"); plt.savefig("outputs/roc_curves.png"); plt.clf()

best = res[res.Type == "Anomaly"].sort_values("F1", ascending=False).iloc[0]["Model"]
sns.heatmap(confusion_matrix(y_te, scores_store[best][0]), annot=True, fmt="d", cmap="Blues",
            xticklabels=["Ham", "Spam"], yticklabels=["Ham", "Spam"])
plt.title(f"Confusion matrix - {best}"); plt.savefig("outputs/confusion_matrix.png"); plt.clf()

# ---------- 8. INTERPRET ANOMALIES ----------
orig = df.loc[y_te.index, "text"].values
sc = scores_store[best][1]
out = pd.DataFrame({"text": [t[:300] for t in orig], "true": y_te.values, "score": sc})
pd.concat([out[out.true == 0].nlargest(10, "score").assign(note="Unusual HAM (flagged)"),
           out[out.true == 1].nsmallest(10, "score").assign(note="Spam that looks normal (missed)")]
         ).to_csv("outputs/anomalies_examples.csv", index=False)

# ---------- 9. SAVE FOR DASHBOARD ----------
joblib.dump(dict(tfidf=tfidf, svd=svd, norm=norm,
                 model=anom[best] if best in anom else anom["Isolation Forest"],
                 best=best, nb=base["Naive Bayes"]), "models/pipeline.joblib")
df.to_csv("outputs/cleaned_dataset.csv", index=False)
print("\nBest anomaly model:", best, "| Done. Check the outputs/ folder.")