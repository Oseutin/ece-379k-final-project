import re
import random
import os
import sys
import csv
from typing import List, Tuple, Dict

import numpy as np
import pandas as pd
from scipy import sparse as sp

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
    confusion_matrix,
    classification_report,
)
import matplotlib.pyplot as plt


DATASET_FILES = [
    "Assassin.csv",
    "CEAS-08.csv",
    "Enron.csv",
    "Ling.csv",
    "TREC-05.csv",
    "TREC-06.csv",
    "TREC-07.csv",
]


def approximate_subject_body(text: str, max_subject_chars: int = 80) -> Tuple[str, str]:
    if pd.isna(text):
        return "", ""
    s = str(text).strip()
    if not s:
        return "", ""
    if "\n" in s:
        first, rest = s.split("\n", 1)
        return first.strip(), rest.strip()
    subject = s[:max_subject_chars].strip()
    body = s
    return subject, body


def load_figshare_seven_email_sets(data_dir: str, max_per_dataset: int = None, dedup: bool = True, random_state: int = 42) -> pd.DataFrame:
    csv.field_size_limit(sys.maxsize)
    dfs = []

    for fname in DATASET_FILES:
        path = os.path.join(data_dir, fname)
        print(f"[load] {path}")
        if not os.path.exists(path):
            print(f"  WARNING: {fname} not found in {data_dir}, skipping.")
            continue

        engine = "python" if fname.startswith("TREC-0") else "c"

        df = pd.read_csv(path, engine=engine)

        if not {"subject", "body", "label"}.issubset(df.columns):
            raise ValueError(
                f"Unexpected columns in {fname}: {df.columns}. "
                "Expected at least ['subject', 'body', 'label']."
            )

        sub = df[["subject", "body", "label"]].copy()
        sub["dataset"] = os.path.splitext(fname)[0]

        if max_per_dataset is not None and len(sub) > max_per_dataset:
            sub = sub.sample(n=max_per_dataset, random_state=random_state).copy()

        before = len(sub)
        sub = sub.dropna(subset=["label"])
        dropped = before - len(sub)
        if dropped:
            print(f"  Dropped {dropped} rows with NaN label in {fname}")

        sub["label"] = sub["label"].astype(float).round().astype(int)
        dfs.append(sub)

    if not dfs:
        raise RuntimeError("No datasets loaded – check data_dir and filenames.")

    full = pd.concat(dfs, ignore_index=True)

    full = full.dropna(subset=["body", "label"])
    full["subject"] = full["subject"].fillna("")

    if dedup:
        key = (full["subject"].astype(str) + "\n" + full["body"].astype(str)).apply(lambda x: hash(x))
        before = len(full)
        full = full.loc[~key.duplicated()].copy()
        after = len(full)
        if after != before:
            print(f"[load] dropped {before-after} exact duplicate emails")
    print("[load] merged shape:", full.shape)
    print(full["label"].value_counts())
    return full


def split_train_val_test(
    df: pd.DataFrame,
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_val_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df["label"],
        random_state=random_state,
    )
    val_rel = val_size / (1.0 - test_size)
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=val_rel,
        stratify=train_val_df["label"],
        random_state=random_state,
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


URL_REGEX = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
IP_URL_REGEX = re.compile(r"https?://\d{1,3}(?:\.\d{1,3}){3}", re.IGNORECASE)
TRIGGER_WORDS = [
    "verify",
    "account",
    "update",
    "urgent",
    "password",
    "login",
    "bank",
    "gift card",
    "secure message",
]


def build_text_vectorizers(
    train_subjects: List[str],
    train_bodies: List[str],
    max_features_subject: int = 2000,
    max_features_body: int = 10000,
) -> Tuple[TfidfVectorizer, TfidfVectorizer, sp.csr_matrix, sp.csr_matrix]:
    subject_vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=max_features_subject,
        lowercase=True,
        strip_accents="unicode",
    )
    body_vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=max_features_body,
        lowercase=True,
        strip_accents="unicode",
    )
    X_subj_train = subject_vectorizer.fit_transform(train_subjects)
    X_body_train = body_vectorizer.fit_transform(train_bodies)
    return subject_vectorizer, body_vectorizer, X_subj_train, X_body_train


def transform_text(
    subject_vectorizer: TfidfVectorizer,
    body_vectorizer: TfidfVectorizer,
    subjects: List[str],
    bodies: List[str],
) -> Tuple[sp.csr_matrix, sp.csr_matrix]:
    X_subj = subject_vectorizer.transform(subjects)
    X_body = body_vectorizer.transform(bodies)
    return X_subj, X_body


def build_engineered_features(
    subjects: List[str], bodies: List[str]
) -> np.ndarray:
    rows = []
    for subj, body in zip(subjects, bodies):
        subj = subj or ""
        body = body or ""
        text = f"{subj} {body}"
        urls = URL_REGEX.findall(text)
        num_urls = len(urls)
        num_exclam = text.count("!")
        subject_len = len(subj)
        body_len = len(body)
        t_lower = text.lower()
        has_trigger = int(any(w in t_lower for w in TRIGGER_WORDS))
        has_ip_url = int(bool(IP_URL_REGEX.search(text)))
        rows.append(
            [
                num_urls,
                num_exclam,
                subject_len,
                body_len,
                has_trigger,
                has_ip_url,
            ]
        )
    return np.asarray(rows, dtype=float)


def build_feature_matrices(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
):
    subj_vec, body_vec, X_subj_train, X_body_train = build_text_vectorizers(
        train_df["subject"].tolist(),
        train_df["body"].tolist(),
    )
    X_subj_val, X_body_val = transform_text(
        subj_vec, body_vec, val_df["subject"].tolist(), val_df["body"].tolist()
    )
    X_subj_test, X_body_test = transform_text(
        subj_vec, body_vec, test_df["subject"].tolist(), test_df["body"].tolist()
    )

    X_text_train = sp.hstack([X_subj_train, X_body_train], format="csr")
    X_text_val = sp.hstack([X_subj_val, X_body_val], format="csr")
    X_text_test = sp.hstack([X_subj_test, X_body_test], format="csr")

    X_eng_train = build_engineered_features(
        train_df["subject"].tolist(), train_df["body"].tolist()
    )
    X_eng_val = build_engineered_features(
        val_df["subject"].tolist(), val_df["body"].tolist()
    )
    X_eng_test = build_engineered_features(
        test_df["subject"].tolist(), test_df["body"].tolist()
    )

    X_train_lr = sp.hstack(
        [X_text_train, sp.csr_matrix(X_eng_train)], format="csr"
    )
    X_val_lr = sp.hstack(
        [X_text_val, sp.csr_matrix(X_eng_val)], format="csr"
    )
    X_test_lr = sp.hstack(
        [X_text_test, sp.csr_matrix(X_eng_test)], format="csr"
    )

    svd = TruncatedSVD(n_components=200, random_state=42)
    X_train_text_svd = svd.fit_transform(X_text_train)
    X_val_text_svd = svd.transform(X_text_val)
    X_test_text_svd = svd.transform(X_text_test)

    X_train_gbt = np.hstack([X_train_text_svd, X_eng_train])
    X_val_gbt = np.hstack([X_val_text_svd, X_eng_val])
    X_test_gbt = np.hstack([X_test_text_svd, X_eng_test])

    feature_bundles = {
        "nb": {
            "X_train": X_text_train,
            "X_val": X_text_val,
            "X_test": X_text_test,
        },
        "lr": {
            "X_train": X_train_lr,
            "X_val": X_val_lr,
            "X_test": X_test_lr,
        },
        "gbt": {
            "X_train": X_train_gbt,
            "X_val": X_val_gbt,
            "X_test": X_test_gbt,
        },
    }

    aux = {
        "subject_vectorizer": subj_vec,
        "body_vectorizer": body_vec,
        "svd": svd,
        "X_eng_train": X_eng_train,
        "X_eng_val": X_eng_val,
        "X_eng_test": X_eng_test,
    }

    return feature_bundles, aux


class KeywordRuleBaseline:
    def __init__(self, keywords: List[str] = None):
        default_keywords = [
            "urgent",
            "verify",
            "account",
            "password",
            "gift card",
            "secure message",
            "unusual login",
            "invoice",
            "declined",
            "reset your password",
            "service interruption",
            "confirm delivery",
            "bank",
        ]
        if keywords is None:
            keywords = default_keywords
        self.keywords = [kw.lower() for kw in keywords]

    def fit(self, texts: List[str], y=None):
        return self

    def _combine_inputs(self, texts_or_subjects: List[str], bodies: List[str] = None) -> List[str]:
        if bodies is None:
            return ["" if t is None else str(t) for t in texts_or_subjects]
        if len(texts_or_subjects) != len(bodies):
            raise ValueError("subjects and bodies must be the same length")
        out = []
        for s, b in zip(texts_or_subjects, bodies):
            ss = "" if s is None else str(s)
            bb = "" if b is None else str(b)
            out.append(ss + " " + bb)
        return out

    def predict(self, texts_or_subjects: List[str], bodies: List[str] = None) -> np.ndarray:
        texts = self._combine_inputs(texts_or_subjects, bodies)
        preds = []
        for text in texts:
            t = str(text).lower()
            label = 1 if any(kw in t for kw in self.keywords) else 0
            preds.append(label)
        return np.asarray(preds, dtype=int)

    def predict_proba(self, texts_or_subjects: List[str], bodies: List[str] = None) -> np.ndarray:
        preds = self.predict(texts_or_subjects, bodies)
        proba = np.zeros((len(preds), 2), dtype=float)
        for i, p in enumerate(preds):
            if p == 1:
                proba[i] = [0.1, 0.9]
            else:
                proba[i] = [0.9, 0.1]
        return proba


def train_models(
    feature_bundles: Dict[str, Dict[str, np.ndarray]],
    y_train: np.ndarray,
):
    models = {}

    nb = MultinomialNB()
    nb.fit(feature_bundles["nb"]["X_train"], y_train)
    models["Naive Bayes"] = nb

    lr = LogisticRegression(
        penalty="l2",
        C=1.0,
        class_weight="balanced",
        max_iter=4000,
        n_jobs=-1,
        solver="saga",
    )
    lr.fit(feature_bundles["lr"]["X_train"], y_train)
    models["Logistic Regression"] = lr

    gbt = GradientBoostingClassifier(random_state=42)
    gbt.fit(feature_bundles["gbt"]["X_train"], y_train)
    models["Gradient Boosted Trees"] = gbt

    return models


def evaluate_model(
    name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray = None,
) -> Dict[str, float]:
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    metrics = {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
    }
    if y_score is not None:
        try:
            auc = roc_auc_score(y_true, y_score)
        except ValueError:
            auc = float("nan")
        metrics["auc"] = auc

    print(f"=== {name} ===")
    print(f"Accuracy : {acc:.3f}")
    print(f"Precision: {prec:.3f}")
    print(f"Recall   : {rec:.3f}")
    print(f"F1       : {f1:.3f}")
    if "auc" in metrics:
        print(f"AUC      : {metrics['auc']:.3f}")
    print(classification_report(y_true, y_pred, digits=3))
    print()
    return metrics


def choose_threshold_max_f1(
    y_true: np.ndarray,
    y_score: np.ndarray,
    grid_size: int = 200,
) -> Tuple[float, float]:
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    if len(np.unique(y_true)) < 2:
        return 0.5, 0.0

    qs = np.linspace(0.0, 1.0, grid_size)
    thr_grid = np.unique(np.quantile(y_score, qs))
    best_thr = 0.5
    best_f1 = -1.0
    for thr in thr_grid:
        y_pred = (y_score >= thr).astype(int)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        if f1 > best_f1:
            best_f1 = float(f1)
            best_thr = float(thr)
    return best_thr, best_f1


def compute_val_thresholds(
    models: Dict[str, object],
    feature_bundles: Dict[str, Dict[str, np.ndarray]],
    y_val: np.ndarray,
    val_texts: List[str],
) -> Tuple[Dict[str, float], pd.DataFrame]:
    thresholds: Dict[str, float] = {}
    rows = []
    for name, model in models.items():
        if name == "Keyword Rules":
            continue
        if name == "Naive Bayes":
            y_score = model.predict_proba(feature_bundles["nb"]["X_val"])[:, 1]
        elif name == "Logistic Regression":
            y_score = model.predict_proba(feature_bundles["lr"]["X_val"])[:, 1]
        elif name == "Gradient Boosted Trees":
            y_score = model.predict_proba(feature_bundles["gbt"]["X_val"])[:, 1]
        else:
            continue

        thr, best_f1 = choose_threshold_max_f1(y_val, y_score)
        thresholds[name] = thr
        rows.append({"model": name, "val_best_f1": best_f1, "threshold": thr})

    return thresholds, pd.DataFrame(rows)


def plot_roc_curves(
    roc_data: List[Tuple[str, np.ndarray, np.ndarray, float]],
    out_path: str = None,
):
    plt.figure()
    for name, fpr, tpr, auc in roc_data:
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves (Clean Test Set)")
    plt.legend(loc="lower right")
    plt.tight_layout()
    if out_path is not None:
        plt.savefig(out_path, dpi=200)
    else:
        plt.show()
    plt.close()


def plot_precision_recall_curves(
    pr_data: List[Tuple[str, np.ndarray, np.ndarray, float]],
    out_path: str = None,
):
    plt.figure()
    for name, precision, recall, ap in pr_data:
        plt.plot(recall, precision, label=f"{name} (AP={ap:.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision–Recall Curves (Clean Test Set)")
    plt.legend(loc="lower left")
    plt.tight_layout()
    if out_path is not None:
        plt.savefig(out_path, dpi=200)
    plt.close()


def plot_confusion_matrix_heatmap(
    cm: np.ndarray,
    labels: Tuple[str, str] = ("Ham", "Phishing"),
    title: str = "Confusion Matrix (Clean Test Set)",
    out_path: str = None,
):
    plt.figure()
    plt.imshow(cm, interpolation="nearest")
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(labels))
    plt.xticks(tick_marks, labels, rotation=45, ha="right")
    plt.yticks(tick_marks, labels)

    thresh = cm.max() / 2.0 if cm.max() else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], "d"),
                     ha="center", va="center",
                     color="white" if cm[i, j] > thresh else "black")
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    if out_path is not None:
        plt.savefig(out_path, dpi=200)
    plt.close()


def plot_recall_vs_fpr(
    curves: List[Tuple[str, np.ndarray, np.ndarray]],
    out_path: str = None,
):
    plt.figure()
    for name, fpr, tpr in curves:
        plt.plot(fpr, tpr, label=name)
    plt.xscale("log")
    plt.xlabel("False Positive Rate (log scale)")
    plt.ylabel("Recall (TPR)")
    plt.title("Recall vs False Positive Rate (Clean Test Set)")
    plt.legend(loc="lower right")
    plt.tight_layout()
    if out_path is not None:
        plt.savefig(out_path, dpi=200)
    plt.close()


def plot_leave_one_dataset_out(
    df: pd.DataFrame,
    metric: str,
    out_path: str = None,
    title: str = None,
):
    order = df.sort_values(metric, ascending=False)["dataset"].tolist()
    plt.figure(figsize=(8, 4))
    plt.bar(df["dataset"], df[metric])
    plt.xticks(rotation=45, ha="right")
    plt.ylabel(metric.upper())
    plt.title(title or f"Leave-One-Dataset-Out {metric.upper()}")
    plt.tight_layout()
    if out_path is not None:
        plt.savefig(out_path, dpi=200)
    plt.close()


def run_leave_one_dataset_out_lr(
    data_dir: str,
    max_per_dataset: int = 20000,
    random_state: int = 42,
) -> pd.DataFrame:
    rows = []
    for holdout in DATASET_FILES:
        holdout_name = os.path.splitext(holdout)[0]
        print(f"[lodo] holdout={holdout_name}")

        holdout_df = pd.read_csv(os.path.join(data_dir, holdout), engine=("python" if holdout.startswith("TREC-0") else "c"))
        holdout_df = holdout_df[["subject", "body", "label"]].dropna(subset=["body", "label"]).copy()
        holdout_df["subject"] = holdout_df["subject"].fillna("")
        holdout_df["label"] = holdout_df["label"].astype(float).round().astype(int)
        if max_per_dataset is not None and len(holdout_df) > max_per_dataset:
            holdout_df = holdout_df.sample(n=max_per_dataset, random_state=random_state).copy()

        train_parts = []
        for f in DATASET_FILES:
            if f == holdout:
                continue
            dfp = pd.read_csv(os.path.join(data_dir, f), engine=("python" if f.startswith("TREC-0") else "c"))
            dfp = dfp[["subject", "body", "label"]].dropna(subset=["body", "label"]).copy()
            dfp["subject"] = dfp["subject"].fillna("")
            dfp["label"] = dfp["label"].astype(float).round().astype(int)
            if max_per_dataset is not None and len(dfp) > max_per_dataset:
                dfp = dfp.sample(n=max_per_dataset, random_state=random_state).copy()
            train_parts.append(dfp)
        train_full = pd.concat(train_parts, ignore_index=True)

        train_df, val_df = train_test_split(
            train_full,
            test_size=0.1,
            stratify=train_full["label"],
            random_state=random_state,
        )

        feature_bundles, aux = build_feature_matrices(train_df, val_df, holdout_df)
        y_train = train_df["label"].values
        y_test = holdout_df["label"].values

        lr = LogisticRegression(
            penalty="l2",
            C=1.0,
            class_weight="balanced",
            max_iter=4000,
            n_jobs=-1,
            solver="saga",
        )
        lr.fit(feature_bundles["lr"]["X_train"], y_train)

        y_val_local = val_df["label"].values
        y_score_val = lr.predict_proba(feature_bundles["lr"]["X_val"])[:, 1]
        thr, _ = choose_threshold_max_f1(y_val_local, y_score_val)

        y_score = lr.predict_proba(feature_bundles["lr"]["X_test"])[:, 1]
        y_pred = (y_score >= thr).astype(int)

        try:
            auc = roc_auc_score(y_test, y_score)
        except ValueError:
            auc = float("nan")
        f1 = f1_score(y_test, y_pred, zero_division=0)

        rows.append({"dataset": holdout_name, "auc": auc, "f1": f1, "n_test": len(holdout_df)})

    return pd.DataFrame(rows)


BENIGN_SENTENCES = [
    "We hope you are having a great day.",
    "This message is part of our regular updates.",
    "If you have any questions, please contact our support team.",
    "Thank you for being a valued customer.",
    "This email was generated automatically, please do not reply.",
]

HTML_COMMENT = "<!--safe-->"

SENSITIVE_TERMS = {
    "login": "l0gin",
    "log in": "l0g in",
    "password": "passw0rd",
    "account": "acc0unt",
    "paypal": "PayPa1",
    "bank": "b4nk",
    "verify": "ver1fy",
    "update": "upd4te",
    "click": "cl1ck",
}


def pad_with_benign(text: str, num_sentences: int = 3) -> str:
    sentences = random.sample(
        BENIGN_SENTENCES, k=min(num_sentences, len(BENIGN_SENTENCES))
    )
    if random.random() < 0.5:
        return " ".join(sentences) + " " + text
    else:
        return text + " " + " ".join(sentences)


def obfuscate_sensitive_terms(text: str) -> str:
    s = text
    for term, replacement in SENSITIVE_TERMS.items():
        s = re.sub(term, replacement, s, flags=re.IGNORECASE)
    return s


def html_split_keywords(text: str, keywords: List[str] = None) -> str:
    if keywords is None:
        keywords = ["verify", "account", "password", "login", "bank", "update"]
    s = text
    for kw in keywords:
        pattern = re.compile(kw, re.IGNORECASE)

        def repl(match):
            word = match.group(0)
            mid = len(word) // 2
            return word[:mid] + HTML_COMMENT + word[mid:]

        s = pattern.sub(repl, s)
    return s


def random_insert_benign_between_sentences(text: str, prob: float = 0.5) -> str:
    parts = re.split(r"([.!?])", text)
    sentences = []
    for i in range(0, len(parts), 2):
        if i + 1 < len(parts):
            sentences.append(parts[i] + parts[i + 1])
        else:
            if parts[i].strip():
                sentences.append(parts[i])
    new_sentences = []
    for sent in sentences:
        new_sentences.append(sent)
        if random.random() < prob:
            new_sentences.append(random.choice(BENIGN_SENTENCES))
    return " ".join(new_sentences)


def generate_adversarial_texts(
    df_phish: pd.DataFrame,
) -> Dict[str, pd.Series]:
    bodies = df_phish["body"].tolist()
    variants = {
        "padding": [pad_with_benign(b) for b in bodies],
        "obfuscation": [obfuscate_sensitive_terms(b) for b in bodies],
        "html_split": [html_split_keywords(b) for b in bodies],
        "random_insert": [random_insert_benign_between_sentences(b) for b in bodies],
    }
    return {k: pd.Series(v, index=df_phish.index) for k, v in variants.items()}


def evaluate_adversarial_recall(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_aux: Dict,
    models: Dict[str, object],
    thresholds: Dict[str, float] = None,
) -> pd.DataFrame:
    subj_vec = feature_aux["subject_vectorizer"]
    body_vec = feature_aux["body_vectorizer"]
    svd = feature_aux["svd"]

    phish_df = test_df[test_df["label"] == 1].copy()
    if len(phish_df) == 0:
        return pd.DataFrame(columns=["model", "transformation", "recall"])

    y_true = phish_df["label"].values
    subjects_orig = phish_df["subject"].fillna("").tolist()

    adv_bodies = generate_adversarial_texts(phish_df)

    def featurize_for_models(subjects: List[str], bodies: List[str]):
        X_subj, X_body = transform_text(subj_vec, body_vec, subjects, bodies)
        X_text = sp.hstack([X_subj, X_body], format="csr")
        X_eng = build_engineered_features(subjects, bodies)

        X_nb = X_text
        X_lr = sp.hstack([X_text, sp.csr_matrix(X_eng)], format="csr")

        X_text_svd = svd.transform(X_text)
        X_gbt = np.hstack([X_text_svd, X_eng])

        return {
            "nb": X_nb,
            "lr": X_lr,
            "gbt": X_gbt,
        }

    results = []
    pred_cache: Dict[str, Dict[str, np.ndarray]] = {}

    pred_cache["none"] = {}
    clean_bodies = phish_df["body"].tolist()
    clean_texts = [(s + " " + b).strip() for s, b in zip(subjects_orig, clean_bodies)]
    clean_features = featurize_for_models(subjects_orig, clean_bodies)

    if thresholds is None:
        thresholds = {}

    for model_name, model in models.items():
        if model_name == "Keyword Rules":
            y_pred = model.predict(clean_texts)
        elif model_name == "Naive Bayes":
            y_score = model.predict_proba(clean_features["nb"])[:, 1]
            thr = float(thresholds.get(model_name, 0.5))
            y_pred = (y_score >= thr).astype(int)
        elif model_name == "Logistic Regression":
            y_score = model.predict_proba(clean_features["lr"])[:, 1]
            thr = float(thresholds.get(model_name, 0.5))
            y_pred = (y_score >= thr).astype(int)
        elif model_name == "Gradient Boosted Trees":
            y_score = model.predict_proba(clean_features["gbt"])[:, 1]
            thr = float(thresholds.get(model_name, 0.5))
            y_pred = (y_score >= thr).astype(int)
        else:
            continue

        pred_cache["none"][model_name] = np.asarray(y_pred, dtype=int)
        rec = recall_score(y_true, y_pred, zero_division=0)
        results.append({"model": model_name, "transformation": "none", "recall": rec})

    for t_name, mutated_bodies in adv_bodies.items():
        pred_cache[t_name] = {}
        bodies = mutated_bodies.tolist()
        texts = [(s + " " + b).strip() for s, b in zip(subjects_orig, bodies)]
        feats = featurize_for_models(subjects_orig, bodies)

        for model_name, model in models.items():
            if model_name == "Keyword Rules":
                y_pred = model.predict(texts)
            elif model_name == "Naive Bayes":
                y_score = model.predict_proba(feats["nb"])[:, 1]
                thr = float(thresholds.get(model_name, 0.5))
                y_pred = (y_score >= thr).astype(int)
            elif model_name == "Logistic Regression":
                y_score = model.predict_proba(feats["lr"])[:, 1]
                thr = float(thresholds.get(model_name, 0.5))
                y_pred = (y_score >= thr).astype(int)
            elif model_name == "Gradient Boosted Trees":
                y_score = model.predict_proba(feats["gbt"])[:, 1]
                thr = float(thresholds.get(model_name, 0.5))
                y_pred = (y_score >= thr).astype(int)
            else:
                continue

            pred_cache[t_name][model_name] = np.asarray(y_pred, dtype=int)
            rec = recall_score(y_true, y_pred, zero_division=0)
            results.append({"model": model_name, "transformation": t_name, "recall": rec})

    variant_names = ["none"] + list(adv_bodies.keys())
    for model_name in list(pred_cache["none"].keys()):
        try:
            stacked = np.vstack([pred_cache[vn][model_name] for vn in variant_names])
            worst_preds = stacked.min(axis=0)
            rec_wc = recall_score(y_true, worst_preds, zero_division=0)
            results.append({"model": model_name, "transformation": "adaptive_worst_case", "recall": rec_wc})
        except Exception as e:
            print(f"[adversarial] adaptive_worst_case failed for {model_name}: {e}")

    return pd.DataFrame(results)


def plot_adversarial_recall(
    adv_results: pd.DataFrame, out_path: str = None
):
    pivot = adv_results.pivot(
        index="transformation", columns="model", values="recall"
    )
    pivot = pivot.sort_index()
    ax = pivot.plot(kind="bar")
    ax.set_xlabel("Adversarial transformation")
    ax.set_ylabel("Phishing recall")
    ax.set_ylim(0.0, 1.05)
    ax.set_title("Phishing Recall Under Adversarial Text Transformations")
    plt.legend(title="Model")
    plt.tight_layout()
    if out_path is not None:
        plt.savefig(out_path, dpi=200)
    else:
        plt.show()
    plt.close()


def build_feature_matrices_for_ablation(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
):
    subj_vec, body_vec, X_subj_train, X_body_train = build_text_vectorizers(
        train_df["subject"].tolist(),
        train_df["body"].tolist(),
    )
    X_subj_val, X_body_val = transform_text(
        subj_vec, body_vec, val_df["subject"].tolist(), val_df["body"].tolist()
    )
    X_subj_test, X_body_test = transform_text(
        subj_vec, body_vec, test_df["subject"].tolist(), test_df["body"].tolist()
    )

    X_eng_train = build_engineered_features(
        train_df["subject"].tolist(), train_df["body"].tolist()
    )
    X_eng_val = build_engineered_features(
        val_df["subject"].tolist(), val_df["body"].tolist()
    )
    X_eng_test = build_engineered_features(
        test_df["subject"].tolist(), test_df["body"].tolist()
    )

    subject_only = {
        "train": X_subj_train,
        "val": X_subj_val,
        "test": X_subj_test,
    }
    body_only = {
        "train": X_body_train,
        "val": X_body_val,
        "test": X_body_test,
    }
    body_eng = {
        "train": sp.hstack(
            [X_body_train, sp.csr_matrix(X_eng_train)], format="csr"
        ),
        "val": sp.hstack(
            [X_body_val, sp.csr_matrix(X_eng_val)], format="csr"
        ),
        "test": sp.hstack(
            [X_body_test, sp.csr_matrix(X_eng_test)], format="csr"
        ),
    }
    all_features = {
        "train": sp.hstack(
            [X_subj_train, X_body_train, sp.csr_matrix(X_eng_train)],
            format="csr",
        ),
        "val": sp.hstack(
            [X_subj_val, X_body_val, sp.csr_matrix(X_eng_val)], format="csr"
        ),
        "test": sp.hstack(
            [X_subj_test, X_body_test, sp.csr_matrix(X_eng_test)], format="csr"
        ),
    }

    return {
        "subject_only": subject_only,
        "body_only": body_only,
        "body_plus_eng": body_eng,
        "all": all_features,
    }


def run_feature_ablation(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> pd.DataFrame:
    feature_sets = build_feature_matrices_for_ablation(
        train_df, test_df, test_df
    )
    y_train = train_df["label"].values
    y_test = test_df["label"].values

    results = []
    for name, mats in feature_sets.items():
        lr = LogisticRegression(
            penalty="l2",
            C=1.0,
            class_weight="balanced",
            max_iter=4000,
            n_jobs=-1,
            solver="saga",
        )
        lr.fit(mats["train"], y_train)
        y_pred = lr.predict(mats["test"])
        f1 = f1_score(y_test, y_pred, zero_division=0)
        results.append({"feature_config": name, "f1": f1})
    
    return pd.DataFrame(results)


def main(data_dir: str, output_dir: str = "outputs", max_per_dataset: int = None, dedup: bool = True):
    os.makedirs(output_dir, exist_ok=True)

    df = load_figshare_seven_email_sets(data_dir, max_per_dataset=max_per_dataset, dedup=dedup)
    train_df, val_df, test_df = split_train_val_test(df)
    y_train = train_df["label"].values
    y_val = val_df["label"].values
    y_test = test_df["label"].values

    feature_bundles, aux = build_feature_matrices(train_df, val_df, test_df)
    models = train_models(feature_bundles, y_train)

    keyword_model = KeywordRuleBaseline().fit(None, None)
    models_with_keyword = {"Keyword Rules": keyword_model}
    models_with_keyword.update(models)

    val_texts = (val_df["subject"] + " " + val_df["body"]).tolist()
    thresholds, thresholds_df = compute_val_thresholds(
        models_with_keyword, feature_bundles, y_val, val_texts
    )
    thresholds_df.to_csv(os.path.join(output_dir, "model_thresholds.csv"), index=False)

    roc_data = []
    all_metrics = []

    test_texts = (test_df["subject"] + " " + test_df["body"]).tolist()

    for name, model in models_with_keyword.items():
        if name == "Keyword Rules":
            y_score = model.predict_proba(test_texts)[:, 1]
            y_pred = model.predict(test_texts)
        elif name == "Naive Bayes":
            X_test = feature_bundles["nb"]["X_test"]
            y_score = model.predict_proba(X_test)[:, 1]
            thr = float(thresholds.get(name, 0.5))
            y_pred = (y_score >= thr).astype(int)
        elif name == "Logistic Regression":
            X_test = feature_bundles["lr"]["X_test"]
            y_score = model.predict_proba(X_test)[:, 1]
            thr = float(thresholds.get(name, 0.5))
            y_pred = (y_score >= thr).astype(int)
        elif name == "Gradient Boosted Trees":
            X_test = feature_bundles["gbt"]["X_test"]
            y_score = model.predict_proba(X_test)[:, 1]
            thr = float(thresholds.get(name, 0.5))
            y_pred = (y_score >= thr).astype(int)
        else:
            continue

        metrics = evaluate_model(name, y_test, y_pred, y_score)
        metrics["model"] = name
        all_metrics.append(metrics)

        fpr, tpr, _ = roc_curve(y_test, y_score)
        roc_data.append((name, fpr, tpr, metrics.get("auc", np.nan)))

    metrics_df = pd.DataFrame(all_metrics)
    metrics_df.to_csv(os.path.join(output_dir, "clean_test_metrics.csv"), index=False)

    plot_roc_curves(
        roc_data, out_path=os.path.join(output_dir, "roc_curves_clean.png")
    )

    pr_data = []
    for name, model in models_with_keyword.items():
        if name == "Keyword Rules":
            y_score = model.predict_proba(test_texts)[:, 1]
        elif name == "Naive Bayes":
            y_score = model.predict_proba(feature_bundles["nb"]["X_test"])[:, 1]
        elif name == "Logistic Regression":
            y_score = model.predict_proba(feature_bundles["lr"]["X_test"])[:, 1]
        elif name == "Gradient Boosted Trees":
            y_score = model.predict_proba(feature_bundles["gbt"]["X_test"])[:, 1]
        else:
            continue
        precision, recall, _ = precision_recall_curve(y_test, y_score)
        ap = average_precision_score(y_test, y_score)
        pr_data.append((name, precision, recall, ap))
    plot_precision_recall_curves(
        pr_data, out_path=os.path.join(output_dir, "pr_curves_clean.png")
    )

    best_row = metrics_df.sort_values("f1", ascending=False).iloc[0]
    best_model_name = best_row["model"]

    if best_model_name == "Keyword Rules":
        y_pred_best = models_with_keyword["Keyword Rules"].predict(test_texts)
    elif best_model_name == "Naive Bayes":
        y_score_best = models_with_keyword["Naive Bayes"].predict_proba(feature_bundles["nb"]["X_test"])[:, 1]
        thr = float(thresholds.get(best_model_name, 0.5))
        y_pred_best = (y_score_best >= thr).astype(int)
    elif best_model_name == "Logistic Regression":
        y_score_best = models_with_keyword["Logistic Regression"].predict_proba(feature_bundles["lr"]["X_test"])[:, 1]
        thr = float(thresholds.get(best_model_name, 0.5))
        y_pred_best = (y_score_best >= thr).astype(int)
    elif best_model_name == "Gradient Boosted Trees":
        y_score_best = models_with_keyword["Gradient Boosted Trees"].predict_proba(feature_bundles["gbt"]["X_test"])[:, 1]
        thr = float(thresholds.get(best_model_name, 0.5))
        y_pred_best = (y_score_best >= thr).astype(int)
    else:
        y_pred_best = models_with_keyword[best_model_name].predict(test_texts)

    cm = confusion_matrix(y_test, y_pred_best, labels=[0, 1])
    plot_confusion_matrix_heatmap(
        cm,
        labels=("Ham", "Phishing"),
        title=f"Confusion Matrix (Clean Test) – {best_model_name}",
        out_path=os.path.join(output_dir, "confusion_matrix_clean.png"),
    )

    rvf_curves = []
    for name, fpr, tpr, auc in roc_data:
        rvf_curves.append((name, fpr, tpr))
    plot_recall_vs_fpr(
        rvf_curves, out_path=os.path.join(output_dir, "recall_vs_fpr_clean.png")
    )

    try:
        lodo_df = run_leave_one_dataset_out_lr(
            data_dir, max_per_dataset=(max_per_dataset or 20000)
        )
        lodo_df.to_csv(os.path.join(output_dir, "leave_one_dataset_out_lr.csv"), index=False)
        plot_leave_one_dataset_out(
            lodo_df, metric="auc",
            out_path=os.path.join(output_dir, "leave_one_dataset_out_auc.png"),
            title="Leave-One-Dataset-Out AUROC (LogReg)"
        )
        plot_leave_one_dataset_out(
            lodo_df, metric="f1",
            out_path=os.path.join(output_dir, "leave_one_dataset_out_f1.png"),
            title="Leave-One-Dataset-Out F1 (LogReg)"
        )
    except Exception as e:
        print("[lodo] skipped due to error:", e)

    adv_results = evaluate_adversarial_recall(
        train_df, test_df, aux, models_with_keyword, thresholds
    )
    adv_results.to_csv(
        os.path.join(output_dir, "adversarial_recall.csv"), index=False
    )
    plot_adversarial_recall(
        adv_results, out_path=os.path.join(output_dir, "adversarial_recall.png")
    )

    ablation_df = run_feature_ablation(train_df, test_df)
    ablation_df.to_csv(
        os.path.join(output_dir, "feature_ablation_lr.csv"), index=False
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Phishing email ML detector + adversarial analysis (Figshare Seven Datasets)"
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        required=True,
        help="Directory containing Assassin.csv, CEAS-08.csv, Enron.csv, "
             "Ling.csv, TREC-05.csv, TREC-06.csv, TREC-07.csv",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs",
        help="Directory to write metrics and figures",
    )

    parser.add_argument(
        "--max_per_dataset",
        type=int,
        default=None,
        help="Optional cap on the number of emails loaded per dataset (for faster/cheaper experiments).",
    )
    parser.add_argument(
        "--no_dedup",
        action="store_true",
        help="Disable exact subject+body deduplication.",
    )
    args = parser.parse_args()
    main(args.data_dir, args.output_dir, max_per_dataset=args.max_per_dataset, dedup=(not args.no_dedup))
