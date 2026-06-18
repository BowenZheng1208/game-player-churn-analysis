#!/usr/bin/env python
# coding: utf-8

# In[1]:


import warnings, time
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from typing import Dict, List, Tuple, Optional

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, roc_auc_score, classification_report, confusion_matrix,
    average_precision_score, f1_score, roc_curve, precision_recall_curve,
    silhouette_score
)


from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier


from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.manifold import TSNE
try:
    import umap
    UMAP_AVAILABLE = True
except Exception:
    UMAP_AVAILABLE = False

from sklearn.utils.class_weight import compute_class_weight
import shap

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
sns.set(style="whitegrid")


# In[2]:


def plot_binary_curves_inline(y_true, y_proba, title_prefix=""):
    # ROC curve
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    plt.figure()
    plt.plot(fpr, tpr, label="ROC")
    plt.plot([0,1],[0,1],'--')
    plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title(f"{title_prefix} | ROC")
    plt.tight_layout(); plt.show()

    # Precision-Recall curve
    prec, rec, _ = precision_recall_curve(y_true, y_proba)
    plt.figure()
    plt.plot(rec, prec, label="PR")
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title(f"{title_prefix} | PR")
    plt.tight_layout(); plt.show()


def plot_multiclass_curves_inline(y_true, proba, class_names, title_prefix=""):

    Y = pd.get_dummies(y_true).values


    plt.figure()
    for i, cname in enumerate(class_names):
        fpr, tpr, _ = roc_curve(Y[:, i], proba[:, i])
        plt.plot(fpr, tpr, label=str(cname))
    plt.plot([0,1],[0,1],'--')
    plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title(f"{title_prefix} | ROC (OvR)")
    plt.legend(); plt.tight_layout(); plt.show()


    plt.figure()
    for i, cname in enumerate(class_names):
        prec, rec, _ = precision_recall_curve(Y[:, i], proba[:, i])
        plt.plot(rec, prec, label=str(cname))
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title(f"{title_prefix} | PR (OvR)")
    plt.legend(); plt.tight_layout(); plt.show()


def shap_bar_for_tree(model, X_eval_df, title="SHAP Global", top_k=20):


    if isinstance(X_eval_df, pd.DataFrame):
        X_values = X_eval_df.values
        feature_names = list(X_eval_df.columns)
    else:
        X_values = np.asarray(X_eval_df)
        feature_names = [f"f{i}" for i in range(X_values.shape[1])]


    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_values)
    except Exception:
        try:
            explainer = shap.Explainer(model)
            shap_values = explainer(X_values)
        except Exception as e:
            print("[SHAP] Skip: failed to create explainer ->", e)
            return


    def _to_list_of_2d(arr_or_list):
        if hasattr(arr_or_list, "values"):
            v = arr_or_list.values
            if v.ndim == 3:       
                return [v[:, :, c] for c in range(v.shape[2])]
            elif v.ndim == 2:
                return [v]
            else:
                raise ValueError(f"Unexpected Explanation ndim={v.ndim}")

        if isinstance(arr_or_list, list):
            out = []
            for v in arr_or_list:
                v = np.asarray(v)
                if v.ndim == 3 and v.shape[2] == 1:
                    v = v[:, :, 0]
                if v.ndim != 2:
                    raise ValueError(f"Unexpected list element ndim={v.ndim}")
                out.append(v)
            return out

        v = np.asarray(arr_or_list)
        if v.ndim == 3 and v.shape[2] > 1:
            return [v[:, :, c] for c in range(v.shape[2])]
        elif v.ndim == 2:
            return [v]
        elif v.ndim == 3 and v.shape[2] == 1:
            return [v[:, :, 0]]
        else:
            raise ValueError(f"Unexpected SHAP values shape={v.shape}")

    try:
        shap_list = _to_list_of_2d(shap_values)
    except Exception as e:
        print("[SHAP] Skip: incompatible shape ->", e)
        return


    try:
        if len(shap_list) == 1:
            mean_abs = np.mean(np.abs(shap_list[0]), axis=0)
        else:
            per_class = [np.mean(np.abs(sv), axis=0) for sv in shap_list]
            mean_abs = np.sum(per_class, axis=0)
    except Exception as e:
        print("[SHAP] Failed to compute mean |SHAP| ->", e)
        return


    k = min(top_k, len(mean_abs))
    order = np.argsort(mean_abs)[::-1][:k]
    plt.figure(figsize=(7, 0.4 * k + 1.5))
    plt.barh(range(k), mean_abs[order])
    plt.yticks(range(k), [feature_names[i] for i in order])
    plt.gca().invert_yaxis()
    plt.title(title)
    plt.xlabel("Mean |SHAP value|")
    plt.tight_layout()
    plt.show()



# In[3]:


DATA_PATH = r"C:\Users\26227\OneDrive\桌面\online_gaming_behavior_dataset.csv"

df_raw = pd.read_csv(DATA_PATH)
print("Shape:", df_raw.shape)
display(df_raw.head())

BEHAVIOR_FEATURES = [
    "SessionsPerWeek", "AvgSessionDurationMinutes", "PlayTimeHours",
    "PlayerLevel", "AchievementsUnlocked"
]
MONETIZATION_FEATURES = ["InGamePurchases"]
CATEGORY_COLS = ["Gender", "Location", "GameGenre", "GameDifficulty"]



# In[4]:


from pandas.api.types import is_numeric_dtype, is_bool_dtype

def encode_for_model_nb(df: pd.DataFrame) -> pd.DataFrame:


    out = df.copy()
    if "Gender" in out:
        out["Gender"] = out["Gender"].map({"Male": 0, "Female": 1})
    if "GameDifficulty" in out:
        out["GameDifficulty"] = out["GameDifficulty"].map({"Easy": 1, "Medium": 2, "Hard": 3})
    if "EngagementLevel" in out:
        out["EngagementLevel"] = out["EngagementLevel"].map({"Low": 0, "Medium": 1, "High": 2})


    ohe_cols = [c for c in ["Location","GameGenre"] if c in out.columns]
    if ohe_cols:
        out = pd.get_dummies(
            out,
            columns=ohe_cols,
            drop_first=True,
            prefix={"Location":"Location","GameGenre":"Genre"}
        )


    for c in out.columns:
        if out[c].dtype == bool:
            out[c] = out[c].astype("int8")


    out = out.fillna(0)
    out = out.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    return out



encode_for_model = encode_for_model_nb


def get_class_weight_dict(y: np.ndarray) -> Dict[int, float]:

    classes = np.unique(y)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y)
    return {int(c): float(w) for c, w in zip(classes, weights)}



def make_churn_drop_medium(df_raw: pd.DataFrame) -> pd.DataFrame:
  

    m = df_raw["EngagementLevel"].values
    mask = (m == "High") | (m == "Low")
    df = df_raw.loc[mask].copy()


    df["churn"] = (df["EngagementLevel"] == "Low").astype(int)
    return df


def make_churn_medium_to(df_raw: pd.DataFrame, to_label: int = 0) -> pd.DataFrame:
 

    assert to_label in (0, 1)
    df = df_raw.copy()
    y = np.zeros(len(df), dtype=int)


    y[df["EngagementLevel"] == "Low"] = 1


    y[df["EngagementLevel"] == "High"] = 0


    if to_label == 1:
        y[df["EngagementLevel"] == "Medium"] = 1   # treat Medium as churn
    else:
        y[df["EngagementLevel"] == "Medium"] = 0   # treat Medium as non-churn

    df["churn"] = y
    return df


df_ch_drop = make_churn_drop_medium(df_raw)
df_ch_m0   = make_churn_medium_to(df_raw, to_label=0)

print("Drop Medium:", df_ch_drop.shape,
      " | churn=1 rate (Low only):", df_ch_drop["churn"].mean())
print(df_ch_drop["EngagementLevel"].value_counts(dropna=False))
print(pd.crosstab(df_ch_drop["EngagementLevel"], df_ch_drop["churn"]))

print("Medium→0:", df_ch_m0.shape,
      " | churn=1 rate (Low; Medium=0):", df_ch_m0["churn"].mean())
print(pd.crosstab(df_ch_m0["EngagementLevel"], df_ch_m0["churn"]))



# In[5]:


def train_eval_multiclass(df_raw_in: pd.DataFrame):

    enc = encode_for_model(df_raw_in.copy())
    assert "EngagementLevel" in enc.columns, "Missing EngagementLevel column after encoding"


    X = enc.drop(columns=[c for c in ["PlayerID","EngagementLevel","churn"] if c in enc.columns])
    y = enc["EngagementLevel"].values.astype(int)


    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )


    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    # Models
    models = {
        "Random Forest": RandomForestClassifier(random_state=RANDOM_SEED, class_weight="balanced"),
        "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_SEED),
        "LightGBM": LGBMClassifier(verbose=-1, random_state=RANDOM_SEED, class_weight="balanced"),
        "CatBoost": CatBoostClassifier(verbose=0, random_state=RANDOM_SEED)
    }
    print("Models initialized:", list(models.keys()))


    results = []
    class_names = ["Low","Medium","High"]

    for model_name, model in models.items():
        print(f"\nTraining and evaluating: {model_name}")


        model.fit(X_train_scaled, y_train)

        y_pred = model.predict(X_test_scaled)
        proba_ok = hasattr(model, "predict_proba")
        if proba_ok:
            y_proba = model.predict_proba(X_test_scaled)
        else:

            y_proba = np.zeros((len(y_pred), len(np.unique(y))))
            for i, p in enumerate(y_pred):
                y_proba[i, int(p)] = 1.0


        acc = accuracy_score(y_test, y_pred)
        auc_macro = roc_auc_score(y_test, y_proba, multi_class='ovr', average='macro')


        Y_oh = pd.get_dummies(y_test).values
        pr_macro = float(np.mean([
            average_precision_score(Y_oh[:, i], y_proba[:, i])
            for i in range(y_proba.shape[1])
        ]))


        print(f"\nClassification Report for {model_name}:\n")
        print(classification_report(y_test, y_pred, target_names=class_names, digits=4))


        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(6, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="YlGnBu",
                    xticklabels=class_names, yticklabels=class_names)
        plt.title(f"Confusion Matrix for {model_name}")
        plt.xlabel("Predicted Labels")
        plt.ylabel("True Labels")
        plt.tight_layout()
        plt.show()

        results.append({
            "Model": model_name,
            "Accuracy": acc,
            "AUC (macro-ovr)": auc_macro,
            "PR-AUC (macro)": pr_macro
        })


    results_df = pd.DataFrame(results)\
        .sort_values(by="Accuracy", ascending=False)\
        .reset_index(drop=True)

    print("\nSummary of Model Evaluation:")
    display(results_df)


    best_model_name = results_df.loc[
        results_df['AUC (macro-ovr)'].idxmax(), "Model"
    ]
    print(f"The best model is: {best_model_name}\n")

    best_model = models[best_model_name]
    best_model.fit(X_train_scaled, y_train)

    # Feature importance visualization
    if hasattr(best_model, "feature_importances_"):
        importances = best_model.feature_importances_
        feature_names = X.columns
        sorted_idx = importances.argsort()[::-1]
        colors = plt.cm.YlGnBu_r(np.linspace(0, 1, len(importances)))

        plt.figure(figsize=(10, 6))
        plt.barh(range(len(sorted_idx)), importances[sorted_idx],
                 align='center', color=colors)
        plt.yticks(range(len(sorted_idx)),
                   [feature_names[i] for i in sorted_idx])
        plt.xlabel("Feature Importance")
        plt.title(f"Feature Importances for {best_model_name}")
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.show()
    else:
        print(f"{best_model_name} does not support feature importances.")



train_eval_multiclass(df_raw)



# In[6]:


def make_models_for_task(is_binary: bool, class_weight=None) -> Dict[str, object]:
    return {
        "Random Forest": RandomForestClassifier(random_state=RANDOM_SEED, class_weight=class_weight),
        "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_SEED),
        "LightGBM": LGBMClassifier(random_state=RANDOM_SEED, class_weight=class_weight, verbose=-1),
        "CatBoost": CatBoostClassifier(
            random_state=RANDOM_SEED,
            verbose=0,
            loss_function="Logloss" if is_binary else "MultiClass"
        ),
    }


def plot_binary_curves_inline(y_true, y_proba, title_prefix=""):
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    plt.figure()
    plt.plot(fpr, tpr, label="ROC")
    plt.plot([0, 1], [0, 1], '--')
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.title(f"{title_prefix} | ROC")
    plt.tight_layout()
    plt.show()

    prec, rec, _ = precision_recall_curve(y_true, y_proba)
    plt.figure()
    plt.plot(rec, prec, label="PR")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"{title_prefix} | PR")
    plt.tight_layout()
    plt.show()


def train_eval_binary(df_in: pd.DataFrame, setting_name: str):

    enc_in = encode_for_model(df_in.copy())
    assert "churn" in enc_in.columns, "Input df does not contain 'churn' column"

    X = enc_in.drop(columns=[c for c in ["PlayerID", "EngagementLevel", "churn"] if c in enc_in.columns])
    y = enc_in["churn"].values.astype(int)

    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )
    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(Xtr)
    Xte_s = scaler.transform(Xte)

    models = make_models_for_task(is_binary=True, class_weight="balanced")
    print(f"\n==== [Churn binary classification | {setting_name}] 4-model comparison ====\n")

    results = []
    for model_name, model in models.items():
        print(f"Training and evaluating: {model_name}")
        model.fit(Xtr_s, ytr)

        y_pred = model.predict(Xte_s)
        proba = (
            model.predict_proba(Xte_s)[:, 1]
            if hasattr(model, "predict_proba")
            else y_pred.astype(float)
        )

        acc = accuracy_score(yte, y_pred)
        auc = roc_auc_score(yte, proba)
        pr_auc = average_precision_score(yte, proba)

        print(f"\nClassification Report for {model_name}:\n")
        print(classification_report(yte, y_pred, digits=4))

        cm = confusion_matrix(yte, y_pred)
        plt.figure(figsize=(6, 4))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="YlGnBu",
            xticklabels=["No Churn", "Churn"],
            yticklabels=["No Churn", "Churn"],
        )
        plt.title(f"Confusion Matrix for {model_name}")
        plt.xlabel("Predicted Labels")
        plt.ylabel("True Labels")
        plt.tight_layout()
        plt.show()

        plot_binary_curves_inline(yte, proba, title_prefix=f"{setting_name} | {model_name}")

        results.append({
            "Model": model_name,
            "Accuracy": acc,
            "ROC-AUC": auc,
            "PR-AUC": pr_auc,
        })

    results_df = (
        pd.DataFrame(results)
        .sort_values(by="Accuracy", ascending=False)
        .reset_index(drop=True)
    )
    print("\nSummary of Model Evaluation:")
    display(results_df)

    best_model_name = results_df.loc[results_df["ROC-AUC"].idxmax(), "Model"]
    print(f"The best model is: {best_model_name}\n")

    best_model = models[best_model_name]
    best_model.fit(Xtr_s, ytr)

    if hasattr(best_model, "feature_importances_"):
        importances = best_model.feature_importances_
        feature_names = X.columns
        sorted_idx = importances.argsort()[::-1]
        colors = plt.cm.YlGnBu_r(np.linspace(0, 1, len(importances)))

        plt.figure(figsize=(10, 6))
        plt.barh(range(len(sorted_idx)), importances[sorted_idx],
                 align="center", color=colors)
        plt.yticks(range(len(sorted_idx)),
                   [feature_names[i] for i in sorted_idx])
        plt.xlabel("Feature Importance")
        plt.title(f"Feature Importances for {best_model_name} (Churn: {setting_name})")
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.show()
    else:
        print(f"{best_model_name} does not support feature importances.")



train_eval_binary(df_ch_drop, "drop_medium")
train_eval_binary(df_ch_m0,   "medium_to_0")



# In[7]:


from IPython.display import display  

def _safe_display_df(df, title=None, head_n=None):
    if title:
        print(title)
    try:
        if head_n is not None:
            display(df.head(head_n))
            print(df.head(head_n).to_string(index=True))
        else:
            display(df)
            print(df.to_string(index=True))
    except Exception:
        print(df.head(head_n) if head_n else df)


def _scale_for_clustering(df_enc: pd.DataFrame,
                          feature_cols: List[str]) -> Tuple[np.ndarray, List[str], StandardScaler]:
    cols = [c for c in feature_cols if c in df_enc.columns]
    if len(cols) == 0:
        raise ValueError(
            f"[Clustering] No usable features found. "
            f"Check whether BEHAVIOR_FEATURES match encoded column names. "
            f"Available columns: {list(df_enc.columns)[:20]}..."
        )
    X = df_enc[cols].values
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    return Xs, cols, scaler


def search_kmeans_gmm(
    df_enc: pd.DataFrame,
    feature_cols: List[str],
    k_range: range = range(2, 9),
    method: str = "kmeans"
) -> Dict[int, Dict[str, float]]:
    Xs, cols, _ = _scale_for_clustering(df_enc, feature_cols)
    results = {}

    for k in k_range:
        if method == "kmeans":
            model = KMeans(n_clusters=k, random_state=RANDOM_SEED, n_init=10)
            labels = model.fit_predict(Xs)
            inertia = model.inertia_
            sil = silhouette_score(Xs, labels)
            results[k] = {"inertia": float(inertia), "silhouette": float(sil)}
        else:
            model = GaussianMixture(
                n_components=k,
                covariance_type="full",
                random_state=RANDOM_SEED,
            )
            labels = model.fit_predict(Xs)
            sil = silhouette_score(Xs, labels)
            results[k] = {"silhouette": float(sil)}

    if method == "kmeans":
        print(
            f"[{method}] k -> (inertia, silhouette):",
            {k: (round(v["inertia"], 2), round(v["silhouette"], 4))
             for k, v in results.items()}
        )
    else:
        print(
            f"[{method}] k -> silhouette:",
            {k: round(v["silhouette"], 4) for k, v in results.items()}
        )

    return results


def pick_best_k(results: Dict[int, Dict[str, float]],
                metric: str = "silhouette") -> int:
    best = max(results.items(), key=lambda kv: kv[1][metric])[0]
    print(f"[Select k] Best k based on {metric} =", best)
    return best


def fit_cluster(df_enc: pd.DataFrame,
                feature_cols: List[str],
                k: int,
                method: str = "kmeans"):
    Xs, cols, scaler = _scale_for_clustering(df_enc, feature_cols)

    if method == "kmeans":
        model = KMeans(
            n_clusters=k,
            random_state=RANDOM_SEED,
            n_init=10
        )
        labels = model.fit_predict(Xs)
        extra = {"inertia": float(model.inertia_)}
    else:
        model = GaussianMixture(
            n_components=k,
            covariance_type="full",
            random_state=RANDOM_SEED,
        )
        labels = model.fit_predict(Xs)
        extra = {}

    sil = silhouette_score(Xs, labels)
    print(
        f"[{method}] k={k} silhouette={sil:.4f}",
        (" | inertia=" + str(round(extra["inertia"], 2))
         if "inertia" in extra else "")
    )

    return labels, model, scaler, cols, {"silhouette": float(sil), **extra}



# In[8]:


def plot_embedding(X_scaled: np.ndarray, labels: np.ndarray, title: str = "Embedding", churn: Optional[np.ndarray]=None):
    if UMAP_AVAILABLE:
        reducer = umap.UMAP(random_state=RANDOM_SEED)
        emb = reducer.fit_transform(X_scaled)
        label_txt = "UMAP"
    else:
        emb = TSNE(n_components=2, random_state=RANDOM_SEED, init="pca", perplexity=30).fit_transform(X_scaled)
        label_txt = "t-SNE"

    plt.figure(figsize=(6.2,5.2))
    if churn is None:
        sns.scatterplot(x=emb[:,0], y=emb[:,1], hue=labels, palette="Set2", s=12, linewidth=0)
        plt.legend(title="Cluster", bbox_to_anchor=(1.02,1), loc="upper left")
    else:
        sns.scatterplot(x=emb[:,0], y=emb[:,1], hue=labels, style=churn,
                        palette="Set2", s=14, linewidth=0)
        plt.legend(bbox_to_anchor=(1.02,1), loc="upper left")
    plt.title(f"{title} ({label_txt})")
    plt.tight_layout()
    plt.show()



# In[9]:


def cluster_profile_table(df_original: pd.DataFrame, df_enc: pd.DataFrame,
                          labels: np.ndarray, feature_cols: List[str],
                          churn_col: Optional[str] = None) -> pd.DataFrame:
    tmp = df_enc.copy()
    tmp["_cluster"] = labels
    group = tmp.groupby("_cluster")
    prof = group[feature_cols].mean()
    prof["count"] = group.size()


    if churn_col is not None and churn_col in df_original.columns:
        churn_rate = df_original.loc[tmp.index].groupby(tmp["_cluster"])[churn_col].mean()
        prof["churn_rate"] = churn_rate
    elif "EngagementLevel" in df_original.columns:
        if df_original["EngagementLevel"].dtype == "O":
            y_hi = (df_original["EngagementLevel"] == "High").astype(int)
        else:
            y_hi = (df_original["EngagementLevel"] == 2).astype(int)
        hi_rate = y_hi.loc[tmp.index].groupby(tmp["_cluster"]).mean()
        prof["high_eng_rate"] = hi_rate

    prof = prof.sort_values("count", ascending=False)

    _safe_display_df(prof, title="[Cluster Profile] Per-cluster feature means, size, and rates")
    return prof


def plot_cluster_feature_bars(profile_df: pd.DataFrame, top_k: int = 10):
    cols_to_show = [c for c in profile_df.columns if c not in ("count", "churn_rate", "high_eng_rate")]
    top_k = min(top_k, len(cols_to_show))
    for cluster_id, row in profile_df.iterrows():
        plt.figure(figsize=(7, 3.8))
        vals = row[cols_to_show].sort_values(ascending=False)[:top_k]
        sns.barplot(x=vals.values, y=vals.index, orient="h")
        ttl = f"Cluster {cluster_id} | count={int(row['count'])}"
        if "churn_rate" in row.index:
            ttl += f" | churn={row['churn_rate']:.2f}"
        if "high_eng_rate" in row.index:
            ttl += f" | high_eng={row['high_eng_rate']:.2f}"
        plt.title(ttl)
        plt.tight_layout()
        plt.show()



# In[10]:


def within_cluster_binary_modeling(
    df_with_churn: pd.DataFrame, df_enc: pd.DataFrame, labels: np.ndarray,
    features: List[str], churn_col: str = "churn"
):
    from sklearn.linear_model import LogisticRegression
    X_all = df_enc[features].values
    y_all = df_with_churn[churn_col].values.astype(int)

    results = []
    for cl in np.unique(labels):
        idx = (labels == cl)
        Xc, yc = X_all[idx], y_all[idx]
        if len(np.unique(yc)) < 2 or len(yc) < 100:
            results.append({
                "cluster": int(cl),
                "n": int(len(yc)),
                "auc": np.nan,
                "pr_auc": np.nan,
                "f1": np.nan
            })
            continue

        Xtr, Xte, ytr, yte = train_test_split(
            Xc, yc,
            test_size=0.25,
            random_state=RANDOM_SEED,
            stratify=yc
        )
        scaler = StandardScaler()
        Xtr_s = scaler.fit_transform(Xtr)
        Xte_s = scaler.transform(Xte)

        clf = LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_SEED
        )
        clf.fit(Xtr_s, ytr)
        proba = clf.predict_proba(Xte_s)[:, 1]
        pred = (proba >= 0.5).astype(int)

        auc = roc_auc_score(yte, proba)
        pr  = average_precision_score(yte, proba)
        f1  = f1_score(yte, pred)

        results.append({
            "cluster": int(cl),
            "n": int(len(yc)),
            "auc": round(auc, 4),
            "pr_auc": round(pr, 4),
            "f1": round(f1, 4)
        })

    res_df = pd.DataFrame(results).sort_values(["auc", "pr_auc"], ascending=False)
    print("\n[Within-Cluster Logistic] Performance comparison:")
    _safe_display_df(res_df)
    return res_df


# In[11]:


enc_all = encode_for_model(df_raw)
feat_cols_behavior = [c for c in BEHAVIOR_FEATURES if c in enc_all.columns]
print("[Check] Behavioral features used for clustering:", feat_cols_behavior)

res_kmeans = search_kmeans_gmm(enc_all, feat_cols_behavior, k_range=range(2,9), method="kmeans")
res_gmm    = search_kmeans_gmm(enc_all, feat_cols_behavior, k_range=range(2,9), method="gmm")

best_k_km  = pick_best_k(res_kmeans, "silhouette")
labels_km, model_km, scaler_km, cols_used, metrics_km = fit_cluster(enc_all, feat_cols_behavior, best_k_km, method="kmeans")
Xs_km = scaler_km.transform(enc_all[cols_used].values)
plot_embedding(Xs_km, labels_km, title=f"Behavior Clusters (KMeans={best_k_km})")

profile_mc = cluster_profile_table(
    df_original=df_raw,
    df_enc=enc_all,
    labels=labels_km,
    feature_cols=cols_used,
    churn_col=None
)
plot_cluster_feature_bars(profile_mc, top_k=10)


df_bin = make_churn_medium_to(df_raw, to_label=0)
enc_bin = encode_for_model(df_bin)

res_kmeans_bin = search_kmeans_gmm(enc_bin, feat_cols_behavior, k_range=range(2,9), method="kmeans")
best_k_bin = pick_best_k(res_kmeans_bin, "silhouette")
labels_bin, model_bin, scaler_bin, cols_used_bin, metrics_bin = fit_cluster(
    enc_bin,
    feat_cols_behavior,
    best_k_bin,
    method="kmeans"
)
Xs_bin = scaler_bin.transform(enc_bin[cols_used_bin].values)

plot_embedding(
    Xs_bin,
    labels_bin,
    title=f"Behavior Clusters + Churn (KMeans={best_k_bin})",
    churn=df_bin["churn"].values
)

profile_bin = cluster_profile_table(
    df_original=df_bin,
    df_enc=enc_bin,
    labels=labels_bin,
    feature_cols=cols_used_bin,
    churn_col="churn"
)
plot_cluster_feature_bars(profile_bin, top_k=10)

_ = within_cluster_binary_modeling(
    df_with_churn=df_bin,
    df_enc=enc_bin,
    labels=labels_bin,
    features=cols_used_bin,
    churn_col="churn"
)


# In[ ]:





# In[ ]:





# In[ ]:




