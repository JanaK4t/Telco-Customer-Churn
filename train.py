from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data_prep import (
    build_preprocessor,
    clean_data,
    ingenieria_req,
    load_data,
    prepare_datasets,
)


def ensure_binary_target(y: pd.Series) -> pd.Series:
    if y.dtype == object or str(y.dtype) in ("category", "string"):
        y = y.map({"No": 0, "Yes": 1, 0: 0, 1: 1})
    return y.astype(int)


def best_f1_threshold(y_true, y_proba):
    from sklearn.metrics import precision_recall_curve
    prec, rec, thr = precision_recall_curve(y_true, y_proba)
    f1s = 2 * prec * rec / (prec + rec + 1e-12)
    idx = int(np.argmax(f1s[:-1]))
    return float(thr[idx]), float(f1s[idx])


def best_accuracy_threshold(y_true, y_proba, min_recall=0.60):
    mejor = None
    for u in np.arange(0.10, 0.71, 0.01):
        y_pred = (y_proba >= u).astype(int)
        acc = accuracy_score(y_true, y_pred)
        rec = recall_score(y_true, y_pred)
        if rec >= min_recall and (mejor is None or acc > mejor["acc"]):
            mejor = {"u": round(float(u), 2), "acc": acc, "rec": rec}
    return mejor


# Evaluación

def evaluate_model(
    name: str,
    estimator,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    cv_f1: float | None = None,
    umbral: float = 0.50,
) -> dict:
    proba = estimator.predict_proba(X_test)[:, 1]
    y_pred = (proba >= umbral).astype(int)

    metrics = {
        "modelo": name,
        "umbral": umbral,
        "cv_f1": round(cv_f1, 4) if cv_f1 is not None else np.nan,
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_test, y_pred, zero_division=0), 4),
    }

    if len(np.unique(y_test)) < 2:
        metrics["roc_auc"] = np.nan
        metrics["pr_auc"] = np.nan
        metrics["f1_opt"] = np.nan
        metrics["thr_opt"] = np.nan
    else:
        metrics["roc_auc"] = round(roc_auc_score(y_test, proba), 4)
        metrics["pr_auc"] = round(average_precision_score(y_test, proba), 4)
        thr_opt, f1_opt = best_f1_threshold(y_test, proba)
        metrics["f1_opt"] = round(f1_opt, 4)
        metrics["thr_opt"] = round(thr_opt, 3)

    print(f"\n--- {name} (umbral={umbral}) ---")
    print(
        f"CV-F1: {metrics['cv_f1']} | Acc: {metrics['accuracy']} | "
        f"Prec: {metrics['precision']} | Rec: {metrics['recall']} | "
        f"F1: {metrics['f1']} | ROC-AUC: {metrics['roc_auc']} | "
        f"PR-AUC: {metrics['pr_auc']} | F1@opt: {metrics['f1_opt']} "
        f"(thr={metrics['thr_opt']})"
    )
    print(classification_report(y_test, y_pred, digits=4))

    return metrics


# Regresión Logística

def train_logistic_models(X_train, y_train, make_preprocessor, cv):
    pipe_lr_base = Pipeline([
        ("prep", make_preprocessor()),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    cv_scores_base = cross_val_score(
        pipe_lr_base, X_train, y_train, cv=cv, scoring="f1", n_jobs=-1
    )
    pipe_lr_base.fit(X_train, y_train)

    grid_lr = GridSearchCV(
        estimator=Pipeline([
            ("prep", make_preprocessor()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]),
        param_grid={
            "clf__C": [0.01, 0.1, 1.0, 10.0, 100.0],
            "clf__solver": ["lbfgs", "liblinear"],
            "clf__class_weight": [None, "balanced"],
        },
        cv=cv,
        scoring="f1",
        n_jobs=-1,
        refit=True,
    )
    grid_lr.fit(X_train, y_train)

    best_C = grid_lr.best_params_["clf__C"]
    refined_Cs = sorted({round(best_C / 10, 6), round(best_C / 3, 6),
                         best_C, round(best_C * 3, 6), round(best_C * 10, 6)})
    grid_lr_ref = GridSearchCV(
        estimator=Pipeline([
            ("prep", make_preprocessor()),
            ("clf", LogisticRegression(max_iter=2000, random_state=42)),
        ]),
        param_grid={
            "clf__C": refined_Cs,
            "clf__class_weight": [None, "balanced"],
            "clf__solver": ["lbfgs"],
        },
        cv=cv,
        scoring="f1",
        n_jobs=-1,
        refit=True,
    )
    grid_lr_ref.fit(X_train, y_train)

    print("\n[LR] Mejores params (grid amplio):", grid_lr.best_params_)
    print(f"[LR] Mejor F1 CV (grid amplio): {grid_lr.best_score_:.4f}")
    print(f"[LR] C refinados alrededor de {best_C}: {refined_Cs}")
    print("[LR] Mejores params (grid refinado):", grid_lr_ref.best_params_)
    print(f"[LR] Mejor F1 CV (grid refinado): {grid_lr_ref.best_score_:.4f}")

    return {
        "LR_Base":     (pipe_lr_base,               cv_scores_base.mean()),
        "LR_Grid":     (grid_lr.best_estimator_,    grid_lr.best_score_),
        "LR_Refinado": (grid_lr_ref.best_estimator_, grid_lr_ref.best_score_),
    }


# Random Forest

def train_rf_models(X_train, y_train, make_preprocessor, cv):
    pipe_rf_base = Pipeline([
        ("prep", make_preprocessor()),
        ("clf", RandomForestClassifier(random_state=42, n_jobs=1)),
    ])
    cv_scores_base = cross_val_score(
        pipe_rf_base, X_train, y_train, cv=cv, scoring="f1", n_jobs=-1
    )
    pipe_rf_base.fit(X_train, y_train)

    param_dist_rf = {
        "clf__n_estimators": [150, 250, 350],
        "clf__max_depth": [6, 8, 10, 14, None],
        "clf__min_samples_split": [2, 5, 10],
        "clf__min_samples_leaf": [2, 4, 8, 12],
        "clf__max_features": ["sqrt", "log2"],
        "clf__class_weight": [None, "balanced"],
    }
    search_rf = RandomizedSearchCV(
        estimator=Pipeline([
            ("prep", make_preprocessor()),
            ("clf", RandomForestClassifier(random_state=42, n_jobs=1)),
        ]),
        param_distributions=param_dist_rf,
        n_iter=50,
        cv=cv,
        scoring="f1",
        random_state=42,
        n_jobs=-1,
        refit=True,
    )
    search_rf.fit(X_train, y_train)

    print("\n[RF] Mejores params (random):", search_rf.best_params_)
    print(f"[RF] Mejor F1 CV (random): {search_rf.best_score_:.4f}")

    return {
        "RF_Base":   (pipe_rf_base,               cv_scores_base.mean()),
        "RF_Random": (search_rf.best_estimator_,  search_rf.best_score_),
    }


# Gradient Boosting (HGB + XGB opcional)

def train_gb_models(X_train, y_train, make_preprocessor, cv):
    models = {}

    hgb_base = Pipeline([
        ("prep", make_preprocessor()),
        ("clf", HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, random_state=42,
        )),
    ])
    cv_scores_hgb = cross_val_score(
        hgb_base, X_train, y_train, cv=cv, scoring="f1", n_jobs=-1
    )
    hgb_base.fit(X_train, y_train)

    search_hgb = RandomizedSearchCV(
        estimator=Pipeline([
            ("prep", make_preprocessor()),
            ("clf", HistGradientBoostingClassifier(random_state=42)),
        ]),
        param_distributions={
            "clf__max_iter": [200, 300, 500],
            "clf__learning_rate": [0.03, 0.05, 0.1],
            "clf__max_depth": [None, 6, 10],
            "clf__min_samples_leaf": [10, 20, 40],
            "clf__l2_regularization": [0.0, 0.1, 1.0],
            "clf__class_weight": [None, "balanced"],
        },
        n_iter=30,
        cv=cv,
        scoring="f1",
        random_state=42,
        n_jobs=-1,
        refit=True,
    )
    search_hgb.fit(X_train, y_train)

    print("\n[HGB] Mejores params (random):", search_hgb.best_params_)
    print(f"[HGB] Mejor F1 CV (random): {search_hgb.best_score_:.4f}")

    models["HGB_Base"]   = (hgb_base,                 cv_scores_hgb.mean())
    models["HGB_Random"] = (search_hgb.best_estimator_, search_hgb.best_score_)

    try:
        from xgboost import XGBClassifier
        scale = (y_train == 0).sum() / max((y_train == 1).sum(), 1)

        xgb_base = Pipeline([
            ("prep", make_preprocessor()),
            ("clf", XGBClassifier(
                n_estimators=300, learning_rate=0.05, max_depth=4,
                scale_pos_weight=scale, eval_metric="logloss",
                random_state=42, n_jobs=1, verbosity=0,
            )),
        ])
        cv_scores_xgb = cross_val_score(
            xgb_base, X_train, y_train, cv=cv, scoring="f1", n_jobs=-1
        )
        xgb_base.fit(X_train, y_train)

        search_xgb = RandomizedSearchCV(
            estimator=Pipeline([
                ("prep", make_preprocessor()),
                ("clf", XGBClassifier(
                    eval_metric="logloss", random_state=42,
                    n_jobs=1, verbosity=0,
                )),
            ]),
            param_distributions={
                "clf__n_estimators": [200, 300, 500],
                "clf__learning_rate": [0.03, 0.05, 0.1],
                "clf__max_depth": [3, 4, 6, 8],
                "clf__subsample": [0.7, 0.85, 1.0],
                "clf__colsample_bytree": [0.7, 0.85, 1.0],
                "clf__scale_pos_weight": [1.0, scale, scale * 1.5],
            },
            n_iter=30,
            cv=cv,
            scoring="f1",
            random_state=42,
            n_jobs=-1,
            refit=True,
        )
        search_xgb.fit(X_train, y_train)

        print("\n[XGB] Mejores params (random):", search_xgb.best_params_)
        print(f"[XGB] Mejor F1 CV (random): {search_xgb.best_score_:.4f}")

        models["XGB_Base"]   = (xgb_base,                 cv_scores_xgb.mean())
        models["XGB_Random"] = (search_xgb.best_estimator_, search_xgb.best_score_)
    except ImportError:
        print("\n[XGB] xgboost no instalado, se omite.")

    return models


# KMeans

def fit_kmeans_segmenter(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    kmeans_cols: tuple[str, ...] = ("tenure", "MonthlyCharges"),
    n_clusters: int = 3,
    random_state: int = 42,
):
    missing = [c for c in kmeans_cols if c not in X_train.columns]
    if missing:
        raise ValueError(f"Faltan columnas para KMeans: {missing}")

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train[list(kmeans_cols)])
    X_te_s = scaler.transform(X_test[list(kmeans_cols)])

    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    kmeans.fit(X_tr_s)

    X_train_out = X_train.copy()
    X_test_out = X_test.copy()
    X_train_out["cluster"] = kmeans.predict(X_tr_s).astype(str)
    X_test_out["cluster"] = kmeans.predict(X_te_s).astype(str)

    return X_train_out, X_test_out, kmeans, scaler


def build_and_train_models(X_train, y_train, make_preprocessor, cv) -> dict:
    models = {}
    models.update(train_logistic_models(X_train, y_train, make_preprocessor, cv))
    models.update(train_rf_models(X_train, y_train, make_preprocessor, cv))
    models.update(train_gb_models(X_train, y_train, make_preprocessor, cv))
    return models


def main():
   
    data_path = "data/raw/Telco_Customer_Churn_Dataset.csv"
    models_dir = Path("models")
    models_dir.mkdir(parents=True, exist_ok=True)

    df_raw = load_data(data_path)
    df_clean = clean_data(df_raw)
    df_feat = ingenieria_req(df_clean)

    X_train, X_test, y_train, y_test = prepare_datasets(df_feat, encode=False)
    y_train = ensure_binary_target(y_train)
    y_test = ensure_binary_target(y_test)

    X_train, X_test, kmeans_model, kmeans_scaler = fit_kmeans_segmenter(
        X_train, X_test
    )
    joblib.dump(kmeans_model, models_dir / "modelo_churn_kmeans.pkl")
    joblib.dump(kmeans_scaler, models_dir / "scaler_kmeans.pkl")

    def make_preprocessor():
        return build_preprocessor(X_train)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Entrenamiento
    all_models = build_and_train_models(X_train, y_train, make_preprocessor, cv)

    umbrales_por_modelo = {}
    if "LR_Base" in all_models:
        est_lr_base, _ = all_models["LR_Base"]
        proba_lr_base = est_lr_base.predict_proba(X_test)[:, 1]
        mejor = best_accuracy_threshold(y_test, proba_lr_base, min_recall=0.60)
        if mejor:
            umbrales_por_modelo["LR_Base"] = mejor["u"]
            print(
                f"\n[LR_Base] Umbral óptimo (acc con recall>={0.60}): "
                f"{mejor['u']:.2f} | acc={mejor['acc']:.4f} | "
                f"recall={mejor['rec']:.4f}"
            )
        else:
            print("\n[LR_Base] No se encontró umbral con recall >= 0.60. "
                  "Se usará 0.50.")

    results = []
    fitted = {}
    for name, (est, cv_f1) in all_models.items():
        umbral = umbrales_por_modelo.get(name, 0.50)
        results.append(
            evaluate_model(name, est, X_test, y_test, cv_f1=cv_f1, umbral=umbral)
        )
        fitted[name] = est

    metrics_by_model = {row["modelo"]: row for row in results}

    # Resumen ordenado por accuracy
    summary_df = pd.DataFrame(results).sort_values(by="accuracy", ascending=False)
    metric_cols = ["cv_f1", "accuracy", "precision", "recall", "f1",
                   "roc_auc", "pr_auc"]
    summary_df = summary_df.drop_duplicates(subset=metric_cols, keep="first")

    print("\n=== Resumen comparativo en Test (ordenado por ACCURACY) ===")
    print(summary_df.to_string(index=False))

    print("\n=== Resumen comparativo en Test (ordenado por F1) ===")
    print(summary_df.sort_values(by="f1", ascending=False).to_string(index=False))

    if "LR_Base" in fitted:
        print("\n=== Trade-off accuracy/recall — LR_Base ===")
        proba = fitted["LR_Base"].predict_proba(X_test)[:, 1]
        filas = []
        for u in [0.30, 0.35, 0.38, 0.40, 0.45, 0.50]:
            y_pred = (proba >= u).astype(int)
            filas.append({
                "umbral": u,
                "accuracy": round(accuracy_score(y_test, y_pred), 4),
                "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
                "recall": round(recall_score(y_test, y_pred), 4),
                "f1": round(f1_score(y_test, y_pred, zero_division=0), 4),
            })
        tradeoff_df = pd.DataFrame(filas)
        print(tradeoff_df.to_string(index=False))
        tradeoff_df.to_csv(models_dir / "tradeoff_LR_Base.csv", index=False)

    best_lr = max([k for k in fitted if k.startswith("LR")],
                  key=lambda k: metrics_by_model[k]["accuracy"])
    best_rf = max([k for k in fitted if k.startswith("RF")],
                  key=lambda k: metrics_by_model[k]["accuracy"])
    gb_candidates = [k for k in fitted if k.startswith(("HGB", "XGB"))]
    best_gb = (max(gb_candidates, key=lambda k: metrics_by_model[k]["accuracy"])
               if gb_candidates else None)

    joblib.dump(fitted[best_lr], models_dir / f"modelo_churn_lr__{best_lr}.pkl")
    joblib.dump(fitted[best_rf], models_dir / f"modelo_churn_rf__{best_rf}.pkl")
    if best_gb:
        joblib.dump(fitted[best_gb], models_dir / f"modelo_churn_gb__{best_gb}.pkl")

    MIN_RECALL = 0.60
    candidatos_finales = {
        k: v for k, v in metrics_by_model.items()
        if v["recall"] >= MIN_RECALL
    }

    if candidatos_finales:
        best_global = max(
            candidatos_finales,
            key=lambda k: candidatos_finales[k]["accuracy"],
        )
        print(
            f"\n[Criterio] Modelos con recall >= {MIN_RECALL}: "
            f"{list(candidatos_finales.keys())}"
        )
        print(
            f"[Criterio] Ganador por accuracy entre ellos: {best_global} "
            f"(accuracy={metrics_by_model[best_global]['accuracy']:.4f}, "
            f"recall={metrics_by_model[best_global]['recall']:.4f})"
        )
    else:
        best_global = max(fitted, key=lambda k: metrics_by_model[k]["accuracy"])
        print(
            f"\n[Warning] Ningún modelo con recall >= {MIN_RECALL}. "
            f"Se elige por accuracy pura: {best_global} "
            f"(accuracy={metrics_by_model[best_global]['accuracy']:.4f}, "
            f"recall={metrics_by_model[best_global]['recall']:.4f})"
        )

    umbral_final = umbrales_por_modelo.get(best_global, 0.50)
    joblib.dump(
        {
            "model": fitted[best_global],
            "threshold": umbral_final,
            "features": list(X_train.columns),
            "metrics": metrics_by_model[best_global],
            "name": best_global,
            "version": "2.0",
        },
        models_dir / "modelo_churn_final.pkl",
    )

    summary_df.to_csv(models_dir / "resumen_modelos.csv", index=False)

    print(f"\nMejor LR (accuracy): {best_lr}")
    print(f"Mejor RF (accuracy): {best_rf}")
    if best_gb:
        print(f"Mejor GB (accuracy): {best_gb}")
    print(f"Mejor global: {best_global}")
    print(f"Umbral aplicado a {best_global}: {umbral_final}")
    print("Modelos guardados en 'models/'.")

    

if __name__ == "__main__":
    main()