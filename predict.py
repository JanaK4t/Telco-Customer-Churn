from pathlib import Path
import numpy as np
import joblib
import pandas as pd

from data_prep import clean_data, ingenieria_req, load_data

BASE = Path(__file__).resolve().parents[1]  


def main():
    print("Iniciando motor de predicción...")

    df_raw = load_data(BASE / "data/raw/Telco_Customer_Churn_Dataset.csv")
    muestra = df_raw.head(5).copy()

    df_prep = clean_data(muestra)
    muestra_original = df_prep[
        ["gender", "tenure", "Contract", "MonthlyCharges"]
    ].copy()

    df_prep = ingenieria_req(df_prep)
    if "Churn" in df_prep.columns:
        df_prep = df_prep.drop(columns=["Churn"])

    artefacto = joblib.load(BASE / "models/modelo_churn_final.pkl")
    modelo = artefacto["model"]
    umbral = artefacto["threshold"]
    features_esperadas = artefacto["features"]

    print(f"Modelo: {artefacto['name']}  |  Umbral: {umbral}  |  "
          f"Versión: {artefacto.get('version', '?')}")

    if "cluster" in features_esperadas:
        modelo_kmeans = joblib.load(BASE / "models/modelo_churn_kmeans.pkl")
        scaler_kmeans = joblib.load(BASE / "models/scaler_kmeans.pkl")

        kmeans_features = scaler_kmeans.transform(
            df_prep[["tenure", "MonthlyCharges"]]
        )
        df_prep["cluster"] = modelo_kmeans.predict(kmeans_features).astype(str)
        print(f"KMeans aplicado: {df_prep['cluster'].value_counts().to_dict()}")
    else:
        print("KMeans no aplicado (el modelo no espera 'cluster').")

    faltantes = [c for c in features_esperadas if c not in df_prep.columns]
    if faltantes:
        raise ValueError(f"Faltan columnas para el modelo: {faltantes}")

    clusters_para_salida = (
        df_prep["cluster"].values if "cluster" in df_prep.columns else None
    )

    df_prep = df_prep[features_esperadas]

    proba = modelo.predict_proba(df_prep)[:, 1]
    predicciones = (proba >= umbral).astype(int)

    resultados = muestra_original.copy()
    if clusters_para_salida is not None:
        resultados["cluster"] = clusters_para_salida
    resultados["Prediccion_Churn"] = ["Sí" if p == 1 else "No" for p in predicciones]
    resultados["Probabilidad_Fuga (%)"] = (proba * 100).round(2)
    resultados["Umbral_Aplicado"] = umbral

    print("\nPredicciones generadas con éxito:")
    print(resultados.to_string(index=False))

    print(f"\nResumen:")
    print(f"  Modelo usado:             {artefacto['name']}")
    print(f"  Clientes evaluados:       {len(predicciones)}")
    print(f"  Predichos como churn:     {predicciones.sum()} "
          f"({predicciones.mean()*100:.1f}%)")
    print(f"  Probabilidad media fuga:  {proba.mean()*100:.2f}%")
    print(f"  Umbral aplicado:          {umbral}")


    coefs = modelo.named_steps["clf"].coef_[0]
    feature_names = modelo.named_steps["prep"].get_feature_names_out()

    X_transformed = modelo.named_steps["prep"].transform(df_prep)
    contribuciones = X_transformed[0] * coefs
    top_5 = np.argsort(np.abs(contribuciones))[-5:][::-1]

    print("\nTop 5 features que más influyen en el cliente 1:")
    for idx in top_5:
        print(f"  {feature_names[idx]}: {contribuciones[idx]:+.3f}")


if __name__ == "__main__":
    main()