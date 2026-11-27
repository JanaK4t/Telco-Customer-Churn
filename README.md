## 1. Definición de Negocio, Objetivos y KPIs

### Problema de negocio
La alta tasa de cancelación (*churn*) de clientes en la industria de telecomunicaciones genera pérdidas recurrentes de ingresos y debilita la posición competitiva de la empresa. En este sector, se ha demostrado que captar un cliente nuevo es considerablemente más costoso (en términos de marketing, ventas y costos de incorporación) que retener a uno actual. 

El problema principal radica en que la empresa suele detectar la marcha del cliente tarde (cuando ya ha solicitado la baja del servicio), lo que imposibilita cualquier acción de contraoferta o retención oportuna.

### Objetivo del proyecto
El objetivo del proyecto es desarrollar, evaluar e implementar un modelo predictivo de Machine Learning capaz de identificar con antelación a los clientes con alta probabilidad de abandonar el servicio. Esto permitirá al departamento comercial y de atención al cliente anticiparse y desplegar campañas de retención preventivas y focalizadas (tales como descuentos segmentados, mejoras de planes o soporte técnico prioritario).

### KPIs (Indicadores Clave de Desempeño)
Para medir el éxito tanto técnico como financiero de la solución, se han definido los siguientes indicadores:

* **Tasa de Churn Global (Negocio):** 
  * *Definición:* Porcentaje actual de clientes que cancelan el servicio en un periodo determinado. 
  * *Propósito:* Establecer la baseline del problema antes de aplicar el modelo.
* **Recall y Precision / F1-Score (Técnico):** 
  * *Definición:* Métricas de evaluación del modelo de clasificación.
  * *Propósito:* Equilibrar los falsos positivos frente a los falsos negativos. Se priorizará el recall para asegurar la mayor captura posible de clientes en riesgo.
* **ROI de la Campaña de Retención (Financiero):** 
  * *Definición:* Retorno de inversión estimado al comparar el costo de las ofertas de retención aplicadas mediante el modelo frente a las campañas masivas a ciegas o la pérdida directa de ingresos por cada cliente fugado.
 
### Descripción Fuentes de Datos utilizadas
Para este proyecto se usó el Dataset Telco Customer Churn, este consta de una lista de 7043 clientes de una empresa de telecomunicaciones, este cuenta con la variable objetivo churn, la cual es nuestro trabajo predecir mediante una solución de Machine Learning.

## 2. Preparación y Análisis Exploratorio de Datos (EDA)

### Auditoría de Calidad y Limpieza de Datos
* **Transformación de Variables:** La variable objetivo `Churn` fue mapeada a valores binarios, y se aplicó codificación *One-Hot Encoding* para transformar las variables categóricas en estructuras numéricas aptas para los algoritmos de Machine Learning, además la columna  `TotalCharges` fue transformada de objeto a integer.
* **Valores Nulos y Duplicados:** Se verificó la presencia de nulos y duplicados, ambos tipos de datos fueron eliminados del Dataset.

### Hallazgos del Análisis Exploratorio (EDA)
* **Desbalance de Clases:** El análisis de la distribución de la variable objetivo muestra una proporción menor de clientes que cancelan el servicio frente a los que se quedan, lo que justifica el uso de métricas orientadas a la matriz de confusión (como el Recall) por encima del Accuracy global.
* **Variables Relevantes:** Los gráficos bivariados evidencian que los clientes con contratos a corto plazo y cargos mensuales elevados presentan una propensión significativamente mayor al abandono en comparación con aquellos bajo contratos anuales o bianuales, por esto contrato es uno de los predictores más potentes del modelo.
* **Servicio de Internet**: Los clientes que utilizan fibra óptica muestran una proporción de cancelación inusualmente alta en comparación con los usuarios de DSL o aquellos sin servicio de internet, lo que sugiere posibles problemas de satisfacción con este tipo de conexión o tarifas competitivas en el mercado.
* **Servicios de Seguridad y Soporte**: Los clientes que no cuentan con servicios adicionales de seguridad o soporte técnico presentan una tasa de cancelación significativamente mayor. Esto indica que un ecosistema de servicios más integrado reduce el abandono.
* **Método de Pago**: El método de pago cheque electrónico concentra la mayor cantidad de clientes que deciden abandonar el servicio frente a transferencias bancarias o tarjetas de crédito automáticas.

## Metodología Utilizada (CRISP-DM)

El desarrollo de este proyecto se estructuró bajo la metodología estandarizada CRISP-DM (Cross-Industry Standard Process for Data Science), la cual garantiza un enfoque iterativo y orientado a la resolución de problemas de negocio:

1. **Comprensión del Negocio:** Definición del problema de alta tasa de cancelación, establecimiento de objetivos orientados a la retención y selección de KPIs (como *Recall* y *ROI*).
2. **Comprensión y Preparación de los Datos:** Carga del dataset de Telco Customer Churn, validación de tipos de datos (conversión de `TotalCharges`), detección y tratamiento de nulos y codificación de variables categóricas.
3. **Análisis Exploratorio de Datos (EDA):** Visualización de la distribución de la variable objetivo, análisis de correlaciones numéricas y evaluación del impacto de variables clave (como el tipo de contrato) sobre la cancelación.
4. **Modelamiento:** Entrenamiento y comparación de modelos de clasificación supervisada (Regresión Logística y Random Forest).
5. **Evaluación:** Análisis de matrices de confusión, métricas de rendimiento y selección del modelo óptimo para el negocio.

## 3. Desarrollo de los Modelos de Aprendizaje Automático

El preprocesamiento y la clasificación se encapsularon en Pipeline de scikit-learn con ColumnTransformer (StandardScaler para las 10 variables numéricas y OneHotEncoder para las 15 variables categóricas), ajustándose únicamente sobre X_train (5,634 registros) para prevenir fuga de datos:

* **Regresión Logística**: se entrenó un modelo base (LR_Base, con umbral ajustado a 0.42) y variantes con `class_weight="balanced"` (LR_Grid y LR_Refinado).
* **Modelos de ensamble (RandomForestClassifier, HistGradientBoostingClassifier, XGBClassifier)**: se entrenaron versiones base y versiones ajustadas incorporando balanceo de clases para abordar el desbalance de la clase minoritaria.
* **Segmentación complementaria (KMeans)**: se entrenó un modelo de K-Means (`n_clusters = 3`, `n_init = 10`, `random_state = 42`) sobre tenure y MonthlyCharges escalados con StandardScaler (ajustado solo en X_train), guardando `modelo_churn_kmeans.pkl` y `scaler_kmeans.pkl` para agrupar clientes según antigüedad, cargo mensual y nivel de riesgo.

## 4. Optimización de Hiperparámetros y Aplicación de Técnicas de Ensamble

La búsqueda de hiperparámetros se realizó mediante validación cruzada estratificada (StratifiedKFold(n_splits=5, shuffle=True, random_state=42)):

* **Optimización en Regresión Logística**: mediante GridSearchCV (grilla amplia y grilla refinada alrededor de `C = 0.01`, evaluando `C` en `[0.001, 0.003333, 0.01, 0.03, 0.1]`, `class_weight="balanced"` y `solver="lbfgs"`), se obtuvo un `F1` de validación cruzada de `0.6392` con `C = 0.01`.
* **Ensambles de árboles (Bagging y Boosting)**:
  * **Random Forest**: búsqueda aleatoria (`RandomizedSearchCV`) explorando profundidad, `n_estimators = 250`, `min_samples_leaf = 12`, `max_features = "log2"` y `class_weight = "balanced"`, alcanzando `0.6385` de `F1` en validación cruzada.
  * **Gradient Boosting (HGB_Random y XGB_Random)**: ajuste de tasa de aprendizaje (`learning_rate = 0.03`), regularización y submuestreo, logrando `0.6336` (`HGB_Random`) y `0.6346` (`XGB_Random`) de `F1` en validación cruzada.
* **Ajuste de umbral de decisión**: se evaluaron umbrales sobre `predict_proba[:, 1]`, seleccionando `0.42` para `LR_Base` como punto de corte que cumple `Recall >= 0.60` y maximiza el `Accuracy`.

## 5. Evaluación de Resultados Mediante Métricas Apropiadas

En el conjunto de prueba (`1,409` registros: `1,035` clase `0` y `374` clase `1`), se contrastaron los modelos bajo el criterio de exigir `Recall >= 0.60` y elegir el mayor `Accuracy` entre los candidatos válidos:

| Modelo | Umbral | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Cumple `Recall >= 0.60` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **LR_Base** | **0.42** | **0.7913** | **0.6000** | **0.6417** | **0.6202** | **0.8455** | **0.6532** | **Sí (Ganador)** |
| HGB_Base | 0.50 | 0.7906 | 0.6295 | 0.5134 | 0.5655 | 0.8336 | 0.6354 | No |
| RF_Base | 0.50 | 0.7885 | 0.6195 | 0.5267 | 0.5694 | 0.8278 | 0.6223 | No |
| RF_Random | 0.50 | 0.7608 | 0.5335 | 0.7888 | 0.6365 | 0.8444 | 0.6602 | Sí |
| HGB_Random | 0.50 | 0.7608 | 0.5341 | 0.7754 | 0.6325 | 0.8415 | 0.6582 | Sí |
| XGB_Random | 0.50 | 0.7573 | 0.5283 | 0.7995 | 0.6362 | 0.8455 | 0.6657 | Sí |
| LR_Refinado / LR_Grid | 0.50 | 0.7551 | 0.5259 | 0.7861 | 0.6302 | 0.8464 | 0.6546 | Sí |
| XGB_Base | 0.50 | 0.7537 | 0.5245 | 0.7727 | 0.6249 | 0.8381 | 0.6486 | Sí |

* **Modelo seleccionado (`LR_Base` con umbral `0.42`)**: supera el piso de *recall* (`0.6417`) y obtiene el mayor `Accuracy` (`0.7913`) entre los modelos habilitados, además de `Precision = 0.6000`, `F1 = 0.6202` y `ROC-AUC = 0.8455`. Se guarda junto con su umbral y metadatos en `modelo_churn_final.pkl`.
* **Alternativas orientadas a mayor cobertura**: `XGB_Random` (`Recall = 0.7995`, `PR-AUC = 0.6657`) y `RF_Random` (`F1 = 0.6365`, `Recall = 0.7888`) captan más casos positivos, pero con menor `Accuracy` global (`0.7573` y `0.7608`) y mayor cantidad de falsos positivos.


## 6. Conclusiones, Limitaciones y Recomendaciones para el Negocio

### Conclusiones
* Las variables derivadas (`charge_diff_hist`, `charge_ratio_hist`, `num_servicios_add`, `high_risk_payment_contract`, `fiber_no_support` y `new_and_monthly`) aportan señal clara para anticipar la fuga de clientes.
* `LR_Base` con umbral `0.42` cumple la regla operativa (`Accuracy = 0.7913`, `Recall = 0.6417`, `Precision = 0.6000`), logrando un balance consistente entre captura de bajas reales y contención de falsas alarmas.
* Integrar `modelo_churn_final.pkl` con los artefactos de *K-Means* (`modelo_churn_kmeans.pkl` y `scaler_kmeans.pkl`) permite combinar la probabilidad de fuga con el perfil de antigüedad y gasto del cliente.

### Limitaciones
* **Carácter histórico del *dataset***: no incluye señales recientes de interacción (reclamos, tickets de soporte, cortes de servicio o cambios de plan) que suelen anteceder a una baja.
* **Parámetros financieros no observados**: el cálculo exacto del ROI requiere costos internos (valor de la oferta de retención, margen por plan y tasa de aceptación) no presentes en los datos base.
* **Dependencia del umbral**: ajustar el umbral por encima o por debajo de `0.42` modifica directamente el equilibrio entre *recall*, *precisión* y carga operativa del equipo de retención.

### Recomendaciones para el negocio
* **Ejecutar `predict.py` en lotes antes de facturación**: generar puntuaciones de riesgo y clústeres de forma periódica para intervenir antes de que el cliente solicite la baja.
* **Priorizar segmentos críticos**: enfocar ofertas preventivas (descuentos focalizados en fibra óptica, beneficios por permanencia o paquetes con *TechSupport* / *OnlineSecurity*) en clientes con contrato *Month-to-month*, baja antigüedad (`new_and_monthly`), *Electronic check* o *Fiber optic* sin soporte.
* **Validar con prueba piloto A/B**: medir el *lift* real de retención frente a un grupo de control sin intervención antes de escalar la campaña y calcular el ROI financiero definitivo.
