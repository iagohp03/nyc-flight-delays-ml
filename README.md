# Predicción de retrasos en vuelos comerciales (NYC) con Machine Learning

Trabajo de Fin de Máster (Máster en Inteligencia Artificial, IMF Smart Education) orientado a anticipar retrasos en salidas comerciales (>15 min, criterio FAA/Eurocontrol) e identificar sus principales drivers operacionales a partir del dataset `nycflights.csv` (32.735 vuelos de JFK, LGA y EWR en 2013).

## Resumen ejecutivo
- **Problema:** Clasificación binaria (`is_delayed`, retraso en salida > 15 min) con desbalanceo notable (**21.65%** retrasados / **78.35%** a tiempo).
- **Modelo final:** **XGBoost** optimizado con `GridSearchCV` (3-fold stratified) y ponderación de clase (`scale_pos_weight = 3.618`).
- **Resultados en test (N = 6.547):** **ROC-AUC 0.8112**, **F1-Score 0.5503**, **Recall 0.6481** (919/1.418 retrasos detectados), **Precision 0.4781**, **Accuracy 0.7706**.
- **Factores clave:** La franja horaria programada (`hour`, efecto cascada/propagación), la aerolínea operadora (`carrier_EV`, `carrier_DL`, `carrier_WN`, etc.) y la congestión en destinos específicos.

## Hallazgos clave (EDA)
- **Aeropuertos de origen:** EWR presenta la mayor proporción de retrasos (~25%), seguido de JFK (~20.6%) y LGA (~18.9%).
- **Estacionalidad:** Picos en verano (junio–julio, cerca del 30% en julio) y diciembre (~29%); valles en otoño (septiembre–octubre, <14%).
- **Efecto cascada horario:** De ~<8% entre 06:00–08:00 a >16% a las 12:00, ~30% a las 18:00 y 50%–70% en la franja nocturna (21:00–23:00).

## Comparativa de modelos

### Baseline (sin ajuste sensible al coste)
| Modelo | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| XGBoost | 0.8178 | 0.7193 | 0.2602 | 0.3822 | 0.7931 |
| Árbol de decisión | 0.8118 | 0.6898 | 0.2384 | 0.3543 | 0.7393 |
| Regresión logística | 0.7929 | 0.6174 | 0.1150 | 0.1938 | 0.7230 |
| Random Forest | 0.7906 | 0.8983 | 0.0374 | 0.0718 | 0.7714 |

### Optimización XGBoost (`GridSearchCV` + `scale_pos_weight`)
- **Hiperparámetros seleccionados:** `max_depth=8`, `n_estimators=150`, `learning_rate=0.1`, `scale_pos_weight=3.618` (ajustado sobre train para evitar *data leakage*).
- **Matriz de confusión (test):** `TN = 4.126`, `FP = 1.003`, `FN = 499`, `TP = 919`.
- **Enfoque operativo:** Priorizar `Recall` reduce falsos negativos (retrasos no anticipados, con alto coste de conexiones, tripulación y *slots*) frente a falsos positivos (revisiones preventivas).

## Preprocesamiento y prevención de *data leakage*
- Se excluyeron variables posteriores al despegue o sin señal predictiva (`year`, `dep_delay`, `arr_time`, `arr_delay`, `dep_time`, `tailnum`, `flight`).
- Codificación *One-Hot* sobre `carrier`, `origin` y `dest` (124 columnas resultantes) y partición estratificada **80/20** (`26.188` train / `6.547` test).

## Estructura del repositorio
```text
├── notebooks/          # Notebook principal (.ipynb) limpio y con salidas verificadas
├── reports/            # Exportación HTML de referencia y figuras (EDA, matriz, feature importance)
├── docs/               # Memoria del TFM (PDF)
├── requirements.txt    # Dependencias (pandas, numpy, scikit-learn, xgboost, matplotlib, seaborn)
└── README.md
