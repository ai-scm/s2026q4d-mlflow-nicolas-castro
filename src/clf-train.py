"""
Entrena un clasificador RandomForest sobre el dataset Breast Cancer
y lo guarda en formato MLflow (SIN registry).

Uso:
    python clf-train.py <carpeta_modelo> [--outputTestData test.csv]
"""
import argparse
import shutil
from pathlib import Path

import mlflow.sklearn
from mlflow.models import infer_signature
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

# --- Parámetros (las mismas decisiones del notebook) ---
TEST_SIZE = 0.2
RANDOM_STATE = 42
N_ESTIMATORS = 100


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model_path", help="Carpeta donde se guardará el modelo")
    parser.add_argument("--outputTestData", help="Ruta del CSV de prueba (opcional)")
    args = parser.parse_args()

    # 1. Ingestión
    data = load_breast_cancer(as_frame=True)
    X = data.frame.drop(columns="target")
    y = data.frame["target"]

    # 2. Transformación: división train/test (igual que la Celda 7)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    # 3. Entrenamiento
    model = RandomForestClassifier(n_estimators=N_ESTIMATORS, random_state=RANDOM_STATE)
    model.fit(X_train, y_train)

    # 4. Validación
    proba = model.predict_proba(X_test)
    acc = accuracy_score(y_test, model.predict(X_test))
    auc = roc_auc_score(y_test, proba[:, 1])
    print(f"Accuracy: {acc:.4f} | ROC AUC: {auc:.4f}")

    # 5. Guardar el modelo en formato MLflow
    #    - signature: deja registrado qué columnas entran y qué sale
    #    - pyfunc_predict_fn: al servirlo, devuelve probabilidades (como en el tutorial)
    if Path(args.model_path).exists():
        shutil.rmtree(args.model_path)  # MLflow no sobrescribe una carpeta existente

    signature = infer_signature(X_train, proba)
    mlflow.sklearn.save_model(
        model,
        args.model_path,
        signature=signature,
        pyfunc_predict_fn="predict_proba",
    )
    print(f"Modelo guardado en: {args.model_path}")

    # 6. (Opcional) Exportar datos de prueba SIN el target, para hacer inferencias después
    if args.outputTestData:
        X_test.to_csv(args.outputTestData, index=False)
        print(f"Datos de prueba guardados en: {args.outputTestData}")


if __name__ == "__main__":
    main()