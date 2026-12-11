"""
Entrena el clasificador, registra parámetros, métricas y modelo en un servidor MLflow,
y le asigna el alias 'Staging' a la versión nueva.

Uso:
    python clf-train-registry.py <nombre_modelo> <tracking_uri> [--outputTestData test.csv]
"""
import argparse

import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

# --- Parámetros (las mismas decisiones del notebook) ---
TEST_SIZE = 0.2
RANDOM_STATE = 42
N_ESTIMATORS = 100

EXPERIMENT_NAME = "breast-cancer-clf"
ALIAS = "Staging"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model_name", help="Nombre del modelo en el registry")
    parser.add_argument("tracking_uri", help="URL del servidor MLflow")
    parser.add_argument("--outputTestData", help="Ruta del CSV de prueba (opcional)")
    args = parser.parse_args()

    # 0. Conexión con el servidor MLflow
    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)

    # 1. Ingestión
    data = load_breast_cancer(as_frame=True)
    X = data.frame.drop(columns="target")
    y = data.frame["target"]

    # 2. Transformación
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    # Todo lo que pase dentro del 'with' queda anotado en un "run"
    with mlflow.start_run() as run:
        # Linaje: con qué configuración se entrenó
        mlflow.log_params({
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "n_estimators": N_ESTIMATORS,
        })

        # 3. Entrenamiento
        model = RandomForestClassifier(n_estimators=N_ESTIMATORS, random_state=RANDOM_STATE)
        model.fit(X_train, y_train)

        # 4. Validación
        proba = model.predict_proba(X_test)
        acc = accuracy_score(y_test, model.predict(X_test))
        auc = roc_auc_score(y_test, proba[:, 1])
        mlflow.log_metrics({"accuracy": acc, "roc_auc": auc})
        print(f"Accuracy: {acc:.4f} | ROC AUC: {auc:.4f}")

        # 5. Registro: sube el modelo al servidor Y crea una versión nueva en el registry
        mlflow.sklearn.log_model(
            model,
            artifact_path="model",
            signature=infer_signature(X_train, proba),
            pyfunc_predict_fn="predict_proba",
            registered_model_name=args.model_name,
        )
        print(f"Run ID: {run.info.run_id}")

    # 6. Alias: la versión más reciente pasa a ser 'Staging'
    client = MlflowClient()
    versions = client.search_model_versions(f"name='{args.model_name}'")
    latest = max(int(v.version) for v in versions)
    client.set_registered_model_alias(args.model_name, ALIAS, str(latest))
    print(f"Modelo '{args.model_name}' versión {latest} -> alias '{ALIAS}'")

    # 7. (Opcional) datos de prueba para inferencia
    if args.outputTestData:
        X_test.to_csv(args.outputTestData, index=False)
        print(f"Datos de prueba guardados en: {args.outputTestData}")


if __name__ == "__main__":
    main()