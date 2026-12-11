#!/bin/bash
set -e
# Ruta o URI del modelo (por defecto, la carpeta local)
MODEL_URI=${1:-/app/models/clf-model}

echo "Sirviendo modelo: $MODEL_URI"
mlflow models serve -m "$MODEL_URI" -p 1234 -h 0.0.0.0 --env-manager local