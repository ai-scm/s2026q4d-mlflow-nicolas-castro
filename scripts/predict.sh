#!/bin/bash
# Envía un CSV al modelo servido y muestra las predicciones
DATA=${1:-data/test.csv}

curl -s http://localhost:1234/invocations \
  -H 'Content-Type: text/csv' \
  --data-binary @"$DATA"
echo