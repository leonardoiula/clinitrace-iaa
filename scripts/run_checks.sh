#!/usr/bin/env bash
set -euo pipefail

# Script reproducible para Linux/macOS (verificación de entorno, dataset sintético, lint y tests)
PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "==> 1. Verificando linter (ruff)..."
"$PYTHON_BIN" -m ruff check src tests scripts

echo "==> 2. Corriendo suite de tests unitarios y de integración (pytest)..."
"$PYTHON_BIN" -m pytest -q

echo "==> 3. Auditando dataset sintético congelado (dev=30, test=40, 0 overlap)..."
"$PYTHON_BIN" -m clinitrace audit-dataset

echo "==> 4. Verificación offline de Baseline vs Agente (modo mock)..."
"$PYTHON_BIN" -m clinitrace eval --split dev --mode baseline --provider mock --no-mlflow
"$PYTHON_BIN" -m clinitrace eval --split dev --mode agent --provider mock --no-mlflow

echo "OK: Todas las verificaciones de CliniTrace pasaron correctamente."
