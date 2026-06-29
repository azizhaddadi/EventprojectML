#!/usr/bin/env sh
set -e

if [ -z "$SERVICE_MODE" ]; then
  SERVICE_MODE="backend"
fi

case "$SERVICE_MODE" in
  backend)
    cd backend
    exec uvicorn main:app --host 0.0.0.0 --port "${PORT:-8080}"
    ;;
  frontend)
    cd frontend
    exec streamlit run app.py --server.port "${PORT:-8080}" --server.address 0.0.0.0
    ;;
  *)
    echo "Unknown SERVICE_MODE: $SERVICE_MODE" >&2
    echo "Use SERVICE_MODE=backend or SERVICE_MODE=frontend" >&2
    exit 1
    ;;
esac
