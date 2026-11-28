#!/usr/bin/env bash
# ==============================================================================
# COLESION-AI // Formative Evaluation Workplace Launcher (ui-eval)
# ==============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 1. Initialize ui-eval/.env from .env.example if missing
if [[ ! -f "${SCRIPT_DIR}/.env" ]]; then
  if [[ -f "${SCRIPT_DIR}/.env.example" ]]; then
    echo "[INFO] Creating ui-eval/.env from .env.example..."
    cp "${SCRIPT_DIR}/.env.example" "${SCRIPT_DIR}/.env"
  else
    echo "[WARN] No .env or .env.example found. Using defaults."
  fi
fi

# 2. Resolve Python environment: prefer repo .venv, fallback to uv run python, then python3
if [[ -f "${SCRIPT_DIR}/../.venv/bin/python" ]]; then
  PYTHON="${SCRIPT_DIR}/../.venv/bin/python"
elif command -v uv >/dev/null 2>&1; then
  PYTHON="uv run python"
else
  PYTHON="python3"
fi

# 3. Read PORT from ui-eval/.env if present, otherwise default to 8001
PORT=8001
if [[ -f "${SCRIPT_DIR}/.env" ]]; then
  ENV_PORT=$(grep -E '^PORT=' "${SCRIPT_DIR}/.env" | cut -d '=' -f2 | tr -d ' "' | tr -d '\r')
  if [[ -n "${ENV_PORT}" ]]; then
    PORT="${ENV_PORT}"
  fi
fi
URL="http://localhost:${PORT}/"

# 4. Parse flags (--recalibrate/-r, --kill/-k)
RECALIBRATE=false
KILL_EXISTING=false
for arg in "$@"; do
  case "$arg" in
    --recalibrate|-r) RECALIBRATE=true ;;
    --kill|-k) KILL_EXISTING=true ;;
    *)
      echo "[ERROR] Unknown flag: $arg (supported: --recalibrate|-r, --kill|-k)" >&2
      exit 1
      ;;
  esac
done

if [[ "${RECALIBRATE}" == "true" ]]; then
  echo "[INFO] Running core calibration into active ML run export/..."
  $PYTHON "${SCRIPT_DIR}/calibrate.py"
  echo "[INFO] Calibration state successfully built."
fi

# 5. Safely check port conflicts via LISTEN socket & own PID file
STATE_DIR="${SCRIPT_DIR}/state"
PID_FILE="${STATE_DIR}/server.pid"
mkdir -p "${STATE_DIR}"

OCCUPYING_PIDS=$(lsof -tiTCP:${PORT} -sTCP:LISTEN 2>/dev/null || true)
if [[ -n "${OCCUPYING_PIDS}" ]]; then
  OWN_PID=""
  if [[ -f "${PID_FILE}" ]]; then
    OWN_PID=$(cat "${PID_FILE}" 2>/dev/null || true)
  fi

  IS_OWN_PROCESS=false
  for pid in ${OCCUPYING_PIDS}; do
    if [[ -n "${OWN_PID}" && "${pid}" == "${OWN_PID}" ]]; then
      IS_OWN_PROCESS=true
    fi
  done

  if [[ "${IS_OWN_PROCESS}" == "true" || "${KILL_EXISTING}" == "true" ]]; then
    for pid in ${OCCUPYING_PIDS}; do
      PROC_CMD=$(ps -p "${pid}" -o args= 2>/dev/null || echo "")
      if [[ "${IS_OWN_PROCESS}" == "true" || "${PROC_CMD}" == *"${SCRIPT_DIR}/server.py"* ]]; then
        echo "[INFO] Stopping previous COLESION-AI ui-eval server on port ${PORT} (PID ${pid})..."
        kill "${pid}" 2>/dev/null || true
        for _ in 1 2 3 4 5; do
          kill -0 "${pid}" 2>/dev/null || break
          sleep 0.2
        done
        if kill -0 "${pid}" 2>/dev/null; then
          kill -9 "${pid}" 2>/dev/null || true
        fi
      else
        echo "[ERROR] Port ${PORT} is used by a non-COLESION process (PID ${pid}: ${PROC_CMD})." >&2
        echo "        Refusing to terminate foreign process. Change PORT in ui-eval/.env or stop it manually." >&2
        exit 1
      fi
    done
    rm -f "${PID_FILE}"
  else
    echo "[ERROR] Port ${PORT} is already in use by PID(s): ${OCCUPYING_PIDS}" >&2
    for pid in ${OCCUPYING_PIDS}; do
      echo "        PID ${pid}: $(ps -p "${pid}" -o args= 2>/dev/null || echo unknown)" >&2
    done
    echo "        Use '--kill' (-k) to restart an existing ui-eval server, or change PORT in ui-eval/.env." >&2
    exit 1
  fi
fi

# 6. Open browser on macOS / Linux
if command -v open >/dev/null 2>&1; then
  (sleep 0.8 && open "${URL}") &
elif command -v xdg-open >/dev/null 2>&1; then
  (sleep 0.8 && xdg-open "${URL}") &
fi

echo "[INFO] Starting COLESION-AI Formative Evaluation Workplace on ${URL}..."
echo "[INFO] Using Python: ${PYTHON}"
cd "${SCRIPT_DIR}"
echo "$$" > "${PID_FILE}"
exec $PYTHON "${SCRIPT_DIR}/server.py"
