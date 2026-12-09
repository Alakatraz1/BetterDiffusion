#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BIN_PATH="$SCRIPT_DIR/build/betterdiff"

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-7860}"
MODELS_DIR="${MODELS_DIR:-$SCRIPT_DIR/models}"
OUTPUT_DIR="${OUTPUT_DIR:-$SCRIPT_DIR/outputs}"
IDLE_UNLOAD="${IDLE_UNLOAD:-300}"
OPEN_BROWSER="${OPEN_BROWSER:-1}"
REBUILD=0
EXTRA_ARGS=()

print_usage() {
  cat <<EOF
BetterDiffusion v3.0 Studio Launcher

Usage:
  ./start.sh [options]

Options:
  --port <port>            HTTP/WebSocket port (default: 7860)
  --host <ip>              Bind address (default: 0.0.0.0)
  --models-dir <dir>       Directory scanned for checkpoints/LoRAs/VAEs (default: ./models)
  --output-dir <dir>       Auto-save folder for generated PNGs (default: ./outputs)
  --idle-unload-sec <sec>  Auto-purge VRAM after idle seconds (default: 300)
  --no-browser             Do not auto-open http://localhost:<port>
  --rebuild                Force Release CMake rebuild before starting
  -h, --help               Show this help message

Any additional flags (e.g., --vram-reserve-mb 350, --quant fp8) are passed directly to betterdiff.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --port)
      PORT="${2:?Missing value for --port}"
      shift 2
      ;;
    --host)
      HOST="${2:?Missing value for --host}"
      shift 2
      ;;
    --models-dir)
      MODELS_DIR="${2:?Missing value for --models-dir}"
      shift 2
      ;;
    --output-dir)
      OUTPUT_DIR="${2:?Missing value for --output-dir}"
      shift 2
      ;;
    --idle-unload-sec)
      IDLE_UNLOAD="${2:?Missing value for --idle-unload-sec}"
      shift 2
      ;;
    --no-browser)
      OPEN_BROWSER=0
      shift
      ;;
    --rebuild)
      REBUILD=1
      shift
      ;;
    -h|--help)
      print_usage
      exit 0
      ;;
    *)
      EXTRA_ARGS+=("$1")
      shift
      ;;
  esac
done

mkdir -p "$MODELS_DIR/checkpoints" "$MODELS_DIR/video" "$MODELS_DIR/loras" "$MODELS_DIR/vae" "$MODELS_DIR/encoders" "$OUTPUT_DIR"

if [[ "$REBUILD" -eq 1 || ! -x "$BIN_PATH" ]]; then
  echo "[start.sh] Building betterdiff in Release mode..."
  cmake -B "$SCRIPT_DIR/build" -S "$SCRIPT_DIR" -DCMAKE_BUILD_TYPE=Release
  cmake --build "$SCRIPT_DIR/build" -j "$(nproc)"
fi

if command -v ss >/dev/null 2>&1; then
  if [[ -n "$(ss -H -ltn "sport = :${PORT}" 2>/dev/null)" ]]; then
    echo "[start.sh] Error: Port ${PORT} is already in use. Try './start.sh --port 7861'." >&2
    exit 1
  fi
elif command -v lsof >/dev/null 2>&1; then
  if lsof -iTCP:"$PORT" -sTCP:LISTEN -t >/dev/null 2>&1; then
    echo "[start.sh] Error: Port ${PORT} is already in use. Try './start.sh --port 7861'." >&2
    exit 1
  fi
fi

MODEL_COUNT="$(find -L "$MODELS_DIR" -type f \( -name '*.safetensors' -o -name '*.gguf' \) 2>/dev/null | wc -l | tr -d ' ')"

echo "============================================================"
echo "  BetterDiffusion v3.0 Studio"
echo "  URL        : http://localhost:${PORT}"
echo "  Models Dir : ${MODELS_DIR} (${MODEL_COUNT} model file(s) found)"
echo "  Outputs    : ${OUTPUT_DIR}"
echo "============================================================"

if [[ "$MODEL_COUNT" -eq 0 ]]; then
  echo "[Tip] No .safetensors or .gguf checkpoints found in ${MODELS_DIR}."
  echo "      Drop models into ${MODELS_DIR}/checkpoints or pass '--models-dir /path/to/models'."
fi

if [[ "$OPEN_BROWSER" -eq 1 ]] && command -v xdg-open >/dev/null 2>&1 && [[ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]]; then
  TARGET_PID=$$
  (
    for _ in $(seq 1 40); do
      if ! kill -0 "$TARGET_PID" 2>/dev/null; then
        break
      fi
      if command -v curl >/dev/null 2>&1; then
        if curl -sf "http://127.0.0.1:${PORT}/api/models" >/dev/null 2>&1; then
          xdg-open "http://localhost:${PORT}" >/dev/null 2>&1 &
          break
        fi
      fi
      sleep 0.25
    done
  ) &
fi

exec "$BIN_PATH" \
  --models-dir "$MODELS_DIR" \
  --output-dir "$OUTPUT_DIR" \
  --host "$HOST" \
  --port "$PORT" \
  --idle-unload-sec "$IDLE_UNLOAD" \
  "${EXTRA_ARGS[@]}"
