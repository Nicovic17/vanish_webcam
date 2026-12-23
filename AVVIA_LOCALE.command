#!/bin/bash
# VanishCam per macOS (Apple Silicon): doppio clic nel Finder,
# oppure dal Terminale: ./AVVIA_LOCALE.command [opzioni], es. --mode naruto
cd "$(dirname "$0")" || exit 1

fail() {
  echo
  echo "[Vanish Lab] $1"
  echo "Leggi README.md (sezione macOS) per le soluzioni comuni."
  read -r -p "Premi Invio per chiudere..." _
  exit 1
}

VENV=".venv-local"
PY="$VENV/bin/python"

if [ "$(uname -m)" != "arm64" ]; then
  fail "Serve un Mac con chip Apple (M1 o successivo): MediaPipe non esiste per i Mac Intel."
fi

if [ ! -x "$PY" ]; then
  PYTHON=""
  for candidate in python3.13 python3.12 python3.11 python3.10 python3; do
    if command -v "$candidate" >/dev/null 2>&1 \
       && "$candidate" -c 'import sys, platform; sys.exit(not ((3, 10) <= sys.version_info[:2] <= (3, 13) and platform.machine() == "arm64"))' 2>/dev/null; then
      PYTHON="$candidate"
      break
    fi
  done
  [ -n "$PYTHON" ] || fail "Installa Python 3.13 per macOS da https://www.python.org/downloads/macos/ e riprova."
  echo "[Vanish Lab] Creo l'ambiente Python locale con $PYTHON..."
  "$PYTHON" -m venv "$VENV" || fail "Impossibile creare l'ambiente Python."
fi

# Install again when requirements.txt changes: an older MediaPipe imports fine and then crashes.
INSTALLED="$VENV/requirements.installed"
if ! cmp -s requirements.txt "$INSTALLED" \
   || ! "$PY" -c "import cv2, mediapipe, numpy, pyvirtualcam, moderngl, pygame" >/dev/null 2>&1; then
  echo "[Vanish Lab] Installo i componenti necessari. Serve internet solo questa volta..."
  "$PY" -m pip install --upgrade pip || echo "[Vanish Lab] pip not updated, going on with this version."
  "$PY" -m pip install -r requirements.txt || fail "Installazione dei componenti non riuscita."
  cp requirements.txt "$INSTALLED"
fi

echo "[Vanish Lab] Avvio la webcam..."
"$PY" vanish_cam.py "$@"
status=$?
# 130, 137 and 143: closed with Ctrl-C or by another program, not a failure.
case "$status" in
  0|130|137|143) exit 0 ;;
  *) fail "Vanish Lab stopped with an error (code $status)." ;;
esac
