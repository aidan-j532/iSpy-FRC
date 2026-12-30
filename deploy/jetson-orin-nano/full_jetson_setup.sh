#!/usr/bin/env bash
# Zero-to-working Jetson Orin Nano setup (JetPack 7.2+ / Ubuntu 24.04 / CUDA 13.2)
# Matches the working team2207 ~/venvs/ispy setup + PhotonVision CUDA + Pure-MJPEG Mux + vision-start/end
#
# Run as your normal non-root Jetson user (NOT root):
#   bash full_jetson_setup.sh
#
# Note: If flashing a brand-new OS image and you want full apt upgrades first, run:
#   sudo apt update && sudo apt full-upgrade -y && sudo reboot
# BEFORE running this script (so v4l2loopback-dkms builds against the active kernel).
set -euo pipefail

INSTALL_DIR="${ISPY_INSTALL_DIR:-$HOME/iSpy-FRC}"
VENV_DIR="${ISPY_VENV_DIR:-$HOME/venvs/ispy}"
REPO_URL="https://github.com/aidan-j532/iSpy-FRC.git"
FINAL_POWER="25W"     # Safe default (avoids oc3 trips); pass --final-power MAXN_SUPER if PSU handles it
PV_ALIAS=""           # Auto-derived from final hostname unless --pv-alias is passed
HEADLESS=0
WITH_OPTIMIZER=0
SKIP_ISPY=0
NO_REBOOT=0

while [ $# -gt 0 ]; do
  case "$1" in
    --final-power) FINAL_POWER="$2"; shift 2 ;;
    --pv-alias) PV_ALIAS="$2"; shift 2 ;;
    --headless) HEADLESS=1; shift ;;
    --with-optimizer) WITH_OPTIMIZER=1; shift ;;
    --skip-ispy) SKIP_ISPY=1; shift ;;
    --no-reboot) NO_REBOOT=1; shift ;;
    -h|--help)
      cat <<EOF
Usage: bash $0 [options]
  --final-power 25W|MAXN_SUPER   Power mode after setup (default: 25W)
  --pv-alias HOST                mDNS alias for PV (default: auto from hostname)
  --headless                     Boot to multi-user.target (no Ubuntu desktop)
  --with-optimizer               Also pip install .[optimizer] for ispy-optimize on this board
  --skip-ispy                    Skip iSpy install if already configured
  --no-reboot                    Do not reboot at the end
EOF
      exit 0
      ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

if [ "$(id -u)" -eq 0 ]; then
  echo "ERROR: Run as your normal Jetson user (without sudo); sudo is called internally." >&2
  exit 1
fi

log() { echo "[full-setup] $(date '+%H:%M:%S') $*"; }

log "Checking internet connectivity..."
net_ok=0
for _ in $(seq 1 60); do
  if ping -c1 -W2 1.1.1.1 >/dev/null 2>&1; then
    net_ok=1; break
  fi
  sleep 2
done
[ "$net_ok" -eq 1 ] || { echo "ERROR: No internet connection." >&2; exit 1; }

if [ "$SKIP_ISPY" -eq 0 ] && [ "${ISPY_FORCE_SETUP:-0}" != "1" ] && [ -f "$INSTALL_DIR/Config/config.json" ]; then
  read -r -p "Existing Config/config.json found at $INSTALL_DIR. Overwrite with fresh setup? [y/N] " reply
  case "$reply" in
    [yY]*) ;;
    *) echo "Aborted."; exit 1 ;;
  esac
fi

log "=== Phase 1: Base OS packages, video group & iSpy clone ==="
sudo apt-get update -y
sudo apt-get install -y \
  git python3-pip python3-venv python3-dev \
  v4l-utils libgl1 libglib2.0-0 python3-opencv

sudo usermod -aG video "$USER"

if [ -d "$INSTALL_DIR/.git" ]; then
  git -C "$INSTALL_DIR" pull --ff-only || true
else
  git clone "$REPO_URL" "$INSTALL_DIR"
fi

DEPLOY_DIR="$INSTALL_DIR/deploy/jetson-orin-nano"
[ -f "$DEPLOY_DIR/setup_pv_and_cam_mux.sh" ] || {
  echo "ERROR: missing $DEPLOY_DIR/setup_pv_and_cam_mux.sh" >&2
  exit 1
}

if [ "$SKIP_ISPY" -eq 0 ]; then
  log "=== Phase 2: Creating ~/venvs/ispy (--system-site-packages) & running ispy setup -s ==="
  mkdir -p "$(dirname "$VENV_DIR")"
  if [ ! -d "$VENV_DIR" ]; then
    python3 -m venv --system-site-packages "$VENV_DIR"
  fi
  # shellcheck disable=SC1091
  source "$VENV_DIR/bin/activate"
  python -m pip install --upgrade pip setuptools wheel

  cd "$INSTALL_DIR"
  pip install -e .

  # `ispy setup -s` runs `ispy-boot -f -s` (provisions CUDA torch/TRT, downloads models,
  # sets hostname, and installs/starts iSpy.service).
  if [ -x "$VENV_DIR/bin/ispy" ]; then
    "$VENV_DIR/bin/ispy" setup -s
  else
    "$VENV_DIR/bin/python" -m iSpy.boot.boot -f -s
  fi

  if [ "$WITH_OPTIMIZER" -eq 1 ]; then
    log "Installing [optimizer] extras for ispy-optimize..."
    pip install -e ".[optimizer]"
  fi

  # Stop iSpy during PV C++/CUDA build so it doesn't hold /dev/video0 or 1.7 GB RAM
  sudo systemctl stop iSpy.service 2>/dev/null || true
fi

log "=== Phase 3: Locking 25W mode for safe WPILib / CUDA / PhotonVision build ==="
sudo nvpmodel -m 1 >/dev/null 2>&1 || sudo nvpmodel -n 25W >/dev/null 2>&1 || true

HOST_NOW="$(hostname)"
if [ -z "$PV_ALIAS" ]; then
  if [ "$HOST_NOW" = "ispy" ]; then
    PV_ALIAS="photonvision.local"
  elif [[ "$HOST_NOW" == ispy-* ]]; then
    PV_ALIAS="photonvision-${HOST_NOW#ispy-}.local"
  else
    PV_ALIAS="photonvision-${HOST_NOW}.local"
  fi
fi

PV_ARGS=(--user "$USER" --ispy-dir "$INSTALL_DIR" --pv-alias "$PV_ALIAS")
[ "$HEADLESS" -eq 1 ] && PV_ARGS+=(--headless)

log "=== Phase 4: Installing PhotonVision (CUDA) + Pure-MJPEG Mux ($PV_ALIAS) ==="
sudo bash "$DEPLOY_DIR/setup_pv_and_cam_mux.sh" "${PV_ARGS[@]}"

for cmd in vision-start vision-end; do
  if [ -f "$DEPLOY_DIR/$cmd" ]; then
    sudo cp "$DEPLOY_DIR/$cmd" "/usr/local/bin/$cmd"
    sudo chmod +x "/usr/local/bin/$cmd"
  fi
done

log "=== Phase 5: Pointing fresh iSpy camera config to /dev/video10 ==="
if [ -f "$INSTALL_DIR/Config/config.json" ]; then
  python3 - "$INSTALL_DIR/Config/config.json" <<'PY'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
data = json.loads(p.read_text())
cams = data.get("camera_configs") or {}
changed = False
for key, cam in cams.items():
    if isinstance(cam, dict) and cam.get("source") in (0, "0", "/dev/video0", None):
        cam["source"] = "/dev/video10"
        changed = True
if changed:
    p.write_text(json.dumps(data, indent=4) + "\n")
    print("Updated iSpy placeholder camera source -> /dev/video10")
PY
fi

log "=== Phase 6: Setting final power mode ($FINAL_POWER) ==="
if [ "$FINAL_POWER" = "MAXN_SUPER" ] || [ "$FINAL_POWER" = "MAXN" ]; then
  sudo nvpmodel -n "$FINAL_POWER" >/dev/null 2>&1 || true
  sudo tee /etc/systemd/system/jetson_clocks.service >/dev/null <<'EOF'
[Unit]
Description=Lock Jetson clocks to maximum performance
After=nvpmodel.service

[Service]
Type=oneshot
ExecStart=/usr/bin/jetson_clocks
RemainAfterExit=yes

[Install]
WantedBy=multi-user.target
EOF
  sudo systemctl daemon-reload
  sudo systemctl enable --now jetson_clocks.service
else
  sudo systemctl disable --now jetson_clocks.service 2>/dev/null || true
  sudo nvpmodel -m 1 >/dev/null 2>&1 || true
fi

cat <<EOF

====================================================================
Full Jetson setup complete!
  - Venv:                   ${VENV_DIR} (--system-site-packages)
  - iSpy dashboard:         http://${HOST_NOW}.local:5000
  - PhotonVision dashboard: http://${PV_ALIAS}:5800
  - Stack controls:         vision-start [--sync]  |  vision-end
  - Mux / 120 FPS sim:      ispy-pv-cams {sync|probe|sim|status}

One-time ~30s UI step after reboot:
  Open http://${PV_ALIAS}:5800 -> Camera Matching -> activate PV_Cam0..3
  (/dev/video20..23), leave raw /dev/video0 Unassigned, and set Team # in Settings
  (keep "Manage Device Networking" OFF).
====================================================================
EOF

if [ "$NO_REBOOT" -eq 0 ]; then
  log "Rebooting in 15 seconds (Ctrl+C to cancel)..."
  sleep 15 || true
  sudo reboot
fi
