#!/usr/bin/env bash
#
# One-command iSpy setup for a fresh Jetson Orin Nano Developer Kit
# (JetPack 7.2+ / Ubuntu 24.04 / aarch64).
#
# Run this ONCE on the Jetson, logged in as the user created during Ubuntu
# first-boot setup (oem-config):
#
#     bash first_boot_setup.sh
#
# It then finishes everything without interaction:
#   1. installs git/venv/pip, clones iSpy-FRC, builds the virtual environment
#   2. runs `ispy setup -s`: fresh install + installs the iSpy systemd
#      service (auto-starts on every boot, restarts on crash), the repo's
#      first-boot guard, and the mDNS hostname
#   3. selects the MAXN_SUPER power mode and installs jetson_clocks.service
#      so the GPU/CPU clocks stay pinned at maximum on every boot
#   4. reboots; from then on check status via the web dashboard
#      (http://ispy.local:5000, or ispy-2.local etc. if another board already
#      uses that name) or `systemctl status iSpy` over SSH
#
# There is no status LED step: the Orin Nano dev kit has no controllable
# onboard LED (the green power LED is hardwired, the Ethernet jack LEDs
# belong to the network PHY).
#
# WARNING: `ispy setup` is a destructive fresh setup. Re-running this script
# on an already-configured board REPLACES Config/config.json unless
# ISPY_FORCE_SETUP=1 is set (then the confirmation prompt is skipped).
#
set -euo pipefail

# ============================ CONFIGURATION ============================
INSTALL_DIR="${ISPY_INSTALL_DIR:-$HOME/iSpy-FRC}"
REPO_URL="https://github.com/aidan-j532/iSpy-FRC.git"
# =======================================================================

log() {
    echo "[ispy-setup] $(date '+%H:%M:%S') $*"
}

wait_for_network() {
    log "Waiting for network (iSpy needs internet for its dependency download)..."
    local i
    for i in $(seq 1 60); do
        if ping -c1 -W2 1.1.1.1 >/dev/null 2>&1; then
            log "Network is up."
            return 0
        fi
        sleep 2
    done
    log "ERROR: no internet after 2 minutes. Plug in Ethernet, or connect"
    log "WiFi via the desktop/NetworkManager, then run this script again."
    exit 1
}

confirm_fresh_setup() {
    if [ "${ISPY_FORCE_SETUP:-0}" = "1" ]; then
        return 0
    fi
    if [ ! -f "$INSTALL_DIR/Config/config.json" ]; then
        return 0  # nothing configured yet - this is the normal first run
    fi
    log "iSpy is already configured at $INSTALL_DIR."
    log "A fresh setup will REPLACE Config/config.json (calibration, settings)."
    local reply=""
    if ! read -r -p "Continue with a destructive fresh setup? [y/N] " reply; then
        log "Cannot ask interactively (script piped or no terminal)."
        log "Re-run in a terminal, or set ISPY_FORCE_SETUP=1 to skip this check."
        exit 1
    fi
    case "$reply" in
        [yY]*) return 0 ;;
        *) log "Aborted. Nothing was changed."; exit 1 ;;
    esac
}

install_ispy() {
    log "Installing system basics (git, python venv, pip)..."
    sudo apt-get update -y
    sudo apt-get install -y git python3-venv python3-pip

    log "Cloning iSpy-FRC to $INSTALL_DIR..."
    if [ -d "$INSTALL_DIR/.git" ]; then
        git -C "$INSTALL_DIR" pull --ff-only
    else
        git clone "$REPO_URL" "$INSTALL_DIR"
    fi
    cd "$INSTALL_DIR"

    log "Creating the Python virtual environment..."
    python3 -m venv .venv
    # shellcheck disable=SC1091
    source .venv/bin/activate
    pip install --upgrade pip

    log "Installing iSpy (downloads the vision stack - this takes a while)..."
    pip install -e .
}

run_setup() {
    log "Running fresh iSpy setup and installing the auto-start service..."
    # `ispy setup -s` = fresh boot + installs iSpy.service (auto-start),
    # ispy-first-boot.service, and the mDNS hostname. It prompts for the
    # sudo password when writing the unit files.
    if command -v ispy >/dev/null 2>&1; then
        ispy setup -s
    else
        .venv/bin/python -m iSpy.boot.boot -f -s
    fi
}

configure_max_performance() {
    log "Setting maximum performance power mode..."
    if sudo nvpmodel -n MAXN_SUPER >/dev/null 2>&1; then
        log "Power mode set to MAXN_SUPER."
    elif sudo nvpmodel -n MAXN >/dev/null 2>&1; then
        log "Power mode set to MAXN."
    else
        log "WARNING: could not switch to MAXN_SUPER/MAXN; keeping current power mode."
    fi

    log "Installing jetson_clocks.service to pin clocks on every boot..."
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
}

main() {
    log "iSpy Jetson Orin Nano setup starting."
    wait_for_network
    confirm_fresh_setup
    install_ispy
    run_setup
    if [ "${ISPY_SKIP_POWER:-0}" != "1" ]; then
        configure_max_performance
    fi
    log ""
    log "Setup complete. iSpy is installed, running at max clocks, and auto-starts on boot."
    log "Dashboard: http://$(hostname).local:5000"
    log "If that address does not resolve, run tools/find_ispy.py from"
    log "another computer on the same network to discover this board."
    log ""
    if [ "${ISPY_NO_REBOOT:-0}" = "1" ]; then
        log "ISPY_NO_REBOOT=1 set; skipping reboot."
        return 0
    fi
    log "Rebooting in 15 seconds for a clean start (Ctrl+C to skip)."
    sleep 15 || true
    sudo reboot
}

main "$@"
