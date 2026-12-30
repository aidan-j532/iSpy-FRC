#!/usr/bin/env bash
# Jetson Orin Nano installer (JetPack 7.2 / CUDA 13.2 / Ubuntu 24.04) for:
#   - allwpilib v2025.2.1 (C++ wpiutil only; avoids OpenCV 4.6/4.8 conflict)
#   - FRC-Team-4143/GpuDetectorJNI (lib971apriltag.so) patched for CUDA 13 / CCCL 3
#   - FRC-Team-4143/photonvision (jetson-orin fork: CPU AprilTag + CUDA ApriltagCuda)
#   - Pure-MJPEG Camera Mux (delegates to ./setup_cam_mux.sh)
#   - avahi-photonvision.service (photonvision.local:5800 alongside system hostname)
#   - Boot auto-start & ordering for iSpy, photonvision, avahi-photonvision, cam-mux@*
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET_USER="${TARGET_USER:-${SUDO_USER:-team2207}}"
TARGET_HOME="$(getent passwd "$TARGET_USER" | cut -d: -f6 || true)"
[ -n "$TARGET_HOME" ] || { echo "ERROR: user '$TARGET_USER' not found" >&2; exit 1; }

ISPY_DIR="${ISPY_DIR:-$TARGET_HOME/iSpy-FRC}"
PV_ALIAS="${PV_ALIAS:-photonvision.local}"
BUILD_JOBS="${BUILD_JOBS:-4}"
SWAP_GB="${SWAP_GB:-8}"
FORCE_REBUILD=0
SKIP_PV_BUILD=0
ENABLE_HEADLESS=0
CLEAN_BUILD_DIRS=0
CREATED_SWAP=0

while [ $# -gt 0 ]; do
  case "$1" in
    --user) TARGET_USER="$2"; TARGET_HOME="$(getent passwd "$TARGET_USER" | cut -d: -f6)"; shift 2 ;;
    --ispy-dir) ISPY_DIR="$2"; shift 2 ;;
    --pv-alias) PV_ALIAS="$2"; shift 2 ;;
    --jobs) BUILD_JOBS="$2"; shift 2 ;;
    --skip-pv-build) SKIP_PV_BUILD=1; shift ;;
    --force-rebuild) FORCE_REBUILD=1; shift ;;
    --headless) ENABLE_HEADLESS=1; shift ;;
    --clean-build-dirs) CLEAN_BUILD_DIRS=1; shift ;;
    -h|--help)
      cat <<EOF
Usage: sudo $0 [options]
  --user USER          Non-root runtime user (default: SUDO_USER or team2207)
  --ispy-dir PATH      Path to iSpy repo (default: ~/iSpy-FRC)
  --pv-alias HOST      mDNS alias for PhotonVision (default: photonvision.local)
  --jobs N             Parallel compile jobs (default: 4)
  --skip-pv-build      Skip WPILib/CUDA/PV compilation (update mux & services only)
  --force-rebuild      Rebuild allwpilib, GpuDetectorJNI, and PhotonVision even if present
  --headless           Switch boot target to multi-user.target (no Ubuntu desktop)
  --clean-build-dirs   Delete ~/allwpilib, ~/GpuDetectorJNI, ~/photonvision after install
EOF
      exit 0
      ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

[ "$(id -u)" -eq 0 ] || { echo "ERROR: Run with sudo" >&2; exit 1; }
[ -f "$SCRIPT_DIR/setup_cam_mux.sh" ] || { echo "ERROR: missing $SCRIPT_DIR/setup_cam_mux.sh" >&2; exit 1; }

cleanup_swap() {
  if [ "$CREATED_SWAP" -eq 1 ] && [ -f /swapfile ]; then
    echo "[cleanup] Removing temporary build swapfile..."
    swapoff /swapfile 2>/dev/null || true
    rm -f /swapfile
  fi
}
trap cleanup_swap EXIT

run_as_user() {
  sudo -u "$TARGET_USER" -H "$@"
}

ensure_swap() {
  local swap_bytes
  swap_bytes="$(swapon --show=SIZE --bytes --noheadings 2>/dev/null | awk '{s+=$1} END {print s+0}')"
  if [ "${swap_bytes:-0}" -lt $((4 * 1024 * 1024 * 1024)) ]; then
    echo "[swap] Creating temporary ${SWAP_GB}G /swapfile for safe compilation..."
    fallocate -l "${SWAP_GB}G" /swapfile
    chmod 600 /swapfile
    mkswap /swapfile >/dev/null
    swapon /swapfile
    CREATED_SWAP=1
  else
    echo "[swap] Existing swap >= 4G detected; reusing."
  fi
}

echo "=== [1/7] Installing build & mDNS system dependencies ==="
if command -v nvpmodel >/dev/null 2>&1; then
  nvpmodel -q || true
  echo "NOTE: Recommended 25W mode during heavy compile: sudo nvpmodel -m 1"
fi

apt-get update
apt-get install -y \
  openjdk-17-jdk ninja-build protobuf-compiler libxrandr-dev libssh-dev \
  cmake git gcc g++ python3 libuv1-dev libeigen3-dev avahi-utils

BASHRC="$TARGET_HOME/.bashrc"
if ! grep -q "JAVA_HOME=/usr/lib/jvm/java-17-openjdk-arm64" "$BASHRC" 2>/dev/null; then
  cat >> "$BASHRC" <<'EOF'

# PhotonVision / CUDA build environment
export PATH=$PATH:/usr/local/cuda/bin
export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}:/usr/local/cuda/lib64:/usr/local/lib
export JAVA_HOME=/usr/lib/jvm/java-17-openjdk-arm64/
EOF
  chown "$TARGET_USER:$TARGET_USER" "$BASHRC"
fi

if [ "$SKIP_PV_BUILD" -eq 0 ]; then
  ensure_swap

  echo "=== [2/7] Building allwpilib v2025.2.1 (C++ wpiutil only) ==="
  if [ "$FORCE_REBUILD" -eq 1 ] || [ ! -f /usr/local/share/wpiutil/wpiutil-config.cmake ]; then
    if [ ! -d "$TARGET_HOME/allwpilib/.git" ]; then
      run_as_user git clone --branch v2025.2.1 --depth 1 \
        https://github.com/wpilibsuite/allwpilib.git "$TARGET_HOME/allwpilib"
    else
      run_as_user git -C "$TARGET_HOME/allwpilib" fetch --tags --depth 1 origin tag v2025.2.1 || true
      run_as_user git -C "$TARGET_HOME/allwpilib" checkout v2025.2.1
    fi
    run_as_user bash -lc "
      set -euo pipefail
      cd '$TARGET_HOME/allwpilib'
      rm -rf build-cmake
      cmake --preset default -DWITH_GUI=OFF -DWITH_JAVA=OFF \
        -DWITH_SIMULATION_MODULES=OFF -DWITH_TESTS=OFF
      cmake --build build-cmake --parallel '$BUILD_JOBS'
    "
    cmake --build "$TARGET_HOME/allwpilib/build-cmake" --target install
    ldconfig
  else
    echo "wpiutil already installed; skipping."
  fi

  echo "=== [3/7] Patching & building GpuDetectorJNI (lib971apriltag.so) for CUDA 13 ==="
  if [ "$FORCE_REBUILD" -eq 1 ] || [ ! -f /usr/lib/lib971apriltag.so ]; then
    if [ ! -d "$TARGET_HOME/GpuDetectorJNI/.git" ]; then
      run_as_user git clone https://github.com/FRC-Team-4143/GpuDetectorJNI.git "$TARGET_HOME/GpuDetectorJNI"
    fi

    run_as_user python3 - "$TARGET_HOME/GpuDetectorJNI" <<'PY'
from pathlib import Path
import sys

root = Path(sys.argv[1])

cm = root / "CMakeLists.txt"
cs = cm.read_text()
cs = cs.replace("find_package(wpilib REQUIRED)", "find_package(wpiutil REQUIRED)")
if "/usr/local/cuda/include/cccl" not in cs:
    old = "include_directories( . /usr/local/cuda/include ${JNI_INCLUDE_DIRS} ${OpenCV_INCLUDE_DIRS})"
    new = "include_directories( . /usr/local/cuda/include /usr/local/cuda/include/cccl ${JNI_INCLUDE_DIRS} ${OpenCV_INCLUDE_DIRS})"
    assert old in cs, "Unexpected GpuDetectorJNI CMakeLists.txt include_directories line"
    cs = cs.replace(old, new, 1)
cm.write_text(cs)

cu = root / "frc971/orin/971apriltag.cu"
s = cu.read_text()
old_inc = "#include <cub/iterator/discard_output_iterator.cuh>\n#include <cub/iterator/transform_input_iterator.cuh>"
if old_inc in s:
    new_inc = """#include <thrust/iterator/discard_iterator.h>
#include <thrust/iterator/transform_iterator.h>

template <typename ValueType, typename ConversionOp, typename InputIteratorT>
using CubTransformInputIterator =
    thrust::transform_iterator<ConversionOp, InputIteratorT>;"""
    s = s.replace(old_inc, new_inc, 1)
s = s.replace("cub::TransformInputIterator", "CubTransformInputIterator")
s = s.replace("cub::DiscardOutputIterator<uint64_t>", "thrust::discard_iterator<>")
s = s.replace("cub::DiscardOutputIterator<uint32_t>", "thrust::discard_iterator<>")
cu.write_text(s)

th = root / "frc971/orin/transform_output_iterator.h"
ts = th.read_text()
if "operator+(Distance" not in ts:
    anchor = "  // equal to\n"
    add_op = """  // addition
  template <typename Distance>
  __host__ __device__ __forceinline__ self_type operator+(Distance n) const {
    self_type retval = *this;
    retval.ptr += n;
    return retval;
  }

"""
    assert anchor in ts, "Unexpected transform_output_iterator.h layout"
    th.write_text(ts.replace(anchor, add_op + anchor, 1))
print("Applied CUDA 13 / WPILib 2025 patches to GpuDetectorJNI.")
PY

    run_as_user bash -lc "
      set -euo pipefail
      export PATH=\$PATH:/usr/local/cuda/bin
      export JAVA_HOME=/usr/lib/jvm/java-17-openjdk-arm64/
      cd '$TARGET_HOME/GpuDetectorJNI/third_party/apriltag'
      mkdir -p build && cd build
      cmake .. && make -j'$BUILD_JOBS'
      cd '$TARGET_HOME/GpuDetectorJNI'
      rm -rf build && mkdir -p build && cd build
      cmake .. && make -j'$BUILD_JOBS'
    "
    cp "$TARGET_HOME/GpuDetectorJNI/build/lib971apriltag.so" /usr/lib/lib971apriltag.so
    ldconfig
    if ldd /usr/lib/lib971apriltag.so | grep -q "not found"; then
      ldd /usr/lib/lib971apriltag.so | grep "not found"
      echo "ERROR: Unresolved shared library dependency in lib971apriltag.so" >&2
      exit 1
    fi
  else
    echo "lib971apriltag.so already installed; skipping."
  fi

  echo "=== [4/7] Building FRC-Team-4143/photonvision (jetson-orin) ==="
  if [ "$FORCE_REBUILD" -eq 1 ] || [ ! -f /opt/photonvision/photonvision.jar ]; then
    if [ ! -d "$TARGET_HOME/photonvision/.git" ]; then
      run_as_user git clone -b jetson-orin \
        https://github.com/FRC-Team-4143/photonvision.git "$TARGET_HOME/photonvision"
    fi

    run_as_user bash -lc "
      set -euo pipefail
      export JAVA_HOME=/usr/lib/jvm/java-17-openjdk-arm64/
      export PATH=\$PATH:/usr/local/cuda/bin
      cd '$TARGET_HOME/photonvision'

      PNPM_BIN=\"\$PWD/photon-server/.gradle/pnpm/pnpm-latest/bin\"
      if [ ! -x \"\$PNPM_BIN/pnpm\" ]; then
        ./gradlew :photon-server:pnpmSetup --max-workers='$BUILD_JOBS'
      fi

      WS='photon-client/pnpm-workspace.yaml'
      if [ ! -f \"\$WS\" ] || ! grep -q 'allowBuilds:' \"\$WS\"; then
        cat >> \"\$WS\" <<'PYEOF'
allowBuilds:
  \"@parcel/watcher\": false
  core-js: false
  esbuild: true
PYEOF
      fi

      ./gradlew --stop || true
      PATH=\"\$PNPM_BIN:\$PATH\" ./gradlew shadowJar --max-workers='$BUILD_JOBS'
      ./gradlew --stop || true
    "

    PV_JAR="$(find "$TARGET_HOME/photonvision/photon-server/build/libs" -maxdepth 1 -name 'photonvision-*.jar' ! -name '*-sources.jar' ! -name '*-javadoc.jar' | head -n 1)"
    [ -n "$PV_JAR" ] || { echo "ERROR: PhotonVision jar not found" >&2; exit 1; }
    mkdir -p /opt/photonvision
    cp "$PV_JAR" /opt/photonvision/photonvision.jar
    chown -R "$TARGET_USER:$TARGET_USER" /opt/photonvision
  else
    echo "/opt/photonvision/photonvision.jar already installed; skipping."
  fi

  cleanup_swap
  CREATED_SWAP=0
else
  echo "=== [2-4/7] Skipping WPILib/CUDA/PhotonVision compilation (--skip-pv-build) ==="
fi

echo "=== [5/7] Installing Pure-MJPEG Camera Mux (setup_cam_mux.sh) ==="
bash "$SCRIPT_DIR/setup_cam_mux.sh" --user "$TARGET_USER"

echo "=== [6/7] Installing systemd services (photonvision + avahi alias + boot order) ==="
cat > /usr/local/bin/avahi-photonvision-alias.sh <<AVAHI_EOF
#!/bin/bash
set -u
ALIAS="${PV_ALIAS}"
PUB_PID=""
LAST_IP=""

get_ip() {
  local ip=""
  ip=\$(ip -4 -o addr show dev enP8p1s0 scope global 2>/dev/null | awk '{print \$4}' | cut -d/ -f1 | head -n1)
  if [ -z "\$ip" ]; then
    ip=\$(ip -4 -o addr show dev wlP1p1s0 scope global 2>/dev/null | awk '{print \$4}' | cut -d/ -f1 | head -n1)
  fi
  if [ -z "\$ip" ]; then
    ip=\$(ip -4 -o addr show scope global 2>/dev/null | awk '\$2 !~ /^(lo|docker|l4tbr|br-|veth)/ {print \$4}' | cut -d/ -f1 | head -n1)
  fi
  echo "\$ip"
}

is_alive() {
  [ -n "\$PUB_PID" ] && ps -p "\$PUB_PID" -o stat= 2>/dev/null | grep -qv '^Z'
}

cleanup() {
  [ -n "\$PUB_PID" ] && kill "\$PUB_PID" 2>/dev/null || true
  exit 0
}
trap cleanup INT TERM

while true; do
  IP=\$(get_ip)
  if [ -n "\$IP" ] && { [ "\$IP" != "\$LAST_IP" ] || ! is_alive; }; then
    [ -n "\$PUB_PID" ] && kill "\$PUB_PID" 2>/dev/null || true
    wait "\$PUB_PID" 2>/dev/null || true
    avahi-publish -a -R "\$ALIAS" "\$IP" &
    PUB_PID=\$!
    LAST_IP="\$IP"
  fi
  sleep 5
done
AVAHI_EOF
chmod +x /usr/local/bin/avahi-photonvision-alias.sh

cat > /etc/systemd/system/avahi-photonvision.service <<UNIT_EOF
[Unit]
Description=Publish ${PV_ALIAS} mDNS alias alongside system hostname
After=avahi-daemon.service network-online.target
Requires=avahi-daemon.service

[Service]
Type=simple
ExecStart=/usr/local/bin/avahi-photonvision-alias.sh
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
UNIT_EOF

cat > /etc/systemd/system/photonvision.service <<UNIT_EOF
[Unit]
Description=PhotonVision (4143 jetson-orin fork)
After=network-online.target cam-mux@0.service cam-mux@1.service cam-mux@2.service cam-mux@3.service
Wants=network-online.target

[Service]
Type=simple
User=${TARGET_USER}
WorkingDirectory=/opt/photonvision
ExecStartPre=/bin/sleep 15
ExecStart=/usr/bin/java -jar /opt/photonvision/photonvision.jar
SuccessExitStatus=143
Restart=always
RestartSec=5
Environment="LD_LIBRARY_PATH=/usr/local/lib:/usr/local/cuda/lib64:/usr/lib/jvm/java-17-openjdk-arm64/lib/server"

[Install]
WantedBy=multi-user.target
UNIT_EOF

if [ -f /etc/systemd/system/iSpy.service ]; then
  mkdir -p /etc/systemd/system/iSpy.service.d
  cat > /etc/systemd/system/iSpy.service.d/10-cam-mux-order.conf <<'EOF'
[Unit]
After=cam-mux@0.service cam-mux@1.service cam-mux@2.service cam-mux@3.service
EOF
fi

systemctl daemon-reload
systemctl enable --now avahi-photonvision.service
systemctl enable --now photonvision.service || true
if [ -f /etc/systemd/system/iSpy.service ]; then
  systemctl enable iSpy.service
fi

if [ "$ENABLE_HEADLESS" -eq 1 ]; then
  echo "Setting default boot target to headless (multi-user.target)..."
  systemctl set-default multi-user.target
fi

if [ "$CLEAN_BUILD_DIRS" -eq 1 ]; then
  echo "Removing build trees to free disk space..."
  rm -rf "$TARGET_HOME/allwpilib" "$TARGET_HOME/GpuDetectorJNI" "$TARGET_HOME/photonvision"
fi

echo "=== [7/7] Setup complete! ==="
for s in iSpy photonvision avahi-photonvision cam-mux@0 cam-mux@1 cam-mux@2 cam-mux@3; do
  printf "%-20s %-12s %s\n" "$s" \
    "$(systemctl is-active "$s" 2>/dev/null || true)" \
    "$(systemctl is-enabled "$s" 2>/dev/null || true)"
done
echo "Dashboards: http://$(hostname).local:5000  |  http://${PV_ALIAS}:5800"
