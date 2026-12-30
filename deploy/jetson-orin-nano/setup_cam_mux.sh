#!/usr/bin/env bash
# Universal Jetson Orin Nano Camera-Mux Installer (Camera Mux ONLY — no iSpy or PV install)
# Installs and configures:
#   - v4l2loopback (8 fixed slots: /dev/video10..13 for iSpy, /dev/video20..23 for PV, max_buffers=4)
#   - udev rule exposing ONLY /dev/video20..23 under /dev/v4l/by-path/ (required by PV, hides 10..13)
#   - /usr/local/bin/mjpg-tee (pure-C raw MJPEG splitter + synthetic 120 FPS file simulator)
#   - /usr/local/bin/cam-mux-worker.sh & cam-mux@.service (auto-starts & auto-restarts per camera)
#   - /usr/local/bin/ispy-pv-cams (setup | sync | probe | sim | stress-test | status)
set -euo pipefail

TARGET_USER="${TARGET_USER:-${SUDO_USER:-team2207}}"
TARGET_HOME="$(getent passwd "$TARGET_USER" | cut -d: -f6 || true)"
[ -n "$TARGET_HOME" ] || { echo "ERROR: user '$TARGET_USER' not found" >&2; exit 1; }

while [ $# -gt 0 ]; do
  case "$1" in
    --user)
      TARGET_USER="$2"
      TARGET_HOME="$(getent passwd "$TARGET_USER" | cut -d: -f6 || true)"
      [ -n "$TARGET_HOME" ] || { echo "ERROR: user '$TARGET_USER' not found" >&2; exit 1; }
      shift 2
      ;;
    -h|--help)
      cat <<EOF
Usage: sudo $0 [--user USERNAME]
Installs ONLY the camera multiplexer layer (v4l2loopback, mjpg-tee, udev rule, cam-mux@.service, ispy-pv-cams).
Does NOT install or modify iSpy or PhotonVision.
EOF
      exit 0
      ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

[ "$(id -u)" -eq 0 ] || { echo "ERROR: Run with sudo" >&2; exit 1; }

echo "=== [1/4] Installing camera-mux system dependencies ==="
apt-get update
apt-get install -y \
  v4l2loopback-dkms v4l2loopback-utils v4l-utils gcc python3 \
  gstreamer1.0-tools gstreamer1.0-plugins-base gstreamer1.0-plugins-good

echo "=== [2/4] Compiling /usr/local/bin/mjpg-tee ==="
cat > /tmp/mjpg-tee.c <<'C_EOF'
#include <errno.h>
#include <fcntl.h>
#include <linux/videodev2.h>
#include <poll.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define MAX_OUT 16
#define REQ_BUFS 4

static volatile sig_atomic_t running = 1;
static void on_sig(int sig) { (void)sig; running = 0; }

static int xioctl(int fd, unsigned long req, void *arg) {
    int r;
    do { r = ioctl(fd, req, arg); } while (r == -1 && errno == EINTR);
    return r;
}

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void ns_to_ts(uint64_t ns, struct timespec *ts) {
    ts->tv_sec = (time_t)(ns / 1000000000ULL);
    ts->tv_nsec = (long)(ns % 1000000000ULL);
}

/* Outputs use the V4L2 streaming writer API instead of write(): v4l2loopback
 * only restores exclusive_caps output capability on close when the opener
 * started a VIDEO_OUTPUT stream. */
typedef struct {
    int fd;
    const char *path;
    void *buf_ptrs[REQ_BUFS];
    size_t buf_lens[REQ_BUFS];
    uint32_t n_bufs;
    int streaming;
} output_t;

static void init_outputs(output_t *outs, int n_out) {
    for (int i = 0; i < n_out; i++) {
        memset(&outs[i], 0, sizeof(outs[i]));
        outs[i].fd = -1;
    }
}

static void close_outputs(output_t *outs, int n_out) {
    for (int i = 0; i < n_out; i++) {
        if (outs[i].fd >= 0 && outs[i].streaming) {
            enum v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_OUTPUT;
            xioctl(outs[i].fd, VIDIOC_STREAMOFF, &type);
        }
        for (uint32_t j = 0; j < outs[i].n_bufs; j++) {
            if (outs[i].buf_ptrs[j])
                munmap(outs[i].buf_ptrs[j], outs[i].buf_lens[j]);
            outs[i].buf_ptrs[j] = NULL;
        }
        outs[i].n_bufs = 0;
        outs[i].streaming = 0;
        if (outs[i].fd >= 0) {
            close(outs[i].fd);
            outs[i].fd = -1;
        }
    }
}

static void output_error(const output_t *out, const char *what) {
    fprintf(stderr, "output %s: %s: %s\n", out->path ? out->path : "?",
            what, strerror(errno));
}

static int setup_outputs(output_t *outs, char **out_paths, int n_out,
                         uint32_t w, uint32_t h, uint32_t fps,
                         uint32_t sizeimage, uint32_t colorspace) {
    for (int i = 0; i < n_out; i++) {
        output_t *out = &outs[i];
        out->path = out_paths[i];
        out->fd = open(out_paths[i], O_RDWR);
        if (out->fd < 0) { perror(out_paths[i]); return -1; }

        struct v4l2_format ofmt;
        memset(&ofmt, 0, sizeof(ofmt));
        ofmt.type = V4L2_BUF_TYPE_VIDEO_OUTPUT;
        ofmt.fmt.pix.width = w;
        ofmt.fmt.pix.height = h;
        ofmt.fmt.pix.pixelformat = V4L2_PIX_FMT_MJPEG;
        ofmt.fmt.pix.field = V4L2_FIELD_NONE;
        ofmt.fmt.pix.sizeimage = sizeimage;
        ofmt.fmt.pix.colorspace = colorspace;
        if (xioctl(out->fd, VIDIOC_S_FMT, &ofmt) < 0) {
            output_error(out, "VIDIOC_S_FMT");
            return -1;
        }

        struct v4l2_streamparm osp;
        memset(&osp, 0, sizeof(osp));
        osp.type = V4L2_BUF_TYPE_VIDEO_OUTPUT;
        osp.parm.output.timeperframe.numerator = 1;
        osp.parm.output.timeperframe.denominator = fps;
        xioctl(out->fd, VIDIOC_S_PARM, &osp);

        struct v4l2_requestbuffers req;
        memset(&req, 0, sizeof(req));
        req.count = REQ_BUFS;
        req.type = V4L2_BUF_TYPE_VIDEO_OUTPUT;
        req.memory = V4L2_MEMORY_MMAP;
        if (xioctl(out->fd, VIDIOC_REQBUFS, &req) < 0) {
            output_error(out, "VIDIOC_REQBUFS");
            return -1;
        }
        if (req.count < 1) {
            fprintf(stderr, "ERROR: output %s returned no buffers\n", out->path);
            return -1;
        }
        out->n_bufs = req.count > REQ_BUFS ? REQ_BUFS : req.count;

        for (uint32_t j = 0; j < out->n_bufs; j++) {
            struct v4l2_buffer b;
            memset(&b, 0, sizeof(b));
            b.type = V4L2_BUF_TYPE_VIDEO_OUTPUT;
            b.memory = V4L2_MEMORY_MMAP;
            b.index = j;
            if (xioctl(out->fd, VIDIOC_QUERYBUF, &b) < 0) {
                output_error(out, "VIDIOC_QUERYBUF");
                return -1;
            }
            out->buf_lens[j] = b.length;
            out->buf_ptrs[j] = mmap(NULL, b.length, PROT_READ | PROT_WRITE,
                                    MAP_SHARED, out->fd, b.m.offset);
            if (out->buf_ptrs[j] == MAP_FAILED) {
                out->buf_ptrs[j] = NULL;
                output_error(out, "mmap");
                return -1;
            }
        }

        enum v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_OUTPUT;
        if (xioctl(out->fd, VIDIOC_STREAMON, &type) < 0) {
            output_error(out, "VIDIOC_STREAMON");
            return -1;
        }
        out->streaming = 1;
    }
    return 0;
}

static int send_output_frame(output_t *out, const uint8_t *data, size_t len) {
    struct v4l2_buffer b;
    memset(&b, 0, sizeof(b));
    b.type = V4L2_BUF_TYPE_VIDEO_OUTPUT;
    b.memory = V4L2_MEMORY_MMAP;
    if (xioctl(out->fd, VIDIOC_DQBUF, &b) < 0) {
        if (errno == EAGAIN)
            return 0;
        output_error(out, "VIDIOC_DQBUF");
        return -1;
    }
    if (b.index >= out->n_bufs || !out->buf_ptrs[b.index]) {
        fprintf(stderr, "ERROR: output %s returned invalid buffer index %u\n",
                out->path, b.index);
        return -1;
    }
    size_t copy_len = len > out->buf_lens[b.index] ? out->buf_lens[b.index] : len;
    memcpy(out->buf_ptrs[b.index], data, copy_len);
    b.bytesused = (uint32_t)copy_len;
    b.timestamp.tv_sec = 0;
    b.timestamp.tv_usec = 0;
    if (xioctl(out->fd, VIDIOC_QBUF, &b) < 0) {
        output_error(out, "VIDIOC_QBUF");
        return -1;
    }
    return 0;
}

static int send_output_frame_all(output_t *outs, int n_out,
                                 const uint8_t *data, size_t len) {
    for (int i = 0; i < n_out; i++) {
        if (send_output_frame(&outs[i], data, len) < 0)
            return -1;
    }
    return 0;
}

static uint8_t *read_jpeg_file(const char *path, size_t *out_len) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror(path); return NULL; }
    struct stat st;
    if (fstat(fd, &st) < 0 || st.st_size < 2) {
        fprintf(stderr, "ERROR: invalid JPEG file: %s\n", path);
        close(fd);
        return NULL;
    }
    size_t sz = (size_t)st.st_size;
    uint8_t *buf = (uint8_t *)malloc(sz);
    if (!buf) { close(fd); return NULL; }
    size_t got = 0;
    while (got < sz) {
        ssize_t n = read(fd, buf + got, sz - got);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            perror("read jpeg");
            free(buf);
            close(fd);
            return NULL;
        }
        got += (size_t)n;
    }
    close(fd);
    if (buf[0] != 0xFF || buf[1] != 0xD8) {
        fprintf(stderr, "ERROR: %s does not start with JPEG SOI marker\n", path);
        free(buf);
        return NULL;
    }
    *out_len = sz;
    return buf;
}

int main(int argc, char **argv) {
    int argi = 1;
    int rate = 0;
    const char *file_path = NULL;

    while (argi + 1 < argc) {
        if (strcmp(argv[argi], "--rate") == 0) {
            rate = atoi(argv[argi + 1]);
            argi += 2;
        } else if (strcmp(argv[argi], "--file") == 0) {
            file_path = argv[argi + 1];
            argi += 2;
        } else {
            break;
        }
    }

    signal(SIGINT, on_sig);
    signal(SIGTERM, on_sig);
    signal(SIGPIPE, SIG_IGN);

    output_t outs[MAX_OUT];
    init_outputs(outs, MAX_OUT);

    /* Synthetic JPEG file playback mode (0 physical cameras required) */
    if (file_path != NULL) {
        if (argc - argi < 3) {
            fprintf(stderr, "Usage: %s --file frame.jpg [--rate FPS] <w> <h> <out1> [out2 ...]\n", argv[0]);
            return 1;
        }
        uint32_t w = (uint32_t)atoi(argv[argi++]);
        uint32_t h = (uint32_t)atoi(argv[argi++]);
        int n_out = argc - argi;
        if (n_out > MAX_OUT) n_out = MAX_OUT;
        if (n_out <= 0) return 1;
        uint32_t out_fps = (rate > 0) ? (uint32_t)rate : 30;

        size_t len = 0;
        uint8_t *jpg = read_jpeg_file(file_path, &len);
        if (!jpg) return 1;

        uint32_t sizeimage = w * h;
        if (sizeimage < (uint32_t)(len + 4096)) sizeimage = (uint32_t)(len + 4096);

        if (setup_outputs(outs, &argv[argi], n_out, w, h, out_fps,
                          sizeimage, V4L2_COLORSPACE_JPEG) < 0) {
            close_outputs(outs, n_out);
            free(jpg);
            return 1;
        }
        fprintf(stderr, "mjpg-tee (synthetic): %s (%zu B) -> %d outputs, MJPG %ux%u @ %u fps\n",
                file_path, len, n_out, w, h, out_fps);

        int failed = 0;
        uint64_t period_ns = 1000000000ULL / (uint64_t)out_fps;
        uint64_t next_ns = now_ns();
        while (running) {
            if (send_output_frame_all(outs, n_out, jpg, len) < 0) {
                failed = 1;
                break;
            }
            next_ns += period_ns;
            uint64_t t = now_ns();
            if (next_ns < t) next_ns = t + period_ns;
            struct timespec ts;
            ns_to_ts(next_ns, &ts);
            if (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, NULL) == EINTR && !running)
                break;
        }
        close_outputs(outs, n_out);
        free(jpg);
        return failed;
    }

    /* Live physical V4L2 camera tee mode (with optional --rate frame repetition) */
    if (argc - argi < 5) {
        fprintf(stderr, "Usage: %s [--rate FPS] <in_dev> <w> <h> <fps> <out1> [out2 ...]\n", argv[0]);
        return 1;
    }
    const char *in_dev = argv[argi++];
    uint32_t req_w = (uint32_t)atoi(argv[argi++]);
    uint32_t req_h = (uint32_t)atoi(argv[argi++]);
    uint32_t req_fps = (uint32_t)atoi(argv[argi++]);
    int n_out = argc - argi;
    if (n_out > MAX_OUT) n_out = MAX_OUT;
    if (n_out <= 0) return 1;

    int in_fd = open(in_dev, O_RDWR);
    if (in_fd < 0) { perror("open input"); return 1; }

    struct v4l2_format fmt;
    memset(&fmt, 0, sizeof(fmt));
    fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    fmt.fmt.pix.width = req_w;
    fmt.fmt.pix.height = req_h;
    fmt.fmt.pix.pixelformat = V4L2_PIX_FMT_MJPEG;
    fmt.fmt.pix.field = V4L2_FIELD_NONE;
    if (xioctl(in_fd, VIDIOC_S_FMT, &fmt) < 0) { perror("input VIDIOC_S_FMT"); return 1; }
    if (fmt.fmt.pix.pixelformat != V4L2_PIX_FMT_MJPEG) {
        fprintf(stderr, "ERROR: camera did not accept MJPEG format\n");
        return 1;
    }

    uint32_t w = fmt.fmt.pix.width;
    uint32_t h = fmt.fmt.pix.height;
    uint32_t sizeimage = fmt.fmt.pix.sizeimage;
    if (sizeimage < w * h) sizeimage = w * h;

    struct v4l2_streamparm sp;
    memset(&sp, 0, sizeof(sp));
    sp.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    sp.parm.capture.timeperframe.numerator = 1;
    sp.parm.capture.timeperframe.denominator = req_fps;
    if (xioctl(in_fd, VIDIOC_S_PARM, &sp) < 0) perror("input VIDIOC_S_PARM (continuing)");

    uint32_t out_fps = (rate > 0) ? (uint32_t)rate : req_fps;
    if (setup_outputs(outs, &argv[argi], n_out, w, h, out_fps,
                      sizeimage, fmt.fmt.pix.colorspace) < 0) {
        close_outputs(outs, n_out);
        close(in_fd);
        return 1;
    }

    struct v4l2_requestbuffers req;
    memset(&req, 0, sizeof(req));
    req.count = REQ_BUFS;
    req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    req.memory = V4L2_MEMORY_MMAP;
    if (xioctl(in_fd, VIDIOC_REQBUFS, &req) < 0) {
        perror("VIDIOC_REQBUFS");
        close_outputs(outs, n_out);
        close(in_fd);
        return 1;
    }

    void *buf_ptrs[REQ_BUFS];
    size_t buf_lens[REQ_BUFS];
    for (uint32_t i = 0; i < req.count; i++) {
        struct v4l2_buffer b;
        memset(&b, 0, sizeof(b));
        b.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        b.memory = V4L2_MEMORY_MMAP;
        b.index = i;
        if (xioctl(in_fd, VIDIOC_QUERYBUF, &b) < 0) { perror("VIDIOC_QUERYBUF"); return 1; }
        buf_lens[i] = b.length;
        buf_ptrs[i] = mmap(NULL, b.length, PROT_READ | PROT_WRITE, MAP_SHARED, in_fd, b.m.offset);
        if (buf_ptrs[i] == MAP_FAILED) { perror("mmap"); return 1; }
        if (xioctl(in_fd, VIDIOC_QBUF, &b) < 0) { perror("VIDIOC_QBUF"); return 1; }
    }

    enum v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if (xioctl(in_fd, VIDIOC_STREAMON, &type) < 0) { perror("VIDIOC_STREAMON"); return 1; }

    fprintf(stderr, "mjpg-tee: %s -> %d outputs, MJPG %ux%u (in=%u fps, out=%u fps, buf=%u B)\n",
            in_dev, n_out, w, h, req_fps, out_fps, sizeimage);

    int failed = 0;
    uint8_t *last_frame = (rate > 0) ? (uint8_t *)malloc(sizeimage) : NULL;
    size_t last_len = 0;
    uint64_t period_ns = (rate > 0) ? (1000000000ULL / (uint64_t)rate) : 0;
    uint64_t next_ns = now_ns() + period_ns;

    struct pollfd pfd = { .fd = in_fd, .events = POLLIN };
    while (running) {
        int timeout_ms = 500;
        if (rate > 0) {
            uint64_t t = now_ns();
            timeout_ms = (next_ns > t) ? (int)((next_ns - t) / 1000000ULL) : 0;
            if (timeout_ms > 50) timeout_ms = 50;
        }
        int pr = poll(&pfd, 1, timeout_ms);
        if (pr < 0) {
            if (errno == EINTR) continue;
            perror("poll");
            failed = 1;
            break;
        }
        if (pr > 0 && (pfd.revents & POLLIN)) {
            struct v4l2_buffer b;
            memset(&b, 0, sizeof(b));
            b.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
            b.memory = V4L2_MEMORY_MMAP;
            if (xioctl(in_fd, VIDIOC_DQBUF, &b) < 0) {
                if (errno == EAGAIN || errno == EINTR) continue;
                perror("VIDIOC_DQBUF");
                failed = 1;
                break;
            }
            if (b.bytesused > 0 && b.bytesused <= sizeimage) {
                if (rate > 0 && last_frame) {
                    memcpy(last_frame, buf_ptrs[b.index], b.bytesused);
                    last_len = b.bytesused;
                } else if (send_output_frame_all(outs, n_out, buf_ptrs[b.index], b.bytesused) < 0) {
                    failed = 1;
                }
            }
            if (failed) break;
            if (xioctl(in_fd, VIDIOC_QBUF, &b) < 0) { perror("VIDIOC_QBUF"); failed = 1; break; }
        }
        if (rate > 0 && last_len > 0) {
            uint64_t t = now_ns();
            if (t >= next_ns) {
                if (send_output_frame_all(outs, n_out, last_frame, last_len) < 0) {
                    failed = 1;
                    break;
                }
                next_ns += period_ns;
                if (next_ns < t) next_ns = t + period_ns;
            }
        }
    }

    xioctl(in_fd, VIDIOC_STREAMOFF, &type);
    for (uint32_t i = 0; i < req.count; i++) munmap(buf_ptrs[i], buf_lens[i]);
    close_outputs(outs, n_out);
    close(in_fd);
    free(last_frame);
    return failed;
}
C_EOF

gcc -O2 -Wall -o /usr/local/bin/mjpg-tee /tmp/mjpg-tee.c
rm -f /tmp/mjpg-tee.c

echo "=== [3/4] Installing /usr/local/bin/ispy-pv-cams ==="
cat > /usr/local/bin/ispy-pv-cams <<'SCRIPT'
#!/usr/bin/env bash
set -euo pipefail

CONF_DIR="/etc/ispy-pv-mux"
PORT_MAP="${CONF_DIR}/port_map.json"
WORKER="/usr/local/bin/cam-mux-worker.sh"
SERVICE_FILE="/etc/systemd/system/cam-mux@.service"
UDEV_RULE="/etc/udev/rules.d/99-pv-loopback-bypath.rules"
TEE_BIN="/usr/local/bin/mjpg-tee"
RUNTIME_USER="__RUNTIME_USER__"
RUNTIME_HOME="__RUNTIME_HOME__"

die() { echo "ERROR: $*" >&2; exit 1; }
need_root() { [ "$(id -u)" -eq 0 ] || die "Run with sudo"; }

stop_all_mux() {
  for s in 0 1 2 3; do
    systemctl stop "cam-mux@${s}.service" 2>/dev/null || true
  done
}

ensure_pv_bypath_symlinks() {
  mkdir -p /dev/v4l/by-path
  for n in 20 21 22 23; do
    if [ -e "/dev/video${n}" ]; then
      ln -sfn "../../video${n}" "/dev/v4l/by-path/platform-pv-loopback-video${n}"
    fi
  done
}

write_worker_and_unit() {
  cat > "$WORKER" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
CAM="$1"
ENV_FILE="/etc/ispy-pv-mux/cam${CAM}.env"
[ -f "$ENV_FILE" ] || { echo "Missing $ENV_FILE" >&2; exit 1; }
# shellcheck disable=SC1090
source "$ENV_FILE"

v4l2-ctl -d "$SRC" -c exposure_dynamic_framerate=0 2>/dev/null || true

if [ "${FMT:-MJPG}" = "MJPG" ]; then
  exec /usr/local/bin/mjpg-tee "$SRC" "$WIDTH" "$HEIGHT" "$FPS" "$ISPY_DEV" "$PV_DEV"
else
  exec gst-launch-1.0 v4l2src device="$SRC" \
    ! "video/x-raw,format=YUY2,width=${WIDTH},height=${HEIGHT},framerate=${FPS}/1" \
    ! tee name=t \
      t. ! queue leaky=downstream max-size-buffers=1 ! v4l2sink device="$ISPY_DEV" sync=false \
      t. ! queue leaky=downstream max-size-buffers=1 ! v4l2sink device="$PV_DEV" sync=false
fi
EOF
  chmod +x "$WORKER"

  cat > "$SERVICE_FILE" <<EOF
[Unit]
Description=Camera multiplexer for slot %i
After=network-online.target

[Service]
Type=simple
User=${RUNTIME_USER}
ExecStart=/usr/local/bin/cam-mux-worker.sh %i
Restart=always
RestartSec=2

[Install]
WantedBy=multi-user.target
EOF
  systemctl daemon-reload
}

cmd_setup() {
  need_root
  [ -x "$TEE_BIN" ] || die "Missing $TEE_BIN"

  if ! modinfo v4l2loopback >/dev/null 2>&1; then
    apt-get update && apt-get install -y v4l2loopback-dkms v4l2loopback-utils
  fi

  cat > /etc/modules-load.d/ispy-pv-loopback.conf <<'EOF'
v4l2loopback
EOF
  cat > /etc/modprobe.d/ispy-pv-loopback.conf <<'EOF'
options v4l2loopback devices=8 video_nr=10,11,12,13,20,21,22,23 exclusive_caps=1 max_buffers=4 card_label=iSpy_Cam0,iSpy_Cam1,iSpy_Cam2,iSpy_Cam3,PV_Cam0,PV_Cam1,PV_Cam2,PV_Cam3
EOF
  cat > "$UDEV_RULE" <<'EOF'
SUBSYSTEM=="video4linux", KERNEL=="video2[0-3]", SYMLINK+="v4l/by-path/platform-pv-loopback-%k"
EOF
  udevadm control --reload-rules 2>/dev/null || true

  local cur_bufs
  cur_bufs="$(cat /sys/module/v4l2loopback/parameters/max_buffers 2>/dev/null || echo 0)"
  if [ ! -e /dev/video10 ] || [ ! -e /dev/video23 ] || [ "$cur_bufs" -lt 4 ]; then
    stop_all_mux
    modprobe -r v4l2loopback 2>/dev/null || true
    modprobe v4l2loopback \
      devices=8 \
      video_nr=10,11,12,13,20,21,22,23 \
      exclusive_caps=1 \
      max_buffers=4 \
      card_label=iSpy_Cam0,iSpy_Cam1,iSpy_Cam2,iSpy_Cam3,PV_Cam0,PV_Cam1,PV_Cam2,PV_Cam3
  fi

  ensure_pv_bypath_symlinks
  mkdir -p "$CONF_DIR"
  write_worker_and_unit
  echo "Setup complete. Slots: StreamA=/dev/video10..13, StreamB(by-path)=/dev/video20..23 (max_buffers=4)"
}

discover_cameras_json() {
  local req_fps="${1:-auto}"
  local req_res="${2:-auto}"
  local write_map="${3:-0}"
  local rebind="${4:-0}"
  python3 - "$req_fps" "$req_res" "$PORT_MAP" "$write_map" "$rebind" <<'PY'
import glob, json, os, re, subprocess, sys
from collections import Counter

req_fps, req_res, map_path, write_map, rebind = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4] == "1", sys.argv[5] == "1"

paths = sorted(glob.glob("/dev/v4l/by-path/*-video-index*"))
if not paths:
    paths = sorted(glob.glob("/dev/video*"))

seen_real = set()
cams = []
for p in paths:
    real = os.path.realpath(p)
    if real in seen_real:
        continue
    seen_real.add(real)
    info = subprocess.run(["v4l2-ctl", "-d", real, "--info"], capture_output=True, text=True).stdout
    if "v4l2 loopback" in info.lower():
        continue

    vname = os.path.basename(real)
    sys_dev = os.path.realpath(f"/sys/class/video4linux/{vname}/device") if os.path.exists(f"/sys/class/video4linux/{vname}/device") else ""
    m_bus = re.search(r"/(usb\d+)/", sys_dev)
    usb_bus = m_bus.group(1) if m_bus else "unknown"

    fmts = subprocess.run(["v4l2-ctl", "-d", real, "--list-formats-ext"], capture_output=True, text=True).stdout
    cur_fmt = None
    cur_w = cur_h = None
    modes = []
    for line in fmts.splitlines():
        mf = re.search(r"\[\d+\]:\s*'(\w+)'", line)
        if mf:
            f = mf.group(1)
            cur_fmt = f if f in ("MJPG", "YUYV") else None
            cur_w = cur_h = None
            continue
        if not cur_fmt:
            continue
        ms = re.search(r"Size:\s*Discrete\s*(\d+)x(\d+)", line)
        if ms:
            cur_w, cur_h = int(ms.group(1)), int(ms.group(2))
            continue
        mfps = re.search(r"\((\d+(?:\.\d+)?)\s*fps\)", line)
        if mfps and cur_w and cur_h:
            modes.append((cur_fmt, cur_w, cur_h, int(round(float(mfps.group(1))))))
    if not modes:
        continue
    cams.append({"source": p, "real": real, "bus": usb_bus, "modes": modes})

port_map = {}
if not rebind and os.path.exists(map_path):
    try:
        port_map = json.loads(open(map_path).read())
    except Exception:
        port_map = {}

used_slots = set(port_map.values())
assigned, unmapped = [], []
for c in cams:
    if c["source"] in port_map and port_map[c["source"]] in (0, 1, 2, 3):
        assigned.append((port_map[c["source"]], c))
    else:
        unmapped.append(c)

for c in unmapped:
    free = [s for s in range(4) if s not in used_slots]
    if not free:
        break
    slot = free[0]
    used_slots.add(slot)
    port_map[c["source"]] = slot
    assigned.append((slot, c))

assigned.sort(key=lambda x: x[0])
if write_map:
    os.makedirs(os.path.dirname(map_path), exist_ok=True)
    with open(map_path, "w") as f:
        json.dump(port_map, f, indent=2)

bus_counts = Counter(c["bus"] for _, c in assigned)

def res_tier(w, h):
    if 1200 <= w <= 1360 and 700 <= h <= 864:
        return 4
    if 640 <= w <= 1024 and 400 <= h <= 768:
        return 3
    if w > 1360:
        return 2
    return 1

results = []
for slot, c in assigned:
    bus_n = bus_counts[c["bus"]]
    cap = (60 if bus_n >= 3 else 100) if req_fps == "auto" else int(req_fps)
    modes = c["modes"]
    if req_res != "auto":
        rw, rh = map(int, req_res.split("x"))
        filt = [m for m in modes if m[1] == rw and m[2] == rh]
        if filt:
            modes = filt
    within_cap = [m for m in modes if m[3] <= cap]
    pool = within_cap if within_cap else modes

    def score(m):
        fmt, w, h, fps = m
        return (1 if fps >= 24 else 0, 1 if fmt == "MJPG" else 0, res_tier(w, h),
                min(fps, cap) if fps <= cap else -fps, -abs(w * h - 1280 * 800))

    fmt, w, h, fps = max(pool, key=score)
    note = f"WARN: camera lacks <={cap}fps mode; running {fps}fps (run 'probe')" if fps > cap else ""
    results.append({
        "slot": slot, "source": c["source"], "real": c["real"],
        "bus": c["bus"], "bus_cams": bus_n, "fmt": fmt,
        "width": w, "height": h, "fps": fps,
        "ispy": f"/dev/video{10 + slot}", "pv": f"/dev/video{20 + slot}", "note": note,
    })

print(json.dumps({"total_found": len(cams), "cams": results}))
PY
}

cmd_sync() {
  need_root
  local req_fps="auto" req_res="auto" rebind=0
  while [ $# -gt 0 ]; do
    case "$1" in
      --fps) req_fps="${2:-}"; shift 2 ;;
      --res) req_res="${2:-}"; shift 2 ;;
      --rebind) rebind=1; shift ;;
      *) die "Unknown option: $1" ;;
    esac
  done

  [ -e /dev/video10 ] && [ -e /dev/video23 ] || cmd_setup
  ensure_pv_bypath_symlinks
  mkdir -p "$CONF_DIR"
  write_worker_and_unit
  stop_all_mux
  rm -f "$CONF_DIR"/cam*.env

  local json_out
  json_out=$(discover_cameras_json "$req_fps" "$req_res" 1 "$rebind")

  python3 - "$json_out" "$CONF_DIR" <<'PY'
import json, pathlib, sys
data = json.loads(sys.argv[1])
conf_dir = pathlib.Path(sys.argv[2])
cams = data["cams"]
if not cams:
    print("No physical cameras detected (use 'sudo ispy-pv-cams sim' to simulate cameras).")
    sys.exit(0)
print(f"{'Slot':<5} {'Dev':<12} {'Bus':<6} {'Mode':<19} {'StreamA':<13} {'StreamB(PV)':<13} {'Note'}")
for c in cams:
    (conf_dir / f"cam{c['slot']}.env").write_text(
        f'SRC="{c["source"]}"\nFMT="{c["fmt"]}"\nWIDTH={c["width"]}\nHEIGHT={c["height"]}\n'
        f'FPS={c["fps"]}\nISPY_DEV="{c["ispy"]}"\nPV_DEV="{c["pv"]}"\n'
    )
    print(f"{c['slot']:<5} {c['real']:<12} {c['bus']:<6} {c['fmt']} {c['width']}x{c['height']}@{c['fps']:<7} {c['ispy']:<13} {c['pv']:<13} {c['note']}")
PY

  for slot in 0 1 2 3; do
    if [ -f "$CONF_DIR/cam${slot}.env" ]; then
      systemctl enable --now "cam-mux@${slot}.service"
    else
      systemctl disable --now "cam-mux@${slot}.service" 2>/dev/null || true
    fi
  done
  echo "Slots pinned in $PORT_MAP (use '--rebind' only if you intentionally swap ports)."
}

cmd_probe() {
  need_root
  echo "Stopping cam-mux temporarily to measure real camera frame sizes & FPS..."
  stop_all_mux
  local json_out
  json_out=$(discover_cameras_json auto auto 0 0)
  python3 - "$json_out" <<'PY'
import json, re, subprocess, sys
cams = json.loads(sys.argv[1])["cams"]
if not cams:
    print("No physical cameras found."); sys.exit(0)
bus_mbps = {}
for c in cams:
    if c["fmt"] != "MJPG":
        print(f"Slot {c['slot']} ({c['real']}): {c['fmt']} (skipping MJPG byte probe)"); continue
    cmd = (
        f'v4l2-ctl -d {c["real"]} --set-fmt-video=width={c["width"]},height={c["height"]},pixelformat=MJPG '
        f'--set-parm={c["fps"]} --stream-mmap --stream-count=100 --stream-to=- 2>/tmp/_v4l_probe.log | wc -c'
    )
    out = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True).stdout.strip()
    total_bytes = int(out) if out.isdigit() else 0
    log = open("/tmp/_v4l_probe.log").read()
    m = re.findall(r"(\d+\.\d+)\s*fps", log)
    meas_fps = float(m[-1]) if m else float(c["fps"])
    avg_kb = (total_bytes / 100.0) / 1024.0
    mb_s = (avg_kb * meas_fps) / 1024.0
    bus_mbps[c["bus"]] = bus_mbps.get(c["bus"], 0.0) + mb_s
    print(f"Slot {c['slot']} ({c['real']} on {c['bus']}): {c['width']}x{c['height']} measured {meas_fps:.1f} fps, {avg_kb:.1f} KB/frame -> {mb_s:.1f} MB/s")
print("\n=== USB Bus Bandwidth Estimate (USB 2.0 real ceiling ~40 MB/s) ===")
for bus, tot in bus_mbps.items():
    verdict = "OK" if tot <= 38 else ("TIGHT - consider --fps 60" if tot <= 45 else "OVERLOADED - use --fps 60 or --res 640x480")
    print(f"  {bus}: {tot:.1f} MB/s total -> {verdict}")
PY
  echo "Run 'sudo ispy-pv-cams sync' to restart cam-mux."
}

generate_sim_jpeg() {
  local w="$1" h="$2" out="$3"
  mkdir -p "$CONF_DIR"
  if command -v gst-launch-1.0 >/dev/null 2>&1; then
    gst-launch-1.0 -q videotestsrc num-buffers=1 pattern=smpte \
      ! "video/x-raw,width=${w},height=${h}" ! videoconvert ! jpegenc quality=85 \
      ! filesink location="$out" && [ -s "$out" ] && return 0
  fi
  local py=""
  for cand in "${RUNTIME_HOME}/venvs/ispy/bin/python" "${RUNTIME_HOME}/iSpy-FRC/.venv/bin/python" "$(command -v python3)"; do
    [ -x "$cand" ] && { py="$cand"; break; }
  done
  "$py" - "$w" "$h" "$out" <<'PY'
import sys
w, h, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
import cv2, numpy as np
img = np.zeros((h, w, 3), dtype=np.uint8)
img[:, :, 0] = np.linspace(0, 255, w, dtype=np.uint8)[None, :]
img[:, :, 2] = np.linspace(0, 255, h, dtype=np.uint8)[:, None]
cv2.putText(img, f"SIM {w}x{h}", (40, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (255, 255, 255), 4)
assert cv2.imwrite(out, img, [cv2.IMWRITE_JPEG_QUALITY, 85])
PY
}

cmd_sim() {
  need_root
  local cams=4 fps=120 res="1280x800" source_mode="auto" image_path=""
  while [ $# -gt 0 ]; do
    case "$1" in
      --cams) cams="${2:-4}"; shift 2 ;;
      --fps) fps="${2:-120}"; shift 2 ;;
      --res) res="${2:-1280x800}"; shift 2 ;;
      --source) source_mode="${2:-auto}"; shift 2 ;;
      --image) image_path="${2:-}"; source_mode="synthetic"; shift 2 ;;
      *) die "Unknown option: $1" ;;
    esac
  done
  [[ "$cams" =~ ^[1-4]$ ]] || die "--cams must be 1..4"
  [[ "$res" =~ ^[0-9]+x[0-9]+$ ]] || die "--res must be WxH (e.g. 1280x800)"
  local rw="${res%x*}" rh="${res#*x}"

  [ -e /dev/video10 ] && [ -e /dev/video23 ] || cmd_setup
  ensure_pv_bypath_symlinks
  stop_all_mux

  local outs=()
  for ((i = 0; i < cams; i++)); do
    outs+=("/dev/video$((10 + i))" "/dev/video$((20 + i))")
  done

  local use_live=0 src="" fmt="" w="" h="" in_fps=""
  if [ "$source_mode" = "live" ] || [ "$source_mode" = "auto" ]; then
    local json_out
    json_out=$(discover_cameras_json auto auto 0 0)
    if read -r src fmt w h in_fps < <(python3 -c '
import json, sys
d = json.loads(sys.argv[1])["cams"]
if not d: sys.exit(1)
c = d[0]
print(c["real"], c["fmt"], c["width"], c["height"], c["fps"])
' "$json_out" 2>/dev/null); then
      if [ "$fmt" = "MJPG" ]; then
        use_live=1
      elif [ "$source_mode" = "live" ]; then
        die "Live camera $src is $fmt, not MJPG"
      fi
    elif [ "$source_mode" = "live" ]; then
      die "No physical camera found for --source live"
    fi
  fi

  if [ "$use_live" -eq 1 ]; then
    echo "Simulating ${cams} camera pairs @ ${fps} FPS using LIVE camera $src (MJPG ${w}x${h}@${in_fps})"
    echo "Outputs: ${outs[*]}"
    echo "Press Ctrl+C to stop, then run: sudo ispy-pv-cams sync"
    exec "$TEE_BIN" --rate "$fps" "$src" "$w" "$h" "$in_fps" "${outs[@]}"
  else
    if [ -z "$image_path" ]; then
      image_path="${CONF_DIR}/sim_${rw}x${rh}.jpg"
      if [ ! -s "$image_path" ]; then
        echo "Generating synthetic ${rw}x${rh} JPEG at $image_path ..."
        generate_sim_jpeg "$rw" "$rh" "$image_path"
      fi
    fi
    [ -f "$image_path" ] || die "Image not found: $image_path"
    echo "Simulating ${cams} camera pairs @ ${fps} FPS using SYNTHETIC JPEG $image_path (${rw}x${rh})"
    echo "Outputs: ${outs[*]}"
    echo "Press Ctrl+C to stop, then run: sudo ispy-pv-cams sync"
    exec "$TEE_BIN" --file "$image_path" --rate "$fps" "$rw" "$rh" "${outs[@]}"
  fi
}

cmd_status() {
  echo "=== Power Mode ==="
  nvpmodel -q 2>/dev/null || true
  echo "=== v4l2loopback max_buffers ==="
  cat /sys/module/v4l2loopback/parameters/max_buffers 2>/dev/null || echo "not loaded"
  echo "=== USB Camera Topology ==="
  lsusb -t 2>/dev/null | grep -E "Bus|Port|uvcvideo" || true
  echo "=== Smart Camera Choices (Dry-Run Preview) ==="
  local json_out
  json_out=$(discover_cameras_json auto auto 0 0)
  python3 - "$json_out" <<'PY'
import json, sys
for c in json.loads(sys.argv[1])["cams"]:
    note = f" [{c['note']}]" if c["note"] else ""
    print(f"Slot {c['slot']}: {c['real']} ({c['bus']}) -> {c['fmt']} {c['width']}x{c['height']}@{c['fps']} -> {c['ispy']} & {c['pv']}{note}")
PY
  echo "=== Mux Services (active / enabled) ==="
  for s in cam-mux@0 cam-mux@1 cam-mux@2 cam-mux@3; do
    printf "%-20s %-12s %s\n" "$s" \
      "$(systemctl is-active "$s" 2>/dev/null || true)" \
      "$(systemctl is-enabled "$s" 2>/dev/null || true)"
  done
}

case "${1:-status}" in
  setup) shift; cmd_setup "$@" ;;
  sync) shift; cmd_sync "$@" ;;
  probe) shift; cmd_probe "$@" ;;
  sim) shift; cmd_sim "$@" ;;
  stress-test) shift; cmd_sim --source live --cams 4 "$@" ;;
  status) shift; cmd_status "$@" ;;
  *)
    echo "Usage: $0 {setup|sync [--fps auto|60|100] [--res auto|1280x800] [--rebind]|probe|sim [--cams 1..4] [--fps 30|60|100|120] [--res 1280x800] [--source auto|live|synthetic] [--image FILE]|status}" >&2
    exit 1
    ;;
esac
SCRIPT

sed -i "s|__RUNTIME_USER__|${TARGET_USER}|g" /usr/local/bin/ispy-pv-cams
sed -i "s|__RUNTIME_HOME__|${TARGET_HOME}|g" /usr/local/bin/ispy-pv-cams
chmod +x /usr/local/bin/ispy-pv-cams

echo "=== [4/4] Initializing v4l2loopback, udev rule, and syncing cameras ==="
/usr/local/bin/ispy-pv-cams setup
/usr/local/bin/ispy-pv-cams sync || true
/usr/local/bin/ispy-pv-cams status

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
for cmd in vision-start vision-end ispy-start ispy-stop pv-start pv-stop; do
  if [ -f "$SCRIPT_DIR/$cmd" ]; then
    cp "$SCRIPT_DIR/$cmd" "/usr/local/bin/$cmd"
    chmod +x "/usr/local/bin/$cmd"
  fi
done