import subprocess
import sys
import os
import platform
import socket
import getpass
from pathlib import Path

# make the ispy package importable even when this file is run directly
if str(Path(__file__).resolve().parents[2]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from iSpy.boot._venv import record_python

SERVICE_NAME = "iSpy"
FIRST_BOOT_SERVICE_NAME = "ispy-first-boot"
DEFER_SERVICE_START_ENV = "ISPY_DEFER_SERVICE_START"
# ispy start -s installs the unit while the foreground supervisor still owns
# port 5000. starting systemd immediately would create a second supervisor
# that fails to bind. the child sets this so installation only enables the unit

def _defer_service_start() -> bool:
    return os.environ.get(DEFER_SERVICE_START_ENV, "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )

MDNS_HOSTNAME = "ispy"

MDNS_HOSTNAME_ENV = "ISPY_MDNS_HOSTNAME"

def _local_addresses() -> set[str]:
    addresses = {"127.0.0.1", "::1"}
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None):
            if info[4]:
                addresses.add(info[4][0])
    except OSError:
        pass
    try:
        result = subprocess.run(
            ["hostname", "-I"], check=False, text=True, capture_output=True
        )
        if result.returncode == 0:
            addresses.update(result.stdout.split())
    except OSError:
        pass
    return addresses

def _mdns_name_in_use(hostname: str) -> bool:
    try:
        infos = socket.getaddrinfo(f"{hostname}.local", None)
    except OSError:
        return False
    resolved = {info[4][0] for info in infos if len(info) > 4 and info[4]}
    if not resolved:
        return False
    # Keep our own advertised name when re-running the installer.
    return not resolved.issubset(_local_addresses())

def default_mdns_hostname() -> str:
    override = os.environ.get(MDNS_HOSTNAME_ENV, "").strip()
    if override:
        return override
    suffix = 1
    while True:
        candidate = MDNS_HOSTNAME if suffix == 1 else f"{MDNS_HOSTNAME}-{suffix}"
        if not _mdns_name_in_use(candidate):
            return candidate
        print(f"mDNS hostname {candidate}.local is already in use.")
        suffix += 1

def setup_mdns(hostname: str | None = None) -> None:
    hostname = hostname or default_mdns_hostname()
    platform_kind = get_platform()

    if platform_kind == "macos":
        _setup_mdns_macos(hostname)
        return

    if platform_kind not in ("linux_systemd", "linux_other"):
        print("mDNS setup skipped (unsupported platform).")
        return

    check = run(["systemctl", "list-unit-files", "avahi-daemon.service"], check=False)
    if "avahi-daemon.service" not in check.stdout:
        print("Installing avahi-daemon...")
        install = run(["sudo", "apt-get", "install", "-y", "avahi-daemon"], check=False)
        if install.returncode != 0:
            print(f"Failed to install avahi-daemon: {install.stderr.strip()}")
            print(
                f"Install it manually, then re-run setup_mdns() to get {hostname}.local"
            )
            return

    current = run(["hostname"], check=False).stdout.strip()
    if current != hostname:
        result = run(["sudo", "hostnamectl", "set-hostname", hostname], check=False)
        if result.returncode != 0:
            print(f"Failed to set hostname: {result.stderr.strip()}")
            return
        run(
            ["sudo", "sed", "-i", f"s/{current}/{hostname}/g", "/etc/hosts"],
            check=False,
        )

    run(["sudo", "systemctl", "enable", "avahi-daemon"], check=False)
    run(["sudo", "systemctl", "restart", "avahi-daemon"], check=False)
    print(f"mDNS ready - board will be reachable at http://{hostname}.local:5000")
    print("(requires a reboot if the hostname just changed)")

    _configure_dhcp_hostname(hostname)

def _setup_mdns_macos(hostname: str | None = None) -> None:
    hostname = hostname or default_mdns_hostname()
    current = run(["scutil", "--get", "LocalHostName"], check=False).stdout.strip()
    if current == hostname:
        print(f"mDNS already set - reachable at http://{hostname}.local:5000")
        return

    for cmd in (
        ["sudo", "scutil", "--set", "ComputerName", hostname],
        ["sudo", "scutil", "--set", "LocalHostName", hostname],
        ["sudo", "scutil", "--set", "HostName", hostname],
    ):
        result = run(cmd, check=False)
        if result.returncode != 0:
            print(f"Failed to set {cmd[-2]}: {result.stderr.strip()}")
            print(
                "Set it manually in System Settings > General > Sharing, "
                "or re-run setup_mdns()."
            )
            return

    run(["sudo", "killall", "-HUP", "mDNSResponder"], check=False)
    print(f"mDNS ready - board will be reachable at http://{hostname}.local:5000")

def _update_dhcpcd_hostname(existing: str, hostname: str) -> str:
    marker = "# iSpy hostname hint"
    lines = existing.splitlines()
    for index, line in enumerate(lines):
        if line.strip() != marker:
            continue
        if index + 1 < len(lines) and lines[index + 1].strip().startswith(
            "hostname "
        ):
            lines[index + 1] = f"hostname {hostname}"
        else:
            lines.insert(index + 1, f"hostname {hostname}")
        return "\n".join(lines) + "\n"

    prefix = existing.rstrip("\n")
    if prefix:
        prefix += "\n\n"
    return f"{prefix}{marker}\nhostname {hostname}\n"

def _configure_dhcp_hostname(hostname: str) -> None:
    # try dhcpcd first (common on raspberry pi os / armbian)
    dhcpcd_conf = "/etc/dhcpcd.conf"
    if os.path.exists(dhcpcd_conf):
        try:
            with open(dhcpcd_conf) as f:
                existing = f.read()
            updated = _update_dhcpcd_hostname(existing, hostname)
            if updated != existing:
                result = run(
                    ["sudo", "tee", dhcpcd_conf],
                    check=False,
                    input=updated,
                )
                if result.returncode != 0:
                    print(
                        "dhcpcd: could not set hostname hint (non-fatal): "
                        f"{result.stderr.strip()}"
                    )
                    return
                run(["sudo", "systemctl", "restart", "dhcpcd"], check=False)
                print(f"dhcpcd: configured hostname hint '{hostname}' for DHCP.")
        except Exception as exc:
            print(f"dhcpcd: could not set hostname hint (non-fatal): {exc}")

    # try networkmanager (used on some armbian builds)
    nm_conns = run(
        ["sudo", "nmcli", "-t", "-f", "NAME,DEVICE", "connection", "show", "--active"],
        check=False,
    )
    if nm_conns.returncode == 0 and nm_conns.stdout.strip():
        try:
            primary = run(
                ["sudo", "nmcli", "-t", "-f", "NAME", "general", "status"], check=False
            )
            conn_name = (
                primary.stdout.strip().split("\n")[0] if primary.stdout.strip() else ""
            )
            if conn_name:
                run(
                    [
                        "sudo",
                        "nmcli",
                        "connection",
                        "modify",
                        conn_name,
                        "ipv4.dhcp-send-hostname",
                        "yes",
                        "ipv4.dhcp-hostname",
                        hostname,
                    ],
                    check=False,
                )
                run(["sudo", "nmcli", "connection", "up", conn_name], check=False)
                print(f"NetworkManager: configured DHCP hostname '{hostname}'.")
        except Exception as exc:
            print(f"NetworkManager: could not set DHCP hostname (non-fatal): {exc}")

    # try systemd-networkd (fallback for minimal images)
    networkd_dir = "/etc/systemd/network"
    if os.path.isdir(networkd_dir):
        try:
            for conffile in os.listdir(networkd_dir):
                if conffile.endswith(".network"):
                    path = os.path.join(networkd_dir, conffile)
                    with open(path) as f:
                        existing = f.read()
                    if "Hostname" not in existing:
                        updated = (
                            f"{existing.rstrip()}\n\n[DHCP]\nHostname={hostname}\n"
                        )
                        result = run(
                            ["sudo", "tee", path], check=False, input=updated
                        )
                        if result.returncode == 0:
                            print(
                                "systemd-networkd: configured DHCP hostname in "
                                f"{conffile}."
                            )
        except Exception as exc:
            print(f"systemd-networkd: could not set DHCP hostname (non-fatal): {exc}")

def run(cmd, check=True, input=None):
    return subprocess.run(
        cmd, check=check, text=True, capture_output=True, input=input
    )

def get_platform():
    if platform.system() == "Windows":
        return "windows"
    if platform.system() == "Darwin":
        return "macos"
    result = run(["pidof", "systemd"], check=False)
    if result.returncode == 0:
        return "linux_systemd"
    return "linux_other"

def _make_python() -> str:
    python = sys.executable
    record_python(python)
    return python

def _systemd_is_running() -> bool:
    return os.path.isdir("/run/systemd/system")

def setup_first_boot_service(project_root: str | None = None) -> None:
    python = _make_python()
    workdir = project_root or os.getcwd()

    unit = f"""[Unit]
Description=iSpy first-boot setup
After=network-online.target
Wants=network-online.target

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart={python} -m iSpy.boot.first_boot
WorkingDirectory={workdir}
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
"""
    unit_file = f"/etc/systemd/system/{FIRST_BOOT_SERVICE_NAME}.service"

    proc = subprocess.run(
        ["sudo", "tee", unit_file],
        input=unit,
        text=True,
        capture_output=True,
    )
    if proc.returncode != 0:
        print(f"Failed to write {FIRST_BOOT_SERVICE_NAME}.service: {proc.stderr}")
        sys.exit(1)

    run(["sudo", "systemctl", "enable", FIRST_BOOT_SERVICE_NAME])
    if _systemd_is_running():
        run(["sudo", "systemctl", "daemon-reload"])
        run(["sudo", "systemctl", "start", FIRST_BOOT_SERVICE_NAME])
        print(f"Service '{FIRST_BOOT_SERVICE_NAME}' installed, enabled, and started.")
    else:
        print(f"Service '{FIRST_BOOT_SERVICE_NAME}' installed and enabled.")

def _service_user() -> str:
    if hasattr(os, "geteuid"):
        try:
            if os.geteuid() == 0:
                sudo_user = os.environ.get("SUDO_USER", "").strip()
                if sudo_user and sudo_user != "root":
                    return sudo_user
                return "root"
        except OSError:
            pass
    try:
        user = getpass.getuser()
        if user:
            return user
    except Exception:
        pass
    return "pi"

def setup_systemd(script_path, project_root: str | None = None):
    user = _service_user()
    python = _make_python()
    workdir = project_root or os.getcwd()

    service = f"""[Unit]
Description={SERVICE_NAME}
After=network-online.target ispy-first-boot.service
Requires=ispy-first-boot.service

[Service]
ExecStart={python} -m iSpy.cli start
Restart=on-failure
RestartSec=5
User={user}
WorkingDirectory={workdir}

[Install]
WantedBy=multi-user.target
"""
    service_file = f"/etc/systemd/system/{SERVICE_NAME}.service"

    # write via tee so we can use sudo
    proc = subprocess.run(
        ["sudo", "tee", service_file], input=service, text=True, capture_output=True
    )
    if proc.returncode != 0:
        print(f"Failed to write service file: {proc.stderr}")
        sys.exit(1)

    run(["sudo", "systemctl", "enable", SERVICE_NAME])
    if _systemd_is_running():
        run(["sudo", "systemctl", "daemon-reload"])
        if _defer_service_start():
            print(
                f"Service '{SERVICE_NAME}' installed and enabled, but not "
                "started so it cannot fight this foreground run for port 5000."
            )
            print(f"  Start later: sudo systemctl start {SERVICE_NAME}")
        else:
            run(["sudo", "systemctl", "start", SERVICE_NAME])
            print(f"Service '{SERVICE_NAME}' installed and started.")
    else:
        print(f"Service '{SERVICE_NAME}' installed and enabled.")
    print(f"  Logs:    journalctl -u {SERVICE_NAME} -f")
    print(f"  Stop:    sudo systemctl stop {SERVICE_NAME}")
    print(f"  Disable: sudo systemctl disable {SERVICE_NAME}")
    print("  Status:  http://localhost:5000 (stays available while iSpy boots/restarts)")

def _is_admin_windows():
    try:
        import ctypes

        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False

def _relaunch_as_admin_windows(cmd):
    try:
        # write the cmd to a .bat so we avoid quoting/escaping issues through
        # start-process
        public = "C:\\Users\\Public"
        bat_file = os.path.join(public, "vc_elevate.bat")
        out_file = os.path.join(public, "vc_schtasks_result.txt")

        # quote args that contain spaces
        def quote(s):
            return f'"{s}"' if " " in s else s

        cmd_line = " ".join(quote(a) for a in cmd)

        with open(bat_file, "w") as f:
            f.write("@echo off\r\n")
            f.write(f"{cmd_line}\r\n")
            f.write(f'echo %ERRORLEVEL% > "{out_file}"\r\n')

        # run the bat file elevated
        ps_cmd = f"Start-Process -FilePath '{bat_file}' -Verb RunAs -Wait"
        subprocess.run(["powershell", "-NoProfile", "-Command", ps_cmd], check=False)

        try:
            exit_code = int(open(out_file).read().strip())
        except Exception:
            exit_code = -1
        finally:
            for f in [bat_file, out_file]:
                try:
                    os.remove(f)
                except:
                    pass

        if exit_code != 0:
            print(f"Elevated schtasks failed with exit code {exit_code}")
            return False
        return True
    except Exception as e:
        print(f"UAC elevation failed: {e}")
        return False

def setup_windows(script_path):
    python = _make_python()
    script_path = os.path.abspath(script_path)

    # register as a scheduled task that runs at startup
    cmd = [
        "schtasks",
        "/create",
        "/tn",
        SERVICE_NAME,
        "/tr",
        f"{python} {script_path}",
        "/sc",
        "onlogon",
        "/rl",
        "highest",
        "/f",  # overwrite if exists
    ]
    result = run(cmd, check=False)
    if result.returncode != 0:
        print(f"Failed to create task: {result.stderr.strip()}")

        # if i'm not already admin, re-run just the schtasks command elevated
        if not _is_admin_windows():
            print("Requesting administrator privileges via UAC...")
            if _relaunch_as_admin_windows(cmd):
                print(
                    f"Scheduled task '{SERVICE_NAME}' created successfully (elevated)."
                )
                return
            else:
                print("UAC elevation was declined or the task creation failed.")

        # either i'm admin and schtasks still failed, or elevation got
        # declined - fall back to a per-user startup entry
        try:
            appdata = str(Path.home() / "AppData" / "Roaming")
            startup_dir = os.path.join(
                appdata, "Microsoft", "Windows", "Start Menu", "Programs", "Startup"
            )
            os.makedirs(startup_dir, exist_ok=True)
            bat_path = os.path.join(startup_dir, f"{SERVICE_NAME}_startup.bat")
            cmdline = f'"{python}" "{script_path}"'
            with open(bat_path, "w", encoding="utf-8") as f:
                f.write("@echo off\n")
                f.write(cmdline + "\n")
            print(f"Created per-user startup fallback: {bat_path}")
            print(
                "Note: this will run at user login (not at system boot). To register a system task, run this installer as Administrator."
            )
            return
        except Exception as e:
            print(f"Fallback failed: {e}")
            print(
                "Please rerun this script in an elevated Administrator PowerShell to install as a system task."
            )
            return

    print(f"Scheduled task '{SERVICE_NAME}' created.")
    print(f"  Start:  schtasks /run /tn {SERVICE_NAME}")
    print(f"  Stop:   schtasks /end /tn {SERVICE_NAME}")
    print(f"  Remove: schtasks /delete /tn {SERVICE_NAME}")

def setup_macos(script_path):
    python = _make_python()
    script_path = os.path.abspath(script_path)
    plist_path = os.path.expanduser(f"~/Library/LaunchAgents/com.{SERVICE_NAME}.plist")

    plist = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>com.{SERVICE_NAME}</string>
    <key>ProgramArguments</key>
    <array>
        <string>{python}</string>
        <string>{script_path}</string>
    </array>
    <key>RunAtLoad</key>
    <true/>
    <key>KeepAlive</key>
    <true/>
</dict>
</plist>
"""
    with open(plist_path, "w") as f:
        f.write(plist)

    if _defer_service_start():
        print(
            f"LaunchAgent '{SERVICE_NAME}' installed; it will start at the next "
            "login instead of competing with this foreground run."
        )
    else:
        run(["launchctl", "load", plist_path])
        print(f"LaunchAgent '{SERVICE_NAME}' installed and started.")
    print(f"  Stop:    launchctl unload {plist_path}")
    print(f"  Remove:  rm {plist_path}")

def setup(script_path: str, project_root: str | None = None):
    detected = get_platform()
    print(f"Detected platform: {detected}")
    if detected == "linux_systemd":
        setup_first_boot_service(project_root)
        setup_systemd(script_path, project_root)
        setup_mdns()
    elif detected == "windows":
        setup_windows(script_path)
    elif detected == "macos":
        setup_macos(script_path)
    else:
        print("Unsupported platform (no systemd detected). Set up a cron job manually:")
        print(f"  @reboot {_make_python()} {os.path.abspath(script_path)}")

def main() -> int:
    setup("watchdog.py iSpy/boot/service_daemon.py")
    return 0

if __name__ == "__main__":
    sys.exit(main())
