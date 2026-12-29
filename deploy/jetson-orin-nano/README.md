# Jetson Orin Nano — fast iSpy setup

Everything needed to take a brand-new Jetson Orin Nano Developer Kit (JetPack
7.2+) from "just unboxed" to "iSpy running and auto-starting on every boot".

## What is automatic vs. manual

NVIDIA's OS installer and Ubuntu's first-boot setup are interactive, so those
steps need a human. Everything after them is one command, and everything
after that command is automatic.

| Step | How |
|------|-----|
| 1. Write the Jetson ISO to a USB stick | Manual — once, on any PC (Balena Etcher) |
| 2. Install JetPack from the USB stick | Manual — boot installer, press `Y` for the firmware update, pick microSD/NVMe, finish oem-config (user/password) |
| 3. Set up iSpy | **One command** — `bash first_boot_setup.sh` |
| 4. Run iSpy at max speed on every boot | **Automatic** — systemd service, crash-restart, max power mode + pinned clocks |

## Quick start

### 1. USB stick (PC, once)

1. Download the Jetson ISO for JetPack 7.2+ from
   [NVIDIA's JetPack page](https://developer.nvidia.com/embedded/jetpack/downloads).
2. Flash it to a 16 GB+ USB stick with [Balena Etcher](https://etcher.balena.io/).

### 2. Install JetPack (Orin, ~15 min)

1. Insert the USB stick and a 64 GB+ microSD card (or NVMe SSD).
2. Connect a DisplayPort monitor + USB keyboard, then power on.
3. Press `Esc` at the NVIDIA splash → **Boot Manager** → select the USB stick.
4. When prompted, press **Y** within 30 seconds to apply the firmware update
   (the most commonly missed step — if it times out, the install fails later).
5. Select the microSD/NVMe as the install target and let it finish.
6. Reboot into Ubuntu and complete first-boot setup (username, password).

### 3. Set up iSpy (Orin, one command)

Log in and get `first_boot_setup.sh` onto the Jetson — any of:

```bash
# Option A: from a USB stick
bash /media/$USER/<stick>/first_boot_setup.sh

# Option B: once this folder is on GitHub main
curl -fsSL https://raw.githubusercontent.com/aidan-j532/iSpy-FRC/main/deploy/jetson-orin-nano/first_boot_setup.sh -o first_boot_setup.sh
bash first_boot_setup.sh
```

(Download-then-run, not `curl | bash`, so the script's confirmation prompt
works correctly.)

Enter the sudo password when asked. That is the last thing you type. The
script clones iSpy-FRC, builds its environment, runs the fresh setup,
installs the auto-start service, sets the `MAXN_SUPER` power mode and pins
the clocks at maximum (`jetson_clocks.service`), and reboots.

### 4. Done

After the reboot, check iSpy from any computer on the same network:

```
http://ispy.local:5000
```

If another board on the network already uses `ispy.local`, setup automatically
picks `ispy-2.local`, `ispy-3.local`, and so on. The script's last log lines
print the exact hostname it configured.

## Checking status without a hardware light

The Orin Nano dev kit has no controllable onboard LED: the green power LED
next to the USB-C port is hardwired to the power rail, and the small LEDs in
the Ethernet jack belong to the network PHY. So status is checked over the
network instead:

1. **Web dashboard** — `http://ispy.local:5000` (or `ispy-2.local`,
   `ispy-3.local`, etc. if another board already uses the name). The process
   supervisor keeps this page available even while iSpy is booting or
   restarting, so it doubles as a liveness check.
2. **Board discovery** — if mDNS does not resolve on your network (common on
   Windows pit laptops without Bonjour), run the repo's beacon listener from
   another computer:

   ```bash
   python tools/find_ispy.py --timeout 10
   ```

   It prints the hostname, IP, and web port of every iSpy board it hears from.
3. **SSH** — for detail or when the dashboard is unreachable:

   ```bash
   systemctl status iSpy              # is the vision service running?
   journalctl -u iSpy -f              # follow iSpy's logs
   ```

## Files

| File | Purpose |
|------|---------|
| `first_boot_setup.sh` | The one-command installer; run once after oem-config |

## Notes and warnings

- **`ispy setup` is destructive.** Re-running `first_boot_setup.sh` on a
  configured board replaces `Config/config.json`; the script asks for
  confirmation unless `ISPY_FORCE_SETUP=1` is set.
- The script needs **internet** — iSpy downloads its vision stack on first
  setup. Ethernet is the most reliable option.
- iSpy's own service installer (run by the script via `ispy setup -s`)
  already handles: auto-start on boot, restart on crash, the
  `ispy-first-boot` guard, and the mDNS hostname. This deploy folder only
  orchestrates that existing machinery.
- **Max performance clocks:** the script selects `MAXN_SUPER` (falling back
  to `MAXN` if unavailable) and installs `jetson_clocks.service` so clocks
  stay at maximum across reboots. This increases power draw and heat; to
  return to automatic clock scaling, run
  `sudo systemctl disable --now jetson_clocks.service` and
  `sudo rm /etc/systemd/system/jetson_clocks.service`.
