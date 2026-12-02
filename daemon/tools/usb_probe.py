#!/usr/bin/env python3
"""
SenseForge USB / video / RealSense probe — answers "does this PC see the Sense 2?"
before anything else is tried. Same as `senseforge_daemon.py --probe`.

    npm run probe                 # or: python3 daemon/tools/usb_probe.py
    python3 daemon/tools/usb_probe.py --json

Checks, in order:
  1. every USB device present (sysfs on Linux, PowerShell on Windows) and whether
     its VID:PID is an Intel SR300-class id (the Sense 2 module);
  2. on Linux: every /dev/video* node with its driver, capture capability and
     pixel formats (the depth node should offer Z16 / Y16, or INZI on a stock
     kernel);
  3. whether pyrealsense2 / librealsense2 is installed and lists the device.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import senseforge_daemon as daemon  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    a = ap.parse_args()
    if a.json:
        out = {
            "usb": daemon.list_usb_devices(),
            "matches": [d for d in daemon.list_usb_devices()
                        if (d["vid"].lower(), d["pid"].lower()) in daemon.KNOWN_IDS],
            "realsense": None,
        }
        try:
            import pyrealsense2 as rs  # type: ignore
            ctx = rs.context()
            out["realsense"] = [
                {"name": d.get_info(rs.camera_info.name), "serial": d.get_info(rs.camera_info.serial_number),
                 "firmware": d.get_info(rs.camera_info.firmware_version),
                 "usb": d.get_info(rs.camera_info.usb_type_descriptor)}
                for d in ctx.query_devices()
            ]
        except ImportError:
            pass
        print(json.dumps(out, indent=2))
        return 0 if out["matches"] or out["realsense"] else 1
    return daemon.probe()


if __name__ == "__main__":
    sys.exit(main())
