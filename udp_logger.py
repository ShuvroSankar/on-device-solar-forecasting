#!/usr/bin/env python3
"""Receive the ESP32-C6's UDP log lines and write them to disk.

CSV lines (starting with "20") go to <name>.csv. The header line is written only
once (a reboot prints it again). Rows with a timestamp already seen are skipped.
Everything else (status lines starting with "#") goes to <name>_status.log with a
Mac-side timestamp and the sender's IP.

Usage:  caffeinate -i python3 udp_logger.py 5005 run3.csv
"""
import datetime
import socket
import sys

port = int(sys.argv[1]) if len(sys.argv) > 1 else 5005
out_csv = sys.argv[2] if len(sys.argv) > 2 else "solar_udp.csv"
out_status = out_csv.rsplit(".", 1)[0] + "_status.log"

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind(("0.0.0.0", port))
print(f"listening on UDP {port}; writing {out_csv} and {out_status}")

seen = set()
with open(out_csv, "a+") as f_csv, open(out_status, "a") as f_log:
    f_csv.seek(0)
    have_header = f_csv.readline() != ""
    f_csv.seek(0, 2)
    while True:
        data, addr = sock.recvfrom(2048)
        for line in data.decode(errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith("timestamp"):
                if not have_header:
                    f_csv.write(line + "\n")
                    f_csv.flush()
                    have_header = True
            elif line.startswith("20"):
                key = line.split(",")[0]
                if key in seen:
                    continue
                seen.add(key)
                f_csv.write(line + "\n")
                f_csv.flush()
            else:
                f_log.write(f"{datetime.datetime.now().isoformat()} {addr[0]} {line}\n")
                f_log.flush()
