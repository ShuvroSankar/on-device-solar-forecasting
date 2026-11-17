#!/usr/bin/env python3
"""Receive the ESP32-C6's UDP log lines and write them to disk (v2).

Differences from v1:
  - Existing rows in the CSV are loaded at start-up, so restarting the receiver
    (or the board re-sending old rows from its carousel) never creates duplicates.
  - Rows can arrive late and out of order (the v3 firmware re-sends the last 8
    hours). They are appended as they arrive; analyze_run.py sorts by timestamp.

CSV lines (starting with "20") go to <name>.csv. The header is written once.
Everything else (status lines starting with "#") goes to <name>_status.log with a
Mac-side timestamp and the sender's IP.

Usage:  caffeinate -i python3 udp_logger_v2.py 5005 run5.csv
"""
import datetime
import socket
import sys

port = int(sys.argv[1]) if len(sys.argv) > 1 else 5005
out_csv = sys.argv[2] if len(sys.argv) > 2 else "solar_udp.csv"
out_status = out_csv.rsplit(".", 1)[0] + "_status.log"

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind(("0.0.0.0", port))

seen = set()
have_header = False
with open(out_csv, "a+") as f_csv, open(out_status, "a") as f_log:
    f_csv.seek(0)
    for existing in f_csv:
        existing = existing.strip()
        if existing.startswith("timestamp"):
            have_header = True
        elif existing.startswith("20"):
            seen.add(existing.split(",")[0])
    f_csv.seek(0, 2)
    print(f"listening on UDP {port}; writing {out_csv} and {out_status}; "
          f"{len(seen)} existing rows loaded")

    new_rows = 0
    dupes = 0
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
                    dupes += 1
                    continue
                seen.add(key)
                f_csv.write(line + "\n")
                f_csv.flush()
                new_rows += 1
                print(f"{key}  new rows: {new_rows}  duplicates ignored: {dupes}")
            else:
                f_log.write(f"{datetime.datetime.now().isoformat()} {addr[0]} {line}\n")
                f_log.flush()
