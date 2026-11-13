#!/usr/bin/env python3
"""Log the ESP32-C6's serial output to disk for long runs.

CSV lines (starting with "20" or "timestamp") go to <name>.csv.
Status lines (everything else, including "#" messages) go to <name>_status.log
with a Mac-side timestamp.

DTR/RTS are forced low before opening so that opening the port does not reset
the board. If the port disappears (USB re-enumeration), it retries every 5 s;
run `ls /dev/cu.usbmodem*` in case the device name changed.

Usage:  caffeinate -i python3 log_serial.py /dev/cu.usbmodem21201 run1.csv
Needs:  pip install pyserial
"""
import datetime
import sys
import time

import serial

if len(sys.argv) < 2:
    sys.exit("usage: log_serial.py PORT [output.csv]")

port = sys.argv[1]
out_csv = sys.argv[2] if len(sys.argv) > 2 else "solar_log.csv"
out_status = out_csv.rsplit(".", 1)[0] + "_status.log"

while True:
    try:
        ser = serial.Serial()
        ser.port = port
        ser.baudrate = 115200
        ser.timeout = 5
        ser.dtr = False
        ser.rts = False
        ser.open()
        print(f"opened {port}, writing {out_csv} and {out_status}")
        with open(out_csv, "a") as f_csv, open(out_status, "a") as f_log:
            while True:
                line = ser.readline().decode(errors="replace").strip()
                if not line:
                    continue
                if line.startswith("20") or line.startswith("timestamp"):
                    f_csv.write(line + "\n")
                    f_csv.flush()
                else:
                    f_log.write(f"{datetime.datetime.now().isoformat()} {line}\n")
                    f_log.flush()
    except (serial.SerialException, OSError) as e:
        print(f"serial error: {e}; retrying in 5 s")
        time.sleep(5)
