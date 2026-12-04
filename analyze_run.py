#!/usr/bin/env python3
"""Summarize a run CSV from the solar node.

Works with the v1 format (24 columns), v2 (30 columns: adds six I2C failure counts)
and v3 (35 columns: adds retry and address-probe counts), with or without a header.

Reports:
  - rows, time span, missing 5-minute rows (lost UDP packets or real gaps)
  - sampling health and I2C failures by hour of day
  - failure "regimes": stretches where >= 15 of 300 samples failed
  - effective load resistance V/I
  - forecast skill versus persistence per horizon (model MAE / persistence MAE,
    the same "MASE" definition as in the progress report)

Usage:  python3 analyze_run.py run5.csv [--from "2026-11-16 06:00"] [--to "..."]
"""
import argparse
import sys

import numpy as np
import pandas as pd

BASE = ["timestamp", "mean_v", "mean_i_mA", "mean_lux", "energy_wh", "n_ok"]
STEPS = list(range(1, 19))
FC = [f"f{5 * k:02d}" for k in STEPS]
ERR = ["i_to", "i_nack", "i_oth", "v_to", "v_nack", "v_oth"]
ERR3 = ["i_rec", "i_lost", "i_pok", "i_pbad", "i_alt"]


def load(path):
    with open(path) as f:
        first = f.readline().strip()
    if first.startswith("timestamp"):
        df = pd.read_csv(path, on_bad_lines="skip")
    else:
        ncols = len(first.split(","))
        names = BASE + FC
        if ncols >= len(BASE + FC + ERR + ERR3):
            names = BASE + FC + ERR + ERR3
        elif ncols >= len(BASE + FC + ERR):
            names = BASE + FC + ERR
        df = pd.read_csv(path, header=None, names=names, on_bad_lines="skip",
                         usecols=range(len(names)))
    df = df[df["timestamp"].astype(str) != "timestamp"].copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"])
    for c in df.columns:
        if c != "timestamp":
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--from", dest="t_from")
    ap.add_argument("--to", dest="t_to")
    args = ap.parse_args()

    df = load(args.csv)
    if args.t_from:
        df = df[df.timestamp >= pd.Timestamp(args.t_from)]
    if args.t_to:
        df = df[df.timestamp <= pd.Timestamp(args.t_to)]
    df = df.reset_index(drop=True)
    if df.empty:
        sys.exit("no rows")

    print(f"rows: {len(df)}   span: {df.timestamp.min()} -> {df.timestamp.max()}")
    grid = pd.date_range(df.timestamp.min(), df.timestamp.max(), freq="5min")
    missing = grid.difference(pd.DatetimeIndex(df.timestamp))
    print(f"missing 5-min rows: {len(missing)} of {len(grid)}")
    if len(missing):
        # group consecutive missing rows into stretches
        gaps, start, prev = [], missing[0], missing[0]
        for t in missing[1:]:
            if t - prev > pd.Timedelta(minutes=5):
                gaps.append((start, prev))
                start = t
            prev = t
        gaps.append((start, prev))
        big = sorted(gaps, key=lambda g: g[1] - g[0], reverse=True)[:6]
        print("  longest missing stretches:")
        for a, b in big:
            n = int((b - a) / pd.Timedelta(minutes=5)) + 1
            print(f"    {a:%m-%d %H:%M} -> {b:%m-%d %H:%M}  ({n} rows)")

    # ---- sampling health ----
    df["hour"] = df.timestamp.dt.hour
    df["fail"] = (300 - df.n_ok.clip(upper=300)).clip(lower=0)
    print("\nsampling health by hour (n_ok = valid INA226 samples out of 300):")
    g = df.groupby("hour").agg(n_ok_mean=("n_ok", "mean"), n_ok_min=("n_ok", "min"),
                               records=("n_ok", "size"))
    for c in ERR + ERR3:
        if c in df.columns:
            g[c] = df.groupby("hour")[c].sum()
    print(g.round(1).to_string())
    print(f"records with n_ok < 270: {(df.n_ok < 270).sum()}   < 150: {(df.n_ok < 150).sum()}")

    if "i_rec" in df.columns:
        first_fail = df.i_to.sum() + df.i_nack.sum() + df.i_oth.sum()
        print(f"\nINA226 retry results: {int(first_fail)} first-attempt failures, "
              f"{int(df.i_rec.sum())} recovered by retry, {int(df.i_lost.sum())} lost")
        print(f"address probe after a failure: still answers 0x40 in {int(df.i_pok.sum())}, "
              f"does not in {int(df.i_pbad.sum())}, answered at another address in {int(df.i_alt.sum())}")

    # ---- failure regimes ----
    bad = df.fail >= 15
    blk = (bad != bad.shift()).cumsum()
    print("\nfailure regimes (bad = at least 15 of 300 samples failed):")
    for _, b in df.groupby(blk):
        tag = "BAD " if (b.fail >= 15).iloc[0] else "good"
        print(f"  {b.timestamp.iloc[0]:%m-%d %H:%M} -> {b.timestamp.iloc[-1]:%m-%d %H:%M}  "
              f"{tag}  records={len(b):3d}  mean failed/record={b.fail.mean():5.1f}  mean V={b.mean_v.mean():.2f}")

    # ---- effective load ----
    hi = df[df.mean_i_mA > 5]
    if len(hi):
        r = hi.mean_v / (hi.mean_i_mA / 1000.0)
        print(f"\neffective load V/I at I > 5 mA: median {r.median():.0f} ohm "
              f"(10th-90th pct {r.quantile(0.1):.0f}-{r.quantile(0.9):.0f}), n={len(hi)}")
        print("  (a fixed resistor gives one constant value)")

    # ---- forecast skill ----
    e = df.set_index("timestamp")["energy_wh"].reindex(grid)
    fc_rows = df[df[FC[0]].notna()] if FC[0] in df.columns else df.iloc[0:0]
    if fc_rows.empty:
        print("\nno forecast rows in this range")
        return
    scale = e.dropna().quantile(0.99)
    min_e = 0.02 * scale
    print(f"\nforecast rows: {len(fc_rows)}   (daylight filter: energy at issue time or "
          f"any actual > {min_e:.5f} Wh)")
    rows = []
    for k, col in zip(STEPS, FC):
        mae_m, mae_p = [], []
        for _, r in fc_rows.iterrows():
            t = r.timestamp
            actual = e.get(t + pd.Timedelta(minutes=5 * k), np.nan)
            now_e = e.get(t, np.nan)
            pred = r[col]
            if np.isnan(actual) or np.isnan(now_e) or np.isnan(pred):
                continue
            if max(actual, now_e) <= min_e:
                continue
            mae_m.append(abs(actual - pred))
            mae_p.append(abs(actual - now_e))
        if mae_m:
            rows.append((5 * k, len(mae_m), np.mean(mae_m), np.mean(mae_p),
                         np.mean(mae_m) / np.mean(mae_p) if np.mean(mae_p) > 0 else np.nan))
    if not rows:
        print("no forecast/actual pairs after filtering")
        return
    out = pd.DataFrame(rows, columns=["horizon_min", "n", "MAE_model_Wh", "MAE_persist_Wh", "ratio"])
    print(out.round(6).to_string(index=False))
    tot_m = (out.MAE_model_Wh * out.n).sum() / out.n.sum()
    tot_p = (out.MAE_persist_Wh * out.n).sum() / out.n.sum()
    print(f"\noverall MASE (vs same-window persistence): {tot_m / tot_p:.3f}   "
          f"(below 1.0 beats persistence; the UK test set gave 0.808 for fp32, 0.846 for int8)")


if __name__ == "__main__":
    main()
