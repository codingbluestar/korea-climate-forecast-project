# -*- coding: utf-8 -*-
"""Precompute weekly climate grids (1970-2126) for every climate type.

Types
  avg/min/max 기온 : RF avgTa model (+ warming trend). min/max via seasonal offsets.
  습도 rhm / 강수 rn / 풍속 ws : dedicated RF models (+ each variable's own trend).

RandomForest cannot extrapolate past its training range (~2025) — every future year
returns a flat value. For each variable we keep the model's seasonal shape and add the
observed long-term trend (fitted from 1970-2024 yearly means).

Output: climate_data.json
"""
import json
import os
import pickle
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

DATA_PATH = "korea_asos_daily_temperature_1970_2025.csv"
OUT = "climate_data.json"
FEATURES = ["year", "day_of_year", "sin_day", "cos_day", "sin2_day", "cos2_day"]
REF_YEAR = 2025.0
START = pd.Timestamp("1970-01-01")
END = pd.Timestamp("2126-12-31")
STEP_DAYS = 7

GEO = {
    "서울": {"lat": 37.5665, "lon": 126.9780, "stnId": 108},
    "인천": {"lat": 37.4563, "lon": 126.7052, "stnId": 112},
    "대전": {"lat": 36.3504, "lon": 127.3845, "stnId": 133},
    "대구": {"lat": 35.8714, "lon": 128.6014, "stnId": 143},
    "광주": {"lat": 35.1595, "lon": 126.8526, "stnId": 156},
    "부산": {"lat": 35.1796, "lon": 129.0756, "stnId": 159},
    "제주": {"lat": 33.4996, "lon": 126.5312, "stnId": 184},
}

# key -> (label, csv col, unit, model tag or None=avgTa, clip(min,max))
TYPES = {
    "avg": ("평균기온", "avgTa", "°C", None, (None, None)),
    "min": ("최저기온", "minTa", "°C", "OFFSET_MIN", (None, None)),
    "max": ("최고기온", "maxTa", "°C", "OFFSET_MAX", (None, None)),
    "rhm": ("습도", "avgRhm", "%", "rhm", (0, 100)),
    "rn":  ("강수량", "sumRn", "mm", "rn", (0, None)),
    "ws":  ("풍속", "avgWs", "m/s", "ws", (0, None)),
}


def feature_frame(dates):
    doy = dates.dayofyear.values.astype(float)
    return pd.DataFrame({
        "year": dates.year.values.astype(float),
        "day_of_year": doy,
        "sin_day": np.sin(2 * np.pi * doy / 365),
        "cos_day": np.cos(2 * np.pi * doy / 365),
        "sin2_day": np.sin(4 * np.pi * doy / 365),
        "cos2_day": np.cos(4 * np.pi * doy / 365),
    })[FEATURES]


def yearly_slope(df, sid, col):
    s = df[(df.stnId == sid) & (df.year < 2025)].dropna(subset=[col])
    y = s.groupby("year")[col].mean()
    return float(np.polyfit(y.index.values, y.values, 1)[0])


def circular_smooth(a, w=15):
    k = np.ones(w) / w
    ext = np.concatenate([a[-w:], a, a[:w]])
    return np.convolve(ext, k, mode="same")[w:-w]


def seasonal_offsets(sub):
    """doy-indexed mean (min-avg) and (max-avg), smoothed. length 366."""
    doy = sub["tm"].dt.dayofyear.values
    dmin = (sub["minTa"] - sub["avgTa"]).values
    dmax = (sub["maxTa"] - sub["avgTa"]).values
    omin = np.zeros(366); omax = np.zeros(366); cnt = np.zeros(366)
    for d, a, b in zip(doy, dmin, dmax):
        if np.isfinite(a) and np.isfinite(b):
            omin[d - 1] += a; omax[d - 1] += b; cnt[d - 1] += 1
    cnt[cnt == 0] = 1
    return circular_smooth(omin / cnt), circular_smooth(omax / cnt)


def clip(arr, lo, hi):
    if lo is not None:
        arr = np.maximum(arr, lo)
    if hi is not None:
        arr = np.minimum(arr, hi)
    return arr


def main():
    df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    df["tm"] = pd.to_datetime(df["tm"])
    df["year"] = df["tm"].dt.year
    df["sumRn"] = df["sumRn"].fillna(0.0)

    dates = pd.date_range(START, END, freq=f"{STEP_DAYS}D")
    doy = dates.dayofyear.values
    year_frac = dates.year.values + (doy - 1) / 365.25
    trend_gain = np.maximum(0.0, year_frac - REF_YEAR)
    X = feature_frame(dates)

    stations = []
    grids = {"avg": [], "rhm": [], "rn": [], "ws": []}   # stored grids
    offMin, offMax = [], []
    slopes = {k: [] for k in TYPES}

    for name, info in GEO.items():
        sid = info["stnId"]
        sub = df[df.stnId == sid]

        # avg temperature (provided model) + warming trend
        avg_model = pickle.load(open(f"model_{sid}.pkl", "rb"))
        s_avg = yearly_slope(df, sid, "avgTa")
        avg_series = np.round(avg_model.predict(X) + s_avg * trend_gain, 1)
        grids["avg"].append(avg_series.tolist())

        # min/max seasonal offsets (doy-indexed)
        omin, omax = seasonal_offsets(sub)
        offMin.append([round(float(v), 2) for v in omin])
        offMax.append([round(float(v), 2) for v in omax])

        # new variables (dedicated models) + own trend
        for tag, col, dec in [("rhm", "avgRhm", 1), ("rn", "sumRn", 1), ("ws", "avgWs", 1)]:
            model = pickle.load(open(f"model_{tag}_{sid}.pkl", "rb"))
            slope = yearly_slope(df, sid, col)
            series = clip(model.predict(X) + slope * trend_gain,
                          *TYPES[tag][4])
            grids[tag].append(np.round(series, dec).tolist())
            slopes[tag].append(round(slope, 4))

        slopes["avg"].append(round(s_avg, 4))
        slopes["min"].append(round(s_avg, 4))
        slopes["max"].append(round(s_avg, 4))
        stations.append({"name": name, "id": sid,
                         "lat": info["lat"], "lon": info["lon"]})

    # per-type value ranges (for color scales)
    idx = doy - 1
    ranges = {}
    amin = np.array(grids["avg"]);
    ranges["avg"] = [round(float(amin.min()), 1), round(float(amin.max()), 1)]
    off_min_a = np.array(offMin); off_max_a = np.array(offMax)
    mn = amin + off_min_a[:, idx]
    mx = amin + off_max_a[:, idx]
    ranges["min"] = [round(float(mn.min()), 1), round(float(mn.max()), 1)]
    ranges["max"] = [round(float(mx.min()), 1), round(float(mx.max()), 1)]
    for tag in ["rhm", "rn", "ws"]:
        g = np.array(grids[tag])
        ranges[tag] = [round(float(g.min()), 1), round(float(g.max()), 1)]

    types_meta = [{"key": k, "label": v[0], "unit": v[2],
                   "dec": (0 if k == "rhm" else 1)} for k, v in TYPES.items()]

    out = {
        "start": START.strftime("%Y-%m-%d"), "stepDays": STEP_DAYS,
        "nFrames": len(dates), "refYear": int(REF_YEAR),
        "stations": stations, "types": types_meta,
        "ranges": ranges, "slopes": slopes,
        "grids": grids, "offMin": offMin, "offMax": offMax,
    }
    json.dump(out, open(OUT, "w"), separators=(",", ":"))
    size = os.path.getsize(OUT) / 1024
    print("ranges:", {k: ranges[k] for k in ranges})
    print(f"frames={len(dates)} stations={len(stations)} file={size:.0f}KB")


if __name__ == "__main__":
    main()
