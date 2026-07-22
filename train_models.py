# -*- coding: utf-8 -*-
"""Train RandomForest models for humidity / precipitation / wind (per station).

Temperature (avgTa) already has provided models (model_<stnId>.pkl); min/max are
derived from avgTa via seasonal offsets. Here we add the three new variables so the
map/graphs can switch climate types.

Output: model_rhm_<stnId>.pkl, model_rn_<stnId>.pkl, model_ws_<stnId>.pkl
"""
import pickle
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

warnings.filterwarnings("ignore")

DATA_PATH = "korea_asos_daily_temperature_1970_2025.csv"
FEATURES = ["year", "day_of_year", "sin_day", "cos_day", "sin2_day", "cos2_day"]
STN_IDS = [108, 112, 133, 143, 156, 159, 184]

# variable -> (csv column, file tag, RF kwargs)
VARS = {
    "습도":  ("avgRhm", "rhm", dict(n_estimators=200, min_samples_leaf=4)),
    "강수":  ("sumRn",  "rn",  dict(n_estimators=200, min_samples_leaf=10)),
    "풍속":  ("avgWs",  "ws",  dict(n_estimators=200, min_samples_leaf=4)),
}


def feature_frame(dates):
    doy = dates.dt.dayofyear.values.astype(float)
    return pd.DataFrame({
        "year": dates.dt.year.values.astype(float),
        "day_of_year": doy,
        "sin_day": np.sin(2 * np.pi * doy / 365),
        "cos_day": np.cos(2 * np.pi * doy / 365),
        "sin2_day": np.sin(4 * np.pi * doy / 365),
        "cos2_day": np.cos(4 * np.pi * doy / 365),
    })[FEATURES]


def main():
    df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    df["tm"] = pd.to_datetime(df["tm"])
    df["sumRn"] = df["sumRn"].fillna(0.0)   # NaN 강수 = 비 안 옴 = 0mm

    for sid in STN_IDS:
        sub = df[df.stnId == sid]
        X = feature_frame(sub["tm"])
        for label, (col, tag, kw) in VARS.items():
            m = sub[col].notna().values
            model = RandomForestRegressor(n_jobs=-1, random_state=42, **kw)
            model.fit(X[m], sub[col].values[m])
            with open(f"model_{tag}_{sid}.pkl", "wb") as f:
                pickle.dump(model, f)
        print(f"station {sid}: trained {', '.join(VARS)}")
    print("done.")


if __name__ == "__main__":
    main()
