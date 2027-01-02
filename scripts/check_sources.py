"""临时：新数据源（腾讯、东方财富）和缓存里的 baostock 数据对照，Actions 上跑，测完删掉。"""

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from astock import data, sources  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
k, v, f = data.load_kline(), data.load_valuation(), data.load_forecast()
print("cache kline max", k["date"].max(), "rows", len(k), "| valuation max", v["date"].max(), "| forecast pub max", f["pub"].max())
basic = data.load_basic()
codes = data.stock_codes(basic, listed_only=True)
rng = np.random.default_rng(0)
samp = sorted(set(rng.choice(codes, 400, replace=False)) | {"sh.600000", "sz.000001", "sh.688981", "sz.300750"})
s = sources._session()
parts = []
for c in samp:
    try:
        df = sources.fetch_kline(c, "2026-11-15", "2026-12-31", s)
        if df is not None:
            parts.append(df)
    except Exception as exc:
        print("fail", c, exc)
t = data.clean_kline(pd.concat(parts))
print("tencent rows", len(t), "codes", t["code"].nunique(), "max date", t["date"].max())
m = t.merge(k[k["code"].isin(samp)], on=["code", "date"], suffixes=("_t", "_b"))
m = m[m["date"] >= "2026-11-20"]
print("matched rows", len(m))
for c in ["open", "high", "low", "close", "preclose"]:
    d = ((m[c + "_t"] - m[c + "_b"]).abs() / m[c + "_b"])
    print(f"{c}: share within 0.1% {np.mean(d < 0.001):.4f}, max {d.max():.4f}")
    bad = m[d >= 0.001]
    if len(bad):
        print(bad[["code", "date", c + "_t", c + "_b"]].head(8).to_string())
m["board"] = m["code"].str[:5]
for c in ["volume", "amount", "turn"]:
    r = m[c + "_t"] / m[c + "_b"]
    print(c, "ratio median by board:", r.groupby(m["board"]).median().round(4).to_dict(), "share within 1%:", round(float(np.mean((r - 1).abs() < 0.01)), 4))
bm = k[k["code"].isin(samp) & (k["date"] >= "2026-11-20") & (k["date"] <= "2026-12-28")]
miss = bm.merge(t[["code", "date"]], on=["code", "date"], how="left", indicator=True)
miss = miss[miss["_merge"] == "left_only"]
print("baostock rows not in tencent:", len(miss), "of", len(bm), "tradestatus of those:", miss["tradestatus"].value_counts().to_dict())
print("isST cache share", float(bm["isST"].mean()))

q = sources.quotes(samp, s).set_index("code")
print("quotes", len(q), "time max", q["time"].max())
lastv = v[v["code"].isin(samp)].sort_values("date").groupby("code").tail(1).set_index("code")
lastc = k[k["code"].isin(samp)].sort_values("date").groupby("code").tail(1).set_index("code")["close"]
tc = t[t["date"] == t["date"].max()].set_index("code")["close"]
ratio = (tc / lastc).reindex(q.index)
for a, b in (("pe", "peTTM"), ("pb", "pbMRQ")):
    est = lastv[b].reindex(q.index) * ratio
    rr = (q[a] / est).replace([np.inf, -np.inf], np.nan).dropna()
    print(a, "tencent / scaled baostock: quantiles", rr.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).round(3).to_dict(), "within 2%:", round(float(np.mean((rr - 1).abs() < 0.02)), 3))
st = q["name"].str.contains("ST").astype(int)
prev_st = k[k["code"].isin(samp)].sort_values("date").groupby("code").tail(1).set_index("code")["isST"]
print("ST agreement", float((st == prev_st.reindex(st.index)).mean()))

em = sources.fetch_forecast("2026-07-01")
fb = f[f["pub"] >= "2026-07-01"]
print("forecast rows: eastmoney", len(em), "baostock cache", len(fb), "cache pub max", fb["pub"].max())
fb2 = fb[fb["pub"] <= fb["pub"].max()]
em2 = em[em["pub"] <= fb["pub"].max()]
mm = fb2.merge(em2, on=["code", "pub"], how="outer", suffixes=("_b", "_e"), indicator=True)
print(mm["_merge"].value_counts().to_dict())
both = mm[mm["_merge"] == "both"]
print("stat same", float((both["stat_b"] == both["stat_e"]).mean()), "type same", float((both["type_b"] == both["type_e"]).mean()))
print("up same", float(np.isclose(both["up_b"], both["up_e"], equal_nan=True).mean()), "dn same", float(np.isclose(both["dn_b"], both["dn_e"], equal_nan=True).mean()))
print(both[both["type_b"] != both["type_e"]][["code", "pub", "type_b", "type_e"]].head(10).to_string())
print(both[~np.isclose(both["up_b"], both["up_e"], equal_nan=True)][["code", "pub", "up_b", "up_e", "dn_b", "dn_e"]].head(10).to_string())
print(mm[mm["_merge"] == "left_only"].head(8).to_string())
print(mm[mm["_merge"] == "right_only"].head(8).to_string())
