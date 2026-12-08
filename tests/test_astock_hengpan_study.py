import json

import numpy as np
import pandas as pd

from astock import hengpan_study as hs
from astock.factors import Panel, eligible
from test_astock import synthetic_kline


def _setup(seed=4):
    k, basic = synthetic_kline(n_codes=20, start="2014-01-01", end="2015-12-31", seed=seed)
    p = Panel(k)
    return p, eligible(p, basic)


def test_features_no_lookahead():
    p, elig = _setup()
    f = hs.features(p, elig)
    cut = p.dates[300]
    p2 = Panel.__new__(Panel)
    p2.__dict__.update(p.__dict__)
    for name in ("close", "high", "low", "preclose", "open", "turn"):
        x = getattr(p, name).copy()
        x.loc[x.index > cut] *= 1.5
        setattr(p2, name, x)
    f2 = hs.features(p2, elig)
    for key in f:
        a, b = f[key].loc[:cut], f2[key].loc[:cut]
        assert np.allclose(a.to_numpy(dtype=float), b.to_numpy(dtype=float), equal_nan=True), key


def test_pattern_logic():
    p, elig = _setup()
    f = hs.features(p, elig)
    t = f["trigger"]
    for k in ("full", "core", "box_trig", "dry_trig", "full_loose"):
        assert not (f[k] & ~t).to_numpy().any(), k
    assert not (f["full"] & ~f["setup"]).to_numpy().any()
    assert not (f["full"] & ~f["core"]).to_numpy().any()
    assert not (f["core"] & ~f["box_trig"]).to_numpy().any()
    assert not (f["full"] & ~f["full_loose"]).to_numpy().any()
    assert not (f["boxes"] & ~f["boxes_loose"]).to_numpy().any()
    ret = (p.close / p.preclose - 1)
    assert (ret.to_numpy()[t.to_numpy()] >= 0.03).all()
    assert (f["volx"].to_numpy()[t.to_numpy()] >= 2).all()
    # 横 2 振幅：t−45..t−11
    adj = (1 + ret.where(p.traded).fillna(0)).cumprod()
    k = adj / p.close
    hi, lo = p.high * k, p.low * k
    amp2 = hi.shift(11).rolling(35, min_periods=28).max() / lo.shift(11).rolling(35, min_periods=28).min() - 1
    b = f["boxes"].to_numpy()
    assert (amp2.to_numpy()[b] <= 0.15 + 1e-6).all()


def test_run_smoke(tmp_path, monkeypatch):
    k, basic = synthetic_kline(n_codes=12, start="2019-06-01", end="2021-03-31", seed=5)
    codes = sorted(k["code"].unique())
    fc = pd.DataFrame([(c, "2020-03-02", "2019-12-31", "预增", 40.0 + i, 20.0) for i, c in enumerate(codes)]
                      + [(c, "2020-08-10", "2020-06-30", "预增", 80.0 - 5 * i, 50.0) for i, c in enumerate(codes)],
                      columns=["code", "pub", "stat", "type", "up", "dn"])
    fc["pub"], fc["stat"] = pd.to_datetime(fc["pub"]), pd.to_datetime(fc["stat"])
    monkeypatch.setattr(hs, "N_RANDOM", 1)
    monkeypatch.setattr(hs, "N_RANDOM_MIX", 1)
    sm = json.loads(hs.MODEL_FILE.read_text())
    sm["weights"].pop("eps_chg60")
    mf = tmp_path / "m.json"
    mf.write_text(json.dumps(sm))
    monkeypatch.setattr(hs, "MODEL_FILE", mf)
    res = hs.run(k, basic, None, fc, dump=tmp_path / "d.csv.gz", cut="2021-03-31")
    assert res["rows"][0]["key"] == "live" and "total" in res["rows"][0]
    assert len(res["cons"]) == 4
    md = hs.to_markdown(res)
    assert "横盘启动" in md and "事件统计" in md
    assert {"p_full_h40", "f_footprint", "e_trigger", "rnd1_h40"} <= {r["key"] for r in res["rows"]}
    assert len(res["events"]) == 3 * 2 * len(hs.PATTERNS)
    out = pd.read_csv(tmp_path / "d.csv.gz", index_col="date")
    assert "live|total" in out and "rnd1_live|total" in out and "p_core_h20|raw" in out


def _pattern_kline():
    """造一只标准的“横盘启动”：先涨、横 1（约 26%）、横 2（约 8%，阳多阴少、阳放量阴缩量、中间一根 5 倍量），
    再缩量小阴破位，第 200 天放 3 倍量涨 6%。"""
    k, basic = synthetic_kline(n_codes=2, start="2014-01-01", end="2015-06-30", seed=1)
    code = sorted(k["code"].unique())[0]
    k = k[k["code"] == code].sort_values("date").reset_index(drop=True).iloc[:230].copy()
    rets, turns = [], []
    for i in range(230):
        if i < 75:
            r, tv = 0.003, 1.0
        elif i < 155:
            up = (i - 75) % 20 < 14
            r, tv = (0.016, 1.3) if up else (-0.036, 0.8)
        elif i < 190:
            up = (i - 155) % 10 < 7
            r, tv = (0.011, 1.3) if up else (-0.025, 0.8)
        elif i < 200:
            r, tv = -0.012, 0.5
        elif i == 200:
            r, tv = 0.06, 3.0
        else:
            r, tv = 0.0, 1.0
        rets.append(r)
        turns.append(tv)
    turns[170] = 5.0
    close = 8 * np.cumprod(1 + np.array(rets))
    pre = np.r_[8.0, close[:-1]]
    k["close"], k["preclose"], k["open"] = close, pre, pre
    k["high"], k["low"] = np.maximum(close, pre) * 1.002, np.minimum(close, pre) * 0.998
    k["turn"], k["tradestatus"], k["isST"] = turns, 1, 0
    k["volume"] = np.array(turns) * 1e6
    k["amount"] = k["volume"] * k["close"]
    return k, basic, k["date"].iloc[200]


def test_detects_constructed_pattern():
    k, basic, day = _pattern_kline()
    p = Panel(k)
    f = hs.features(p, eligible(p, basic))
    code = p.codes[0]
    for key in ("trigger", "boxes", "setup_box", "footprint", "updn_ok", "ma_shape", "full", "core", "dry_trig"):
        assert bool(f[key].loc[day, code]), key
    assert not f["full"][code].drop(day).any()  # 只有启动那一天
