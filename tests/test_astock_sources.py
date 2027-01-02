"""astock/sources.py：腾讯日线、东方财富业绩预告和股票列表的解析（不联网，用假的响应）。"""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from astock import config, data, sources  # noqa: E402


class FakeResp:
    def __init__(self, js):
        self._js = js

    def raise_for_status(self):
        pass

    def json(self):
        return self._js


class FakeSession:
    def __init__(self, fn):
        self.fn = fn
        self.calls = []

    def get(self, url, params=None, timeout=None, headers=None):
        self.calls.append((url, params))
        return FakeResp(self.fn(url, params or {}))


def _kline_js(sym, key, rows):
    return {"code": 0, "data": {sym: {key: rows}}}


def test_fetch_kline_preclose_from_qfq_handles_ex_dividend():
    # 第三天除息 1 元：不复权收盘 10 → 9.5，前复权把前两天价格都减 1
    raw = [["2026-12-29", "9.9", "10.0", "10.1", "9.8", "1000.00", {}, "0.50", "100.00", "0", "0"],
           ["2026-12-30", "10.0", "10.0", "10.2", "9.9", "2000.00", {}, "1.00", "200.00", "0", "0"],
           ["2026-12-31", "9.0", "9.5", "9.6", "8.9", "3000.00", {}, "1.50", "300.00", "0", "0"]]
    qfq = [["2026-12-29", "8.9", "9.0", "9.1", "8.8", "1000.00", {}, "0.50", "100.00", ""],
           ["2026-12-30", "9.0", "9.0", "9.2", "8.9", "2000.00", {}, "1.00", "200.00", ""],
           ["2026-12-31", "9.0", "9.5", "9.6", "8.9", "3000.00", {}, "1.50", "300.00", ""]]

    def fn(url, params):
        return _kline_js("sz000001", "qfqday", qfq) if params["param"].endswith("qfq") else _kline_js("sz000001", "day", raw)

    df = sources.fetch_kline("sz.000001", "2026-12-29", "2026-12-31", FakeSession(fn))
    assert list(df.columns) == data.KLINE_FIELDS.split(",")
    assert list(df["date"]) == ["2026-12-30", "2026-12-31"]  # 第一天没有昨收，丢掉
    assert df["preclose"].iloc[0] == pytest.approx(10.0)
    assert df["preclose"].iloc[1] == pytest.approx(9.0)  # 除息后的昨收 = 10 − 1
    assert df["volume"].iloc[1] == 300000  # 手 → 股
    assert df["amount"].iloc[1] == 3_000_000  # 万元 → 元
    assert (df["tradestatus"] == 1).all()


def test_fetch_kline_star_market_volume_in_shares_and_no_qfq_key():
    raw = [["2026-12-30", "100", "101", "102", "99", "5000.00", {}, "1.0", "50.00", "0", "0"],
           ["2026-12-31", "101", "103", "104", "100", "6000.00", {}, "1.2", "61.00", "0", "0"]]

    def fn(url, params):
        return _kline_js("sh688981", "day", raw)  # 没有分红的股票，前复权也返回 day

    df = sources.fetch_kline("sh.688981", "2026-12-30", "2026-12-31", FakeSession(fn))
    assert df["preclose"].iloc[0] == pytest.approx(101)
    assert df["volume"].iloc[0] == 6000  # 科创板本来就按股


def test_fetch_forecast_picks_parent_net_profit_and_maps_codes():
    rows = [
        dict(SECUCODE="300014.SZ", NOTICE_DATE="2026-12-31 00:00:00", REPORT_DATE="2026-12-31 00:00:00",
             PREDICT_FINANCE_CODE="005", PREDICT_TYPE="预增", ADD_AMP_LOWER=40, ADD_AMP_UPPER=60),
        dict(SECUCODE="300014.SZ", NOTICE_DATE="2026-12-31 00:00:00", REPORT_DATE="2026-12-31 00:00:00",
             PREDICT_FINANCE_CODE="004", PREDICT_TYPE="预增", ADD_AMP_LOWER=46, ADD_AMP_UPPER=56),
        dict(SECUCODE="600000.SH", NOTICE_DATE="2026-12-20 00:00:00", REPORT_DATE="2026-12-31 00:00:00",
             PREDICT_FINANCE_CODE="003", PREDICT_TYPE="略减", ADD_AMP_LOWER=-10, ADD_AMP_UPPER=-5),
        dict(SECUCODE="600001.SH", NOTICE_DATE="2026-12-20 00:00:00", REPORT_DATE="2026-12-31 00:00:00",
             PREDICT_FINANCE_CODE="002", PREDICT_TYPE="首亏", ADD_AMP_LOWER=None, ADD_AMP_UPPER=None),
        dict(SECUCODE="830001.BJ", NOTICE_DATE="2026-12-20 00:00:00", REPORT_DATE="2026-12-31 00:00:00",
             PREDICT_FINANCE_CODE="004", PREDICT_TYPE="预增", ADD_AMP_LOWER=1, ADD_AMP_UPPER=2),
    ]

    def fn(url, params):
        return {"result": {"pages": 1, "data": rows}}

    df = sources.fetch_forecast("2026-12-01", session=FakeSession(fn))
    assert list(df.columns) == ["code", "pub", "stat", "type", "up", "dn"]
    assert set(df["code"]) == {"sz.300014", "sh.600001"}  # 每股收益那条和北交所不要
    r = df[df["code"] == "sz.300014"].iloc[0]
    assert (r["up"], r["dn"], r["type"]) == (56, 46, "预增")
    assert r["pub"] == pd.Timestamp("2026-12-31")


def test_update_basic_merges_new_listings(tmp_path, monkeypatch):
    monkeypatch.setattr(sources, "PAGE_PAUSE", 0)
    monkeypatch.setattr(data, "BASIC_FILE", tmp_path / "basic.csv")
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    pd.DataFrame(dict(code=["sh.600000", "sz.000002"], code_name=["浦发银行", "万科A"], ipoDate=["1999-11-10", "1991-01-29"],
                      outDate=["", ""], type=["1", "1"], status=["1", "1"])).to_csv(data.BASIC_FILE, index=False)
    listing = [dict(f12=f"{600000 + i:06d}", f13=1, f14=f"股{i}", f26=20200101) for i in range(3200)]
    listing[0]["f14"] = "ST浦发"
    listing.append(dict(f12="301999", f13=0, f14="新股", f26=20261230))

    def fn(url, params):
        page = params["pn"]
        chunk = listing[(page - 1) * 100: page * 100]
        return {"data": {"total": len(listing), "diff": chunk}}

    b = sources.update_basic(FakeSession(fn)).set_index("code")
    assert b.loc["sh.600000", "code_name"] == "ST浦发"
    assert b.loc["sh.600000", "ipoDate"] == "1999-11-10"  # 已有的只改名称
    assert b.loc["sz.301999", "ipoDate"] == "2026-12-30"
    assert b.loc["sz.301999", "status"] == "1" and b.loc["sz.301999", "type"] == "1"
    assert "sz.000002" in b.index  # 列表里没有的不删


def test_update_basic_keeps_old_table_when_list_is_short(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "BASIC_FILE", tmp_path / "basic.csv")
    pd.DataFrame(dict(code=["sh.600000"], code_name=["浦发银行"], ipoDate=["1999-11-10"], outDate=[""], type=["1"],
                      status=["1"])).to_csv(data.BASIC_FILE, index=False)
    b = sources.update_basic(FakeSession(lambda u, p: {"data": {"total": 1, "diff": [dict(f12="600000", f13=1, f14="x", f26=1)]}}))
    assert list(b["code_name"]) == ["浦发银行"]


def test_trade_dates_skip_new_year_holiday():
    d = sources.trade_dates("2026-12-30", "2027-01-05")
    assert [x.strftime("%m-%d") for x in d] == ["12-30", "12-31", "01-04", "01-05"]


def _cache(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(data, "KINDS", {"kline": (data.KLINE_FIELDS, tmp_path / "k.pkl"),
                                        "valuation": (data.VALUATION_FIELDS, tmp_path / "v.pkl")})
    monkeypatch.setattr(sources, "TENCENT_VAL_FILE", tmp_path / "tv.pkl")


def _kl(rows):
    df = pd.DataFrame(rows, columns=["code", "date", "close"])
    df["date"] = pd.to_datetime(df["date"])
    return df


def test_extend_valuation_scales_gap_days_and_uses_tencent_eps_change(tmp_path, monkeypatch):
    _cache(tmp_path, monkeypatch)
    old_val = data.clean_valuation(pd.DataFrame(dict(date=["2026-12-25"], code=["sh.600000"], peTTM=[10.0], pbMRQ=[1.0],
                                                     psTTM=[2.0])))
    kline = _kl([("sh.600000", "2026-12-25", 10.0), ("sh.600000", "2026-12-28", 11.0), ("sh.600000", "2026-12-29", 12.0)])
    # 上一次腾讯报价（12-28 收盘）：腾讯口径市盈率 11.5（和 baostock 口径 11 不一样，只用变化）
    pd.DataFrame(dict(date=pd.to_datetime(["2026-12-28"]), code=["sh.600000"], pe=[11.5], pb=[1.1])).to_pickle(sources.TENCENT_VAL_FILE)
    # 12-29 出了新财报：腾讯口径每股收益从 11/11.5 涨到 12/10，涨了 15%
    q = pd.DataFrame(dict(code=["sh.600000"], time=[pd.Timestamp("2026-12-29 16:00")], name=["浦发银行"], preclose=[11.0],
                          pe=[10.0], pb=[1.2])).set_index("code")
    v = sources._extend_valuation(old_val, kline, q).set_index("date")
    assert v.loc["2026-12-28", "peTTM"] == pytest.approx(11.0)  # 缺的日子按收盘价推
    eps_ratio = (12 / 10) / (11 / 11.5)
    assert v.loc["2026-12-29", "peTTM"] == pytest.approx(12.0 / eps_ratio, rel=1e-5)
    assert v.loc["2026-12-29", "pbMRQ"] == pytest.approx(1.2, rel=1e-5)  # 每股净资产没变：12/1.2 = 11/1.1
    assert v.loc["2026-12-29", "psTTM"] == pytest.approx(2.4, rel=1e-5)
    assert len(pd.read_pickle(sources.TENCENT_VAL_FILE)) == 2


def test_fetch_kline_uses_raw_prev_close_unless_ex_date():
    raw = [["2026-12-29", "1.0", "2.03", "2.1", "1.9", "10", {}, "1", "1", "0", "0"],
           ["2026-12-30", "2.0", "2.05", "2.1", "1.9", "10", {}, "1", "1", "0", "0"]]
    qfq = [["2026-12-29", "1.0", "1.01", "2.1", "1.9", "10", {}, "1", "1", ""],
           ["2026-12-30", "2.0", "1.02", "2.1", "1.9", "10", {}, "1", "1", ""]]  # 前复权只到分：比值有舍入误差

    def fn(url, params):
        return _kline_js("sh600001", "qfqday", qfq) if params["param"].endswith("qfq") else _kline_js("sh600001", "day", raw)

    df = sources.fetch_kline("sh.600001", "2026-12-29", "2026-12-30", FakeSession(fn))
    assert df["preclose"].iloc[0] == pytest.approx(2.03)
