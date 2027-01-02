"""每日选股用的数据源，不再依赖 baostock（2026-12 起 baostock 又把 GitHub Actions 拉黑）。

- 日线：腾讯 newfqkline（不复权价 + 前复权价；昨收由前复权价的涨跌幅倒推，除权日也对）
- 最新一天的估值（市盈率 TTM、市净率）、股票名（判断 ST）：腾讯实时报价 qt.gtimg.cn
- 业绩预告：东方财富数据中心（整表分页拉，几十次请求，不再每只股票查一次）
- 股票列表：东方财富行情列表，并入已有的 data/astock/basic.csv
- 交易日历：exchange_calendars 的上交所日历（离线，不用联网）

输出的字段和 astock/data.py 的 baostock 缓存一致，写进同一份缓存，回测和选股代码不用改。
"""

import logging
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from . import config, data, realtime

log = logging.getLogger(__name__)

UA = {"User-Agent": "Mozilla/5.0"}
KLINE_URL = "https://proxy.finance.qq.com/ifzqgtimg/appstock/app/newfqkline/get"
EM_DATA_URL = "https://datacenter-web.eastmoney.com/api/data/v1/get"
EM_LIST_URL = "https://push2.eastmoney.com/api/qt/clist/get"
# 沪深 A股：深主板、创业板、沪主板、科创板（不含北交所）
EM_LIST_FS = "m:0+t:6,m:0+t:80,m:1+t:2,m:1+t:23"
# 业绩预告按“归母净利润”的同比幅度（和 baostock 的 profitForcastChgPct 一致），没有时退到净利润、扣非净利润
FORECAST_ITEMS = ("004", "002", "005")
WORKERS = 8
PAGE_PAUSE = 0.5  # 秒；东方财富列表翻页太快会回 502


def _session():
    import requests

    s = requests.Session()
    s.headers.update(UA)
    return s


def _get_json(session, url, params=None, attempts=5, timeout=20):
    for i in range(attempts):
        try:
            r = session.get(url, params=params, timeout=timeout)
            r.raise_for_status()
            return r.json()
        except Exception as exc:
            if i == attempts - 1:
                raise
            log.debug("retry %s: %s", url, exc)
            time.sleep(1 + 2 * i)


# ---------- 交易日历 ----------

def trade_dates(start, end):
    """[start, end] 之间的上交所交易日。"""
    import exchange_calendars as xc

    cal = xc.get_calendar("XSHG")
    start, end = pd.Timestamp(start), min(pd.Timestamp(end), cal.last_session)
    if start > end:
        return []
    return [pd.Timestamp(d).tz_localize(None) if pd.Timestamp(d).tzinfo else pd.Timestamp(d)
            for d in cal.sessions_in_range(start, end)]


# ---------- 股票列表 ----------

def fetch_stock_list(session=None):
    """东方财富的沪深 A股列表：code（sh.600000 格式）、code_name、ipoDate。"""
    session = session or _session()
    rows, page = [], 1
    while True:
        # fs 里的 + 不能被转义成 %2B，所以直接拼进网址
        js = _get_json(session, f"{EM_LIST_URL}?fs={EM_LIST_FS}",
                       params=dict(pn=page, pz=100, po=0, np=1, fid="f12", fields="f12,f13,f14,f26"))
        d = (js or {}).get("data") or {}
        diff = d.get("diff") or []
        diff = list(diff.values()) if isinstance(diff, dict) else diff
        rows += diff
        if not diff or len(rows) >= d.get("total", 0):
            break
        page += 1
        time.sleep(PAGE_PAUSE)
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=["code", "code_name", "ipoDate"])
    mk = np.where(df["f13"].astype(int) == 1, "sh.", "sz.")
    ipo = pd.to_datetime(df["f26"].astype(str), format="%Y%m%d", errors="coerce")
    return pd.DataFrame(dict(code=mk + df["f12"].astype(str), code_name=df["f14"].astype(str),
                             ipoDate=ipo.dt.strftime("%Y-%m-%d").fillna(""))).drop_duplicates("code")


def update_basic(session=None):
    """把最新的股票列表并进 basic.csv：已有的股票只更新名称，新上市的补进来。拉不到时沿用旧表。"""
    old = data.load_basic() if data.BASIC_FILE.exists() else None
    try:
        new = fetch_stock_list(session)
    except Exception as exc:
        log.warning("stock list fetch failed, keep basic.csv: %s", exc)
        new = pd.DataFrame(columns=["code", "code_name", "ipoDate"])
    if len(new) < 3000:
        if old is None:
            raise RuntimeError(f"stock list: only {len(new)} stocks and no basic.csv")
        log.warning("stock list has only %d stocks, keep basic.csv", len(new))
        return old
    if old is None:
        old = pd.DataFrame(columns=["code", "code_name", "ipoDate", "outDate", "type", "status"])
    out = old.set_index("code")
    names = new.set_index("code")["code_name"]
    known = names.index.intersection(out.index)
    out.loc[known, "code_name"] = names[known]
    add = new[~new["code"].isin(out.index)].set_index("code")
    if len(add):
        log.info("basic: %d new stocks", len(add))
        add = add.assign(outDate="", type="1", status="1")
        out = pd.concat([out, add[out.columns.intersection(add.columns)]])
    out = out.reset_index().sort_values("code")
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(data.BASIC_FILE, index=False)
    return data.load_basic()


# ---------- 日线和估值 ----------

def _kline_rows(js, sym, key):
    d = ((js or {}).get("data") or {}).get(sym) or {}
    rows = d.get(key) or d.get("day") or []
    return [r[:9] for r in rows if isinstance(r, list) and len(r) >= 6]


def fetch_kline(code, start, end, session=None):
    """一只股票 [start, end] 的日线（不复权），字段同 baostock；第一天没有昨收，丢掉。"""
    session = session or _session()
    sym = code.replace(".", "")
    param = f"{sym},day,{start},{end},640,"
    raw = _kline_rows(_get_json(session, KLINE_URL, params=dict(param=param)), sym, "day")
    if not raw:
        return None
    qfq = _kline_rows(_get_json(session, KLINE_URL, params=dict(param=param + "qfq")), sym, "qfqday")
    df = pd.DataFrame([r + [None] * (9 - len(r)) for r in raw],
                      columns=["date", "open", "close", "high", "low", "volume", "_", "turn", "amount"])
    for c in ("open", "close", "high", "low", "volume", "turn", "amount"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    q = pd.Series({r[0]: float(r[2]) for r in qfq}, dtype=float)
    qc = q.reindex(df["date"]).to_numpy()
    # 前复权收盘价的涨跌幅 = 真实涨跌幅：昨收 = 今收 × 前复权昨收 / 前复权今收
    prev_q = np.r_[np.nan, qc[:-1]]
    by_q = df["close"] * prev_q / qc
    raw_prev = df["close"].shift(1)
    # 平常日子昨收就是前一天收盘价；前复权算出的昨收差 0.3% 以上才是除权除息日（前复权价只到分，低价股有舍入误差）
    ex = np.isfinite(by_q) & ((by_q / raw_prev - 1).abs() > 0.003)
    df["preclose"] = raw_prev.where(~ex, by_q)
    # 腾讯的成交量：科创板按股，其余按手；成交额按万元
    if not code.startswith("sh.68"):
        df["volume"] = df["volume"] * 100
    df["amount"] = df["amount"] * 1e4
    df["code"] = code
    df["tradestatus"] = (df["volume"] > 0).astype(int)
    df["isST"] = 0
    return df.iloc[1:][data.KLINE_FIELDS.split(",")].reset_index(drop=True)


def _bj_now():
    return pd.Timestamp.now(tz="Asia/Shanghai").tz_localize(None)


def quotes(codes, session=None):
    """腾讯实时报价：code, time, name, preclose, pe（TTM）, pb。"""
    import re

    session = session or _session()
    out = []
    syms = [c.replace(".", "") for c in codes]
    for i in range(0, len(syms), realtime.BATCH):
        try:
            r = session.get(realtime.URL + ",".join(syms[i:i + realtime.BATCH]), headers=realtime.UA, timeout=15)
            got = realtime._parse(r.content.decode("gbk", errors="replace"))
        except Exception as exc:
            log.warning("tencent quotes batch %d failed: %s", i, exc)
            continue
        for s, f in got.items():
            try:
                t = pd.Timestamp(pd.to_datetime(f[30], format="%Y%m%d%H%M%S"))
            except (ValueError, TypeError):
                continue
            out.append(dict(code=s[:2] + "." + s[2:], time=t, name=f[1], preclose=realtime._num(f[4]),
                            pe=realtime._num(f[39]), pb=realtime._num(f[46])))
    return pd.DataFrame(out, columns=["code", "time", "name", "preclose", "pe", "pb"])


def update_kline(codes, start, workers=WORKERS, overlap_days=15):
    """把缓存补到最新收盘：每只股票从缓存最后一天往前 overlap_days 天拉起，只加缓存里没有的日期。

    返回 (kline, valuation, failed)。估值：最新一天用腾讯报价的市盈率 TTM 和市净率，
    中间缺的日子按收盘价变化从上一天推（和 realtime.fill_today 相同）；市销率一律这样推。
    """
    old = data.load_kline()
    old_val = data.load_valuation()
    last = old.groupby("code")["date"].max() if old is not None else pd.Series(dtype="datetime64[ns]")
    now = _bj_now()
    end = now.normalize()
    # 收盘前拉到的当天日线还没走完，不要
    if now.hour * 60 + now.minute < 15 * 60 + 10:
        end -= pd.Timedelta(days=1)
    jobs = []
    for c in codes:
        s = pd.Timestamp(start)
        if c in last.index:
            s = max(s, last[c] - pd.Timedelta(days=overlap_days))
        jobs.append((c, s.strftime("%Y-%m-%d")))

    sessions = {}

    def one(job):
        import threading

        tid = threading.get_ident()
        sess = sessions.setdefault(tid, _session())
        c, s = job
        try:
            return c, fetch_kline(c, s, end.strftime("%Y-%m-%d"), sess)
        except Exception as exc:
            log.warning("tencent kline %s failed: %s", c, exc)
            return c, False

    parts, failed = [], []
    with ThreadPoolExecutor(max(1, workers)) as pool:
        for n, (c, df) in enumerate(pool.map(one, jobs), 1):
            if df is False:
                failed.append(c)
            elif df is not None and len(df):
                if c in last.index:
                    df = df[pd.to_datetime(df["date"]) > last[c]]
                if len(df):
                    parts.append(df)
            if n % 1000 == 0:
                log.info("tencent kline %d/%d (%d failed)", n, len(jobs), len(failed))
    log.info("tencent kline: %d codes with new bars, %d failed", len(parts), len(failed))
    if old is None and not parts:
        raise RuntimeError("no kline data")
    q = quotes(codes).set_index("code")
    if not parts:
        return old, _extend_valuation(old_val, old, q), failed
    new = data.clean_kline(pd.concat(parts, ignore_index=True))

    st_now = q["name"].str.contains("ST", na=False).astype("int8")
    prev_st = old.sort_values("date").groupby("code").tail(1).set_index("code")["isST"] if old is not None else None
    new["isST"] = new["code"].map(st_now)
    if prev_st is not None:
        new["isST"] = new["isST"].fillna(new["code"].map(prev_st))
    new["isST"] = new["isST"].fillna(0).astype("int8")

    kline = data._merge(old, [new], "kline")
    valuation = _extend_valuation(old_val, kline, q)
    return kline, valuation, failed


TENCENT_VAL_FILE = config.CACHE_DIR / "tencent_val.pkl.gz"


def _extend_valuation(old_val, kline, q, lookback_days=40):
    """给缓存里还没有估值的日线补估值行（最近 lookback_days 天内）。

    水平沿用 baostock 的口径：按收盘价变化从上一行推（每股收益、每股净资产不变）。
    腾讯的市盈率 TTM 和 baostock 的口径不完全一样（2026-12 对照：中位数差 1%，一半股票差 2% 以上），
    直接拼接会让每股收益凭空跳一下；所以只用腾讯“每股收益、每股净资产的变化”：
    把每天收盘后的腾讯市盈率、市净率存一份（TENCENT_VAL_FILE），新一天和上一次比，出了新财报时按同样比例调整。
    """
    if old_val is None or old_val.empty:
        return old_val
    tv_old = pd.read_pickle(TENCENT_VAL_FILE) if TENCENT_VAL_FILE.exists() else None
    tv_new = None
    if q is not None and len(q):
        qt = q[q["time"].dt.hour >= 15].reset_index()
        tv_new = pd.DataFrame(dict(date=qt["time"].dt.normalize(), code=qt["code"], pe=qt["pe"], pb=qt["pb"]))
        tv = pd.concat(([tv_old] if tv_old is not None else []) + [tv_new], ignore_index=True)
        tv = tv.drop_duplicates(["code", "date"], keep="last").sort_values(["code", "date"])
        tv = tv[tv["date"] >= tv["date"].max() - pd.Timedelta(days=lookback_days)]
        config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tv.reset_index(drop=True).to_pickle(TENCENT_VAL_FILE)

    since = kline["date"].max() - pd.Timedelta(days=lookback_days)
    val = old_val[old_val["date"] >= since - pd.Timedelta(days=lookback_days)].sort_values(["code", "date"])
    lv = val.groupby("code").tail(1).set_index("code")
    k = kline[kline["date"] >= since][["code", "date", "close"]]
    k = k.merge(lv[["date"]].rename(columns={"date": "vdate"}), left_on="code", right_index=True)
    todo = k[k["date"] > k["vdate"]]
    if todo.empty:
        return old_val
    closes = kline.set_index(["code", "date"])["close"]
    base_close = closes.reindex(pd.MultiIndex.from_arrays([todo["code"], todo["vdate"]])).to_numpy()
    r = todo["close"].to_numpy() / base_close
    add = pd.DataFrame(dict(date=todo["date"].to_numpy(), code=todo["code"].to_numpy()))
    for c in data.VALUATION_NUMERIC:
        add[c] = lv[c].reindex(todo["code"]).to_numpy().astype("float64") * r
    add = add[np.isfinite(r)]
    n_adj = 0
    if tv_new is not None and tv_old is not None and len(tv_old):
        # 腾讯口径的每股收益（净资产）从上一次到这一次的变化
        prev = tv_old.sort_values("date").groupby("code").tail(1).set_index("code")
        cur = tv_new.set_index("code")
        both = cur.index.intersection(prev.index)
        pc = closes.reindex(pd.MultiIndex.from_arrays([both, prev.loc[both, "date"]])).to_numpy()
        cc = closes.reindex(pd.MultiIndex.from_arrays([both, cur.loc[both, "date"]])).to_numpy()
        for tcol, vcol in (("pe", "peTTM"), ("pb", "pbMRQ")):
            e0 = pc / prev.loc[both, tcol].to_numpy()
            e1 = cc / cur.loc[both, tcol].to_numpy()
            ratio = pd.Series(e1 / e0, index=both)
            # 只在每股收益真的变了（>0.5%）且同号、倍数不离谱时调整
            ok = np.isfinite(ratio) & (ratio > 0.1) & (ratio < 10) & ((ratio - 1).abs() > 0.005)
            ratio = ratio[ok]
            day = cur.loc[ratio.index, "date"]
            m = add.set_index(["code", "date"]).index.isin(pd.MultiIndex.from_arrays([ratio.index, day]))
            add.loc[m, vcol] = add.loc[m, vcol].to_numpy() / ratio.reindex(add.loc[m, "code"]).to_numpy()
            n_adj += int(m.sum())
    log.info("valuation: %d rows added, %d adjusted for new reports via tencent", len(add), n_adj)
    return data._merge(old_val, [data.clean_valuation(add)], "valuation")


# ---------- 业绩预告 ----------

def fetch_forecast(start, end=None, session=None):
    """东方财富业绩预告（公告日在 [start, end]），整理成 data.clean_forecast 的格式：code, pub, stat, type, up, dn。"""
    session = session or _session()
    flt = f"(NOTICE_DATE>='{pd.Timestamp(start):%Y-%m-%d}')"
    if end:
        flt += f"(NOTICE_DATE<='{pd.Timestamp(end):%Y-%m-%d}')"
    rows, page = [], 1
    while True:
        js = _get_json(session, EM_DATA_URL, params=dict(
            reportName="RPT_PUBLIC_OP_NEWPREDICT", pageSize=500, pageNumber=page, filter=flt,
            columns="SECUCODE,NOTICE_DATE,REPORT_DATE,PREDICT_FINANCE_CODE,PREDICT_TYPE,ADD_AMP_LOWER,ADD_AMP_UPPER",
            sortColumns="NOTICE_DATE,SECUCODE", sortTypes="1,1"), timeout=30)
        res = (js or {}).get("result") or {}
        rows += res.get("data") or []
        if page >= res.get("pages", 0):
            break
        page += 1
    cols = ["code", "pub", "stat", "type", "up", "dn"]
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=cols)
    df = df[df["PREDICT_FINANCE_CODE"].isin(FORECAST_ITEMS)].copy()
    df["_pri"] = df["PREDICT_FINANCE_CODE"].map({k: i for i, k in enumerate(FORECAST_ITEMS)})
    df = df.sort_values("_pri").drop_duplicates(["SECUCODE", "NOTICE_DATE", "REPORT_DATE"])
    num, mk = df["SECUCODE"].str.split(".", expand=True)[[0, 1]].T.values
    out = pd.DataFrame(dict(code=pd.Series(mk).str.lower().values + "." + num,
                            pub=pd.to_datetime(df["NOTICE_DATE"], errors="coerce").values,
                            stat=pd.to_datetime(df["REPORT_DATE"], errors="coerce").values,
                            type=df["PREDICT_TYPE"].fillna("").values,
                            up=pd.to_numeric(df["ADD_AMP_UPPER"], errors="coerce").values,
                            dn=pd.to_numeric(df["ADD_AMP_LOWER"], errors="coerce").values))
    out = out[out["code"].str[:5].isin(config.BOARD_PREFIXES)]
    return out.dropna(subset=["pub"]).sort_values(["code", "pub"]).reset_index(drop=True)


def update_forecast(start, merge=True):
    """拉 start 以来的业绩预告并进缓存 FORECAST_FILE；拉不到就报错（不拿空结果覆盖缓存）。"""
    df = fetch_forecast(start)
    if df.empty:
        raise RuntimeError(f"eastmoney forecast: no rows since {start}")
    old = data.load_forecast() if merge else None
    if old is not None and len(old):
        # 同一只股票、同一公告日、同一报告期只留一条（以新来源为准）
        key = ["code", "pub", "stat"]
        old = old.merge(df[key], on=key, how="left", indicator=True)
        old = old[old["_merge"] == "left_only"].drop(columns="_merge")
        df = pd.concat([old, df], ignore_index=True).sort_values(["code", "pub"]).reset_index(drop=True)
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_pickle(data.FORECAST_FILE)
    log.info("forecast: %d rows cached (%d since %s)", len(df), int((df["pub"] >= pd.Timestamp(start)).sum()), start)
    return df
