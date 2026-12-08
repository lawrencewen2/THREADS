"""横盘启动选股研究（2026-12-08 用户发来抖音图文截图：“帮我吸收下里面的内容转化成选股策略”）。

截图原文要点（作者自称复盘多年牛股，中长线持有 1–2 个月）：
一、横盘启动（作者说更好判断）
  特征 1：图形是“两横 + 破位”；
  特征 2：近三个月有过涨停、跳空高开或 4 倍量阳/阴（有主力行为）；
  特征 3：阳多阴少，阳放量、阴缩量（吸筹洗盘）；
  特征 4：从 20% 的横盘变成 5% 的横盘，横盘振幅变窄（基本吸筹完毕）；
  特征 5：均线走平，1、2 个月上涨突破 60 日均线后继续下砸（先解放套牢盘，再下砸洗跟风盘）；
  特征 6：启动前日 K 量能萎靡，小阴小阳破位下跌，然后突然放量或大阳 = 启动点。
二、单边下跌突然启动（作者说不好判断，多是公司或政策消息）：单边下跌成交量萎靡，突然放天量。

下面把它写成事先定死的规则（全部只用信号日 t 收盘及以前的数据；参数在看结果之前定好，不在样本外调）。
t = 启动日（放量大阳那天），次日开盘买：
- 横 2（近的横盘）：t−45 到 t−11 共 35 天，最高/最低 − 1 ≤ 15%；
- 横 1（早的横盘）：t−125 到 t−46 共 80 天，振幅 ≤ 40%，且横 2 振幅 ≤ 横 1 的 0.6 倍（横盘变窄，特征 4）；
- 破位（特征 1、6）：t−10 到 t−1 的最低价跌破横 2 下沿 1% 以上；
- 量能萎靡、小阴小阳下跌（特征 6）：t−5 到 t−1 平均换手 ≤ t−60 到 t−6 平均的 0.7 倍，平均涨跌幅绝对值 ≤ 2.5%，
  且 t−1 收盘低于 t−6；
- 启动（特征 6）：t 日换手 ≥ 前 20 日平均的 2 倍，涨幅 ≥ 3%，收阳；
- 主力痕迹（特征 2）：t−60 到 t−1 内有过涨停收盘、或向上跳空（最低价高于前一天最高价）、或换手 ≥ 前 20 日平均 4 倍；
- 阳多阴少、阳放量阴缩量（特征 3）：t−60 到 t−1 上涨天数 > 下跌天数，上涨日平均换手 ≥ 下跌日的 1.2 倍；
- 均线走平 + 先站上 60 日线再下砸（特征 5）：60 日线 t−1 比 t−41 变化不超过 ±8%；t−125 到 t−11 至少 20 天收在 60 日线上方；
  t−1 收盘不高于 60 日线的 1.02 倍。
宽松版：横 2 ≤ 20%、横 1 ≤ 50%、变窄 0.75 倍、阳量/阴量 ≥ 1.0、萎靡 0.8 倍，其他相同。
第二种（单边下跌启动）：t−1 收盘比 60 天前跌 25% 以上且 60 天里下跌天数多于上涨天数；t−10 到 t−1 平均换手 ≤ t−60 到 t−11 的 0.6 倍；
t 日换手 ≥ 前 20 日平均 3 倍、涨幅 ≥ 5%。

用法：
- 单独选股（不看业绩预期）：每天全市场满足形态的股票按放量倍数排，最多 20 只（每只 1/20 资金），三种出场：
  线上口径（止盈 2 倍 ATR、止损 3 倍 ATR、最长 10 天）；作者口径 1 个月 / 2 个月（不止盈、止损 3 倍 ATR、最长 20 / 40 天）；
  默认用线上的涨停情绪开关，另测不用开关；
- 叠加线上（业绩预期 + 情绪开关）：过滤 / 加分 / 只在启动日买；
- 随机参照：全市场随机选 20 只（三种出场各 12 次），线上得分随机过滤、随机加分；
- 事件统计：形态出现后次日开盘买，持有 10 / 20 / 40 天的平均收益和同期全市场平均。
训练 2015–2020，2021 至今样本外；同时给线上总组合口径（选股 35% + 纳指/黄金/国债 ETF 分仓、闲钱停泊）。
"""

import json
import logging

import numpy as np
import pandas as pd

from . import config, diversify as dv, model, redline
from .alt_study import emotion_regime, iter_alt_factors
from .factor_hunt import _summ
from .factors import Panel, eligible
from .kline_study import _diff_t, total_returns
from .live_slots import MODEL_FILE, apply_blend
from .slots import simulate
from .winrate import adjusted_ohlc

log = logging.getLogger(__name__)

N_RANDOM = 12
N_RANDOM_MIX = 8
WEIGHTS = (0.15, 0.30)
CONS_SLIPPAGE = 0.002
EXITS = {"live": None, "h20": (None, "atr3", 20), "h40": (None, "atr3", 40)}
EXIT_NAMES = {"live": "线上出场（止盈 2ATR / 止损 3ATR / 最长 10 天）", "h20": "持有约 1 个月（不止盈、止损 3ATR、最长 20 天）",
              "h40": "持有约 2 个月（不止盈、止损 3ATR、最长 40 天）"}
MAIN = dict(amp2=0.15, amp1=0.40, narrow=0.60, updn=1.2, dry=0.70)
LOOSE = dict(amp2=0.20, amp1=0.50, narrow=0.75, updn=1.0, dry=0.80)


def _win(x, a, b, how):
    """[t−b, t−a] 窗口内的统计（含两端），至少 80% 的天数有数据。"""
    n = b - a + 1
    r = x.shift(a).rolling(n, min_periods=max(1, int(n * 0.8)))
    return getattr(r, how)()


def features(p, elig):
    ret = (p.close / p.preclose - 1).where(p.traded)
    adj = (1 + ret.fillna(0)).cumprod().astype("float32")
    k = adj / p.close
    hi, lo = (p.high * k).astype("float32"), (p.low * k).astype("float32")
    turn = p.turn.where(p.turn > 0)
    up_px, _ = p.limit_prices()
    f = {}
    avg20 = _win(turn, 1, 20, "mean")
    volx = (turn / avg20).astype("float32")
    f["volx"] = volx
    # 横 2 / 横 1 振幅
    h2, l2 = _win(hi, 11, 45, "max"), _win(lo, 11, 45, "min")
    amp2 = h2 / l2 - 1
    amp1 = _win(hi, 46, 125, "max") / _win(lo, 46, 125, "min") - 1
    brk_down = _win(lo, 1, 10, "min") < 0.99 * l2
    # 量能萎靡、小阴小阳下跌
    t5 = _win(turn, 1, 5, "mean")
    t_base = _win(turn, 6, 60, "mean")
    small = _win(ret.abs(), 1, 5, "mean") <= 0.025
    drift = adj.shift(1) < adj.shift(6)
    # 启动
    trigger = (volx >= 2.0) & (ret >= 0.03) & (p.close > p.open)
    f["trigger"] = trigger
    # 主力痕迹
    limit_up = (p.close >= up_px - 0.005) & p.traded
    gap = lo > hi.shift(1)
    big = volx >= 4.0
    f["footprint"] = _win((limit_up | gap | big).astype("float32"), 1, 60, "max").fillna(0) > 0
    # 阳多阴少、阳放量阴缩量
    up_d, dn_d = (ret > 0).astype("float32"), (ret < 0).astype("float32")
    n_up, n_dn = _win(up_d, 1, 60, "sum"), _win(dn_d, 1, 60, "sum")
    tu = _win((turn * up_d).fillna(0), 1, 60, "sum") / n_up.where(n_up > 0)
    td = _win((turn * dn_d).fillna(0), 1, 60, "sum") / n_dn.where(n_dn > 0)
    updn = tu / td
    # 均线走平 + 先站上 60 日线再下砸
    ma60 = adj.rolling(60, min_periods=48).mean()
    flat = ((ma60.shift(1) / ma60.shift(41) - 1).abs() <= 0.08)
    above = _win((adj > ma60).astype("float32"), 11, 125, "sum") >= 20
    pulled = adj.shift(1) <= 1.02 * ma60.shift(1)
    f["ma_shape"] = flat & above & pulled
    f["updn_ok"] = (n_up > n_dn) & (updn >= MAIN["updn"])
    for tag, c in (("", MAIN), ("_loose", LOOSE)):
        boxes = (amp2 <= c["amp2"]) & (amp1 <= c["amp1"]) & (amp2 <= c["narrow"] * amp1)
        dry = (t5 <= c["dry"] * t_base) & small & drift
        f["boxes" + tag] = boxes
        f["setup_box" + tag] = boxes & brk_down & dry  # 两横 + 破位 + 量能萎靡（还没启动）
        f["shape" + tag] = f["footprint"] & (n_up > n_dn) & (updn >= c["updn"]) & f["ma_shape"]
        f["full" + tag] = f["setup_box" + tag] & f["shape" + tag] & trigger
        f["setup" + tag] = f["setup_box" + tag] & f["shape" + tag]  # 埋伏：形态都齐了，等启动
    f["core"] = f["setup_box"] & f["footprint"] & trigger
    f["box_trig"] = f["setup_box"] & trigger
    f["dry_trig"] = (t5 <= MAIN["dry"] * t_base) & small & drift & trigger  # 只看启动点
    # 第二种：单边下跌突然启动
    fall = (adj.shift(1) / adj.shift(61) - 1 <= -0.25) & (n_dn > n_up)
    dry2 = _win(turn, 1, 10, "mean") <= 0.6 * _win(turn, 11, 60, "mean")
    f["type2"] = fall & dry2 & (volx >= 3.0) & (ret >= 0.05)
    # 叠加线上用：最近 5 天内出现过启动 / 形态分数
    f["post5"] = f["core"].astype("float32").rolling(5, min_periods=1).max().fillna(0) > 0
    score = (f["boxes"].astype("float32") + f["footprint"].astype("float32") + f["updn_ok"].astype("float32")
             + f["ma_shape"].astype("float32") + (brk_down & (t5 <= MAIN["dry"] * t_base)).astype("float32"))
    f["r_shape"] = model.xs_rank(score.where(elig), elig)  # 5 个特征满足几个
    f["r_narrow"] = model.xs_rank((-(amp2 / amp1)).where(elig), elig)  # 横盘变窄的程度
    f["adj"] = adj
    del ret, k, hi, lo, turn, up_px, avg20, h2, l2, amp2, amp1, t5, t_base, ma60, tu, td
    return f


PATTERNS = {"full": "完整版：6 个特征 + 启动日", "core": "核心版：两横 + 破位 + 量能萎靡 + 主力痕迹 + 启动日",
            "box_trig": "两横 + 破位 + 量能萎靡 + 启动日（不要求主力痕迹等）",
            "dry_trig": "只看启动点：量能萎靡、小阴小阳下跌后突然放量大阳",
            "setup": "埋伏版：形态都齐了、还没启动就买（低位埋伏）",
            "full_loose": "宽松版：门槛放宽的完整版", "type2": "第二种：单边下跌后突然放天量"}


def event_stats(p, f, elig, ohl):
    """描述统计：形态出现后次日开盘买，持有 h 天（开盘卖）的平均收益、胜率，和同期全市场平均（未扣成本）。"""
    o = pd.DataFrame(ohl[0], index=p.dates, columns=p.codes)
    out = []
    for h in (10, 20, 40):
        fwd = (o.shift(-1 - h) / o.shift(-1) - 1).where(elig)
        fv = fwd.to_numpy()
        for per, (s, e) in dict(train=(config.TRAIN_START, config.TRAIN_END), test=(config.TEST_START, None)).items():
            sl_ = slice(*fwd.index.slice_locs(s, e))
            base = fv[sl_]
            mkt = float(np.nanmean(base))
            for key, name in PATTERNS.items():
                m = (f[key] & elig).to_numpy()[sl_] & np.isfinite(base)
                v = base[m]
                out.append(dict(h=h, period=per, key=key, name=name, n=int(m.sum()),
                                mean=float(v.mean()) if len(v) else None,
                                win=float((v > 0).mean()) if len(v) else None,
                                excess=float(v.mean() - mkt) if len(v) else None, market=mkt))
    return out


def run(kline, basic, valuation=None, forecast=None, dump=None, etf=True, cut=None):
    kline = kline() if callable(kline) else kline
    valuation = valuation() if callable(valuation) else valuation
    forecast = forecast() if callable(forecast) else forecast
    sm = json.loads(MODEL_FILE.read_text())
    weights = {k: v for k, v in sm["weights"].items() if v}
    tp, sl, hold, n = sm["take_profit"], sm["stop_loss"], sm["max_hold"], sm["n"]
    share = float(sm.get("capital_share", 0.35))
    sleeve = None
    if etf:
        rets = dv.etf_returns()
        sleeve = dv.sleeve_returns(rets, sm["sleeve"]["codes"], sm["sleeve"].get("rebalance", 20))
        # 总组合要 ETF 数据：行情截到 ETF 数据的最后一天，样本外区间和以前的研究一致
        cut = cut or rets[sm["sleeve"]["codes"]].dropna(how="all").index.max()
    if cut is not None:
        kline = kline[kline["date"] <= pd.Timestamp(cut)]
        if valuation is not None:
            valuation = valuation[valuation["date"] <= pd.Timestamp(cut)]
    p = Panel(kline, valuation)
    del kline, valuation
    elig = eligible(p, basic)
    lr = {}
    for k, v in iter_alt_factors(p, forecast):
        if k in weights:
            lr[k] = model.xs_rank(v, elig)
        del v
    base = apply_blend(model.score(lr, weights, elig), p, forecast, elig, sm.get("blend"))
    del lr
    f = features(p, elig)
    gate = emotion_regime(p, elig)
    gate_on = pd.Series(True, index=p.dates)
    ohl = adjusted_ohlc(p)
    end = str(p.dates[-1].date())
    periods = dict(train=(config.TRAIN_START, config.TRAIN_END), test=(config.TEST_START, end))
    cols, rows, specs, series = {}, [], {}, {}

    def sim(key, sc, exits=None, g=None):
        e_tp, e_sl, e_hold = exits or (tp, sl, hold)
        res, parts = {}, []
        for k, (s, e) in periods.items():
            d, t = simulate(p, ohl, sc, gate if g is None else g, n, e_tp, e_sl, e_hold, s, e)
            res[k] = _summ(d, t)
            res[k]["coverage"] = float(sc.loc[s:e].notna().sum(axis=1).mean())
            held = pd.Series(0, index=d.index)
            for x in t:
                held[(held.index >= x["entry"]) & (held.index < x["exit"])] += 1
            res[k]["avg_held"] = float(held.mean()) if len(held) else 0.0
            parts.append(pd.DataFrame({key + "|raw": d, key + "|held": held}))
        frame = pd.concat(parts)
        tot_r = None
        if sleeve is not None:
            tot_r = total_returns(frame, key, sleeve, share)
            res["total"] = {}
            for per, r in tot_r.items():
                st = redline.stats(r)
                res["total"][per] = {k: st.get(k) for k in ("ann_return", "max_drawdown", "sharpe")}
                res["total"][per]["yearly"] = {str(y): float((1 + g_).prod() - 1) for y, g_ in r.groupby(r.index.year)}
        return res, frame, tot_r

    def add(name, group, sc, key, exits=None, g=None, keep=True, **extra):
        res, frame, tot_r = sim(key, sc, exits, g)
        row = dict(name=name, group=group, key=key, **extra, **res)
        if tot_r is not None:
            series[key] = tot_r
            if "live" in series and key != "live":
                row["t_vs_live"] = {per: _diff_t(tot_r[per], series["live"][per]) for per in tot_r}
        rows.append(row)
        if keep:
            specs[key] = (name, group, sc, exits, g)
        if dump is not None and (keep or group == "random_all"):
            for c in frame:
                cols[c] = frame[c]
            if tot_r is not None:
                cols[key + "|total"] = pd.concat([tot_r["train"], tot_r["test"]])
        if not keep and tot_r is not None:
            del series[key]
        log.info("%s: train %.2f/%s test %.2f/%s cov %.1f", key, row["train"]["sharpe"] or 0, row["train"]["ann_return"],
                 row["test"]["sharpe"] or 0, row["test"]["ann_return"], row["test"]["coverage"])
        return row

    def tkey(r):
        return (r["total"]["train"] if "total" in r else r["train"])["sharpe"] or -9

    add("线上规则：业绩预期（对照）", "live", base, "live")
    add("线上规则｜持有约 2 个月（不止盈、最长 40 天）", "live_exit", base, "live_h40", exits=EXITS["h40"])
    # —— 单独用形态选股（不看业绩预期），按放量倍数排 ——
    for pk, pname in PATTERNS.items():
        sc = f["volx"].where(f[pk] & elig)
        if pk == "setup":
            sc = f["r_narrow"].where(f[pk] & elig)  # 还没放量：按横盘变窄的程度排
        for ek, ex in EXITS.items():
            add(f"{pname}｜{EXIT_NAMES[ek]}", "pure", sc, f"p_{pk}_{ek}", exits=ex, pattern=pk, exit=ek)
    pure_rows = [r for r in rows if r["group"] == "pure"]
    for r in sorted(pure_rows, key=tkey, reverse=True)[:3] + [x for x in pure_rows if x["key"] == "p_full_h40"]:
        nm, _, sc, exits, _ = specs[r["key"]]
        if r["key"] + "_nogate" not in specs:
            add(nm + "｜不用情绪开关", "pure_nogate", sc, r["key"] + "_nogate", exits=exits, g=gate_on)
    # —— 叠加线上 ——
    filt = {"footprint": "近三个月有主力痕迹（涨停/跳空/4 倍量）", "updn_ok": "阳多阴少、阳放量阴缩量",
            "boxes_loose": "处在“两横、横盘变窄”的形态里（宽松门槛）", "ma_shape": "均线走平、站上过 60 日线后回落",
            "setup_box_loose": "两横 + 破位 + 量能萎靡（宽松门槛，等启动）", "post5": "5 天内出现过横盘启动（核心版）"}
    for fk, desc in filt.items():
        add(f"只买{desc}的", "filter", base.where(f[fk]), f"f_{fk}")
    add("避开：近三个月没有主力痕迹的不买（同“只买有主力痕迹的”）", "filter", base.where(f["footprint"]), "f_fp_dup", keep=False)
    for key, desc in (("r_shape", "形态特征满足个数"), ("r_narrow", "横盘变窄程度")):
        for w in WEIGHTS:
            add(f"{desc} 加分 {w}", "blend", (base + w * f[key].fillna(0)).where(base.notna()), f"{key}_{w}", w=w)
    trig_rank = (f["trigger"].astype("float32") - 0.5).where(elig)
    for w in WEIGHTS:
        add(f"当天放量大阳（启动信号）加分 {w}", "blend", (base + w * trig_rank.fillna(0)).where(base.notna()), f"r_trig_{w}", w=w)
    add("只在当天放量大阳（启动信号）时买", "entry", base.where(f["trigger"]), "e_trigger")
    add("只在量能萎靡后放量大阳时买", "entry", base.where(f["dry_trig"]), "e_dry_trig")
    # —— 随机参照 ——
    rng = np.random.default_rng(1208)
    for i in range(N_RANDOM):
        noise = pd.DataFrame(rng.random(base.shape, dtype=np.float32), index=base.index, columns=base.columns)
        for ek, ex in EXITS.items():
            add(f"全市场随机选 {i + 1}｜{EXIT_NAMES[ek]}", "random_all", noise.where(elig), f"rnd{i + 1}_{ek}",
                exits=ex, keep=False, exit=ek)
        if i < N_RANDOM_MIX:
            add(f"线上得分随机保留 30% {i + 1}", "random_filter", base.where(noise < 0.3), f"rndf{i + 1}", keep=False)
            add(f"线上得分 + 0.3 × 随机因子 {i + 1}", "random_blend", (base + 0.3 * (noise - 0.5)).where(base.notna()),
                f"rndb{i + 1}", keep=False)
        del noise
    # —— 保守成本：线上 + 训练期总组合夏普最好的 3 个 ——
    cand = sorted((r for r in rows if r["key"] in specs and r["key"] != "live"), key=tkey, reverse=True)[:3]
    cons = []
    slip0 = config.SLIPPAGE
    config.SLIPPAGE = CONS_SLIPPAGE
    try:
        for key in ["live"] + [r["key"] for r in cand]:
            name, group, sc, exits, g = specs[key]
            res, _, _ = sim(key + "_cons", sc, exits, g)
            cons.append(dict(name=name, group=group, key=key, **res))
    finally:
        config.SLIPPAGE = slip0
    share_of = {k: float((v & elig).sum().sum() / max(elig.sum().sum(), 1)) for k, v in f.items()
                if v.dtypes.iloc[0] == bool}
    counts = {k: {per: int((f[k] & elig).loc[s:e].sum().sum()) for per, (s, e) in periods.items()} for k in PATTERNS}
    ev = event_stats(p, f, elig, ohl)
    if dump is not None:
        out = pd.DataFrame(cols)
        out.index.name = "date"
        out.to_csv(dump, float_format="%.6g")
    return dict(updated=end, capital_share=share, rows=rows, cons=cons, share=share_of, counts=counts, events=ev)


def _p(x, d=1):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x * 100:.{d}f}%"


GROUPS = {"live": "对照", "live_exit": "对照（换出场）", "pure": "单独用形态选股", "pure_nogate": "单独用形态（不用情绪开关）",
          "filter": "叠加线上：过滤", "blend": "叠加线上：加分", "entry": "叠加线上：只在启动日买"}


def _tot_cells(r):
    t = r.get("total")
    if not t:
        return "— | — | — | — | — | —"
    a, b = t["train"], t["test"]
    return (f"{_p(a['ann_return'])} | {_p(a['max_drawdown'])} | {a['sharpe'] or 0:.2f} | "
            f"{_p(b['ann_return'])} | {_p(b['max_drawdown'])} | {b['sharpe'] or 0:.2f}")


def _band(rows, group, per, total=True, exit=None):
    v = [((r["total"] if total else r)[per]["ann_return"]) for r in rows
         if r["group"] == group and (exit is None or r.get("exit") == exit) and (not total or "total" in r)]
    v = np.array([x for x in v if x is not None])
    if not len(v):
        return "—"
    return f"{_p(np.quantile(v, 0.1))}–{_p(np.quantile(v, 0.9))}（中位 {_p(np.median(v))}）"


def to_markdown(res):
    rows = res["rows"]
    L = [f"# 横盘启动选股研究（数据到 {res['updated']}）", "",
         "规则来自用户 2026-12-08 发来的抖音图文（两横 + 破位、主力痕迹、阳量阴缩、横盘变窄、均线走平、量能萎靡后放量启动；"
         "第二种：单边下跌后放天量）。参数事先定死。训练期 2015–2020，样本外 2021 至今，已扣成本，"
         "回测用 2026-11-16 修正后的口径（盘中卖出腾的仓位第二天才能买）。", "",
         "## 随机参照（总组合年化，10–90 分位）", ""]
    for ek in EXITS:
        L.append(f"- 全市场随机选 20 只｜{EXIT_NAMES[ek]}：训练 {_band(rows, 'random_all', 'train', exit=ek)}，"
                 f"样本外 {_band(rows, 'random_all', 'test', exit=ek)}")
    L.append(f"- 线上得分随机保留 30%：样本外 {_band(rows, 'random_filter', 'test')}")
    L.append(f"- 线上得分 + 0.3 × 随机因子：样本外 {_band(rows, 'random_blend', 'test')}")
    L += ["", f"## 总组合（选股 {res['capital_share'] * 100:.0f}% + ETF 分仓闲钱停泊，线上口径）", "",
          "| 用法 | 方案 | 训练年化 | 训练回撤 | 训练夏普 | 样本外年化 | 样本外回撤 | 样本外夏普 | 样本外比线上 t 值 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["group"].startswith("random") or r["key"] == "f_fp_dup":
            continue
        tv = (r.get("t_vs_live") or {}).get("test")
        L.append(f"| {GROUPS[r['group']]} | {r['name']} | {_tot_cells(r)} | {'—' if tv is None else f'{tv:.1f}'} |")
    L += ["", "## 选股层（100% 资金口径，含 20 日均线空仓）", "",
          "| 用法 | 方案 | 训练年化 | 训练夏普 | 训练胜率 | 样本外年化 | 样本外回撤 | 样本外夏普 | 样本外胜率 | 样本外笔数 | 候选数/天 | 平均持仓只数 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["group"].startswith("random") or r["key"] == "f_fp_dup":
            continue
        a, b = r["train"], r["test"]
        L.append(f"| {GROUPS[r['group']]} | {r['name']} | {_p(a['ann_return'])} | {a['sharpe'] or 0:.2f} | "
                 f"{_p(a['trade_win'])} | {_p(b['ann_return'])} | {_p(b['max_drawdown'])} | {b['sharpe'] or 0:.2f} | "
                 f"{_p(b['trade_win'])} | {b['trades']} | {b['coverage']:.1f} | {b['avg_held']:.1f} |")
    L += ["", "## 保守成本（滑点 0.2%/边）：线上 + 训练期最好的 3 个", "",
          "| 方案 | 选股层训练年化 | 选股层样本外年化 | 总组合训练年化 | 训练回撤 | 训练夏普 | 总组合样本外年化 | 样本外回撤 | 样本外夏普 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in res.get("cons", []):
        L.append(f"| {r['name']} | {_p(r['train']['ann_return'])} | {_p(r['test']['ann_return'])} | {_tot_cells(r)} |")
    L += ["", "## 事件统计（全市场可买股票，形态出现后次日开盘买、持有 h 天开盘卖，未扣成本）", "",
          "| 持有 | 时期 | 形态 | 次数 | 平均收益 | 胜率 | 同期全市场平均 | 超额 |", "|---|---|---|---|---|---|---|---|"]
    for x in res["events"]:
        L.append(f"| {x['h']} 天 | {'训练' if x['period'] == 'train' else '样本外'} | {x['name']} | {x['n']} | "
                 f"{_p(x['mean'], 2)} | {_p(x['win'])} | {_p(x['market'], 2)} | {_p(x['excess'], 2)} |")
    L += ["", "可买股票里满足各条件的比例：" + "，".join(f"{k} {v * 100:.3f}%" for k, v in res["share"].items()), ""]
    return "\n".join(L) + "\n"


def write(res, stem="hengpan_study"):
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    config.PAGE_DIR.mkdir(parents=True, exist_ok=True)
    (config.REPORT_DIR / f"{stem}.md").write_text(to_markdown(res))
    (config.PAGE_DIR / f"{stem}.json").write_text(json.dumps(res, ensure_ascii=False, default=float))
