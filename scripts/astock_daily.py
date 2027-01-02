"""A股每日开盘前选股：更新最近行情和业绩预告，写 docs/astock/picks.json 并跟踪历史清单。

有 astock/forecast_model.json 时用“业绩预期 + 涨停情绪开关”的 20 只持仓组合（2026-10-28 起）；
没有时退回 astock/model.json 的单日清单。
"""

import argparse
import json
import logging
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from astock import alt_study, data, guards, ledger, live_sleeve, live_slots, realtime, screen  # noqa: E402


def _dates(cal, today, trade_date_arg):
    """交易日历 → (今天及以后的交易日, 清单日, 清单日前一个交易日)。"""
    cal = sorted(pd.to_datetime(cal))
    days = [d for d in cal if d >= today]
    trade_date = pd.Timestamp(trade_date_arg) if trade_date_arg else days[0]
    prev = [d for d in cal if d < trade_date][-1]
    return days, trade_date, prev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--trade-date", help="默认取今天之后（含今天）的第一个交易日")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    today = pd.Timestamp.now(tz="Asia/Shanghai").tz_localize(None).normalize()
    fm = json.loads(alt_study.LIVE_FILE.read_text()) if alt_study.LIVE_FILE.exists() else None
    log_file = screen.PORT_LOG if fm else screen.LOG_FILE
    log_df = pd.read_csv(log_file, dtype={"code": str}) if log_file.exists() else None

    if args.offline:
        kline, basic = data.load_kline(), data.load_basic()
        trade_date = pd.Timestamp(args.trade_date) if args.trade_date else kline["date"].max() + pd.offsets.BDay()
    else:
        # 2027-01 起 baostock 只用来查交易日历和股票列表（几次请求）；行情改从腾讯拉（astock/realtime.py），
        # 大批量从 baostock 拉日线从 2026-12 中起几分钟就被拉黑，12-29 到 12-31 的清单都没出
        cal_start = (today - pd.Timedelta(days=40)).strftime("%Y-%m-%d")
        cal_end = (today + pd.Timedelta(days=40)).strftime("%Y-%m-%d")
        try:
            with data.Session() as sess:
                cal = sess.trade_dates(cal_start, cal_end)
                data.save_trade_dates(cal)
                days, trade_date, prev = _dates(cal, today, args.trade_date)
                if not args.trade_date and trade_date != today:
                    logging.info("today %s is not a trading day, skip", today.date())
                    return
                basic = data.update_basic(sess)
        except data.BaostockBlocked as exc:
            # 连登录都被拒：用上次存下的交易日历和股票列表
            logging.warning("baostock unavailable (%s); using the saved calendar and stock list", exc)
            cal, basic = data.load_trade_dates(), data.load_basic()
            days, trade_date, prev = _dates(cal, today, args.trade_date)
            if not args.trade_date and trade_date != today:
                logging.info("today %s is not a trading day, skip", today.date())
                return
        codes = data.stock_codes(basic, listed_only=True)
        tracked_codes = set(log_df["code"]) if log_df is not None else set()
        all_codes = sorted(set(codes) | tracked_codes)
        kline, valuation = data.load_kline(), data.load_valuation()
        if kline is None:
            raise RuntimeError("no price cache")
        now = pd.Timestamp.now(tz="Asia/Shanghai").tz_localize(None)
        # 收盘后（15:05 以后）补到今天，出下一个交易日的清单；其余时候补到上一个交易日
        after_close = not args.trade_date and trade_date == today and now.hour * 60 + now.minute >= 15 * 60 + 5
        target = today if after_close else prev
        missing = [d for d in cal if kline["date"].max() < d <= target]
        if len(missing) > 1:
            kline, valuation = realtime.fill_history(all_codes, missing[:-1], kline, valuation)
        if missing:
            try:
                # 最近一个交易日用实时报价：收盘后到第二天开盘前，报价就是那天收盘的完整一根（含成交额、换手率）
                kline, valuation = realtime.fill_today(all_codes, missing[-1], kline, valuation)
            except RuntimeError as exc:
                logging.warning("tencent quotes for %s not usable (%s); using daily history", missing[-1].date(), exc)
                kline, valuation = realtime.fill_history(all_codes, missing[-1:], kline, valuation)
        if fm:
            # 业绩预告暂时不更新，用缓存：baostock 要逐只查 5000 多次，正是被拉黑的原因，其他免费来源还没试通。
            # 最新公告日离信号日超过 45 天时 guards 会把清单标红、不买新股
            fc = data.load_forecast()
            logging.info("earnings forecasts: using the cached copy (latest announcement %s)",
                         None if fc is None or not len(fc) else pd.to_datetime(fc["pub"]).max().date())
        # 收盘后手动运行时最新一根 K 线就是今天，清单应给下一个交易日
        if kline["date"].max() >= trade_date and not args.trade_date:
            trade_date = days[1]
        if kline["date"].max() < prev:
            raise RuntimeError(f"no bars for {prev.date()} yet")
        if os.environ.get("GITHUB_ACTIONS"):
            # 拉行情的这段时间里恐慌指数（07:30 的任务）多半已经更新，选股前取最新的 data/index.csv
            subprocess.run(["git", "pull", "--rebase", "--autostash"], check=False)
    last = kline["date"].max()
    if (trade_date - last).days > 7:
        raise RuntimeError(f"stale data: last bar {last.date()} for trade date {trade_date.date()}")
    sm = live_slots.load_model()
    if fm:
        forecast = data.load_forecast()
        if forecast is None:
            # 分支上 --offline 检查流程时缓存里可能还没有业绩预告：补拉一次（Actions 上能连 baostock）
            forecast, _ = data.update_forecast(data.stock_codes(basic, listed_only=True),
                                               start=(kline["date"].max() - pd.Timedelta(days=screen.PANEL_DAYS + 60)).strftime("%Y-%m-%d"))
        if sm:
            # 2026-10-30 起：最多 20 只，止盈止损 + 均线空仓（astock/slot_model.json）
            result, live = live_slots.screen(kline, basic, trade_date, sm, valuation=data.load_valuation(),
                                             forecast=forecast)
            # 2026-11-16 起：数据过期或 −15% 红线时不买新股（astock/guards.py）
            guards.apply(result, kline, forecast)
            now_bj = pd.Timestamp.now(tz="Asia/Shanghai").tz_localize(None)
            if not args.offline and guards.frozen(trade_date, now_bj):
                # 09:15 以后同一天已有清单：不覆盖，只留一份备查
                late = {k: v for k, v in result.items() if k != "ranking"}
                guards.LATE_FILE.write_text(json.dumps(late, ensure_ascii=False, indent=1, default=float))
                print("picks for", trade_date.date(), "already published before 09:15; wrote picks_late.json only")
                return
            live_slots.write(result, live)
            sleeve = None
            if sm.get("sleeve"):
                # 2026-11-10 起：其余资金和闲钱放 ETF 分仓（astock/live_sleeve.py）；出错不影响选股清单
                try:
                    sleeve = live_sleeve.update(result, sm)
                except Exception as exc:
                    print("sleeve update failed:", exc)
            if not args.offline:
                # 2026-11-16 起：只追加的留痕账本 docs/astock/ledger（astock/ledger.py）；出错不影响选股清单
                try:
                    ledger.update(result, live, sleeve, sm)
                except Exception as exc:
                    print("ledger update failed:", exc)
        else:
            result, state = screen.screen_forecast(kline, basic, trade_date, fm, valuation=data.load_valuation(),
                                                   forecast=forecast)
            screen.save_state(state)
            log_df = screen.append_port_log(result)
            rows, days_done = screen.track_portfolio(kline, log_df, fm["n"])
            screen.write(result, rows, days_done)
    else:
        result = screen.screen(kline, basic, trade_date, valuation=data.load_valuation())
        log_df = screen.append_log(result)
        screen.write(result, screen.track(kline, log_df))
    print({k: v for k, v in result.items() if k != "ranking"})


if __name__ == "__main__":
    main()
