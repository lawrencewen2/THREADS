"""横盘启动选股研究：写 reports/astock/hengpan_study.md、docs/astock/hengpan_study.json、data/research/hengpan_daily.csv.gz。"""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from astock import data, hengpan_study  # noqa: E402


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if "--check-forecast" in sys.argv:
        # 回测要 2015 年以来完整的业绩预告；缓存里不够就打印 refetch，由 workflow 决定是否补拉
        fc = data.load_forecast()
        old = 0 if fc is None else int((fc["pub"].dt.year < 2021).sum())
        kl = data.load_kline()
        logging.info("forecast rows before 2021: %d; kline %s..%s, %d codes", old, kl["date"].min().date(),
                     kl["date"].max().date(), kl["code"].nunique())
        print("refetch" if old < 2000 else "ok")
        return
    if "--ensure-forecast" in sys.argv:
        data.update_forecast(data.stock_codes(data.load_basic()), workers=2, merge=True)
        return
    out = Path(__file__).resolve().parent.parent / "data" / "research" / "hengpan_daily.csv.gz"
    out.parent.mkdir(parents=True, exist_ok=True)
    res = hengpan_study.run(data.load_kline, data.load_basic(), data.load_valuation, data.load_forecast, dump=out)
    hengpan_study.write(res)
    print(hengpan_study.to_markdown(res))


if __name__ == "__main__":
    main()
