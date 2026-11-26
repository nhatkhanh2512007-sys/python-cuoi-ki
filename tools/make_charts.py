"""Ve san cac bieu do tinh (Bai 3, Bai 4) thanh PNG trong static/charts/.
Chay 1 lan o may ban (trong thu muc final-web) sau khi thay du lieu that:
    python tools/make_charts.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import services as sv  # noqa: E402

OUT = ROOT / "static" / "charts"
OUT.mkdir(parents=True, exist_ok=True)

jobs = {f"macro_{n}": (lambda n=n: sv.macro_chart(n))
        for n in ("duong", "cot", "phantan", "giaidoan", "tuongquan")}
jobs["health_tuongquan"] = sv.fig_correlation
jobs["health_hoiquy"] = sv.fig_regression

for key, fn in jobs.items():
    (OUT / f"{key}.png").write_bytes(fn())
    print("OK", key)