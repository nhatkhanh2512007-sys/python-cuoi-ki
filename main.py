from fastapi import FastAPI, HTTPException, Query, Request
from pathlib import Path

from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

import services as sv

app = FastAPI(title="Python nang cao - Cuoi ki")
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

CHART_DIR = Path(__file__).parent / "static" / "charts"
CACHE = {"Cache-Control": "public, max-age=86400"}


def pre_or_render(key: str, fn):
    """Uu tien anh ve san trong static/charts (tuc thi); neu chua co thi ve va cache."""
    f = CHART_DIR / f"{key}.png"
    if f.exists():
        return FileResponse(f, media_type="image/png", headers=CACHE)
    return Response(friendly(fn), media_type="image/png", headers=CACHE)


PAGES = [
    ("/bai-1", "Bài 1", "Chuyển động Brown"),
    ("/bai-2", "Bài 2", "Cổ phiếu ABC-12"),
    ("/bai-3", "Bài 3", "Hồi quy Cholesterol"),
    ("/bai-4", "Bài 4", "GDP & Lạm phát"),
]


def render(request: Request, name: str, active: str, **ctx):
    return templates.TemplateResponse(
        request=request, name=name,
        context={"pages": PAGES, "active": active, **ctx})


def friendly(fn):
    """Doi loi thieu file/du lieu thanh HTTP 503/422 de giao dien bao ro rang."""
    try:
        return fn()
    except FileNotFoundError as e:
        raise HTTPException(503, str(e))
    except (ValueError, KeyError) as e:
        raise HTTPException(422, str(e))


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return render(request, "home.html", "/")


@app.get("/bai-1", response_class=HTMLResponse)
async def bai1(request: Request):
    return render(request, "bai1.html", "/bai-1")


# ---------------- Bai 2 ----------------
@app.get("/bai-2", response_class=HTMLResponse)
def bai2(request: Request):
    try:
        df = sv.load_abc()
        info = {"first": df.index[0].strftime("%Y-%m-%d"), "last": df.index[-1].strftime("%Y-%m-%d"), "n": len(df)}
        err = None
    except FileNotFoundError as e:
        info, err = None, str(e)
    return render(request, "bai2.html", "/bai-2", info=info, error=err,
                  cols=sv.COLS, kinds=sv.KINDS)


@app.get("/api/abc/data")
def abc_data(start: str | None = None, end: str | None = None, month: int = Query(0, ge=0, le=12)):
    def run():
        d = sv.abc_filter(start, end, month)
        if d.empty:
            raise ValueError("Khong co du lieu trong khoang da chon.")
        return {"stats": sv.make_stats(d), "table": sv.table_rows(d),
                "range": [d.index[0].strftime("%Y-%m-%d"), d.index[-1].strftime("%Y-%m-%d")]}
    return friendly(run)


@app.get("/charts/abc.png")
def abc_chart(start: str | None = None, end: str | None = None, month: int = Query(0, ge=0, le=12),
              kind: str = "Duong gia", cols: str = "Mo cua,Dong cua", ma: int = Query(0, ge=0, le=60)):
    def run():
        if kind not in sv.KINDS:
            raise ValueError("Loai bieu do khong hop le.")
        chosen = [c for c in cols.split(",") if c in sv.COLS]
        if kind == "Duong gia" and not chosen:
            raise ValueError("Hay chon it nhat mot cot gia.")
        d = sv.abc_filter(start, end, month)
        if d.empty:
            raise ValueError("Khong co du lieu trong khoang da chon.")
        return Response(sv.draw_chart(d, chosen, kind, ma), media_type="image/png",
                        headers={"Cache-Control": "no-store"})
    return friendly(run)


@app.get("/api/abc/export.csv")
def abc_export(start: str | None = None, end: str | None = None, month: int = Query(0, ge=0, le=12)):
    def run():
        d = sv.abc_filter(start, end, month)
        return Response(d.to_csv(encoding="utf-8-sig"), media_type="text/csv",
                        headers={"Content-Disposition": "attachment; filename=abc-12_da_loc.csv"})
    return friendly(run)


# ---------------- Bai 3 ----------------
@app.get("/bai-3", response_class=HTMLResponse)
def bai3(request: Request):
    try:
        t = sv.train_models()
        ctx = {"results": t["results"], "n": t["n"], "rng": t["train_range"],
               "corr": sv.correlation_info(), "error": None}
    except FileNotFoundError as e:
        ctx = {"error": str(e)}
    return render(request, "bai3.html", "/bai-3", **ctx)


@app.get("/charts/health/{name}.png")
def health_chart(name: str):
    fn = {"tuongquan": sv.fig_correlation, "hoiquy": sv.fig_regression}.get(name)
    if fn is None:
        raise HTTPException(404)
    return pre_or_render(f"health_{name}", fn)


class BmiIn(BaseModel):
    height_cm: float = Field(ge=50, le=250)
    weight_kg: float = Field(ge=10, le=300)


class CholIn(BmiIn):
    age: float = Field(ge=1, le=120)


@app.post("/api/bmi")
def api_bmi(body: BmiIn):
    bmi = sv.calc_bmi(body.height_cm, body.weight_kg)
    cat, risk = sv.bmi_category(bmi)
    return {"bmi": round(bmi, 1), "category": cat, "risk": risk}


@app.post("/api/cholesterol")
def api_chol(body: CholIn):
    def run():
        bmi = sv.calc_bmi(body.height_cm, body.weight_kg)
        chol = sv.predict_cholesterol(body.age, bmi)
        rng = sv.train_models()["train_range"]
        warns = []
        for label, v, key in [("Tuoi", body.age, "age"), ("BMI", bmi, "bmi")]:
            lo, hi = rng[key]
            if not lo <= v <= hi:
                warns.append(f"{label} = {v:.1f} nam ngoai khoang du lieu huan luyen [{lo:.1f}, {hi:.1f}]")
        return {"cholesterol": round(chol, 2), "bmi": round(bmi, 1),
                "category": sv.bmi_category(bmi)[0], "warnings": warns,
                "n_train": sv.train_models()["n"]}
    return friendly(run)


# ---------------- Bai 4 ----------------
@app.get("/bai-4", response_class=HTMLResponse)
def bai4(request: Request):
    try:
        ctx = {"m": sv.macro_info(), "error": None}
    except FileNotFoundError as e:
        ctx = {"m": None, "error": str(e)}
    return render(request, "bai4.html", "/bai-4", **ctx)


@app.get("/charts/macro/{name}.png")
def macro_png(name: str):
    if name not in ("duong", "cot", "phantan", "giaidoan", "tuongquan"):
        raise HTTPException(404)
    return pre_or_render(f"macro_{name}", lambda: sv.macro_chart(name))