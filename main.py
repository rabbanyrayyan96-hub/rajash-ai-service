"""REST API AI Service - Depot Air Minum Isi Ulang RAJASH (Capstone Asah 2026, Tim A26-CS148)."""
import logging
import os
from contextlib import asynccontextmanager
from datetime import date, timedelta
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from genai_service import GenAIConfigError, GenAIError, generate_insight

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("rajash_ai")

ARTIFACT_PATH = os.environ.get("MODEL_ARTIFACTS_PATH", "model_artifacts.joblib")
HARI = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]
STATE: Dict[str, Any] = {"artifacts": None}


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        STATE["artifacts"] = joblib.load(ARTIFACT_PATH)
        logger.info("Model artifacts dimuat dari %s", ARTIFACT_PATH)
    except Exception as exc:  # noqa: BLE001
        STATE["artifacts"] = None
        logger.error("Gagal memuat %s: %s", ARTIFACT_PATH, exc)
    yield
    STATE["artifacts"] = None


app = FastAPI(
    title="RAJASH AI Service",
    description="Prediksi volume penjualan harian & insight keuangan (Gemini) untuk Depot RAJASH.",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # produksi: ganti dengan domain frontend/Laravel
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ----------------------------- Schemas -----------------------------
class RiwayatHarian(BaseModel):
    tanggal: date
    jumlah_transaksi: float = Field(ge=0, description="Jumlah order pada hari tsb")
    total_galon: float = Field(ge=0, description="Total galon (RO + BS) pada hari tsb")


class PredictRequest(BaseModel):
    riwayat: List[RiwayatHarian] = Field(min_length=7, description="Minimal 7 hari terakhir")
    horizon: int = Field(default=1, ge=1, le=7, description="Jumlah hari ke depan (1-7)")


class PrediksiHarian(BaseModel):
    tanggal: date
    hari: Optional[str] = None
    total_galon: float = Field(ge=0)
    jumlah_transaksi: float = Field(ge=0)


class PredictResponse(BaseModel):
    status: str = "success"
    nama_model: Dict[str, str]
    tanggal_terakhir_riwayat: date
    horizon: int
    prediksi: List[PrediksiHarian]


class RekapPemasukan(BaseModel):
    periode: str = Field(description="Contoh: '2026-10-17 s/d 2026-10-23'")
    total_pemasukan: float = Field(ge=0, description="Omzet periode (termasuk yang belum dibayar)")
    total_belum_dibayar_periode: float = Field(default=0, ge=0)
    total_galon: float = Field(default=0, ge=0)
    jumlah_transaksi: int = Field(default=0, ge=0)


class PengeluaranItem(BaseModel):
    jenis: str
    jumlah: float = Field(ge=0)


class PiutangItem(BaseModel):
    nama_pelanggan: str
    jumlah: float = Field(ge=0)
    tanggal: Optional[date] = None


class InsightRequest(BaseModel):
    nama_depot: str = "Depot Air Minum Isi Ulang RAJASH"
    rekap_pemasukan: RekapPemasukan
    pengeluaran: List[PengeluaranItem] = Field(default_factory=list)
    piutang: List[PiutangItem] = Field(default_factory=list)
    prediksi: List[PrediksiHarian] = Field(default_factory=list)


class InsightContent(BaseModel):
    ringkasan_kondisi: str
    analisis_arus_kas: str
    peringatan_piutang: str
    rekomendasi_aksi: List[str]


class InsightResponse(BaseModel):
    status: str = "success"
    insight: InsightContent


# ----------------------------- Forecast logic -----------------------------
def forecast_recursive(values: List[float], start_date: date, horizon: int, model, features: List[str]) -> List[float]:
    """Prediksi multi-hari rekursif. Fitur identik dengan saat training (rolling memakai data s/d H-1)."""
    hist = [float(v) for v in values]
    out: List[float] = []
    for i in range(horizon):
        d = start_date + timedelta(days=i)
        row = {
            "lag_1": hist[-1], "lag_2": hist[-2], "lag_3": hist[-3], "lag_7": hist[-7],
            "rolling_mean_3": float(np.mean(hist[-3:])),
            "rolling_mean_7": float(np.mean(hist[-7:])),
            "day_of_week": d.weekday(),
            "is_weekend": int(d.weekday() >= 5),
        }
        pred = float(max(0.0, model.predict(pd.DataFrame([row])[features])[0]))
        out.append(pred)
        hist.append(pred)
    return out


def get_artifacts() -> Dict[str, Any]:
    art = STATE.get("artifacts")
    if art is None:
        raise HTTPException(status_code=503, detail="Model belum dimuat. Pastikan model_artifacts.joblib ada.")
    return art


# ----------------------------- Endpoints -----------------------------
@app.get("/health", tags=["System"])
def health():
    art = STATE.get("artifacts")
    return {
        "status": "ok",
        "model_loaded": art is not None,
        "nama_model": {t: v["nama_model"] for t, v in art["targets"].items()} if art else None,
        "genai_configured": bool(os.environ.get("GEMINI_API_KEY")),
        "version": app.version,
    }


@app.post("/predict", response_model=PredictResponse, tags=["Forecast"])
def predict(req: PredictRequest):
    art = get_artifacts()
    features = art["features"]

    df = pd.DataFrame([r.model_dump() for r in req.riwayat])
    df["tanggal"] = pd.to_datetime(df["tanggal"])
    df = df.groupby("tanggal")[["jumlah_transaksi", "total_galon"]].sum().sort_index()
    df = df.reindex(pd.date_range(df.index.min(), df.index.max(), freq="D"), fill_value=0.0)
    if len(df) < 7:
        raise HTTPException(status_code=422, detail="Riwayat harus mencakup minimal 7 hari kalender berbeda.")

    last_date = df.index.max().date()
    start_date = last_date + timedelta(days=1)

    try:
        per_target = {
            t: forecast_recursive(df[t].tolist(), start_date, req.horizon, art["targets"][t]["model"], features)
            for t in art["targets"]
        }
    except Exception as exc:  # noqa: BLE001
        logger.exception("Prediksi gagal")
        raise HTTPException(status_code=500, detail=f"Prediksi gagal: {exc}") from exc

    hasil = []
    for i in range(req.horizon):
        d = start_date + timedelta(days=i)
        hasil.append(PrediksiHarian(
            tanggal=d, hari=HARI[d.weekday()],
            total_galon=round(per_target["total_galon"][i], 1),
            jumlah_transaksi=round(per_target["jumlah_transaksi"][i], 1),
        ))
    return PredictResponse(
        nama_model={t: v["nama_model"] for t, v in art["targets"].items()},
        tanggal_terakhir_riwayat=last_date, horizon=req.horizon, prediksi=hasil,
    )


@app.post("/generate-insight", response_model=InsightResponse, tags=["Generative AI"])
def generate_insight_endpoint(req: InsightRequest):
    try:
        insight = generate_insight(
            rekap_pemasukan=req.rekap_pemasukan.model_dump(mode="json"),
            pengeluaran=[p.model_dump(mode="json") for p in req.pengeluaran],
            piutang=[p.model_dump(mode="json") for p in req.piutang],
            prediksi=[p.model_dump(mode="json") for p in req.prediksi],
            nama_depot=req.nama_depot,
        )
    except GenAIConfigError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except GenAIError as exc:
        logger.error("GenAI error: %s", exc)
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return InsightResponse(insight=InsightContent(**insight))
