from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.model_loader import DualFaceVerifier

BASE_DIR = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = BASE_DIR / "weights"

verifier: DualFaceVerifier | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global verifier
    verifier = DualFaceVerifier(WEIGHTS_DIR)
    yield
    verifier = None


app = FastAPI(
    title="Verifikasi Wajah Dokumen Identitas vs Selfie (Model 1 & Model 2)",
    version="1.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=BASE_DIR / "app" / "static"), name="static")


@app.get("/")
async def serve_home():
    return FileResponse(BASE_DIR / "app" / "static" / "index.html")


@app.post("/api/verify")
async def verify_faces(
    ktp_file: UploadFile = File(...),
    selfie_file: UploadFile = File(...),
    degradation_mode: str = Form("normal"),
    threshold_m1: float = Form(0.64),
    threshold_m2: float = Form(1.0),
):
    if verifier is None:
        raise HTTPException(status_code=503, detail="Model belum siap.")

    try:
        ktp_bytes = await ktp_file.read()
        selfie_bytes = await selfie_file.read()
        return verifier.verify(
            ktp_bytes=ktp_bytes,
            selfie_bytes=selfie_bytes,
            degradation_mode=degradation_mode,
            threshold_m1=threshold_m1,
            threshold_m2=threshold_m2,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Kesalahan internal server: {str(e)}")