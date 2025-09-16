from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from routers.meter_router import router as meter_router

app = FastAPI(title="Meter OCR API", version="1.0.0")

# CORS (tighten in production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/")
def root():
    return {"message": "Meter OCR API. Use POST /ocr or /ocr/detect. See /docs for UI."}

# Register routers
app.include_router(meter_router)
