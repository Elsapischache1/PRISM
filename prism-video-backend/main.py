from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import tempfile
import os
import shutil
from detector import analyze_video

app = FastAPI(title="PRISM Video Detection API")

# IMPORTANT: Allow your HTML frontend to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # In production, replace with your frontend's URL
    allow_methods=["POST"],
    allow_headers=["*"],
)

@app.get("/")
def root():
    return {"status": "PRISM Video Backend is running"}

@app.post("/detect/video")
async def detect_video(file: UploadFile = File(...)):
    # Validate file type
    allowed_types = ["video/mp4", "video/quicktime", "video/x-msvideo", "video/webm"]
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {file.content_type}. Upload MP4, MOV, or AVI."
        )

    # Save uploaded file to a temp location
    suffix = os.path.splitext(file.filename)[-1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        result = analyze_video(tmp_path)
    finally:
        os.unlink(tmp_path)  # Always clean up temp file

    if "error" in result:
        raise HTTPException(status_code=422, detail=result["error"])

    return result