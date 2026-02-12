"""
FastAPI backend for Lego Assembly QC frontend.

Serves the UI and handles image upload + verification.
"""

import shutil
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import HTMLResponse

from verifier import AssemblyVerifier

app = FastAPI(title="Lego Assembly QC")

# Lazy-loaded singleton
_verifier = None


def get_verifier():
    global _verifier
    if _verifier is None:
        _verifier = AssemblyVerifier()
    return _verifier


def get_steps_ordered():
    v = get_verifier()
    return sorted(v.steps, key=lambda s: int(s.split("_")[1]))


@app.get("/", response_class=HTMLResponse)
def index():
    return Path("static/index.html").read_text()


@app.get("/api/steps")
def get_steps():
    """Return ordered list of steps for the frontend."""
    return {"steps": get_steps_ordered()}


@app.post("/api/verify")
async def verify_image(
    image: UploadFile = File(...),
    expected_step: str = Form(default=""),
):
    """
    Accept an uploaded image, run verification, return structured result.
    """
    # Save upload to temp file
    suffix = Path(image.filename).suffix or ".jpg"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(image.file, tmp)
        tmp_path = tmp.name

    try:
        if expected_step:
            raw = get_verifier().verify_expected_step(tmp_path, expected_step)
        else:
            raw = get_verifier().verify(tmp_path)

        best = raw["best_match"]
        confidence = raw["confidence"]
        scores = raw["all_scores"]

        # Three-state verdict
        if not raw["passed"]:
            verdict = "uncertain"
        elif expected_step and not raw.get("correct", True):
            verdict = "fail"
        else:
            verdict = "pass"

        # Confusion risk: find second-best score
        sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        runner_up_step, runner_up_score = sorted_scores[1]
        margin = confidence - runner_up_score
        confusion_warning = None
        if margin < 0.05 and raw["passed"]:
            confusion_warning = (
                f"Close call — {runner_up_step} scored {runner_up_score:.4f}, "
                f"only {margin:.4f} behind. Double-check this step."
            )

        # Progress info
        step_index = (
            get_steps_ordered().index(best) + 1 if best in get_steps_ordered() else None
        )
        total_steps = len(get_steps_ordered())
        next_step = None
        if best and step_index and step_index < total_steps:
            next_step = get_steps_ordered()[step_index]

        return {
            "verdict": verdict,
            "matched_step": best,
            "confidence": round(confidence, 4),
            "all_scores": {k: round(v, 4) for k, v in scores.items()},
            "expected_step": expected_step or None,
            "confusion_warning": confusion_warning,
            "progress": {
                "current": step_index,
                "total": total_steps,
                "next_step": next_step,
            },
            "threshold": get_verifier().threshold,
        }
    finally:
        Path(tmp_path).unlink(missing_ok=True)
