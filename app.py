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
from verifier_v2 import AssemblyVerifierV2

app = FastAPI(title="Lego Assembly QC")

# Lazy-loaded singletons for both versions
_verifier_v1 = None
_verifier_v2 = None


def get_verifier(version: str = "v1"):
    """Get verifier instance for specified version."""
    global _verifier_v1, _verifier_v2
    
    if version == "v2":
        if _verifier_v2 is None:
            _verifier_v2 = AssemblyVerifierV2()
        return _verifier_v2
    else:
        if _verifier_v1 is None:
            _verifier_v1 = AssemblyVerifier()
        return _verifier_v1


def get_steps_ordered(version: str = "v1"):
    v = get_verifier(version)
    if version == "v2":
        steps = v.correct_steps
    else:
        steps = v.steps
    return sorted(steps, key=lambda s: int(s.split("_")[1]))


@app.get("/", response_class=HTMLResponse)
def index():
    return Path("static/index.html").read_text()


@app.get("/api/steps")
def get_steps(version: str = "v2"):
    """Return ordered list of steps for the frontend (only correct steps)."""
    return {"steps": get_steps_ordered(version)}


@app.post("/api/verify")
async def verify_image(
    image: UploadFile = File(...),
    expected_step: str = Form(default=""),
    version: str = Form(default="v1"),
):
    """
    Accept an uploaded image, run verification, return structured result.
    Supports v1 (basic similarity) and v2 (negative example detection).
    """
    # Save upload to temp file
    suffix = Path(image.filename).suffix or ".jpg"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(image.file, tmp)
        tmp_path = tmp.name

    try:
        verifier = get_verifier(version)
        
        if expected_step:
            raw = verifier.verify_expected_step(tmp_path, expected_step)
        else:
            raw = verifier.verify(tmp_path)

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
        steps_list = get_steps_ordered(version)
        step_index = (
            steps_list.index(best) + 1 if best in steps_list else None
        )
        total_steps = len(steps_list)
        next_step = None
        if best and step_index and step_index < total_steps:
            next_step = steps_list[step_index]

        result = {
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
            "threshold": verifier.threshold,
            "version": version,
        }
        
        # Add v2-specific fields
        if version == "v2":
            result["wrong_similarity"] = raw.get("wrong_similarity", 0.0)
            result["wrong_warning"] = raw.get("wrong_warning")
            if "wrong_check" in raw:
                result["wrong_check"] = raw["wrong_check"]
        
        return result
    finally:
        Path(tmp_path).unlink(missing_ok=True)
