"""
Verification logic for Lego assembly quality control.

Compares a query image against the reference database using cosine
similarity to determine which assembly step it matches (if any).
"""

import pickle
from pathlib import Path

import numpy as np

from feature_extractor import extract_features, load_model


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two vectors."""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


class AssemblyVerifier:
    """Verifies assembly step by comparing query image to reference database."""

    def __init__(
        self,
        database_path: str = "models/reference_features.pkl",
        threshold: float = 0.80,
    ):
        self.model = load_model()
        self.threshold = threshold

        db_path = Path(database_path)
        if not db_path.exists():
            raise FileNotFoundError(
                f"Reference database not found at {db_path}. "
                "Run feature_extractor.py first."
            )

        with open(db_path, "rb") as f:
            self.database = pickle.load(f)

        self.steps = sorted(self.database.keys())
        print(f"Loaded reference database: {len(self.steps)} steps")

    def verify(self, image_path: str) -> dict:
        """
        Compare a query image against all reference steps.

        Returns:
            dict with keys:
                - best_match: str (e.g. "step_1") or None if below threshold
                - confidence: float (cosine similarity of best match)
                - all_scores: dict mapping step name -> similarity score
                - passed: bool (True if confidence >= threshold)
        """
        query_features = extract_features(self.model, image_path)
        query_norm = query_features / np.linalg.norm(query_features)

        scores = {}
        for step_name, step_data in self.database.items():
            sim = cosine_similarity(query_norm, step_data["centroid"])
            scores[step_name] = round(sim, 4)

        best_step = max(scores, key=scores.get)
        best_score = scores[best_step]
        passed = best_score >= self.threshold

        return {
            "best_match": best_step if passed else None,
            "confidence": best_score,
            "all_scores": scores,
            "passed": passed,
        }

    def verify_expected_step(self, image_path: str, expected_step: str) -> dict:
        """
        Verify that an image matches a specific expected step.

        Returns the standard verify() result plus:
            - expected_step: str
            - correct: bool (True if best_match == expected_step and passed)
        """
        result = self.verify(image_path)
        result["expected_step"] = expected_step
        result["correct"] = result["passed"] and result["best_match"] == expected_step
        return result
