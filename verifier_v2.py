"""
Version 2 Verification logic with negative example detection.

Enhances v1.0 by checking against both correct and wrong examples
to better detect assembly errors.
"""

import pickle
from pathlib import Path

import numpy as np

from feature_extractor import extract_features, load_model


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two vectors."""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


class AssemblyVerifierV2:
    """
    Version 2: Enhanced verifier with negative example detection.
    
    Checks against both correct and wrong examples to improve
    detection of assembly errors.
    """

    def __init__(
        self,
        database_path: str = "models/reference_features.pkl",
        threshold: float = 0.80,
        wrong_margin: float = 0.05,
    ):
        self.model = load_model()
        self.threshold = threshold
        self.wrong_margin = wrong_margin  # How much better correct must be than wrong

        db_path = Path(database_path)
        if not db_path.exists():
            raise FileNotFoundError(
                f"Reference database not found at {db_path}. "
                "Run feature_extractor.py first."
            )

        with open(db_path, "rb") as f:
            self.database = pickle.load(f)

        # Separate correct and wrong steps
        self.correct_steps = sorted([s for s in self.database.keys() if "_wrong" not in s])
        self.wrong_steps = sorted([s for s in self.database.keys() if "_wrong" in s])
        
        print(f"Loaded reference database (v2.0):")
        print(f"  - {len(self.correct_steps)} correct steps")
        print(f"  - {len(self.wrong_steps)} wrong example sets")

    def verify(self, image_path: str) -> dict:
        """
        Compare a query image against all reference steps (v2.0 logic).

        Returns:
            dict with keys:
                - best_match: str (e.g. "step_1") or None if below threshold
                - confidence: float (cosine similarity of best match)
                - all_scores: dict mapping step name -> similarity score
                - passed: bool (True if confidence >= threshold)
                - version: str ("v2.0")
                - wrong_similarity: float (highest similarity to wrong examples)
                - wrong_warning: str or None (if too similar to wrong examples)
        """
        query_features = extract_features(self.model, image_path)
        query_norm = query_features / np.linalg.norm(query_features)

        # Score against all correct steps
        scores = {}
        for step_name in self.correct_steps:
            sim = cosine_similarity(query_norm, self.database[step_name]["centroid"])
            scores[step_name] = round(sim, 4)

        best_step = max(scores, key=scores.get)
        best_score = scores[best_step]

        # Check against wrong examples
        wrong_scores = {}
        max_wrong_score = 0.0
        wrong_warning = None
        
        for wrong_step in self.wrong_steps:
            sim = cosine_similarity(query_norm, self.database[wrong_step]["centroid"])
            wrong_scores[wrong_step] = round(sim, 4)
            max_wrong_score = max(max_wrong_score, sim)

        # V2 logic: Check if too similar to wrong examples
        if max_wrong_score > best_score - self.wrong_margin:
            wrong_warning = (
                f"Warning: Image is similar to known wrong examples "
                f"(wrong: {max_wrong_score:.4f}, correct: {best_score:.4f})"
            )

        passed = best_score >= self.threshold and (
            max_wrong_score < best_score - self.wrong_margin
        )

        return {
            "best_match": best_step if passed else None,
            "confidence": best_score,
            "all_scores": scores,
            "passed": passed,
            "version": "v2.0",
            "wrong_similarity": round(max_wrong_score, 4),
            "wrong_scores": wrong_scores,
            "wrong_warning": wrong_warning,
        }

    def verify_expected_step(self, image_path: str, expected_step: str) -> dict:
        """
        Verify that an image matches a specific expected step (v2.0).

        Returns the standard verify() result plus:
            - expected_step: str
            - correct: bool (True if best_match == expected_step and passed)
            - wrong_check: dict (similarity to wrong examples for this step)
        """
        result = self.verify(image_path)
        result["expected_step"] = expected_step
        
        # Check specifically against wrong examples for this step
        wrong_step_key = f"{expected_step}_wrong"
        if wrong_step_key in self.database:
            wrong_sim = cosine_similarity(
                extract_features(self.model, image_path) / np.linalg.norm(
                    extract_features(self.model, image_path)
                ),
                self.database[wrong_step_key]["centroid"]
            )
            result["wrong_check"] = {
                "has_wrong_examples": True,
                "similarity_to_wrong": round(wrong_sim, 4),
                "similarity_to_correct": result["confidence"],
                "margin": round(result["confidence"] - wrong_sim, 4),
            }
        else:
            result["wrong_check"] = {"has_wrong_examples": False}

        result["correct"] = result["passed"] and result["best_match"] == expected_step
        return result
