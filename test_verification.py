"""
Test script for the Lego assembly verification system.

Usage:
    # Test a single image against the database
    python test_verification.py data/test/step_1_test.jpg

    # Test a single image with an expected step
    python test_verification.py data/test/step_1_test.jpg --expected step_1

    # Test all images in data/test/
    python test_verification.py --test-all
"""

import argparse
import sys
from pathlib import Path

from verifier import AssemblyVerifier


def test_single(verifier: AssemblyVerifier, image_path: str, expected: str = None):
    """Test a single image."""
    print(f"\nImage: {image_path}")
    if expected:
        result = verifier.verify_expected_step(image_path, expected)
        status = "CORRECT" if result["correct"] else "WRONG"
        print(f"  Expected: {expected}")
        print(f"  Result:   {status}")
    else:
        result = verifier.verify(image_path)

    if result["passed"]:
        print(f"  Match:    {result['best_match']} (confidence: {result['confidence']:.4f})")
    else:
        print(f"  No match above threshold (best: {result['confidence']:.4f})")

    print("  All scores:")
    for step, score in sorted(result["all_scores"].items()):
        marker = " <--" if step == result.get("best_match") else ""
        print(f"    {step}: {score:.4f}{marker}")

    return result


def test_all(verifier: AssemblyVerifier, test_dir: str = "data/test"):
    """Test all images in the test directory."""
    test_path = Path(test_dir)
    images = sorted(
        p for p in test_path.iterdir()
        if p.suffix.lower() in (".jpg", ".jpeg", ".png")
    )

    if not images:
        print(f"No test images found in {test_path}")
        return

    print(f"Testing {len(images)} images from {test_path}\n")
    print("-" * 60)

    results = []
    for img_path in images:
        # Try to infer expected step from filename (e.g. step_1_test.jpg)
        name = img_path.stem.lower()
        expected = None
        for i in range(1, 6):
            if f"step_{i}" in name:
                expected = f"step_{i}"
                break

        result = test_single(verifier, str(img_path), expected)
        results.append(result)
        print("-" * 60)

    # Summary
    if any("correct" in r for r in results):
        correct = sum(1 for r in results if r.get("correct", False))
        total = sum(1 for r in results if "correct" in r)
        print(f"\nAccuracy: {correct}/{total} ({100*correct/total:.0f}%)")


def main():
    parser = argparse.ArgumentParser(description="Test Lego assembly verification")
    parser.add_argument("image", nargs="?", help="Path to test image")
    parser.add_argument("--expected", help="Expected step (e.g. step_1)")
    parser.add_argument("--test-all", action="store_true", help="Test all images in data/test/")
    parser.add_argument("--threshold", type=float, default=0.80, help="Similarity threshold (default: 0.80)")
    parser.add_argument("--database", default="models/reference_features.pkl", help="Path to reference database")
    args = parser.parse_args()

    if not args.image and not args.test_all:
        parser.print_help()
        sys.exit(1)

    verifier = AssemblyVerifier(
        database_path=args.database,
        threshold=args.threshold,
    )

    if args.test_all:
        test_all(verifier)
    else:
        test_single(verifier, args.image, args.expected)


if __name__ == "__main__":
    main()
