"""
Test script for Version 2 verifier with negative examples.
"""

from verifier_v2 import AssemblyVerifierV2

def test_wrong_images():
    """Test v2 with wrong step images."""
    print("=" * 70)
    print("Testing Version 2.0 with Wrong Step Images")
    print("=" * 70)
    
    verifier = AssemblyVerifierV2()
    
    # Test step 617 wrong images
    wrong_617_images = [
        "data/reference/step_617_wrong/IMG_20260212_103621.jpg",
        "data/reference/step_617_wrong/IMG_20260212_103624.jpg",
        "data/reference/step_617_wrong/IMG_20260212_103627.jpg",
    ]
    
    print("\n### Testing Step 617 Wrong Images ###\n")
    correct_count = 0
    total_count = 0
    
    for img_path in wrong_617_images:
        result = verifier.verify_expected_step(img_path, "step_617")
        total_count += 1
        
        status = "✓ CAUGHT" if not result["correct"] else "✗ MISSED"
        if not result["correct"]:
            correct_count += 1
        
        print(f"{status}: {img_path.split('/')[-1]}")
        print(f"  Verdict: {'WRONG' if not result['correct'] else 'CORRECT'}")
        print(f"  Best match: {result['best_match']} (confidence: {result['confidence']:.4f})")
        
        if "wrong_check" in result and result["wrong_check"]["has_wrong_examples"]:
            wc = result["wrong_check"]
            print(f"  Similarity to correct: {wc['similarity_to_correct']:.4f}")
            print(f"  Similarity to wrong:   {wc['similarity_to_wrong']:.4f}")
            print(f"  Margin: {wc['margin']:.4f}")
        
        if result.get("wrong_warning"):
            print(f"  Warning: {result['wrong_warning']}")
        print()
    
    # Test step 612 wrong images
    wrong_612_images = [
        "data/reference/step_612_wrong/IMG_20260212_104152.jpg",
        "data/reference/step_612_wrong/IMG_20260212_104159.jpg",
        "data/reference/step_612_wrong/IMG_20260212_104209.jpg",
    ]
    
    print("\n### Testing Step 612 Wrong Images ###\n")
    
    for img_path in wrong_612_images:
        result = verifier.verify_expected_step(img_path, "step_612")
        total_count += 1
        
        status = "✓ CAUGHT" if not result["correct"] else "✗ MISSED"
        if not result["correct"]:
            correct_count += 1
        
        print(f"{status}: {img_path.split('/')[-1]}")
        print(f"  Verdict: {'WRONG' if not result['correct'] else 'CORRECT'}")
        print(f"  Best match: {result['best_match']} (confidence: {result['confidence']:.4f})")
        
        if "wrong_check" in result and result["wrong_check"]["has_wrong_examples"]:
            wc = result["wrong_check"]
            print(f"  Similarity to correct: {wc['similarity_to_correct']:.4f}")
            print(f"  Similarity to wrong:   {wc['similarity_to_wrong']:.4f}")
            print(f"  Margin: {wc['margin']:.4f}")
        
        if result.get("wrong_warning"):
            print(f"  Warning: {result['wrong_warning']}")
        print()
    
    # Summary
    print("=" * 70)
    print(f"SUMMARY: {correct_count}/{total_count} wrong images detected ({100*correct_count/total_count:.0f}%)")
    print("=" * 70)
    print(f"\nImprovement over v1.0: {correct_count}/{total_count} vs 1/9")
    print(f"Detection rate: v2.0 = {100*correct_count/total_count:.0f}%, v1.0 = 11%")


if __name__ == "__main__":
    test_wrong_images()
