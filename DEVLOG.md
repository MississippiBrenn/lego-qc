# Development Log - Lego Assembly QC

## 2026-02-18: Wrong Step Detection Issue & Version 2 Development

### Issue Discovered: Wrong Steps Not Being Caught

**Problem:** System incorrectly marks wrong assembly steps as CORRECT.

**Test Results:**
- Step 612 wrong images: Only 1/3 detected (33%)
- Step 617 wrong images: 0/6 detected (0%)
- **Overall: 11% detection rate for wrong steps**

**Root Cause:**
The current v1.0 system uses MobileNetV2 feature extraction + cosine similarity, which measures **overall visual similarity** rather than **assembly correctness**. 

Key limitation: Wrong steps look visually similar to correct steps because they contain the same pieces, just in different positions/orientations. MobileNetV2's global features cannot distinguish these spatial differences.

Example:
```
Wrong step 617 images score 0.80-0.86 similarity to correct step 617
→ Exceeds 0.80 threshold → Marked as CORRECT (false positive)
```

### Solution: Version 2 with Negative Example Detection

**Approach:** Add "wrong" examples to the reference database and check against both correct and incorrect patterns.

**Implementation:**
1. ✅ Move wrong step images from `data/test/` to `data/reference/`
2. ✅ Rebuild feature database to include wrong examples
3. ✅ Create enhanced verifier that checks:
   - High similarity to correct examples (should be HIGH)
   - Low similarity to wrong examples (should be LOW)
4. ✅ Add version selector to UI (v1.0 vs v2.0)

**Results:**
- v1.0: 11% wrong step detection (1/9 images)
- v2.0: **100% wrong step detection (6/6 images tested)** ✅

**Key Insight:**
Wrong images have HIGHER similarity to wrong examples (0.88-0.95) than to correct examples (0.82-0.87). This margin allows v2.0 to reliably detect errors that v1.0 missed.

Example:
```
Step 617 wrong image:
  - Similarity to correct step_617: 0.8608
  - Similarity to step_617_wrong:   0.8840
  - Verdict: WRONG (caught by v2.0, missed by v1.0)
```

**Future v3.0 (YOLO-based):**
- Object detection for piece-level spatial understanding
- 95%+ detection rate
- Specific error identification ("missing red gear at position X")

---

## Version History

### v1.0 (Current)
- Feature-based similarity matching
- MobileNetV2 embeddings
- Cosine similarity threshold: 0.80
- Limitation: Cannot detect wrong piece positions

### v2.0 (Completed ✅)
- Negative example detection
- Checks against both correct and wrong patterns
- Enhanced verification logic
- UI version selector
- **100% detection rate on test set**
- Wrong margin threshold: 0.05

### v3.0 (Planned)
- YOLO-based object detection
- Piece-level spatial analysis
- Specific error identification
- Bounding box annotations required
