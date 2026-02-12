# Anki Notecards — ML/AI Concepts from Lego Assembly QC

---

## Card 1: Transfer Learning

**Q:** What is transfer learning, and why did we use it instead of training from scratch?

**A:** Transfer learning reuses a model pre-trained on a large dataset (ImageNet, 1.4M images) and applies its learned features to a new task. We used MobileNetV2's convolutional layers — already trained to detect edges, textures, shapes, and objects — as a feature extractor for Lego assembly images. This eliminates the need for thousands of labeled training images and days of GPU training. The key insight: early CNN layers learn universal visual features (edges, gradients) that transfer across domains.

---

## Card 2: Feature Extraction vs Fine-Tuning

**Q:** What is the difference between feature extraction and fine-tuning in transfer learning?

**A:** **Feature extraction**: Freeze all pre-trained weights, remove the classification head, and use the network as a fixed feature generator. The output embedding is fed to a separate classifier or similarity metric. This is what our project does. **Fine-tuning**: Unfreeze some or all layers and continue training with a small learning rate on your new dataset. Fine-tuning adapts the features to your domain but requires more data and risks overfitting. Use feature extraction when data is scarce (<1000 images); fine-tune when you have enough data and the domain differs significantly from ImageNet.

---

## Card 3: Cosine Similarity

**Q:** What is cosine similarity and why is it preferred over Euclidean distance for comparing embeddings?

**A:** Cosine similarity measures the angle between two vectors: cos(theta) = (A . B) / (||A|| * ||B||). Range: -1 to 1 (1 = identical direction). It's preferred for high-dimensional embeddings because it measures *orientation* (semantic meaning) rather than *magnitude* (scale). Two images of the same Lego step taken in different lighting may have different vector magnitudes but similar directions. Euclidean distance is sensitive to magnitude, making it less robust for comparing neural network embeddings where scale can vary.

---

## Card 4: Embedding Space

**Q:** What is an embedding space, and what does it mean for two images to be "close" in embedding space?

**A:** An embedding space is a continuous vector space where each input (image, word, etc.) is mapped to a fixed-dimensional vector. Neural networks learn to place semantically similar inputs close together and dissimilar inputs far apart. In our project, MobileNetV2 maps each 224x224 image to a 1280-dimensional vector. Two images of the same Lego assembly step will cluster together because they share visual features (same pieces, similar spatial arrangement). This is the same concept behind word2vec (words), CLIP (images+text), and RAG retrieval (documents).

---

## Card 5: Centroid-Based Classification

**Q:** What is a centroid in the context of our reference database, and why do we L2-normalize it?

**A:** A centroid is the mean (average) of all feature vectors for a given class. For each assembly step, we average the embeddings of all reference images to get one representative vector. We L2-normalize it (divide by its magnitude to make ||v|| = 1) so that cosine similarity reduces to a simple dot product, which is faster to compute. Centroid-based classification is a form of nearest-centroid or prototype-based learning — it works well with few examples per class (few-shot learning) because averaging smooths out noise from individual images.

---

## Card 6: MobileNetV2 Architecture

**Q:** Why MobileNetV2 specifically? What makes it different from ResNet or VGG?

**A:** MobileNetV2 uses **depthwise separable convolutions** — splitting a standard convolution into a depthwise step (spatial filtering per channel) and a pointwise step (1x1 cross-channel mixing). This reduces parameters from ~138M (VGG-16) to ~3.4M while maintaining comparable accuracy. It also introduces **inverted residual blocks** with linear bottlenecks: expand channels -> depthwise conv -> compress channels, with a skip connection. The result is fast inference (<100ms on CPU), small model size (13.6MB), and 1280-dim output — ideal for edge deployment like a factory floor MacBook, not a cloud GPU.

---

## Card 7: ImageNet Normalization

**Q:** Why do we normalize input images with mean=[0.485, 0.456, 0.406] and std=[0.229, 0.224, 0.225]?

**A:** These are the per-channel mean and standard deviation of the ImageNet training dataset. Pre-trained models expect inputs normalized to the same distribution they were trained on. If you skip normalization, the pixel values fall outside the learned activation ranges, producing garbage features — like speaking French to a model that only understands English. The formula is: normalized = (pixel - mean) / std, applied per RGB channel. This is a common gotcha in production ML: forgetting to apply the same preprocessing at inference time that was used during training (called **train-serve skew**).

---

## Card 8: Three-State Verdict (Confidence Thresholding)

**Q:** Why use three states (pass/fail/uncertain) instead of binary pass/fail? How does this relate to precision vs recall?

**A:** Binary classification forces a decision even when the model isn't confident, increasing false positives or false negatives. Adding an "uncertain" band (e.g., confidence 0.70-0.80) creates a **reject option** — the system says "I'm not sure, get a human." This directly maps to the precision-recall tradeoff: a high threshold (e.g., 0.90) gives high precision (few false positives) but low recall (rejects many valid images). The uncertain zone lets you maintain high precision on the "pass" side AND avoid dangerous false passes, at the cost of some human review. In manufacturing QC, a false pass (approving a defective assembly) is far costlier than a false reject — so asymmetric error costs justify the three-state approach.

---

## Card 9: Confusion Risk Detection

**Q:** What does it mean when two steps score within 0.05 of each other, and how should a production system handle this?

**A:** When the top two similarity scores are close (margin < 0.05), the model is nearly "confused" between two classes. This means the visual difference between those assembly steps is small in embedding space — perhaps only one or two pieces differ. A production system should: (1) flag this to the operator as a warning, (2) log it for analytics to identify which steps are most confusable, (3) potentially request additional reference images for those steps to improve centroid quality, and (4) consider step-specific thresholds instead of a global one. This concept generalizes to any ML system — margin-based confidence is more informative than raw probability scores.

---

## Card 10: Vector Database Concept

**Q:** How does our reference_features.pkl relate to production vector databases like Pinecone, ChromaDB, or FAISS?

**A:** Our pickle file is a minimal vector database: it stores embeddings indexed by class label, and we query it with cosine similarity. Production vector DBs like FAISS, Pinecone, and ChromaDB solve the same core problem at scale — given a query vector, find the nearest neighbors among millions/billions of stored vectors. They use approximate nearest neighbor (ANN) algorithms like HNSW or IVF to achieve sub-millisecond lookups. Our system works with ~33 vectors (no index needed). At 10K+ vectors, you'd swap the pickle file for FAISS; at 1M+, you'd use a managed service like Pinecone. The concept is identical — same math, different infrastructure. This is also exactly how RAG (Retrieval-Augmented Generation) works: embed documents, store in vector DB, query with embedded user question.
