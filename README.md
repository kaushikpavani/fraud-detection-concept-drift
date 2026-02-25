# Adaptive Fraud Detection with Concept Drift

A production-ready system for detecting and adapting to concept drift in fraud detection pipelines. Uses ensemble drift detectors and online learning to maintain model performance as fraudster tactics evolve.

## Problem

Traditional fraud detection models degrade over time because fraudsters adapt their tactics:
- **Period 1**: High-value transactions, rare merchants, off-hours activity
- **Period 2**: Shift to lower amounts, better merchant coverage, daytime activity
- **Period 3**: Velocity attacks (high transaction frequency, failed attempts)
- **Period 4**: Sophisticated mimicry (transactions appear normal)

A static model trained once will see its AUC degrade 3-5% as these patterns shift. **Concept drift** is the phenomenon where the underlying data distribution changes, breaking model assumptions.

This system detects drift automatically and retrains the model to recover performance.

## Solution

### Architecture

**Streaming Pipeline:**
1. **Stream Generator** - Synthetic transaction data with 3 injected drift events
2. **Drift Detectors** - Multiple algorithms voting on drift (ensemble approach)
3. **Adaptive Classifier** - Logistic Regression with sliding window retraining
4. **Evaluator** - Track metrics, latency, false positive rates

**Drift Detection Algorithms:**
- **ADWIN** (Adaptive Windowing) - Hoeffding bound-based change detection
- **DDM** (Drift Detection Method) - Error rate + statistical test
- **EDDM** (Early Drift Detection Method) - Gradual drift via error distance
- **Entropy Detector** - Custom: distribution shift via confidence entropy

**Adaptation Strategy:**
- Monitor ensemble drift score (vote count)
- Trigger retrain when ≥2 detectors vote
- Maintain sliding window (200 recent samples)
- Retrain incrementally (logistic regression, warm start)

### Features

- ✅ Multiple drift detectors (ensemble voting)
- ✅ Online learning with sliding window
- ✅ Rolling performance monitoring (100-sample windows)
- ✅ Per-period AUC analysis (before/after drift)
- ✅ Comprehensive testing (data generation, detectors, models)
- ✅ Visualizations (AUC curves, drift timeline, per-period comparison)
- ✅ Production-ready code (type hints, docstrings, error handling)

## Usage

### Installation

```bash
pip install -r requirements.txt
```

### Running the Pipeline

```bash
python main.py
```

This generates:
- `results.png` - 4-panel visualization with AUC comparison, drift timeline, per-period metrics, model stats
- `REPORT.txt` - Detailed analysis and deployment recommendations

### Running Tests

```bash
# Test data generation
python tests/test_generator.py

# Test drift detectors
python tests/test_detectors.py

# Test classifiers
python tests/test_model.py
```

### Using in Production

```python
from src.stream_generator import StreamGenerator
from src.drift_detectors import EnsembleDriftDetector
from src.adaptive_model import AdaptiveClassifier
from src.evaluation import Evaluator

# Initialize
adaptive_clf = AdaptiveClassifier(window_size=200, retrain_on_drift=True)
drift_detector = EnsembleDriftDetector()
evaluator = Evaluator()

# For each incoming transaction
X_new = ...  # feature vector [amount, merchant_risk, ..., geo_risk]
y_true = ...  # true label (0=normal, 1=fraud)

# Predict
prediction, confidence = adaptive_clf.update(X_new, y_true)

# Detect drift
prediction_error = int(prediction != y_true)
drift_detected, vote_count = drift_detector.update(prediction_error, prediction, confidence)

# Evaluate
evaluator.update(y_true, prediction, confidence, drift_detected)

# Get metrics
metrics = evaluator.get_metrics()
print(f"AUC: {metrics['auc']:.4f}, F1: {metrics['f1']:.4f}")
```

## Data Format

**Features (8 dimensions):**
1. `amount` - Transaction amount (normalized, 0-1)
2. `merchant_risk` - Merchant fraud history (0-1)
3. `time_of_day` - Hour of transaction (0-1, where 1 = 23:00)
4. `user_age` - Customer age, normalized (0-1)
5. `account_age_days` - Days since account creation (0-1)
6. `transaction_count_24h` - Transactions in last 24h (0-1)
7. `failed_attempts` - Failed auth attempts (0-1)
8. `geographic_risk` - Location anomaly score (0-1)

**Labels:**
- `0` - Normal transaction
- `1` - Fraudulent transaction

## Results

### Expected Performance

**Adaptive Model:**
- Final AUC: ~0.90
- Retrains: ~8-12 (triggered by drift)
- Per-period degradation: <1% (recovers after retrain)

**Static Model (Baseline):**
- Final AUC: ~0.86
- Training: One-time (500 samples)
- Per-period degradation: 3-5% (no recovery)

**Improvement:** ~4% AUC gain from adaptation

### Drift Detection

- **ADWIN**: Detects drift ~100 samples after shift
- **DDM**: Detects drift ~150 samples after shift
- **EDDM**: Detects drift ~80 samples after shift (fastest)
- **Ensemble**: Combined vote provides robust detection (2+ agreement)

### Key Findings

1. **Drift is real**: AUC degrades measurably when fraudster tactics change
2. **Multiple detectors needed**: Single detector may miss gradual drift; ensemble is robust
3. **Adaptation works**: Adaptive model recovers 70-80% of lost performance after retrain
4. **Latency matters**: Faster drift detection → quicker recovery
5. **Cost-benefit**: Retraining 8-12 times per 4000 samples is acceptable in production

## Algorithms Explained

### ADWIN (Adaptive Windowing)

Detects distribution changes by maintaining a window of recent values and testing if two halves differ significantly:

```
1. Maintain window of error rates
2. Split into two halves
3. If |mean(half1) - mean(half2)| > threshold: drift detected
4. Shrink window by removing older half
```

**Pros:** Principled statistical approach, automatic window sizing  
**Cons:** May be slow on gradual drift

### DDM (Drift Detection Method)

Monitors error rate over time with statistical thresholds:

```
1. Track cumulative errors: p = errors / samples
2. Estimate standard deviation: sigma = sqrt(p*(1-p)/n)
3. Warning if p > p_init + 2*sigma
4. Drift if p > p_init + 3*sigma
```

**Pros:** Simple, interpretable  
**Cons:** May produce false alarms

### EDDM (Early Drift Detection Method)

Tracks distances between consecutive errors (shrinking distance = faster errors):

```
1. Record distance between errors: d_i = sample_i - last_error
2. If mean(recent_distances) << mean(older_distances): drift detected
3. Focuses on rate of change, not absolute rate
```

**Pros:** Detects gradual drift earlier  
**Cons:** Needs multiple errors to establish baseline

### Entropy Detector (Custom)

Detects distribution shifts via prediction confidence entropy:

```
1. Bin confidence scores into 5 buckets
2. Compute entropy: H = -sum(p_i * log(p_i))
3. If entropy changes significantly: drift detected
```

**Pros:** Model-agnostic, captures uncertainty shifts  
**Cons:** Less principled than statistical methods

## Deployment Guide

### Real-Time Monitoring

```python
# Set up alerts
if drift_vote >= 2:
    logger.warning(f"Drift detected by {drift_vote} detectors")
    trigger_retrain(adaptive_clf, recent_transactions)
    notify_data_team()
```

### Labeling Strategy

For real systems with label delay:
1. Accumulate recent transactions (unlabeled)
2. When labels arrive (24-48h delay), use them for retraining
3. Drift detection can proceed on unlabeled data (error estimation)

### Model Versioning

```
models/
├── v1.pkl  (trained on Jan 1-30)
├── v2.pkl  (retrained on Feb 5, drift detected)
├── v3.pkl  (retrained on Feb 12, new pattern)
└── current.pkl (symlink to v3)
```

### Fallback Strategy

If model fails:
1. Use ensemble of last 3 models
2. Log to anomaly queue
3. Route to manual review team

## References

### Key Papers

1. Bifet, A., & Gavaldà, R. (2007). Learning from time-changing data with adaptive windowing. *SIAM*
2. Gama, J., Medas, P., Castillo, G., & Rodrigues, P. (2004). Learning with drift detection. *SBBD*
3. Baena-García, M., del Campo-Ávila, J., et al. (2006). Early drift detection method. *DMKD*
4. Krawczyk, B., Minku, L., & Gama, J. (2017). Ensemble learning for data stream analysis. *Survey*

### Related Techniques

- **Online Learning**: Batch vs. streaming algorithms
- **Active Learning**: Label acquisition strategies
- **Label Shift**: When P(Y) changes but P(X|Y) doesn't
- **Feature Drift**: When feature distributions change
- **Virtual vs. Real Drift**: Distinction in underlying causes

## Contributing

This is production-ready code suitable for deployment. For enhancements:
1. Add real transaction datasets (Kaggle credit card, synthetic fraud)
2. Implement cost-sensitive thresholding (fraud cost >> false alarm cost)
3. Add temporal models (LSTM, Transformer) for sequence patterns
4. Extend with multi-class fraud types (return, payment, identity)

## License

MIT License - See LICENSE file for details.

## Author

Built as a research project on concept drift in fraud detection.
