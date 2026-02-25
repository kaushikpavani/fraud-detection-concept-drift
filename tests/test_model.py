"""Tests for adaptive classifier and static classifier."""

import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.adaptive_model import AdaptiveClassifier, StaticClassifier


def test_adaptive_classifier_initialization():
    """Test adaptive classifier initialization."""
    clf = AdaptiveClassifier(window_size=100)
    
    assert clf.window_size == 100
    assert clf.is_fitted == False
    assert clf.n_retrains == 0
    
    print("✓ Adaptive classifier initialization test passed")


def test_static_classifier_initialization():
    """Test static classifier initialization."""
    clf = StaticClassifier(initial_samples=100)
    
    assert clf.initial_samples == 100
    assert clf.is_fitted == False
    
    print("✓ Static classifier initialization test passed")


def test_adaptive_classifier_update():
    """Test adaptive classifier update."""
    clf = AdaptiveClassifier(window_size=50)
    
    # Generate random feature vectors
    np.random.seed(42)
    for i in range(100):
        X = np.random.randn(8)
        y = 1 if np.sum(X) > 0 else 0
        
        prediction, confidence = clf.update(X, y)
        assert isinstance(prediction, (int, np.integer))
        assert 0 <= confidence <= 1
    
    # Should have retrained at some point
    assert clf.n_retrains > 0
    
    print(f"✓ Adaptive classifier update test passed (retrains: {clf.n_retrains})")


def test_static_classifier_update():
    """Test static classifier update and training."""
    clf = StaticClassifier(initial_samples=30)
    
    # Generate training data
    np.random.seed(42)
    X_data = np.random.randn(50, 8)
    y_data = (np.sum(X_data, axis=1) > 0).astype(int)
    
    # Update with data
    for i in range(50):
        clf.update(X_data[i], y_data[i])
    
    # Should be fitted after initial_samples
    assert clf.is_fitted == True
    
    print("✓ Static classifier update test passed")


def test_adaptive_classifier_prediction():
    """Test adaptive classifier prediction."""
    clf = AdaptiveClassifier()
    
    np.random.seed(42)
    
    # Train with some samples
    for i in range(100):
        X = np.random.randn(8)
        y = 1 if np.sum(X) > 0 else 0
        clf.update(X, y)
    
    # Make batch predictions
    X_test = np.random.randn(20, 8)
    predictions, confidences = clf.predict_batch(X_test)
    
    assert predictions.shape == (20,)
    assert confidences.shape == (20,)
    assert all(0 <= c <= 1 for c in confidences)
    
    print("✓ Adaptive classifier prediction test passed")


def test_static_classifier_prediction():
    """Test static classifier prediction."""
    clf = StaticClassifier(initial_samples=20)
    
    np.random.seed(42)
    
    # Train with some samples
    X_train = np.random.randn(50, 8)
    y_train = (np.sum(X_train, axis=1) > 0).astype(int)
    
    for X, y in zip(X_train, y_train):
        clf.update(X, y)
    
    # Make predictions
    X_test = np.random.randn(10, 8)
    predictions, confidences = clf.predict_batch(X_test)
    
    assert predictions.shape == (10,)
    assert confidences.shape == (10,)
    
    print("✓ Static classifier prediction test passed")


def test_window_stats():
    """Test window statistics."""
    clf = AdaptiveClassifier(window_size=50)
    
    np.random.seed(42)
    
    # Update with some data
    for i in range(100):
        X = np.random.randn(8)
        y = i % 2
        clf.update(X, y)
    
    stats = clf.get_window_stats()
    
    assert 'window_size' in stats
    assert 'fraud_rate' in stats
    assert 'model_retrains' in stats
    assert 0 <= stats['fraud_rate'] <= 1
    
    print(f"✓ Window stats test passed (fraud rate: {stats['fraud_rate']:.2f})")


def test_adaptive_classifier_reset():
    """Test adaptive classifier reset."""
    clf = AdaptiveClassifier()
    
    np.random.seed(42)
    
    # Add some data
    for i in range(50):
        X = np.random.randn(8)
        y = i % 2
        clf.update(X, y)
    
    # Reset
    clf.reset()
    
    assert clf.is_fitted == False
    assert len(clf.X_window) == 0
    assert len(clf.y_window) == 0
    assert clf.n_retrains == 0
    
    print("✓ Adaptive classifier reset test passed")


def test_drift_response():
    """Test classifier response to drift signal."""
    clf = AdaptiveClassifier(window_size=50, retrain_on_drift=True)
    
    np.random.seed(42)
    
    # Add initial data
    for i in range(100):
        X = np.random.randn(8)
        y = i % 2
        drift = (i > 80)  # Drift after 80 samples
        clf.update(X, y, drift_signal=drift)
    
    # Should have retrained due to drift signals
    assert clf.n_retrains > 0
    
    print(f"✓ Drift response test passed (retrains: {clf.n_retrains})")


def test_unfitted_classifier_prediction():
    """Test prediction on unfitted classifier."""
    clf_adaptive = AdaptiveClassifier()
    clf_static = StaticClassifier()
    
    X_test = np.random.randn(10, 8)
    
    # Unfitted classifiers should return default predictions
    preds_a, confs_a = clf_adaptive.predict_batch(X_test)
    preds_s, confs_s = clf_static.predict_batch(X_test)
    
    assert preds_a.shape == (10,)
    assert preds_s.shape == (10,)
    assert all(c == 0.5 for c in confs_a)
    assert all(c == 0.5 for c in confs_s)
    
    print("✓ Unfitted classifier prediction test passed")


if __name__ == "__main__":
    test_adaptive_classifier_initialization()
    test_static_classifier_initialization()
    test_adaptive_classifier_update()
    test_static_classifier_update()
    test_adaptive_classifier_prediction()
    test_static_classifier_prediction()
    test_window_stats()
    test_adaptive_classifier_reset()
    test_drift_response()
    test_unfitted_classifier_prediction()
    print("\nAll classifier tests passed! ✓")
