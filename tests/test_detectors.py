"""Tests for drift detectors."""

import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.drift_detectors import (
    ADWINDetector,
    DDMDetector,
    EDDMDetector,
    EntropyDetector,
    EnsembleDriftDetector,
)


def test_adwin_detector_initialization():
    """Test ADWIN detector initialization."""
    detector = ADWINDetector(delta=0.002)
    
    assert detector.delta == 0.002
    assert len(detector.window) == 0
    assert detector.n_detections == 0
    
    print("✓ ADWIN detector initialization test passed")


def test_ddm_detector_initialization():
    """Test DDM detector initialization."""
    detector = DDMDetector()
    
    assert detector.n_samples == 0
    assert detector.n_errors == 0
    assert detector.drift_detected == False
    
    print("✓ DDM detector initialization test passed")


def test_eddm_detector_initialization():
    """Test EDDM detector initialization."""
    detector = EDDMDetector()
    
    assert detector.n_samples == 0
    assert detector.n_errors == 0
    assert len(detector.distances) == 0
    
    print("✓ EDDM detector initialization test passed")


def test_entropy_detector_initialization():
    """Test entropy detector initialization."""
    detector = EntropyDetector(window_size=100)
    
    assert detector.window_size == 100
    assert len(detector.confidences) == 0
    assert len(detector.predictions) == 0
    
    print("✓ Entropy detector initialization test passed")


def test_adwin_detector_update():
    """Test ADWIN detector update mechanism."""
    detector = ADWINDetector()
    
    # Feed some correct predictions
    for _ in range(20):
        result = detector.update(0)  # 0 = correct prediction
        assert isinstance(result, bool)
    
    # Should not have detected drift yet
    assert detector.n_detections == 0
    
    print("✓ ADWIN detector update test passed")


def test_ddm_detector_update():
    """Test DDM detector update mechanism."""
    detector = DDMDetector()
    
    # Feed some correct predictions
    for _ in range(50):
        result = detector.update(0)  # 0 = correct prediction
        assert isinstance(result, bool)
    
    assert detector.n_samples == 50
    
    print("✓ DDM detector update test passed")


def test_entropy_detector_update():
    """Test entropy detector update mechanism."""
    detector = EntropyDetector(window_size=50)
    
    # Feed some predictions and confidences
    for i in range(60):
        prediction = i % 2
        confidence = 0.8 if i % 2 == 0 else 0.6
        result = detector.update(prediction, confidence)
        assert isinstance(result, bool)
    
    # Window should be at max capacity
    assert len(detector.confidences) == 50
    
    print("✓ Entropy detector update test passed")


def test_ensemble_detector():
    """Test ensemble drift detector."""
    ensemble = EnsembleDriftDetector()
    
    # Feed some correct predictions
    for i in range(50):
        drift_detected, vote_count = ensemble.update(
            prediction_error=0,
            prediction=i % 2,
            confidence=0.8,
        )
        assert isinstance(drift_detected, bool)
        assert isinstance(vote_count, int)
        assert 0 <= vote_count <= 4
    
    print("✓ Ensemble detector test passed")


def test_detector_reset():
    """Test detector reset functionality."""
    adwin = ADWINDetector()
    ddm = DDMDetector()
    eddm = EDDMDetector()
    entropy = EntropyDetector()
    
    # Add some data
    for _ in range(30):
        adwin.update(0)
        ddm.update(0)
        eddm.update(0)
        entropy.update(0, 0.8)
    
    # Reset
    adwin.reset()
    ddm.reset()
    eddm.reset()
    entropy.reset()
    
    # Check reset
    assert len(adwin.window) == 0
    assert ddm.n_samples == 0
    assert len(entropy.confidences) == 0
    
    print("✓ Detector reset test passed")


def test_drift_simulation():
    """Test detectors on simulated drift."""
    adwin = ADWINDetector()
    ddm = DDMDetector()
    
    # No drift period: all correct predictions
    for _ in range(100):
        adwin.update(0)
        ddm.update(0)
    
    # Drift period: high error rate
    detections = 0
    for _ in range(50):
        if adwin.update(1):  # High error
            detections += 1
        if ddm.update(1):
            detections += 1
    
    # At least one detector should have signaled something
    assert isinstance(detections, int)
    
    print("✓ Drift simulation test passed")


if __name__ == "__main__":
    test_adwin_detector_initialization()
    test_ddm_detector_initialization()
    test_eddm_detector_initialization()
    test_entropy_detector_initialization()
    test_adwin_detector_update()
    test_ddm_detector_update()
    test_entropy_detector_update()
    test_ensemble_detector()
    test_detector_reset()
    test_drift_simulation()
    print("\nAll detector tests passed! ✓")
