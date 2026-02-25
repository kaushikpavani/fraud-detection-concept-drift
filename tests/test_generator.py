"""Tests for stream generator."""

import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.stream_generator import StreamGenerator


def test_stream_generator_shape():
    """Test that generator produces correct shapes."""
    gen = StreamGenerator()
    X, y, ts = gen.generate_transactions(n_samples=100)
    
    assert X.shape == (100, 8), f"Expected shape (100, 8), got {X.shape}"
    assert y.shape == (100,), f"Expected shape (100,), got {y.shape}"
    assert ts.shape == (100,), f"Expected shape (100,), got {ts.shape}"
    
    print("✓ Stream generator shape test passed")


def test_stream_generator_values():
    """Test that features are in valid ranges."""
    gen = StreamGenerator()
    X, y, _ = gen.generate_transactions(n_samples=500)
    
    # Features should be normalized [0, 1]
    assert np.all(X >= 0) and np.all(X <= 1), "Features should be in [0, 1]"
    assert np.all((y == 0) | (y == 1)), "Labels should be binary"
    
    print("✓ Stream generator values test passed")


def test_stream_generator_fraud_rate():
    """Test fraud rate approximation."""
    gen = StreamGenerator()
    X, y, _ = gen.generate_transactions(n_samples=1000, fraud_rate=0.05)
    
    actual_rate = y.mean()
    expected_rate = 0.05
    
    # Allow ±2% deviation
    assert abs(actual_rate - expected_rate) < 0.02, \
        f"Expected fraud rate ~0.05, got {actual_rate}"
    
    print(f"✓ Stream generator fraud rate test passed (actual: {actual_rate:.3f})")


def test_period_boundaries():
    """Test period boundary calculation."""
    gen = StreamGenerator()
    boundaries = gen.get_period_boundaries(n_samples=4000)
    
    assert boundaries['period_1'] == (0, 1000)
    assert boundaries['period_2'] == (1000, 2000)
    assert boundaries['period_3'] == (2000, 3000)
    assert boundaries['period_4'] == (3000, 4000)
    
    print("✓ Period boundaries test passed")


def test_drift_description():
    """Test drift description is available."""
    gen = StreamGenerator()
    desc = gen.describe_drift()
    
    assert "CONCEPT DRIFT" in desc
    assert "Period 1" in desc
    assert "DRIFT EVENT" in desc
    
    print("✓ Drift description test passed")


def test_reproducibility():
    """Test that same seed produces same data."""
    gen1 = StreamGenerator(seed=42)
    X1, y1, _ = gen1.generate_transactions(n_samples=100)
    
    gen2 = StreamGenerator(seed=42)
    X2, y2, _ = gen2.generate_transactions(n_samples=100)
    
    assert np.allclose(X1, X2), "Same seed should produce same data"
    assert np.array_equal(y1, y2), "Same seed should produce same labels"
    
    print("✓ Reproducibility test passed")


if __name__ == "__main__":
    test_stream_generator_shape()
    test_stream_generator_values()
    test_stream_generator_fraud_rate()
    test_period_boundaries()
    test_drift_description()
    test_reproducibility()
    print("\nAll stream generator tests passed! ✓")
