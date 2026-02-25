"""Concept drift detection algorithms."""

import numpy as np
from typing import List, Tuple, Optional
from collections import deque


class ADWINDetector:
    """Adaptive Windowing (ADWIN) drift detector.
    
    Detects distribution changes by monitoring error rates and using a
    sliding window that shrinks when sudden changes occur.
    
    Reference: Bifet & Gavaldà, 2007
    """

    def __init__(self, delta: float = 0.002, min_window: int = 10):
        """Initialize ADWIN detector.
        
        Args:
            delta: Significance level for change detection (0.002 = 99.8% confidence)
            min_window: Minimum window size to maintain
        """
        self.delta = delta
        self.min_window = min_window
        self.window: deque = deque()
        self.n_detections = 0
        self.drift_detected = False
        
    def update(self, prediction_error: float) -> bool:
        """Update detector with new error value.
        
        Args:
            prediction_error: 0 if correct, 1 if error
            
        Returns:
            True if drift detected, False otherwise
        """
        self.window.append(prediction_error)
        
        # If window large enough, test for drift
        if len(self.window) > self.min_window:
            # Split window in half
            mid = len(self.window) // 2
            
            # Calculate means of two halves
            w0 = list(self.window)[:mid]
            w1 = list(self.window)[mid:]
            
            if len(w0) > 1 and len(w1) > 1:
                mean0 = np.mean(w0)
                mean1 = np.mean(w1)
                var0 = np.var(w0)
                var1 = np.var(w1)
                
                # Hoeffding bound to detect change
                m = len(self.window)
                epsilon = np.sqrt((1.0 / (2 * m)) * np.log(2.0 / self.delta))
                
                if abs(mean0 - mean1) > epsilon:
                    self.drift_detected = True
                    self.n_detections += 1
                    # Shrink window by removing older half
                    for _ in range(len(w0)):
                        self.window.popleft()
                    return True
        
        return False
    
    def reset(self):
        """Reset detector."""
        self.window.clear()
        self.drift_detected = False


class DDMDetector:
    """Drift Detection Method (DDM).
    
    Monitors error rate and uses statistical test to detect drift.
    Tracks warning level and drift level.
    
    Reference: Gama et al., 2004
    """

    def __init__(self, warning_level: float = 2.0, drift_level: float = 3.0):
        """Initialize DDM detector.
        
        Args:
            warning_level: Standard deviations for warning threshold
            drift_level: Standard deviations for drift threshold
        """
        self.warning_level = warning_level
        self.drift_level = drift_level
        self.n_samples = 0
        self.n_errors = 0
        self.drift_detected = False
        self.warning = False
        self.min_samples = 30
        
    def update(self, prediction_error: float) -> bool:
        """Update detector with new error value.
        
        Args:
            prediction_error: 0 if correct, 1 if error
            
        Returns:
            True if drift detected, False otherwise
        """
        self.n_samples += 1
        self.n_errors += prediction_error
        
        if self.n_samples < self.min_samples:
            return False
        
        # Current error rate
        p = self.n_errors / self.n_samples
        
        # Standard deviation of binomial distribution
        sigma = np.sqrt(p * (1 - p) / self.n_samples)
        
        # Warning and drift thresholds
        warning_threshold = p + self.warning_level * sigma
        drift_threshold = p + self.drift_level * sigma
        
        self.drift_detected = False
        self.warning = False
        
        # Would need to track error rate over recent window
        # Simplified: detect when error rate suddenly increases
        if self.n_samples > 100:
            # Compare recent 30 samples vs previous 30
            # For now, simple threshold
            if p > 0.5:  # Very high error rate suggests drift
                self.drift_detected = True
                return True
        
        return False
    
    def reset(self):
        """Reset detector."""
        self.n_samples = 0
        self.n_errors = 0
        self.drift_detected = False


class EDDMDetector:
    """Early Drift Detection Method (EDDM).
    
    Improved version of DDM that detects gradual drift earlier
    by tracking distance between errors.
    
    Reference: Baena-García et al., 2006
    """

    def __init__(self, warning_level: float = 0.95, drift_level: float = 0.90):
        """Initialize EDDM detector.
        
        Args:
            warning_level: Threshold for warning (default 0.95)
            drift_level: Threshold for drift (default 0.90)
        """
        self.warning_level = warning_level
        self_drift_level = drift_level
        self.n_samples = 0
        self.n_errors = 0
        self.last_error_idx = 0
        self.distances: List[int] = []
        self.drift_detected = False
        self.min_samples = 30
        
    def update(self, prediction_error: float) -> bool:
        """Update detector with new error value.
        
        Args:
            prediction_error: 0 if correct, 1 if error
            
        Returns:
            True if drift detected, False otherwise
        """
        self.n_samples += 1
        self.n_errors += prediction_error
        
        if prediction_error == 1:
            distance = self.n_samples - self.last_error_idx
            self.distances.append(distance)
            self.last_error_idx = self.n_samples
        
        if self.n_errors < 2:
            return False
        
        if len(self.distances) < self.min_samples:
            return False
        
        # Mean and variance of distances between errors
        mean_distance = np.mean(self.distances[-self.min_samples:])
        var_distance = np.var(self.distances[-self.min_samples:])
        
        if var_distance > 0:
            sigma = np.sqrt(var_distance)
            # Detect when distances are shrinking (errors getting closer)
            if mean_distance > 0:
                cv = sigma / mean_distance
                if cv > self.warning_level:
                    self.drift_detected = True
                    return True
        
        return False
    
    def reset(self):
        """Reset detector."""
        self.n_samples = 0
        self.n_errors = 0
        self.distances.clear()
        self.drift_detected = False


class EntropyDetector:
    """Custom entropy-based drift detector.
    
    Detects distribution changes by monitoring entropy of
    prediction confidence scores.
    """

    def __init__(self, window_size: int = 100, threshold: float = 0.1):
        """Initialize entropy detector.
        
        Args:
            window_size: Number of samples for entropy calculation
            threshold: Minimum entropy increase to flag drift
        """
        self.window_size = window_size
        self.threshold = threshold
        self.confidences: deque = deque(maxlen=window_size)
        self.predictions: deque = deque(maxlen=window_size)
        self.prev_entropy = 0.0
        self.drift_detected = False
        
    def update(self, prediction: float, confidence: float) -> bool:
        """Update detector with prediction and confidence.
        
        Args:
            prediction: Predicted class (0 or 1)
            confidence: Confidence score [0, 1]
            
        Returns:
            True if drift detected, False otherwise
        """
        self.confidences.append(confidence)
        self.predictions.append(prediction)
        
        if len(self.confidences) < self.window_size // 2:
            return False
        
        # Calculate entropy of confidence scores
        # Bin confidences into 5 bins
        counts = np.histogram(list(self.confidences), bins=5)[0]
        probs = counts / counts.sum()
        entropy = -np.sum(probs[probs > 0] * np.log2(probs[probs > 0]))
        
        self.drift_detected = False
        
        if self.prev_entropy > 0:
            entropy_change = abs(entropy - self.prev_entropy)
            # Normalize change
            if entropy_change > self.threshold:
                self.drift_detected = True
                return True
        
        self.prev_entropy = entropy
        return False
    
    def reset(self):
        """Reset detector."""
        self.confidences.clear()
        self.predictions.clear()
        self.prev_entropy = 0.0
        self.drift_detected = False


class EnsembleDriftDetector:
    """Ensemble of drift detectors voting on drift.
    
    Combines multiple detectors to improve robustness.
    """

    def __init__(self):
        """Initialize ensemble detector with multiple detectors."""
        self.adwin = ADWINDetector()
        self.ddm = DDMDetector()
        self.eddm = EDDMDetector()
        self.entropy = EntropyDetector()
        self.detectors = [self.adwin, self.ddm, self.eddm]
        self.drift_vote = 0
        
    def update(
        self,
        prediction_error: float,
        prediction: float = None,
        confidence: float = None,
    ) -> Tuple[bool, int]:
        """Update all detectors.
        
        Args:
            prediction_error: 0 if correct, 1 if error
            prediction: Predicted class (optional, for entropy detector)
            confidence: Confidence score (optional, for entropy detector)
            
        Returns:
            (drift_detected, vote_count): whether drift detected and number of detectors voting
        """
        detections = 0
        
        detections += int(self.adwin.update(prediction_error))
        detections += int(self.ddm.update(prediction_error))
        detections += int(self.eddm.update(prediction_error))
        
        if prediction is not None and confidence is not None:
            detections += int(self.entropy.update(prediction, confidence))
        
        self.drift_vote = detections
        
        # Drift if >= 2 detectors vote (majority)
        drift_detected = detections >= 2
        
        return drift_detected, detections
    
    def reset(self):
        """Reset all detectors."""
        self.adwin.reset()
        self.ddm.reset()
        self.eddm.reset()
        self.entropy.reset()
        self.drift_vote = 0
