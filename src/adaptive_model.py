"""Adaptive fraud classifier with online retraining."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from typing import Tuple, List, Optional
from collections import deque


class AdaptiveClassifier:
    """Fraud classifier that adapts when concept drift is detected.
    
    Maintains a sliding window of recent data and retrains model
    when drift is detected.
    """

    def __init__(self, window_size: int = 200, retrain_on_drift: bool = True):
        """Initialize adaptive classifier.
        
        Args:
            window_size: Size of sliding window for retraining
            retrain_on_drift: Whether to retrain when drift is detected
        """
        self.window_size = window_size
        self.retrain_on_drift = retrain_on_drift
        
        self.model = LogisticRegression(
            random_state=42,
            max_iter=100,
            n_jobs=-1,
            warm_start=True,
        )
        self.scaler = StandardScaler()
        
        self.X_window: deque = deque(maxlen=window_size)
        self.y_window: deque = deque(maxlen=window_size)
        
        self.is_fitted = False
        self.n_retrains = 0
        self.last_retrain_sample = 0
        self.model_age = 0
        
    def update(
        self,
        X: np.ndarray,
        y: int,
        drift_signal: bool = False,
    ) -> Tuple[int, float]:
        """Update model with new sample.
        
        Args:
            X: Feature vector (1D array, shape (n_features,))
            y: Label (0 or 1)
            drift_signal: Whether drift detector signaled drift
            
        Returns:
            (prediction, confidence): Model prediction (0/1) and confidence [0, 1]
        """
        # Make prediction on current sample (before updating window)
        if self.is_fitted:
            X_scaled = self.scaler.transform([X])
            prediction = int(self.model.predict(X_scaled)[0])
            confidence = self.model.predict_proba(X_scaled)[0].max()
        else:
            prediction = 0
            confidence = 0.5
        
        # Add sample to window
        self.X_window.append(X)
        self.y_window.append(y)
        self.model_age += 1
        
        # Retrain if: (1) first samples, (2) drift detected, or (3) model aging
        should_retrain = False
        
        if not self.is_fitted and len(self.X_window) >= 20:
            should_retrain = True
        elif drift_signal and self.retrain_on_drift:
            should_retrain = True
        elif len(self.X_window) >= self.window_size and self.model_age > 50:
            should_retrain = True
        
        if should_retrain:
            self._retrain()
        
        return prediction, confidence
    
    def _retrain(self):
        """Retrain model on current window."""
        if len(self.X_window) < 10:
            return
        
        X_train = np.array(list(self.X_window))
        y_train = np.array(list(self.y_window))
        
        # Fit scaler if not fitted
        if not self.is_fitted:
            self.scaler.fit(X_train)
        
        X_scaled = self.scaler.transform(X_train)
        
        # Retrain model
        self.model.fit(X_scaled, y_train)
        self.is_fitted = True
        self.n_retrains += 1
        self.last_retrain_sample = len(self.X_window)
        self.model_age = 0
    
    def predict_batch(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Make predictions on batch of samples.
        
        Args:
            X: Feature matrix (n_samples, n_features)
            
        Returns:
            (predictions, confidences): Arrays of predictions and confidence scores
        """
        if not self.is_fitted or X.shape[0] == 0:
            return np.zeros(X.shape[0], dtype=int), np.full(X.shape[0], 0.5)
        
        X_scaled = self.scaler.transform(X)
        predictions = self.model.predict(X_scaled)
        probs = self.model.predict_proba(X_scaled)
        confidences = probs.max(axis=1)
        
        return predictions, confidences
    
    def get_window_stats(self) -> dict:
        """Get statistics about current window.
        
        Returns:
            Dictionary with window statistics
        """
        if len(self.y_window) == 0:
            return {"window_size": 0, "fraud_rate": 0.0, "model_retrains": 0}
        
        y_array = np.array(list(self.y_window))
        fraud_rate = y_array.mean()
        
        return {
            "window_size": len(self.X_window),
            "fraud_rate": fraud_rate,
            "model_retrains": self.n_retrains,
            "model_age": self.model_age,
            "last_retrain": self.last_retrain_sample,
        }
    
    def reset(self):
        """Reset model and window."""
        self.model = LogisticRegression(
            random_state=42,
            max_iter=100,
            n_jobs=-1,
            warm_start=True,
        )
        self.scaler = StandardScaler()
        self.X_window.clear()
        self.y_window.clear()
        self.is_fitted = False
        self.n_retrains = 0
        self.model_age = 0


class StaticClassifier:
    """Non-adaptive baseline classifier trained once on initial data."""

    def __init__(self, initial_samples: int = 500):
        """Initialize static classifier.
        
        Args:
            initial_samples: Number of samples to train on
        """
        self.initial_samples = initial_samples
        self.model = LogisticRegression(
            random_state=42,
            max_iter=100,
            n_jobs=-1,
        )
        self.scaler = StandardScaler()
        self.is_fitted = False
        self.X_train = None
        self.y_train = None
        
    def update(self, X: np.ndarray, y: int):
        """Accumulate training data.
        
        Args:
            X: Feature vector
            y: Label
        """
        if self.X_train is None:
            self.X_train = [X]
            self.y_train = [y]
        else:
            self.X_train.append(X)
            self.y_train.append(y)
        
        # Train once we have enough samples
        if not self.is_fitted and len(self.X_train) >= self.initial_samples:
            self._train()
    
    def _train(self):
        """Train model on accumulated data."""
        X = np.array(self.X_train)
        y = np.array(self.y_train)
        
        self.scaler.fit(X)
        X_scaled = self.scaler.transform(X)
        
        self.model.fit(X_scaled, y)
        self.is_fitted = True
    
    def predict(self, X: np.ndarray) -> Tuple[int, float]:
        """Predict on single sample.
        
        Args:
            X: Feature vector
            
        Returns:
            (prediction, confidence)
        """
        if not self.is_fitted:
            return 0, 0.5
        
        X_scaled = self.scaler.transform([X])
        prediction = int(self.model.predict(X_scaled)[0])
        confidence = self.model.predict_proba(X_scaled)[0].max()
        
        return prediction, confidence
    
    def predict_batch(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Predict on batch.
        
        Args:
            X: Feature matrix
            
        Returns:
            (predictions, confidences)
        """
        if not self.is_fitted or X.shape[0] == 0:
            return np.zeros(X.shape[0], dtype=int), np.full(X.shape[0], 0.5)
        
        X_scaled = self.scaler.transform(X)
        predictions = self.model.predict(X_scaled)
        probs = self.model.predict_proba(X_scaled)
        confidences = probs.max(axis=1)
        
        return predictions, confidences
