"""Evaluation metrics and monitoring."""

import numpy as np
from sklearn.metrics import (
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    average_precision_score,
)
from typing import Dict, List, Tuple, Optional


class Evaluator:
    """Evaluate model performance and drift detection effectiveness."""

    def __init__(self, window_size: int = 100):
        """Initialize evaluator.
        
        Args:
            window_size: Size of window for rolling metrics
        """
        self.window_size = window_size
        self.y_true: List[int] = []
        self.y_pred: List[int] = []
        self.y_proba: List[float] = []
        self.drift_signals: List[bool] = []
        self.timestamps: List[int] = []
        
    def update(
        self,
        y_true: int,
        y_pred: int,
        y_proba: float,
        drift_signal: bool = False,
        timestamp: int = 0,
    ):
        """Update with new prediction.
        
        Args:
            y_true: True label
            y_pred: Predicted label
            y_proba: Predicted probability
            drift_signal: Whether drift was detected
            timestamp: Sample timestamp
        """
        self.y_true.append(y_true)
        self.y_pred.append(y_pred)
        self.y_proba.append(y_proba)
        self.drift_signals.append(drift_signal)
        self.timestamps.append(timestamp)
    
    def get_metrics(self) -> Dict[str, float]:
        """Get overall metrics.
        
        Returns:
            Dictionary of metrics (AUC, F1, precision, recall)
        """
        if len(self.y_true) < 2:
            return self._empty_metrics()
        
        y_true = np.array(self.y_true)
        y_pred = np.array(self.y_pred)
        y_proba = np.array(self.y_proba)
        
        metrics = {}
        
        # Only compute if we have both classes
        if len(np.unique(y_true)) > 1:
            try:
                metrics['auc'] = roc_auc_score(y_true, y_proba)
            except:
                metrics['auc'] = 0.5
            
            try:
                metrics['ap'] = average_precision_score(y_true, y_proba)
            except:
                metrics['ap'] = 0.0
            
            try:
                metrics['precision'] = precision_score(y_true, y_pred, zero_division=0)
            except:
                metrics['precision'] = 0.0
            
            try:
                metrics['recall'] = recall_score(y_true, y_pred, zero_division=0)
            except:
                metrics['recall'] = 0.0
            
            try:
                metrics['f1'] = f1_score(y_true, y_pred, zero_division=0)
            except:
                metrics['f1'] = 0.0
        else:
            metrics = self._empty_metrics()
        
        metrics['accuracy'] = np.mean(y_pred == y_true)
        metrics['samples'] = len(self.y_true)
        
        return metrics
    
    def get_rolling_auc(self, window_size: Optional[int] = None) -> List[float]:
        """Get rolling AUC over windows.
        
        Args:
            window_size: Window size (default from init)
            
        Returns:
            List of AUC scores for each window
        """
        if window_size is None:
            window_size = self.window_size
        
        y_true = np.array(self.y_true)
        y_proba = np.array(self.y_proba)
        
        rolling_auc = []
        for i in range(window_size, len(y_true) + 1):
            window_true = y_true[i - window_size:i]
            window_proba = y_proba[i - window_size:i]
            
            if len(np.unique(window_true)) > 1:
                try:
                    auc = roc_auc_score(window_true, window_proba)
                except:
                    auc = 0.5
            else:
                auc = 0.5
            
            rolling_auc.append(auc)
        
        return rolling_auc
    
    def get_drift_detection_latency(self) -> Dict[str, int]:
        """Calculate drift detection latency.
        
        Returns period where drift occurs vs. when detected.
        Period boundaries: 0-999, 1000-1999, 2000-2999, 3000-3999
        
        Returns:
            Dictionary with detection timing for each period
        """
        drift_indices = np.where(self.drift_signals)[0]
        
        if len(drift_indices) == 0:
            return {
                "period_1_to_2": None,
                "period_2_to_3": None,
                "period_3_to_4": None,
            }
        
        # Period boundaries (approximate for concept drift)
        boundaries = [1000, 2000, 3000]
        latencies = {}
        
        for i, boundary in enumerate(boundaries):
            detected = drift_indices[drift_indices >= boundary]
            if len(detected) > 0:
                latency = detected[0] - boundary
                latencies[f"period_{i+1}_to_{i+2}"] = latency
            else:
                latencies[f"period_{i+1}_to_{i+2}"] = None
        
        return latencies
    
    def get_false_positive_rate(self) -> float:
        """Calculate false positive rate of drift detection.
        
        Assumes drift only occurs at boundaries.
        Returns:
            FPR among non-drift regions
        """
        # Drift expected at 1000-1100, 2000-2100, 3000-3100
        drift_regions = [(950, 1050), (1950, 2050), (2950, 3050)]
        
        false_alarms = 0
        total_non_drift = 0
        
        for i, (signal, ts) in enumerate(zip(self.drift_signals, self.timestamps)):
            in_drift_region = any(start <= ts <= end for start, end in drift_regions)
            
            if not in_drift_region:
                total_non_drift += 1
                if signal:
                    false_alarms += 1
        
        if total_non_drift == 0:
            return 0.0
        
        return false_alarms / total_non_drift
    
    def get_confusion_matrix(self) -> np.ndarray:
        """Get confusion matrix.
        
        Returns:
            Confusion matrix
        """
        y_true = np.array(self.y_true)
        y_pred = np.array(self.y_pred)
        
        return confusion_matrix(y_true, y_pred)
    
    def get_period_metrics(
        self,
        period_boundaries: Dict[str, Tuple[int, int]],
    ) -> Dict[str, Dict[str, float]]:
        """Get metrics for each period.
        
        Args:
            period_boundaries: Dictionary of period names and (start, end) indices
            
        Returns:
            Dictionary with metrics for each period
        """
        y_true = np.array(self.y_true)
        y_pred = np.array(self.y_pred)
        y_proba = np.array(self.y_proba)
        
        period_metrics = {}
        
        for period_name, (start, end) in period_boundaries.items():
            period_true = y_true[start:end]
            period_pred = y_pred[start:end]
            period_proba = y_proba[start:end]
            
            metrics = {}
            
            if len(period_true) > 0:
                metrics['fraud_rate'] = period_true.mean()
                metrics['accuracy'] = (period_pred == period_true).mean()
                
                if len(np.unique(period_true)) > 1:
                    try:
                        metrics['auc'] = roc_auc_score(period_true, period_proba)
                    except:
                        metrics['auc'] = 0.5
                else:
                    metrics['auc'] = 0.5
            
            period_metrics[period_name] = metrics
        
        return period_metrics
    
    def _empty_metrics(self) -> Dict[str, float]:
        """Get empty metrics dict.
        
        Returns:
            Dictionary with zero values
        """
        return {
            'auc': 0.5,
            'ap': 0.0,
            'precision': 0.0,
            'recall': 0.0,
            'f1': 0.0,
            'accuracy': 0.0,
            'samples': 0,
        }
    
    def reset(self):
        """Reset evaluator."""
        self.y_true.clear()
        self.y_pred.clear()
        self.y_proba.clear()
        self.drift_signals.clear()
        self.timestamps.clear()
