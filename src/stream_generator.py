"""Streaming transaction data generator with concept drift injection."""

import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any


class StreamGenerator:
    """Generate streaming transaction data with time-varying fraud patterns.
    
    Simulates concept drift by shifting fraud characteristics over time.
    Three drift events represent fraudster adaptation.
    """

    def __init__(self, seed: int = 42):
        """Initialize stream generator.
        
        Args:
            seed: Random seed for reproducibility.
        """
        self.seed = seed
        np.random.seed(seed)
        
    def generate_transactions(
        self,
        n_samples: int = 4000,
        fraud_rate: float = 0.05,
        n_features: int = 8,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Generate streaming transactions with concept drift.
        
        Drift events occur at:
        - Period 1 (samples 0-999): Initial fraud pattern
        - Period 2 (samples 1000-1999): Drift event 1 (fraudster tactic shift)
        - Period 3 (samples 2000-2999): Drift event 2 (new fraud pattern)
        - Period 4 (samples 3000-3999): Drift event 3 (further adaptation)
        
        Features (8):
        - amount: transaction amount (currency)
        - merchant_risk: merchant fraud history (0-1)
        - time_of_day: hour (0-23)
        - user_age: customer age (18-80)
        - account_age_days: days since account creation
        - transaction_count_24h: number of transactions in last 24h
        - failed_attempts: recent failed authentication attempts
        - geographic_risk: location anomaly score (0-1)
        
        Args:
            n_samples: Total number of samples to generate
            fraud_rate: Overall fraud rate (approximately)
            n_features: Number of features
            
        Returns:
            X: Feature matrix (n_samples, n_features)
            y: Labels (0=normal, 1=fraud)
            timestamps: Timestamps for each sample (0 to n_samples-1)
        """
        X = np.zeros((n_samples, n_features))
        y = np.zeros(n_samples, dtype=int)
        timestamps = np.arange(n_samples)
        
        period_size = n_samples // 4
        
        for i in range(n_samples):
            period = i // period_size
            is_fraud = np.random.random() < fraud_rate
            
            # Base normal transaction
            amount = np.random.lognormal(mean=3.5, sigma=1.2)
            merchant_risk = np.random.beta(2, 5)
            time_of_day = np.random.uniform(0, 23)
            user_age = np.random.normal(45, 15)
            account_age = np.random.exponential(365 * 2)
            trans_24h = np.random.poisson(3)
            failed_attempts = np.random.poisson(0.3)
            geo_risk = np.random.beta(1, 3)
            
            if is_fraud:
                # Fraudster adapts tactics over time
                if period == 0:
                    # Period 1: High-value fraud, rare merchants
                    amount = np.random.lognormal(mean=4.5, sigma=1.0)
                    merchant_risk = np.random.beta(1, 2)
                    time_of_day = np.random.uniform(2, 5)
                    user_age = np.random.normal(35, 10)
                    
                elif period == 1:
                    # Period 2: Fraudsters shift to lower amounts (less detection)
                    amount = np.random.lognormal(mean=3.0, sigma=0.8)
                    merchant_risk = np.random.beta(2, 3)
                    time_of_day = np.random.uniform(10, 16)
                    user_age = np.random.normal(50, 12)
                    trans_24h = np.random.poisson(8)
                    
                elif period == 2:
                    # Period 3: Fraudsters use velocity attacks (high transaction count)
                    amount = np.random.lognormal(mean=2.8, sigma=0.9)
                    merchant_risk = np.random.beta(3, 3)
                    time_of_day = np.random.uniform(6, 12)
                    trans_24h = np.random.poisson(15)
                    failed_attempts = np.random.poisson(1.5)
                    geo_risk = np.random.beta(1, 1.5)
                    
                else:  # period == 3
                    # Period 4: Sophisticated attacks (normal-looking transactions)
                    amount = np.random.lognormal(mean=3.5, sigma=1.0)
                    merchant_risk = np.random.beta(2, 5)
                    time_of_day = np.random.uniform(8, 20)
                    account_age = np.random.exponential(365 * 1)
                    trans_24h = np.random.poisson(5)
                    failed_attempts = np.random.poisson(0.1)
                    geo_risk = np.random.beta(1, 2)
                
                y[i] = 1
            
            # Normalize features to [0, 1] or appropriate ranges
            X[i] = [
                np.clip(amount / 500, 0, 1),  # amount (normalized)
                np.clip(merchant_risk, 0, 1),
                time_of_day / 23,
                np.clip((user_age - 18) / 62, 0, 1),
                np.clip(account_age / 1825, 0, 1),
                np.clip(trans_24h / 30, 0, 1),
                np.clip(failed_attempts / 5, 0, 1),
                np.clip(geo_risk, 0, 1),
            ]
        
        return X, y, timestamps
    
    def get_period_boundaries(self, n_samples: int = 4000) -> Dict[str, Tuple[int, int]]:
        """Get boundaries of drift periods.
        
        Args:
            n_samples: Total samples (must match generate_transactions call)
            
        Returns:
            Dictionary with period names and (start, end) indices
        """
        period_size = n_samples // 4
        return {
            "period_1": (0, period_size),
            "period_2": (period_size, 2 * period_size),
            "period_3": (2 * period_size, 3 * period_size),
            "period_4": (3 * period_size, n_samples),
        }
    
    def describe_drift(self) -> str:
        """Describe injected drift events.
        
        Returns:
            Human-readable description of drift patterns
        """
        return """
        CONCEPT DRIFT INJECTION
        =======================
        Period 1 (0-999):     Initial fraud pattern
                             - High-value transactions
                             - Rare, high-risk merchants
                             - Off-hours (2-5 AM)
                             
        Period 2 (1000-1999): DRIFT EVENT 1 - Amount-based evasion
                             - Fraudsters shift to lower amounts
                             - Better merchant coverage
                             - Daytime transactions (10-4 PM)
                             - Older account holders
                             
        Period 3 (2000-2999): DRIFT EVENT 2 - Velocity attack
                             - Lower individual amounts
                             - High transaction frequency
                             - Early morning hours (6-12 AM)
                             - Higher failed auth attempts
                             
        Period 4 (3000-3999): DRIFT EVENT 3 - Sophisticated mimicry
                             - Transactions appear normal
                             - Balanced amounts and frequency
                             - Normal business hours
                             - Few failed attempts
        
        Each drift represents fraudster adaptation to detection systems.
        """
