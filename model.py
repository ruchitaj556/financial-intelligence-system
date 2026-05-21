"""
Prediction Model - XGBoost with Feature Engineering
"""
import xgboost as xgb
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from loguru import logger
from typing import Tuple, Dict
import pickle

class StockPredictionModel:
    """XGBoost model for stock direction prediction"""
    
    def __init__(self, model_params: Dict = None):
        if model_params is None:
            model_params = {
                'n_estimators': 100,
                'max_depth': 7,
                'learning_rate': 0.1,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'objective': 'binary:logistic',
                'random_state': 42
            }
        
        self.model = xgb.XGBClassifier(**model_params)
        self.scaler = StandardScaler()
        self.feature_names = None
        
    def prepare_features(self, data: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare features and target"""
        feature_cols = [
            'daily_return', 'volatility', 'rsi', 'macd', 'macd_signal',
            'macd_diff', 'bb_position', 'atr', 'volume_change', 'volume_ma_ratio'
        ]
        
        self.feature_names = feature_cols
        X = data[feature_cols].values
        y = data['target'].values
        
        return X, y
    
    def train(self, data: pd.DataFrame, test_size: float = 0.2) -> Dict:
        """Train model with chronological split (IMPORTANT: prevent data leakage)"""
        X, y = self.prepare_features(data)
        
        # Chronological split (NOT random)
        split_idx = int(len(X) * (1 - test_size))
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train model
        logger.info("Training XGBoost model")
        self.model.fit(
            X_train_scaled, y_train,
            eval_set=[(X_test_scaled, y_test)],
            early_stopping_rounds=10,
            verbose=False
        )
        
        # Evaluate
        train_score = self.model.score(X_train_scaled, y_train)
        test_score = self.model.score(X_test_scaled, y_test)
        
        logger.info(f"Train accuracy: {train_score:.4f}")
        logger.info(f"Test accuracy: {test_score:.4f}")
        
        return {
            'train_accuracy': train_score,
            'test_accuracy': test_score,
            'train_size': len(X_train),
            'test_size': len(X_test)
        }
    
    def predict(self, data: pd.DataFrame) -> np.ndarray:
        """Make predictions"""
        X, _ = self.prepare_features(data)
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)
    
    def predict_proba(self, data: pd.DataFrame) -> np.ndarray:
        """Get prediction probabilities"""
        X, _ = self.prepare_features(data)
        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)
    
    def get_feature_importance(self) -> pd.DataFrame:
        """Get feature importance"""
        importance = self.model.feature_importances_
        return pd.DataFrame({
            'feature': self.feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
    
    def save(self, filepath: str):
        """Save model"""
        with open(filepath, 'wb') as f:
            pickle.dump({'model': self.model, 'scaler': self.scaler}, f)
        logger.info(f"Model saved to {filepath}")
    
    def load(self, filepath: str):
        """Load model"""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
            self.model = data['model']
            self.scaler = data['scaler']
        logger.info(f"Model loaded from {filepath}")