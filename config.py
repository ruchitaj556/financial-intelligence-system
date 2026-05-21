"""
Configuration for Financial Intelligence System
"""
from dataclasses import dataclass
from typing import List

@dataclass
class APIConfig:
    """API Configuration"""
    NEWSAPI_KEY: str = "YOUR_NEWSAPI_KEY"
    FINNHUB_KEY: str = "YOUR_FINNHUB_KEY"

@dataclass
class DataConfig:
    """Data Configuration"""
    START_DATE: str = "2022-01-01"
    END_DATE: str = "2024-01-01"
    LOOKBACK_PERIOD: int = 252  # 1 year of trading days
    
@dataclass
class ModelConfig:
    """Model Configuration"""
    TEST_SIZE: float = 0.2
    VALIDATION_SIZE: float = 0.1
    RANDOM_STATE: int = 42
    XGBOOST_PARAMS: dict = None
    
    def __post_init__(self):
        if self.XGBOOST_PARAMS is None:
            self.XGBOOST_PARAMS = {
                'n_estimators': 100,
                'max_depth': 7,
                'learning_rate': 0.1,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'objective': 'binary:logistic',
                'random_state': 42
            }

@dataclass
class NLPConfig:
    """NLP Configuration"""
    FINBERT_MODEL: str = "ProsusAI/finbert"
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    MAX_TEXT_LENGTH: int = 512

class Config:
    """Main Configuration"""
    api = APIConfig()
    data = DataConfig()
    model = ModelConfig()
    nlp = NLPConfig()