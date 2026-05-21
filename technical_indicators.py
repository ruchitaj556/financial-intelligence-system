"""
Technical Indicators for Feature Engineering
"""
import pandas as pd
import numpy as np
import ta
from loguru import logger

class TechnicalIndicatorFeatures:
    """Generate technical indicator features"""
    
    def __init__(self, data: pd.DataFrame):
        self.data = data.copy()
    
    def add_rsi(self, window: int = 14) -> pd.DataFrame:
        """Add Relative Strength Index"""
        logger.info("Calculating RSI")
        self.data['rsi'] = ta.momentum.rsi(self.data['Adj Close'], window=window)
        return self
    
    def add_macd(self) -> pd.DataFrame:
        """Add MACD indicator"""
        logger.info("Calculating MACD")
        macd = ta.trend.macd(self.data['Adj Close'])
        self.data['macd'] = macd.iloc[:, 0]  # MACD line
        self.data['macd_signal'] = macd.iloc[:, 1]  # Signal line
        self.data['macd_diff'] = macd.iloc[:, 2]  # Histogram
        return self
    
    def add_bollinger_bands(self, window: int = 20) -> pd.DataFrame:
        """Add Bollinger Bands"""
        logger.info("Calculating Bollinger Bands")
        bb = ta.volatility.bollinger_bands(self.data['Adj Close'], window=window)
        self.data['bb_high'] = bb.iloc[:, 0]
        self.data['bb_mid'] = bb.iloc[:, 1]
        self.data['bb_low'] = bb.iloc[:, 2]
        # Calculate position in band
        self.data['bb_position'] = (
            (self.data['Adj Close'] - self.data['bb_low']) / 
            (self.data['bb_high'] - self.data['bb_low'])
        )
        return self
    
    def add_atr(self, window: int = 14) -> pd.DataFrame:
        """Add Average True Range"""
        logger.info("Calculating ATR")
        self.data['atr'] = ta.volatility.average_true_range(
            self.data['High'],
            self.data['Low'],
            self.data['Adj Close'],
            window=window
        )
        return self
    
    def add_volume_features(self) -> pd.DataFrame:
        """Add volume-based features"""
        logger.info("Calculating volume features")
        self.data['volume_change'] = self.data['Volume'].pct_change()
        self.data['volume_ma_ratio'] = (
            self.data['Volume'] / self.data['Volume'].rolling(20).mean()
        )
        return self
    
    def get_features(self) -> pd.DataFrame:
        """Get all technical features"""
        self.add_rsi()
        self.add_macd()
        self.add_bollinger_bands()
        self.add_atr()
        self.add_volume_features()
        
        # Drop NaN values created by indicators
        self.data = self.data.dropna()
        logger.info(f"Generated {len(self.data)} rows with technical features")
        return self.data