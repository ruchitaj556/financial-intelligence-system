"""
Data Pipeline for Financial Intelligence System
"""
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
from loguru import logger
from typing import Tuple, Dict

class StockDataPipeline:
    """Handle stock data extraction and preprocessing"""
    
    def __init__(self, ticker: str, start_date: str, end_date: str):
        self.ticker = ticker
        self.start_date = start_date
        self.end_date = end_date
        
    def fetch_ohlcv(self) -> pd.DataFrame:
        """Fetch OHLCV data from yfinance"""
        logger.info(f"Fetching OHLCV data for {self.ticker}")
        try:
            data = yf.download(
                self.ticker,
                start=self.start_date,
                end=self.end_date,
                progress=False
            )
            logger.info(f"Successfully fetched {len(data)} rows")
            return data
        except Exception as e:
            logger.error(f"Error fetching data: {e}")
            raise
    
    def calculate_returns(self, data: pd.DataFrame) -> pd.DataFrame:
        """Calculate daily and log returns"""
        data['daily_return'] = data['Adj Close'].pct_change()
        data['log_return'] = np.log(data['Adj Close'] / data['Adj Close'].shift(1))
        return data
    
    def calculate_volatility(self, data: pd.DataFrame, window: int = 20) -> pd.DataFrame:
        """Calculate rolling volatility"""
        data['volatility'] = data['daily_return'].rolling(window=window).std()
        return data
    
    def add_next_day_target(self, data: pd.DataFrame) -> pd.DataFrame:
        """Create next-day direction target (1: up, 0: down)"""
        data['next_day_return'] = data['daily_return'].shift(-1)
        data['target'] = (data['next_day_return'] > 0).astype(int)
        return data
    
    def process(self) -> pd.DataFrame:
        """Complete data pipeline"""
        data = self.fetch_ohlcv()
        data = self.calculate_returns(data)
        data = self.calculate_volatility(data)
        data = self.add_next_day_target(data)
        return data.dropna()