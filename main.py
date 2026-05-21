"""
Main execution pipeline for Phase 1 MVP
"""
from data_pipeline import StockDataPipeline
from technical_indicators import TechnicalIndicatorFeatures
from model import StockPredictionModel
from config import Config
from loguru import logger
import pandas as pd
import os

def run_pipeline(ticker: str = "AAPL"):
    """Execute complete Phase 1 pipeline"""
    
    logger.info("=" * 60)
    logger.info("Event-Driven Financial Intelligence System - Phase 1 MVP")
    logger.info("=" * 60)
    
    # Create models directory
    os.makedirs("models", exist_ok=True)
    
    # Step 1: Fetch and process stock data
    logger.info(f"\n[STEP 1] Fetching stock data for {ticker}")
    stock_pipeline = StockDataPipeline(
        ticker=ticker,
        start_date=Config.data.START_DATE,
        end_date=Config.data.END_DATE
    )
    stock_data = stock_pipeline.process()
    logger.info(f"Stock data shape: {stock_data.shape}")
    
    # Step 2: Generate technical indicators
    logger.info(f"\n[STEP 2] Generating technical indicators")
    tech_features = TechnicalIndicatorFeatures(stock_data)
    stock_data = tech_features.get_features()
    logger.info(f"Data shape after features: {stock_data.shape}")
    
    # Step 3: Train prediction model
    logger.info(f"\n[STEP 3] Training XGBoost model")
    model = StockPredictionModel(Config.model.XGBOOST_PARAMS)
    results = model.train(stock_data, test_size=0.2)
    logger.info(f"Model training results: {results}")
    
    # Step 4: Feature importance
    logger.info(f"\n[STEP 4] Feature importance")
    importance = model.get_feature_importance()
    logger.info(f"\nTop 5 important features:\n{importance.head()}")
    
    # Step 5: Make predictions on latest data
    logger.info(f"\n[STEP 5] Making predictions")
    latest_data = stock_data.tail(10)
    predictions = model.predict_proba(latest_data)
    
    logger.info(f"\nLatest predictions (probability of UP):")
    for i, prob in enumerate(predictions[-5:]):
        logger.info(f"  Day {i+1}: {prob[1]:.2%}")
    
    # Save model
    model.save(f"models/{ticker}_xgboost_model.pkl")
    
    logger.info("\n" + "=" * 60)
    logger.info("Phase 1 MVP Complete!")
    logger.info("=" * 60)
    
    return model, stock_data

if __name__ == "__main__":
    model, data = run_pipeline(ticker="AAPL")