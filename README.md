# Event-Driven Multimodal Financial Intelligence System

## Phase 1: MVP Foundation

This is the research-grade financial ML pipeline that combines:
- ✅ Stock market data extraction
- ✅ Technical indicator feature engineering
- ✅ FinBERT sentiment analysis
- ✅ XGBoost prediction model
- ✅ Explainable AI with SHAP

### Project Structure

```
.
├── requirements.txt           # All dependencies
├── config.py                  # Configuration
├── data_pipeline.py           # Stock data extraction & preprocessing
├── technical_indicators.py    # Technical feature engineering
├── nlp_pipeline.py           # Sentiment analysis & NLP
├── model.py                  # XGBoost prediction model
├── main.py                   # Main execution pipeline
└── README.md                 # This file
```

### Installation

```bash
# Clone repository
git clone https://github.com/ruchitaj556/financial-intelligence-system.git
cd financial-intelligence-system

# Install dependencies
pip install -r requirements.txt

# Download spaCy model
python -m spacy download en_core_web_sm

# Setup environment
cp .env.example .env
# Edit .env with your API keys
```

### Quick Start

```bash
python main.py
```

This will:
1. Fetch 2 years of stock data for AAPL
2. Calculate 10+ technical indicators
3. Train XGBoost model on historical data
4. Generate predictions for next trading days
5. Save trained model

### Key Design Decisions

#### 1. Data Leakage Prevention
Uses **chronological splits** (not random) to prevent future data from leaking into training:
```
2022-2023: Training
2023-2024: Test
```

#### 2. Feature Engineering
- **Returns-based**: daily_return, log_return
- **Momentum**: RSI, MACD
- **Volatility**: Bollinger Bands, ATR
- **Volume**: Volume change, MA ratio

#### 3. Model Architecture
- **Baseline**: XGBoost classifier
- **Target**: Next-day direction (UP/DOWN)
- **Eval metric**: Accuracy on chronological test set

### Next Steps (Phase 2+)

- [ ] Event extraction & classification
- [ ] Vector database for similar event retrieval
- [ ] LSTM & Temporal Fusion Transformer
- [ ] SHAP explainability
- [ ] Streamlit dashboard
- [ ] Knowledge graph

### Resources

- [FinBERT Paper](https://arxiv.org/abs/1908.10063)
- [XGBoost Documentation](https://xgboost.readthedocs.io/)
- [TA-Lib Documentation](https://github.com/bukosabino/ta)
