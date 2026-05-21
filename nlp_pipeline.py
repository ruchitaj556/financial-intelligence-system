"""
NLP Pipeline for Sentiment Analysis and Event Extraction
"""
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sentence_transformers import SentenceTransformer
import spacy
import pandas as pd
from loguru import logger
from typing import Dict, List
from config import NLPConfig

class FinBERTSentimentAnalyzer:
    """FinBERT-based sentiment analysis"""
    
    def __init__(self, model_name: str = NLPConfig.FINBERT_MODEL):
        logger.info(f"Loading {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()
    
    def analyze(self, text: str) -> Dict[str, float]:
        """Analyze sentiment of text"""
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=1)
        
        return {
            'negative': probs[0][0].item(),
            'neutral': probs[0][1].item(),
            'positive': probs[0][2].item()
        }

class EmbeddingGenerator:
    """Generate semantic embeddings for retrieval"""
    
    def __init__(self, model_name: str = NLPConfig.EMBEDDING_MODEL):
        logger.info(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
    
    def encode(self, texts: List[str]) -> List:
        """Generate embeddings for texts"""
        return self.model.encode(texts, show_progress_bar=True)

class NamedEntityRecognizer:
    """Extract named entities (companies, organizations)"""
    
    def __init__(self, model_name: str = "en_core_web_sm"):
        try:
            self.nlp = spacy.load(model_name)
        except:
            logger.warning(f"Downloading {model_name}")
            import subprocess
            subprocess.run(["python", "-m", "spacy", "download", model_name])
            self.nlp = spacy.load(model_name)
    
    def extract_entities(self, text: str) -> Dict[str, List[str]]:
        """Extract named entities"""
        doc = self.nlp(text)
        entities = {
            'ORG': [],
            'PERSON': [],
            'GPE': [],
            'PRODUCT': []
        }
        
        for ent in doc.ents:
            if ent.label_ in entities:
                entities[ent.label_].append(ent.text)
        
        return entities

class NewsProcessor:
    """Process news articles end-to-end"""
    
    def __init__(self):
        self.sentiment_analyzer = FinBERTSentimentAnalyzer()
        self.ner = NamedEntityRecognizer()
        self.embeddings = EmbeddingGenerator()
    
    def process_news(self, news_articles: List[Dict]) -> pd.DataFrame:
        """Process list of news articles"""
        results = []
        
        for article in news_articles:
            text = article.get('title', '') + ' ' + article.get('description', '')
            
            # Sentiment analysis
            sentiment = self.sentiment_analyzer.analyze(text)
            
            # Entity extraction
            entities = self.ner.extract_entities(text)
            
            # Embedding
            embedding = self.embeddings.encode([text])[0]
            
            results.append({
                'title': article.get('title'),
                'description': article.get('description'),
                'source': article.get('source'),
                'published_at': article.get('publishedAt'),
                'sentiment_negative': sentiment['negative'],
                'sentiment_neutral': sentiment['neutral'],
                'sentiment_positive': sentiment['positive'],
                'companies': entities['ORG'],
                'embedding': embedding
            })
        
        return pd.DataFrame(results)