import pandas as pd
import os
import logging
import json
from transformers import pipeline
from sentence_transformers import SentenceTransformer
os.environ["HF_HOME"] = "./models/huggingface"
os.environ["TRANSFORMERS_CACHE"] = "./models/huggingface"
os.environ["SENTENCE_TRANSFORMERS_HOME"] = "./models/sentence_transformers"
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

def load_data(file_path: str) -> pd.DataFrame:
    """Loads the staging data."""
    if not os.path.exists(file_path):
        logger.error(f"File not found: {file_path}. Run extraction phase first.")
        return pd.DataFrame()
    return pd.read_csv(file_path)

def initialize_models():
    """Loads the HuggingFace models into memory."""
    logger.info("Loading FinBERT Sentiment Model (this may take a moment on first run)...")
    sentiment_analyzer = pipeline("sentiment-analysis", model="ProsusAI/finbert")


    logger.info("Loading MiniLM Embedding Model...")
    embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
    
    return sentiment_analyzer, embedding_model

logger.info("Loading models once at startup...")
SENTIMENT_ANALYZER, EMBEDDING_MODEL = initialize_models()

def process_data(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    logger.info("Initializing models...")

    sentiment_analyzer,embedding_model = initialize_models() 
    logger.info(f"Total rows to process: {len(df)}")

    
    logger.info(f"Processing {len(df)} articles through AI models...")
    logger.info("Preparing text inputs...")


    texts_for_sentiment = (df['title'] + ". " + df['content']).str.slice(0, 512).tolist()



    logger.info("Running Sentiment Analysis...")
    sentiments = SENTIMENT_ANALYZER(texts_for_sentiment, truncation=True, max_length=512,batch_size=16)
    



    df['sentiment_label'] = [s['label'] for s in sentiments]
    df['sentiment_score'] = [round(s['score'], 4) for s in sentiments]

    logger.info("Running Vector Embedding Generation...")
    embeddings = EMBEDDING_MODEL.encode(texts_for_sentiment, batch_size=16,show_progress_bar=True)
    
    df['embedding'] = embeddings.tolist()
    
    df['embedding'] = df['embedding'].apply(json.dumps)

    logger.info("AI Processing complete.")
    return df


if __name__ == "__main__":
    input_file = os.path.join("news_data", "staging_news_data.csv")
    output_dir = "data/processed"
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, "processed_news_data.csv")

    # Step 1: Load
    logger.info("Starting Phase 3: AI Processing...")
    df = load_data(input_file)
    
    if not df.empty:
        # Step 2: Process (AI Layer)
        processed_df = process_data(df)
        
        # Step 3: Save to "Gold Layer"
        processed_df.to_csv(output_file, index=False)
        logger.info(f"Successfully saved AI-enriched data to {output_file}")
        
        # Sneak peek at the results
        preview = processed_df[['ticker', 'title', 'sentiment_label', 'sentiment_score']].head()
        logger.info(f"Data Preview:\n{preview}")
        
        # Verify embedding dimension (MiniLM should be 384)
        sample_vector = json.loads(processed_df.iloc[0]['embedding'])
        logger.info(f"Vector embedding dimension verified: {len(sample_vector)}")
    else:
        logger.error("No data to process.")
