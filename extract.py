import feedparser
import pandas as pd
from bs4 import BeautifulSoup
from datetime import datetime
import os
import logging
import json  
import time  

import hashlib
from typing import Optional, List
from pydantic import BaseModel, HttpUrl, ValidationError, model_validator

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger=logging.getLogger(__name__)

class ArticleSchema(BaseModel):
    id: Optional[str] = None
    ticker: str
    article_id: str
    title: str
    url: HttpUrl
    content: str
    published_at: Optional[datetime] = None
    source: str
    language: str
    content_hash: Optional[str] = None # Make it optional during input

    @model_validator(mode='after')
    def compute_hash(self) -> 'ArticleSchema':
        # Automatically generate the hash using the validated title and content
        hash_string = f"{self.title}-{self.content}".encode('utf-8')
        self.content_hash = hashlib.sha256(hash_string).hexdigest()
        url_string = str(self.url).encode('utf-8')
        self.id = hashlib.sha256(url_string).hexdigest()
        return self

def clean_html(raw_html: str) -> str:
    """Removes HTML tags from the RSS summary/description."""
    if not raw_html:
        return ""
    soup = BeautifulSoup(raw_html, "html.parser")
    return soup.get_text(strip=True)

def parse_date(entry) -> Optional[datetime]:
    """Extracts and formats the published date."""
    if hasattr(entry, "published_parsed") and entry.published_parsed:
        return datetime(*entry.published_parsed[:6])
    return None

def generate_content_hash(title: str, content: str) -> str:
    """
    Creates a SHA-256 hash based on the title and content.
    This guarantees deduplication even if URLs change (e.g., tracking parameters).
    """
    hash_string = f"{title}-{content}".encode('utf-8')
    return hashlib.sha256(hash_string).hexdigest()

def save_bronze_layer(ticker: str, raw_data: list):
    """Saves raw API data exactly as it comes in (Simulating an S3 Bucket)."""
    today_str = datetime.now().strftime('%Y-%m-%d')
    bronze_dir = os.path.join("data", "raw", today_str)
    os.makedirs(bronze_dir, exist_ok=True)
    
    file_path = os.path.join(bronze_dir, f"{ticker}_raw.json")
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(raw_data, f, default=str, indent=4)
    logger.info(f"Bronze layer saved: {file_path}")


def fetch_financial_news(tickers):
    """
    Fetches news for a list of stock tickers from Yahoo Finance RSS.
    """
    print(f"Fetching news for the following: {', '.join(tickers)}...")
    all_articles =[]
    for ticker in tickers:
        rss_url = f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={ticker}"
        max_retries = 3
        attempt = 0
        feed = None
        while attempt < max_retries:
            try:
                feed = feedparser.parse(rss_url)
                if feed.entries:
                    break
            except Exception as e:
                logger.warning(f"Attempt {attempt + 1} failed for {ticker}: {e}")
            attempt += 1
            time.sleep(2) 

        if not feed or not feed.entries:
            logger.warning(f"Skipping {ticker}, no data fetched.")
            continue
        save_bronze_layer(ticker, feed.entries)
        
        for entry in feed.entries:
            clean_summary = clean_html(entry.summary)
            if len(clean_summary) < 20:
                continue
            title = entry.get("title", "")
            content_hash = generate_content_hash(title, clean_summary)

            rawarticle = {
                "ticker": ticker,
                "article_id": entry.get("id", entry.get("link", "")),
                "title": entry.get("title", ""),
                "url": entry.get("link", ""),
                "content": clean_summary,
                "published_at": parse_date(entry),
                "source": "Yahoo Finance",
                "language": feed.feed.get("language", "en-US")
            }

            try:
                validated_article = ArticleSchema(**rawarticle)
                all_articles.append(validated_article.model_dump())
                
            except ValidationError as e:
                logger.warning(f"Validation failed for article '{title}': {e}")
                continue
        time.sleep(1)
    df = pd.DataFrame(all_articles)
    if not df.empty:
        initial_count = len(df)
        df = df.drop_duplicates(subset=['id'])
        final_count = len(df)
        
        logger.info(f"Extracted {initial_count} articles. Deduplicated to {final_count} unique articles.")

    else:
        logger.warning("No articles found.")
        
    return df

if __name__ == "__main__":
    target_tickers = ['AAPL', 'TSLA', 'NVDA', 'JPM', 'XOM'] 
    news_df = fetch_financial_news(target_tickers)
    if not news_df.empty:
        news_df['url'] = news_df['url'].astype(str)        
        logger.info(f"Data Preview:\n{news_df.head()}")
        folder_name = "news_data"
        os.makedirs(folder_name, exist_ok=True)
        file_path = os.path.join(folder_name, "staging_news_data.csv")
        news_df.to_csv(file_path, index=False)
        logger.info(f"Successfully saved pipeline staging data to {file_path}")
    else:
        logger.error("Pipeline failed: DataFrame is empty.")
