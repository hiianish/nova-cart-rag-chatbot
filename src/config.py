import os
from dotenv import load_dotenv

load_dotenv()

DATA_DIR = os.getenv("DATA_DIR", "data")
TEXT_FIELD = os.getenv("TEXT_FIELD", "text")

METADATA_FIELDS = [
    "warehouse_id",
    "product_id",
    "source_type",
    "source_file",
    "order_id",
    "customer_id",
    "product_id",
    "product_name",
    "order_date",
    "warehouse_id",
    "quantity",
    "amount_usd"
    "shipment_id",
    "dispatch_date",
    "arrival_date",
    "delay_days",
    "condition_flag",
    "notes"
]

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))       
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "120"))

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "chroma_db")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "novacart_docs")
DISTANCE_METRIC = os.getenv("DISTANCE_METRIC", "cosine")  

EMBED_BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "64"))
HF_TOKEN = os.getenv("HF_TOKEN")
