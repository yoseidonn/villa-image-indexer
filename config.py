"""
Configuration for the Villa Image Indexer.
Set your API keys here or via environment variables.
"""

import os
from dataclasses import dataclass, field
from typing import Literal

# ── API Configuration ──────────────────────────────────────────────
# Set these via environment variables or edit directly:
#   export VILLA_OPENAI_API_KEY="sk-..."
#   export VILLA_GEMINI_API_KEY="..."
#   export VILLA_ANTHROPIC_API_KEY="sk-ant-..."

OPENAI_API_KEY = os.environ.get("VILLA_OPENAI_API_KEY", os.environ.get("OPENAI_API_KEY", ""))
GEMINI_API_KEY = os.environ.get("VILLA_GEMINI_API_KEY", os.environ.get("GEMINI_API_KEY", ""))
ANTHROPIC_API_KEY = os.environ.get("VILLA_ANTHROPIC_API_KEY", os.environ.get("ANTHROPIC_API_KEY", ""))

# ── Model Selection ─────────────────────────────────────────────────
Provider = Literal["openai", "gemini", "anthropic"]

# Choose your vision model provider
PROVIDER: Provider = "openai"

# Model names per provider
MODELS: dict[Provider, str] = {
    "openai": "gpt-4.1-mini",          # GPT-4.1 Mini — vision-capable, cost effective
    "gemini": "gemini-2.5-flash",      # Gemini 2.5 Flash — best price/performance
    "anthropic": "claude-haiku-4-5",   # Claude Haiku 4.5 — also vision-capable
}

# ── Processing Configuration ────────────────────────────────────────
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".bmp", ".tiff"}

# Max images per API call (batch processing can speed things up)
MAX_IMAGES_PER_BATCH = 1  # One at a time for detailed analysis

# Rate limiting
REQUESTS_PER_MINUTE = 30   # Conservative for GPT-4.1 Mini
MAX_RETRIES = 3
RETRY_DELAY_SECONDS = 5

# Image resizing before sending to API (reduces cost & latency)
MAX_IMAGE_DIMENSION = 1568  # Max pixels on longest side

# ── Output Configuration ────────────────────────────────────────────
OUTPUT_DIR = "./output"
INDEX_FILE = "villa_index.json"
CLUSTERS_FILE = "clusters.json"
EMBEDDINGS_FILE = "embeddings.npy"
REPORT_FILE = "index_report.html"

# ── CLIP Configuration ──────────────────────────────────────────────
CLIP_MODEL = "ViT-B/32"
EMBEDDING_BATCH_SIZE = 32
CLUSTER_EPS = 0.25         # DBSCAN epsilon — lower = tighter clusters
CLUSTER_MIN_SAMPLES = 2    # Minimum images to form a cluster

# ── Room Types (allowed values only) ────────────────────────────────
ROOM_TYPES = [
    "Exterior",
    "Pool",
    "Living Room",
    "Kitchen",
    "Dining Room",
    "Bedroom",
    "Bathroom",
    "Terrace",
    "Garden",
    "Balcony",
    "Sea View",
    "Mountain View",
    "Aerial",
    "Amenities",
    "Unknown",
]

# ── Marketing Tags Vocabulary ───────────────────────────────────────
MARKETING_TAG_VOCABULARY = [
    "luxury", "family", "honeymoon", "weekend getaway", "summer",
    "sea view", "private pool", "sunset", "romantic", "modern",
    "peaceful", "nature", "mountain view", "cozy", "spacious",
    "minimalist", "traditional", "bohemian", "mediterranean",
    "infinity pool", "jacuzzi", "garden", "terrace", "balcony",
    "outdoor dining", "bbq", "fireplace", "sauna", "gym",
    "pet friendly", "eco friendly", "winter sun", "spring",
    "autumn", "golden hour", "blue hour", "night", "daytime",
    "architectural", "interior design", "landscape", "beach",
    "walking distance", "secluded", "panoramic view", "couples",
    "friends", "solo travel", "remote work", "photography",
]
