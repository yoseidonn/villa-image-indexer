# Villa Image Indexer

Analyze and organize villa property images into a searchable media database for social media content generation.

## Quick Start

```bash
# 1. Set your API key
export VILLA_OPENAI_API_KEY="sk-..."

# Or use Gemini:
export VILLA_GEMINI_API_KEY="..."

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the full pipeline
./run_all.sh

# Or test with just 10 images first:
./run_all.sh --limit 10 --provider gemini
```

## Architecture

### Phase 1 — Vision Analysis (`index_phase1.py`)

Scans all images and calls GPT-4.1 Mini (or Gemini 2.5 Flash) vision API to produce structured JSON for each image:

- **Description**: Factual, architectural description (no marketing language)
- **Room classification**: Pool, Bedroom, Kitchen, Exterior, etc. (15 allowed values)
- **Scene analysis**: Time of day, weather, lighting, camera angle
- **Feature extraction**: Objects, architectural style, dominant colors, mood
- **Quality scoring**: 0-10 for sharpness, exposure, composition, lighting, resolution
- **Social media scoring**: 0-10 for Instagram/Facebook suitability
- **Duplicate detection**: Probability estimate for near-duplicates
- **Villa guessing**: Infers villa membership from visual cues
- **Marketing tags**: Feature and audience tags (no captions generated)

### Phase 2 — Database Building (`index_phase2.py`)

Post-processes Phase 1 output:

- **CLIP embeddings**: Vector representations for semantic search
- **Similarity clustering**: DBSCAN groups near-duplicates into clusters
- **Best-per-cluster**: Picks highest social media score from each cluster
- **Villa grouping**: Uses folder structure + AI guesses to group by property
- **Searchable database**: JSON document store with all metadata + embeddings

### Search Tool (`search.py`)

Query the database with flexible filters:

```bash
# Best pool images for social media
python search.py --room Pool --min-social 8 --limit 10

# Romantic sunset exterior shots
python search.py --tags "sunset,romantic" --room Exterior

# Deduplicated best-of-each-cluster
python search.py --best-per-cluster --min-quality 7

# Export for content planning
python search.py --room Bedroom --min-social 8 --export-csv bedroom_shots.csv

# Show stats
python search.py --stats --list-tags --list-rooms
```

## Configuration

Edit `config.py` to customize:

| Setting | Default | Description |
|---------|---------|-------------|
| `PROVIDER` | `openai` | `openai`, `gemini`, or `anthropic` |
| `MODELS["openai"]` | `gpt-4.1-mini` | Vision model for GPT |
| `MODELS["gemini"]` | `gemini-2.5-flash` | Vision model for Gemini |
| `REQUESTS_PER_MINUTE` | `30` | API rate limit |
| `MAX_IMAGE_DIMENSION` | `1568` | Resize images before sending |
| `CLIP_MODEL` | `ViT-B/32` | CLIP model variant |
| `CLUSTER_EPS` | `0.25` | DBSCAN clustering tightness |

## Output Files

| File | Description |
|------|-------------|
| `output/villa_index.json` | Phase 1: All image analyses |
| `output/searchable_database.json` | Phase 2: Full searchable DB |
| `output/best_per_cluster.json` | Best image from each cluster |
| `output/clusters.json` | Cluster groupings |
| `output/embeddings.npy` | CLIP embedding vectors |
| `output/index_report.md` | Text summary report |
| `output/index_report.html` | Visual HTML gallery report |

## Resuming

If processing is interrupted, resume from the checkpoint:

```bash
./run_all.sh --resume
```

## API Costs (Approximate)

| Model | Per 1000 images | 3,644 images |
|-------|----------------|--------------|
| GPT-4.1 Mini | ~$1.50 | ~$5.50 |
| Gemini 2.5 Flash | ~$0.50 | ~$1.80 |

## Requirements

- Python 3.10+
- OpenAI API key (or Gemini API key)
- ~2GB RAM for CLIP embeddings
- CUDA GPU optional (CPU fallback works, slower for CLIP)
