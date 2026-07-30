"""
Villa Image Indexer — Phase 2: Clustering & Searchable Database

Takes the Phase 1 JSON output and:
  1. Builds text fingerprints from AI descriptions via TF-IDF
  2. Clusters similar images to identify duplicates/near-duplicates
  3. Guesses villa membership groups based on folder names
  4. Builds a searchable document database
  5. Picks the best image from each cluster

No model downloads. No GPU needed. Runs on CPU in seconds.

Usage:
    python3 index_phase2.py
    python3 index_phase2.py --index-file output/villa_index.json
    python3 index_phase2.py --cluster-eps 0.3 --cluster-min-samples 3
"""

import argparse
import os
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import orjson
from sklearn.cluster import DBSCAN
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from tqdm import tqdm

import config


# ── Text-based fingerprinting ──────────────────────────────────────


def build_text_fingerprints(results: list[dict]) -> np.ndarray:
    """
    Build TF-IDF vectors from the AI-generated descriptions, room, tags,
    and other text fields. No pixel-level model needed — the AI already
    described each photo in detail, so similar descriptions = similar photos.
    """
    # Combine relevant text fields into one "document" per image
    documents = []
    for r in results:
        parts = [
            r.get("description", ""),
            r.get("room", ""),
            r.get("scene_type", ""),
            r.get("time_of_day", ""),
            r.get("architectural_style", ""),
            " ".join(r.get("mood", [])),
            " ".join(r.get("marketing_tags", [])),
            " ".join(r.get("contains", [])),
            r.get("lighting", ""),
            r.get("weather", ""),
        ]
        doc = " ".join(p for p in parts if p)
        documents.append(doc)

    # TF-IDF: frequent words that appear only in some docs get higher weight
    print(f"Building TF-IDF vectors from {len(documents)} text descriptions...")
    vectorizer = TfidfVectorizer(
        max_features=5000,       # Enough to capture villa-specific vocabulary
        ngram_range=(1, 2),      # Single words + word pairs (e.g. "infinity pool")
        stop_words="english",
        sublinear_tf=True,       # log(tf) dampens repeated words
    )
    tfidf_matrix = vectorizer.fit_transform(documents)

    # Normalize to unit vectors so cosine distance works properly
    embeddings = normalize(tfidf_matrix, norm="l2")

    print(f"   TF-IDF matrix: {embeddings.shape[0]} docs × {embeddings.shape[1]} features")
    return embeddings


# ── Clustering ──────────────────────────────────────────────────────


def cluster_similar_images(
    embeddings: np.ndarray,
    eps: float = config.CLUSTER_EPS,
    min_samples: int = config.CLUSTER_MIN_SAMPLES,
) -> np.ndarray:
    """Cluster embeddings using DBSCAN. Returns cluster labels (-1 = noise)."""
    print(f"Clustering with DBSCAN (eps={eps}, min_samples={min_samples}, metric=cosine)...")

    clusterer = DBSCAN(eps=eps, min_samples=min_samples, metric="cosine", n_jobs=-1)
    labels = clusterer.fit_predict(embeddings)

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = int(np.sum(labels == -1))

    print(f"   Found {n_clusters} clusters, {n_noise} unique images (no near-duplicates)")

    if n_clusters > 0:
        cluster_sizes = defaultdict(int)
        for label in labels:
            if label != -1:
                cluster_sizes[label] += 1
        sizes = sorted(cluster_sizes.values(), reverse=True)
        print(f"   Cluster sizes: min={min(sizes)}, max={max(sizes)}, avg={np.mean(sizes):.1f}")

        # Show top clusters with example descriptions
        print(f"   Top clusters:")
        cluster_examples = defaultdict(list)
        for i, label in enumerate(labels):
            if label != -1:
                cluster_examples[label].append(i)
        for label in sorted(cluster_examples, key=lambda k: len(cluster_examples[k]), reverse=True)[:5]:
            indices = cluster_examples[label][:3]
            # Find the results via a back-reference (we pass them in main)
            print(f"     Cluster {label}: {len(cluster_examples[label])} images")

    return labels


# ── Villa Grouping ──────────────────────────────────────────────────


def guess_villa_groups(results: list[dict]) -> tuple[dict[str, int], dict[str, int]]:
    """Assign villa groups based on folder names (1 folder = 1 villa)."""
    folder_to_images = defaultdict(list)
    for r in results:
        folder = r.get("folder_name", "unknown")
        folder_to_images[folder].append(r)

    folder_groups = {}
    for group_id, folder in enumerate(sorted(folder_to_images.keys())):
        folder_groups[folder] = group_id

    villa_groups = {}
    for r in results:
        image_id = r.get("image_id", "")
        folder = r.get("folder_name", "unknown")
        villa_groups[image_id] = folder_groups.get(folder, -1)

    print(f"Villa groups identified: {len(folder_groups)} (based on {len(folder_to_images)} folders)")

    return villa_groups, folder_groups


# ── Searchable Database ─────────────────────────────────────────────


def build_searchable_database(
    results: list[dict],
    cluster_labels: np.ndarray,
    villa_groups: dict[str, int],
) -> list[dict]:
    """Build the final searchable database, one document per image."""
    database = []

    for i, r in enumerate(results):
        image_id = r.get("image_id", f"img_{i}")

        doc = {
            "image_id": image_id,
            "file_path": r.get("file_path", ""),
            "folder_name": r.get("folder_name", ""),
            "villa_group": villa_groups.get(image_id, -1),
            "cluster_id": int(cluster_labels[i]) if i < len(cluster_labels) else -1,

            # Key search fields
            "room": r.get("room", "Unknown"),
            "quality_score": r.get("quality_score", 0),
            "social_media_score": r.get("social_media_score", 0),
            "marketing_tags": r.get("marketing_tags", []),
            "time_of_day": r.get("time_of_day", "unknown"),
            "orientation": r.get("orientation", "unknown"),
            "description": r.get("description", ""),

            # Detailed metadata
            "scene_type": r.get("scene_type", ""),
            "camera_angle": r.get("camera_angle", ""),
            "lighting": r.get("lighting", ""),
            "weather": r.get("weather", ""),
            "contains": r.get("contains", []),
            "architectural_style": r.get("architectural_style", ""),
            "dominant_colors": r.get("dominant_colors", []),
            "mood": r.get("mood", []),
            "guest_type": r.get("guest_type", []),
            "duplicate_probability": r.get("duplicate_probability", 0),

            # File info
            "width": r.get("width", 0),
            "height": r.get("height", 0),
            "file_size_bytes": r.get("file_size_bytes", 0),
            "format": r.get("format", ""),

            # Analysis metadata
            "analyzed_at": r.get("analyzed_at", ""),
            "villa_guess": r.get("villa_guess", ""),
            "provider": r.get("provider", ""),
            "model": r.get("model", ""),
        }

        database.append(doc)

    return database


# ── Best-of-Cluster Selection ──────────────────────────────────────


def select_best_per_cluster(database: list[dict]) -> list[dict]:
    """
    For each cluster, keep only the image with highest social_media_score.
    Unique images (cluster_id = -1) are all kept.
    This eliminates near-duplicates while preserving one-offs.
    """
    cluster_best = {}

    for doc in database:
        cid = doc["cluster_id"]
        score = doc["social_media_score"]

        if cid == -1:
            cluster_best[f"unique_{doc['image_id']}"] = doc
        elif cid not in cluster_best or score > cluster_best[cid]["social_media_score"]:
            cluster_best[cid] = doc

    return list(cluster_best.values())


# ── Reports ─────────────────────────────────────────────────────────


def generate_summary_report(database: list[dict], output_path: Path):
    """Generate a Markdown summary of the index."""
    lines = [
        "# Villa Image Index — Summary Report",
        f"Generated: {datetime.now().isoformat()}",
        "",
        f"**Total images indexed:** {len(database)}",
        "",
    ]

    # Room distribution
    room_counts = defaultdict(int)
    for doc in database:
        room_counts[doc["room"]] += 1
    lines.append("## Room Distribution")
    lines.append("| Room | Count |")
    lines.append("|------|-------|")
    for room, count in sorted(room_counts.items(), key=lambda x: -x[1]):
        lines.append(f"| {room} | {count} |")
    lines.append("")

    # Villa groups
    villa_counts = defaultdict(int)
    for doc in database:
        villa_counts[f"Group {doc['villa_group']} ({doc['folder_name']})"] += 1
    lines.append("## Villa Groups")
    lines.append("| Villa Group | Images |")
    lines.append("|-------------|--------|")
    for vg, count in sorted(villa_counts.items(), key=lambda x: -x[1]):
        lines.append(f"| {vg} | {count} |")
    lines.append("")

    # Quality stats
    quality_scores = [doc["quality_score"] for doc in database]
    social_scores = [doc["social_media_score"] for doc in database]
    lines.append("## Quality Statistics")
    lines.append(f"- **Quality Score:** min={min(quality_scores):.1f}, "
                 f"max={max(quality_scores):.1f}, "
                 f"mean={np.mean(quality_scores):.1f}, "
                 f"median={np.median(quality_scores):.1f}")
    lines.append(f"- **Social Media Score:** min={min(social_scores):.1f}, "
                 f"max={max(social_scores):.1f}, "
                 f"mean={np.mean(social_scores):.1f}, "
                 f"median={np.median(social_scores):.1f}")
    lines.append("")

    # Top tags
    tag_counts = defaultdict(int)
    for doc in database:
        for tag in doc.get("marketing_tags", []):
            tag_counts[tag] += 1
    lines.append("## Top 30 Marketing Tags")
    lines.append("| Tag | Count |")
    lines.append("|-----|-------|")
    for tag, count in sorted(tag_counts.items(), key=lambda x: -x[1])[:30]:
        lines.append(f"| {tag} | {count} |")
    lines.append("")

    # Top images
    lines.append("## Top 20 Images for Social Media")
    lines.append("| # | Image ID | Room | Score | Folder |")
    lines.append("|---|----------|------|-------|--------|")
    sorted_by_social = sorted(database, key=lambda d: d["social_media_score"], reverse=True)
    for i, doc in enumerate(sorted_by_social[:20]):
        lines.append(
            f"| {i+1} | {doc['image_id'][:50]} | {doc['room']} | "
            f"{doc['social_media_score']:.1f} | {doc['folder_name'][:30]} |"
        )
    lines.append("")

    # Cluster summary
    cluster_counts = defaultdict(int)
    for doc in database:
        cluster_counts[doc["cluster_id"]] += 1
    n_clusters = len([c for c in cluster_counts if c != -1])
    n_unique = cluster_counts.get(-1, 0)
    n_in_clusters = sum(v for k, v in cluster_counts.items() if k != -1)
    lines.append("## Cluster Summary")
    lines.append(f"- **Clusters (similar image groups):** {n_clusters}")
    lines.append(f"- **Unique images (no near-duplicates):** {n_unique}")
    lines.append(f"- **Total images in clusters:** {n_in_clusters}")
    lines.append(f"- **Method:** TF-IDF on AI descriptions (no model download)")
    lines.append("")

    output_path.write_text("\n".join(lines))
    print(f"Report saved to {output_path}")


def generate_html_report(database: list[dict], output_path: Path):
    """Generate a visual HTML report."""
    total = len(database)
    avg_quality = np.mean([d["quality_score"] for d in database])
    avg_social = np.mean([d["social_media_score"] for d in database])
    n_rooms = len(set(d["room"] for d in database))
    n_villas = len(set(d["villa_group"] for d in database))

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Villa Image Index — Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        max-width: 1400px; margin: 0 auto; padding: 20px;
        background: #f8f9fa; color: #1a1a2e; }}
  h1 {{ color: #16213e; border-bottom: 3px solid #0f3460; padding-bottom: 10px; }}
  h2 {{ color: #0f3460; margin-top: 30px; }}
  .stats {{ display: flex; gap: 20px; flex-wrap: wrap; margin: 20px 0; }}
  .stat-card {{ background: white; border-radius: 12px; padding: 20px;
               box-shadow: 0 2px 8px rgba(0,0,0,0.1); flex: 1; min-width: 150px; text-align: center; }}
  .stat-card .value {{ font-size: 2.5em; font-weight: bold; color: #0f3460; }}
  .stat-card .label {{ color: #666; font-size: 0.9em; }}
  .gallery {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(280px, 1fr)); gap: 20px; }}
  .card {{ background: white; border-radius: 12px; overflow: hidden;
          box-shadow: 0 2px 8px rgba(0,0,0,0.1); }}
  .card img {{ width: 100%; height: 200px; object-fit: cover; }}
  .card-body {{ padding: 15px; }}
  .tag {{ display: inline-block; background: #e8f0fe; color: #1a73e8;
          padding: 2px 8px; border-radius: 4px; font-size: 0.8em; margin: 2px; }}
  .score-high {{ color: #0d7c3e; }}
  .score-mid {{ color: #e09f00; }}
  .score-low {{ color: #d93025; }}
  table {{ width: 100%; border-collapse: collapse; background: white;
          border-radius: 8px; overflow: hidden; box-shadow: 0 2px 4px rgba(0,0,0,0.05); }}
  th, td {{ padding: 10px 15px; text-align: left; }}
  th {{ background: #0f3460; color: white; }}
  tr:nth-child(even) {{ background: #f8f9fa; }}
</style>
</head>
<body>
<h1>Villa Image Index — Report</h1>
<div class="stats">
  <div class="stat-card"><div class="value">{total}</div><div class="label">Images Indexed</div></div>
  <div class="stat-card"><div class="value">{avg_quality:.1f}</div><div class="label">Avg Quality</div></div>
  <div class="stat-card"><div class="value">{avg_social:.1f}</div><div class="label">Avg Social Score</div></div>
  <div class="stat-card"><div class="value">{n_rooms}</div><div class="label">Room Types</div></div>
  <div class="stat-card"><div class="value">{n_villas}</div><div class="label">Villa Groups</div></div>
</div>
"""

    # Top images gallery
    html += "<h2>Top 24 Images for Social Media</h2><div class='gallery'>\n"
    for doc in sorted(database, key=lambda d: d["social_media_score"], reverse=True)[:24]:
        score = doc["social_media_score"]
        score_class = "score-high" if score >= 8 else "score-mid" if score >= 5 else "score-low"
        tags_html = " ".join(f'<span class="tag">{t}</span>' for t in doc.get("marketing_tags", [])[:6])
        html += f"""
<div class="card">
  <img src="file://{doc['file_path']}" loading="lazy" onerror="this.style.display='none'">
  <div class="card-body">
    <h3>{doc['room']} — <span class="score {score_class}">{score:.1f}</span></h3>
    <p style="font-size:0.85em;color:#555;">{doc['description'][:120]}...</p>
    <div>{tags_html}</div>
    <p style="font-size:0.75em;color:#888;">{doc['folder_name']} | {doc['time_of_day']}</p>
  </div>
</div>"""
    html += "\n</div>\n"

    # Room distribution
    html += "<h2>Room Distribution</h2><table><tr><th>Room</th><th>Count</th><th>Avg Quality</th><th>Avg Social</th></tr>\n"
    room_data = defaultdict(list)
    for d in database:
        room_data[d["room"]].append(d)
    for room, docs in sorted(room_data.items(), key=lambda x: -len(x[1])):
        avg_q = np.mean([d["quality_score"] for d in docs])
        avg_s = np.mean([d["social_media_score"] for d in docs])
        html += f"<tr><td>{room}</td><td>{len(docs)}</td><td>{avg_q:.1f}</td><td>{avg_s:.1f}</td></tr>\n"
    html += "</table>\n"

    html += "</body></html>"

    output_path.write_text(html)
    print(f"HTML report saved to {output_path}")


# ── Main ────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="Villa Image Indexer — Phase 2 (TF-IDF based)")
    parser.add_argument("--index-file", default="./output/villa_index.json",
                        help="Path to Phase 1 JSON index file")
    parser.add_argument("--output-dir", default="./output",
                        help="Directory for output files")
    parser.add_argument("--cluster-eps", type=float, default=config.CLUSTER_EPS,
                        help=f"DBSCAN epsilon — lower = tighter clusters (default: {config.CLUSTER_EPS})")
    parser.add_argument("--cluster-min-samples", type=int, default=config.CLUSTER_MIN_SAMPLES,
                        help=f"Min images to form a cluster (default: {config.CLUSTER_MIN_SAMPLES})")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    index_path = Path(args.index_file)
    tmp_path = index_path.with_suffix(".json.tmp")

    # Prefer the live .tmp file if it's newer (Phase 1 is still running)
    if tmp_path.exists():
        tmp_mtime = tmp_path.stat().st_mtime
        main_mtime = index_path.stat().st_mtime if index_path.exists() else 0
        if tmp_mtime > main_mtime:
            index_path = tmp_path
            print("(using live .tmp file — Phase 1 still running)")

    if not index_path.exists():
        print(f"Index file not found: {index_path}")
        print("  Run index_phase1.py first.")
        sys.exit(1)

    # Load Phase 1 results
    print(f"Loading index: {index_path}")
    with open(index_path, "rb") as f:
        results = orjson.loads(f.read())
    print(f"  {len(results)} images loaded")
    print()

    # Step 1: Build text fingerprints (no model, no GPU, instant)
    embeddings = build_text_fingerprints(results)

    # Step 2: Cluster similar images
    cluster_labels = cluster_similar_images(
        embeddings,
        eps=args.cluster_eps,
        min_samples=args.cluster_min_samples,
    )

    # Save clusters summary
    cluster_summary = defaultdict(list)
    for i, label in enumerate(cluster_labels):
        if label != -1:
            cluster_summary[int(label)].append({
                "image_id": results[i].get("image_id", f"img_{i}"),
                "file_path": results[i].get("file_path", ""),
                "description": results[i].get("description", "")[:120],
                "room": results[i].get("room", ""),
                "social_media_score": results[i].get("social_media_score", 0),
            })

    clusters_path = output_dir / config.CLUSTERS_FILE
    sorted_summary = {
        str(k): sorted(v, key=lambda x: x["social_media_score"], reverse=True)
        for k, v in cluster_summary.items()
    }
    with open(clusters_path, "wb") as f:
        f.write(orjson.dumps(sorted_summary, option=orjson.OPT_INDENT_2))
    print(f"Clusters saved to {clusters_path}")

    # Step 3: Assign villa groups
    villa_groups, folder_groups = guess_villa_groups(results)

    # Step 4: Build searchable database (no embeddings in DB — smaller file)
    print("Building searchable database...")
    database = build_searchable_database(results, cluster_labels, villa_groups)

    db_path = output_dir / "searchable_database.json"
    with open(db_path, "wb") as f:
        f.write(orjson.dumps(database, option=orjson.OPT_INDENT_2))
    db_size_mb = db_path.stat().st_size / 1024 / 1024
    print(f"Searchable database saved to {db_path} ({db_size_mb:.1f} MB)")

    # Step 5: Best-of-cluster selection (deduplicated set)
    best_images = select_best_per_cluster(database)
    best_path = output_dir / "best_per_cluster.json"
    with open(best_path, "wb") as f:
        f.write(orjson.dumps(best_images, option=orjson.OPT_INDENT_2))
    n_in_clusters = sum(1 for d in best_images if not str(d.get("image_id", "")).startswith("unique_"))
    n_unique = sum(1 for d in best_images if str(d.get("image_id", "")).startswith("unique_"))
    print(f"Best-per-cluster selection: {len(best_images)} images "
          f"({n_in_clusters} from clusters + {n_unique} unique) → {best_path}")

    # Step 6: Reports
    generate_summary_report(database, output_dir / config.REPORT_FILE.replace(".html", ".md"))
    generate_html_report(database, output_dir / config.REPORT_FILE)

    # Quick summary
    n_clusters = len([c for c in set(cluster_labels) if c != -1])
    print()
    print("=" * 60)
    print("Phase 2 complete!")
    print(f"  {len(database)} documents in searchable database")
    print(f"  {len(folder_groups)} villa groups")
    print(f"  {n_clusters} similarity clusters")
    print(f"  {len(best_images)} images after deduplication")
    print(f"  Method: TF-IDF on AI descriptions (no model download, no GPU)")
    print(f"  Reports in {output_dir}/")


if __name__ == "__main__":
    main()
