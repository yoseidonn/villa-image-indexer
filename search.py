"""
Villa Image Indexer — Search Tool

Query the searchable database for images matching criteria.

Usage:
    python search.py --room "Pool" --min-quality 8 --min-social 9 --limit 10
    python search.py --tags "luxury,sunset,sea view" --room "Exterior"
    python search.py --villa 3 --room "Bedroom"
    python search.py --mood "romantic,peaceful" --time "golden_hour"
    python search.py --best-per-cluster  # Only show best from each cluster
    python search.py --export-csv results.csv --room "Pool" --min-social 8
"""

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Optional

import orjson


def load_database(db_path: str) -> list[dict]:
    """Load the searchable database."""
    with open(db_path, "rb") as f:
        return orjson.loads(f.read())


def filter_database(
    database: list[dict],
    *,
    room: Optional[str] = None,
    villa_group: Optional[int] = None,
    folder: Optional[str] = None,
    tags: Optional[list[str]] = None,
    tags_mode: str = "any",  # "any" or "all"
    mood: Optional[list[str]] = None,
    time_of_day: Optional[str] = None,
    scene_type: Optional[str] = None,
    orientation: Optional[str] = None,
    min_quality: Optional[float] = None,
    max_quality: Optional[float] = None,
    min_social: Optional[float] = None,
    max_social: Optional[float] = None,
    min_duplicate_prob: Optional[float] = None,
    max_duplicate_prob: Optional[float] = None,
    contains: Optional[list[str]] = None,
    architectural_style: Optional[str] = None,
    guest_type: Optional[str] = None,
    best_per_cluster: bool = False,
    exclude_noise: bool = False,
    limit: Optional[int] = None,
    sort_by: str = "social_media_score",
) -> list[dict]:
    """Filter the database with multiple criteria."""
    results = database

    if room:
        results = [d for d in results if d.get("room", "").lower() == room.lower()]

    if villa_group is not None:
        results = [d for d in results if d.get("villa_group") == villa_group]

    if folder:
        results = [d for d in results if folder.lower() in d.get("folder_name", "").lower()]

    if tags:
        if tags_mode == "all":
            results = [
                d for d in results
                if all(t.lower() in [x.lower() for x in d.get("marketing_tags", [])] for t in tags)
            ]
        else:
            results = [
                d for d in results
                if any(t.lower() in [x.lower() for x in d.get("marketing_tags", [])] for t in tags)
            ]

    if mood:
        results = [
            d for d in results
            if any(m.lower() in [x.lower() for x in d.get("mood", [])] for m in mood)
        ]

    if time_of_day:
        results = [d for d in results if d.get("time_of_day", "").lower() == time_of_day.lower()]

    if scene_type:
        results = [d for d in results if d.get("scene_type", "").lower() == scene_type.lower()]

    if orientation:
        results = [d for d in results if d.get("orientation", "").lower() == orientation.lower()]

    if min_quality is not None:
        results = [d for d in results if d.get("quality_score", 0) >= min_quality]

    if max_quality is not None:
        results = [d for d in results if d.get("quality_score", 0) <= max_quality]

    if min_social is not None:
        results = [d for d in results if d.get("social_media_score", 0) >= min_social]

    if max_social is not None:
        results = [d for d in results if d.get("social_media_score", 0) <= max_social]

    if min_duplicate_prob is not None:
        results = [d for d in results if d.get("duplicate_probability", 0) >= min_duplicate_prob]

    if max_duplicate_prob is not None:
        results = [d for d in results if d.get("duplicate_probability", 0) <= max_duplicate_prob]

    if contains:
        results = [
            d for d in results
            if any(c.lower() in " ".join(d.get("contains", [])).lower() for c in contains)
        ]

    if architectural_style:
        results = [
            d for d in results
            if d.get("architectural_style", "").lower() == architectural_style.lower()
        ]

    if guest_type:
        results = [
            d for d in results
            if guest_type.lower() in [g.lower() for g in d.get("guest_type", [])]
        ]

    if exclude_noise:
        results = [d for d in results if d.get("cluster_id", -1) != -1]

    if best_per_cluster:
        # Keep only highest social_media_score per cluster
        cluster_best = {}
        for d in results:
            cid = d.get("cluster_id", -1)
            if cid not in cluster_best or d.get("social_media_score", 0) > cluster_best[cid].get("social_media_score", 0):
                cluster_best[cid] = d
        results = list(cluster_best.values())

    # Sort
    reverse = sort_by not in ("duplicate_probability", "file_size_bytes")
    results.sort(key=lambda d: d.get(sort_by, 0), reverse=reverse)

    # Limit
    if limit and limit > 0:
        results = results[:limit]

    return results


def print_results(results: list[dict], detailed: bool = False):
    """Pretty-print search results."""
    if not results:
        print("No results found.")
        return

    for i, doc in enumerate(results):
        score = doc.get("social_media_score", 0)
        q = doc.get("quality_score", 0)
        score_bar = "⭐" * min(5, int(score / 2))

        print(f"\n{'─'*60}")
        print(f"#{i+1}  {score_bar}  Social: {score:.1f}  |  Quality: {q:.1f}")
        print(f"    Room: {doc.get('room', '?')}  |  Time: {doc.get('time_of_day', '?')}")
        print(f"    Villa Group: {doc.get('villa_group', '?')}  |  Folder: {doc.get('folder_name', '')}")
        print(f"    Tags: {', '.join(doc.get('marketing_tags', [])[:8])}")
        if detailed:
            print(f"    Description: {doc.get('description', '')}")
            print(f"    Contains: {', '.join(doc.get('contains', [])[:10])}")
            print(f"    Mood: {', '.join(doc.get('mood', []))}")
            print(f"    Colors: {', '.join(doc.get('dominant_colors', []))}")
            print(f"    File: {doc.get('file_path', '')}")
        print(f"    Cluster: {doc.get('cluster_id', -1)}  |  Orientation: {doc.get('orientation', '')}")


def export_csv(results: list[dict], csv_path: str):
    """Export results to CSV."""
    if not results:
        print("No results to export.")
        return

    fieldnames = [
        "image_id", "file_path", "folder_name", "villa_group", "cluster_id",
        "room", "scene_type", "time_of_day", "orientation",
        "quality_score", "social_media_score", "duplicate_probability",
        "description", "marketing_tags", "mood", "contains",
        "architectural_style", "dominant_colors", "guest_type",
        "lighting", "weather", "camera_angle",
    ]

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for doc in results:
            # Convert lists to strings for CSV
            row = dict(doc)
            for key in row:
                if isinstance(row[key], list):
                    row[key] = "; ".join(str(x) for x in row[key])
            writer.writerow(row)

    print(f"📊 Exported {len(results)} results to {csv_path}")


def main():
    parser = argparse.ArgumentParser(description="Search the Villa Image Index")

    # Database
    parser.add_argument("--db", default="./output/searchable_database.json", help="Path to searchable database")
    parser.add_argument("--list-rooms", action="store_true", help="List all room types found")
    parser.add_argument("--list-villas", action="store_true", help="List all villa groups")
    parser.add_argument("--list-tags", action="store_true", help="List top marketing tags")
    parser.add_argument("--stats", action="store_true", help="Show database statistics")

    # Filters
    parser.add_argument("--room", help="Filter by room type")
    parser.add_argument("--villa", type=int, help="Filter by villa group number")
    parser.add_argument("--folder", help="Filter by folder name (partial match)")
    parser.add_argument("--tags", help="Filter by marketing tags, comma-separated")
    parser.add_argument("--tags-mode", choices=["any", "all"], default="any", help="Match any or all tags")
    parser.add_argument("--mood", help="Filter by mood, comma-separated")
    parser.add_argument("--time", help="Filter by time of day")
    parser.add_argument("--scene", help="Filter by scene type")
    parser.add_argument("--orientation", help="Filter by orientation (landscape/portrait/square)")
    parser.add_argument("--min-quality", type=float, help="Minimum quality score")
    parser.add_argument("--max-quality", type=float, help="Maximum quality score")
    parser.add_argument("--min-social", type=float, help="Minimum social media score")
    parser.add_argument("--max-social", type=float, help="Maximum social media score")
    parser.add_argument("--contains", help="Filter by objects in image, comma-separated")
    parser.add_argument("--style", help="Filter by architectural style")
    parser.add_argument("--guest-type", help="Filter by guest type")
    parser.add_argument("--best-per-cluster", action="store_true", help="Only show best image per cluster")
    parser.add_argument("--exclude-noise", action="store_true", help="Exclude unclustered images")

    # Output
    parser.add_argument("--limit", type=int, default=20, help="Max results to show")
    parser.add_argument("--sort-by", default="social_media_score",
                        choices=["social_media_score", "quality_score", "duplicate_probability",
                                 "villa_group", "cluster_id", "file_size_bytes"])
    parser.add_argument("--detailed", action="store_true", help="Show detailed output")
    parser.add_argument("--export-csv", help="Export results to CSV file")
    parser.add_argument("--export-json", help="Export results to JSON file")

    args = parser.parse_args()

    # Load database
    if not os.path.exists(args.db):
        print(f"❌ Database not found: {args.db}")
        print("   Run index_phase1.py and index_phase2.py first.")
        sys.exit(1)

    database = load_database(args.db)

    # Info commands
    if args.list_rooms:
        rooms = sorted(set(d["room"] for d in database))
        counts = {r: sum(1 for d in database if d["room"] == r) for r in rooms}
        print("Room Types:")
        for r in rooms:
            print(f"  {r}: {counts[r]}")
        return

    if args.list_villas:
        villas = defaultdict(list)
        for d in database:
            villas[d["villa_group"]].append(d.get("folder_name", ""))
        print("Villa Groups:")
        for vg in sorted(villas):
            folders = set(villas[vg])
            count = len(villas[vg])
            print(f"  Group {vg}: {count} images — {', '.join(folders)}")
        return

    if args.list_tags:
        tag_counts = defaultdict(int)
        for d in database:
            for t in d.get("marketing_tags", []):
                tag_counts[t] += 1
        print("Top Marketing Tags:")
        for tag, count in sorted(tag_counts.items(), key=lambda x: -x[1])[:50]:
            bar = "█" * (count // 50)
            print(f"  {tag:30s} {count:5d} {bar}")
        return

    if args.stats:
        print(f"Total images: {len(database)}")
        print(f"Villa groups: {len(set(d['villa_group'] for d in database))}")
        print(f"Room types: {len(set(d['room'] for d in database))}")
        print(f"Avg quality: {sum(d['quality_score'] for d in database) / len(database):.1f}")
        print(f"Avg social: {sum(d['social_media_score'] for d in database) / len(database):.1f}")
        clusters = set(d["cluster_id"] for d in database)
        print(f"Clusters: {len([c for c in clusters if c != -1])}")
        print(f"Unique (noise): {sum(1 for d in database if d['cluster_id'] == -1)}")
        return

    # Search
    tags_list = [t.strip() for t in args.tags.split(",")] if args.tags else None
    mood_list = [m.strip() for m in args.mood.split(",")] if args.mood else None
    contains_list = [c.strip() for c in args.contains.split(",")] if args.contains else None

    results = filter_database(
        database,
        room=args.room,
        villa_group=args.villa,
        folder=args.folder,
        tags=tags_list,
        tags_mode=args.tags_mode,
        mood=mood_list,
        time_of_day=args.time,
        scene_type=args.scene,
        orientation=args.orientation,
        min_quality=args.min_quality,
        max_quality=args.max_quality,
        min_social=args.min_social,
        max_social=args.max_social,
        contains=contains_list,
        architectural_style=args.style,
        guest_type=args.guest_type,
        best_per_cluster=args.best_per_cluster,
        exclude_noise=args.exclude_noise,
        limit=args.limit,
        sort_by=args.sort_by,
    )

    print_results(results, detailed=args.detailed)

    if args.export_csv:
        export_csv(results, args.export_csv)

    if args.export_json:
        with open(args.export_json, "wb") as f:
            clean = [{k: v for k, v in d.items() if k != "embedding"} for d in results]
            f.write(orjson.dumps(clean, option=orjson.OPT_INDENT_2))
        print(f"📊 Exported {len(results)} results to {args.export_json}")


if __name__ == "__main__":
    main()
