#!/usr/bin/env python3
"""
make_video.py — One-shot villa reel generator.
Run it. It picks the best images from the database,
creates a vertical video with Ken Burns motion + crossfades.
No config needed. Everything is automatic.

Usage:
    python3 make_video.py                          # 12 images, 2.5s each → ~28s reel
    python3 make_video.py --count 8 --duration 2   # 8 images, 2s each
    python3 make_video.py --room Pool              # Pool shots only
"""

import argparse, os, shutil, subprocess, sys, tempfile, time
from pathlib import Path
import cv2, numpy as np, orjson

# ── Settings ─────────────────────────────────────────────────────
DB         = "./output/searchable_database.json"
OUT        = "./output/videos"
W, H       = 1080, 1920        # 9:16 vertical
FPS        = 30
FADE       = 0.5               # crossfade seconds

# Camera motion directions (pick randomly per image)
MOVES = [
    (0, 1, 1.00, 1.12),   # top → bottom zoom in
    (0, 0, 1.00, 1.15),   # top-left → zoom in
    (1, 0, 1.00, 1.12),   # right → zoom in
    (1, 1, 1.00, 1.10),   # bottom-right → zoom in
    (0.5, 0.5, 1.15, 1.0),# center zoom out
    (0, 0.5, 1.00, 1.12), # top → center
    (0.5, 0, 1.00, 1.10), # left → center
    (1, 0.5, 1.00, 1.08), # right → center
]
# ──────────────────────────────────────────────────────────────────

def load_db(path):
    with open(path, "rb") as f:
        return orjson.loads(f.read())


def pick_best(db, n, room=None, min_score=7.0):
    """Pick top N images, avoiding same-cluster duplicates."""
    db = sorted(db, key=lambda d: d["social_media_score"], reverse=True)
    seen_clusters, picks = set(), []
    for doc in db:
        if room and doc.get("room", "").lower() != room.lower():
            continue
        if doc.get("social_media_score", 0) < min_score:
            continue
        cid = doc.get("cluster_id", -1)
        if cid == -1 or cid not in seen_clusters:
            picks.append(doc)
            if cid != -1:
                seen_clusters.add(cid)
        if len(picks) >= n:
            break
    return picks


def load_image(path):
    """Load image, resize to fill 1080×1920, center-crop."""
    if not os.path.exists(path):
        return None
    img = cv2.imread(path)
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    scale = H / h
    nw = int(w * scale)
    img = cv2.resize(img, (nw, H))
    if nw > W:
        x0 = (nw - W) // 2
        img = img[:, x0:x0 + W]
    return img


def ken_burns(img, num_frames):
    """Smooth pan + zoom. Returns list of (H, W, 3) numpy frames."""
    h, w = img.shape[:2]
    cx0, cy0, z0, z1 = MOVES[hash(str(h * w + num_frames)) % len(MOVES)]
    frames = []
    for i in range(num_frames):
        t = i / max(num_frames - 1, 1)
        t = t * t * (3 - 2 * t)                  # ease in-out
        cx = cx0 * (1 - t) + 0.5 * t
        cy = cy0 * (1 - t) + 0.5 * t
        zoom = z0 * (1 - t) + z1 * t
        cw, ch = int(w / zoom), int(h / zoom)
        x0 = max(0, min(int((w - cw) * cx), w - cw))
        y0 = max(0, min(int((h - ch) * cy), h - ch))
        crop = img[y0:y0 + ch, x0:x0 + cw]
        frames.append(cv2.resize(crop, (W, H)))
    return frames


def frames_to_mp4(frames, path, fps=FPS):
    """Pipe raw frames to ffmpeg → H.264 MP4 segment."""
    proc = subprocess.Popen([
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", str(fps),
        "-i", "-", "-c:v", "libx264", "-preset", "fast",
        "-crf", "23", "-pix_fmt", "yuv420p", path,
    ], stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    for f in frames:
        proc.stdin.write(f.tobytes())
    proc.stdin.close()
    proc.wait()


def crossfade(segments, out_path, seg_dur, fade=FADE):
    """Concatenate N MP4 segments with xfade transitions via ffmpeg."""
    if len(segments) == 1:
        shutil.copy(segments[0], out_path)
        return

    inputs = [a for s in segments for a in ("-i", s)]
    filters = []
    for i in range(1, len(segments)):
        offset = i * seg_dur - i * fade
        if i == 1:
            filters.append(
                f"[0:v][1:v]xfade=transition=fade:duration={fade}:offset={offset}[v1]"
            )
        else:
            filters.append(
                f"[v{i-1}][{i}:v]xfade=transition=fade:duration={fade}:offset={offset}[v{i}]"
            )

    last = f"[v{len(segments) - 1}]"
    cmd = ["ffmpeg", "-y", *inputs, "-filter_complex", ";".join(filters),
           "-map", last, "-c:v", "libx264", "-preset", "fast",
           "-crf", "23", "-pix_fmt", "yuv420p", out_path]
    subprocess.run(cmd, stderr=subprocess.DEVNULL, check=True)


def main():
    p = argparse.ArgumentParser(description="One-shot villa reel generator")
    p.add_argument("--count", type=int, default=12)
    p.add_argument("--duration", type=float, default=2.5)
    p.add_argument("--room", default=None)
    p.add_argument("--min-score", type=float, default=7.0)
    p.add_argument("--db", default=DB)
    p.add_argument("--out-dir", default=OUT)
    args = p.parse_args()

    if not os.path.exists(args.db):
        sys.exit(f"No database at {args.db}. Run index_phase1.py + index_phase2.py first.")

    db = load_db(args.db)
    print(f"📂 {len(db)} images in database")

    images = pick_best(db, args.count, args.room, args.min_score)
    if len(images) < 2:
        sys.exit(f"Only {len(images)} images found. Lower --min-score or try a different --room.")

    print(f"🎬 Building reel from {len(images)} images ({args.duration}s each):")
    for i, d in enumerate(images):
        print(f"  {i+1}. [{d['social_media_score']:.1f}] {d['room']:15s} {os.path.basename(d['file_path'])}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / "tmp"
    tmp.mkdir(exist_ok=True)

    nf = int(args.duration * FPS)
    segments = []

    for i, doc in enumerate(images):
        fname = os.path.basename(doc["file_path"])
        sys.stdout.write(f"\r[{i+1}/{len(images)}] {fname[:40]:<40s} ")
        sys.stdout.flush()

        img = load_image(doc["file_path"])
        if img is None:
            sys.stdout.write("SKIP")
            continue

        frames = ken_burns(img, nf)
        seg_path = str(tmp / f"seg_{i:03d}.mp4")
        frames_to_mp4(frames, seg_path)
        segments.append(seg_path)
        sys.stdout.write("✓")

    print()

    if len(segments) < 2:
        shutil.rmtree(tmp)
        sys.exit("Not enough valid segments.")

    out_name = f"villa_reel_{int(time.time())}.mp4"
    out_path = str(out_dir / out_name)

    print(f"🔄 Crossfading {len(segments)} clips...")
    crossfade(segments, out_path, args.duration)
    shutil.rmtree(tmp)

    real_dur = args.duration * len(segments) - (len(segments) - 1) * FADE
    mb = os.path.getsize(out_path) / 1024 / 1024
    print(f"\n✅ {out_path}")
    print(f"   {real_dur:.1f}s | {W}×{H} | {FPS}fps | {mb:.1f}MB | {len(segments)} shots")


if __name__ == "__main__":
    main()
