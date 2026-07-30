"""
Video Pipeline — Generate Reel/TikTok videos from indexed villa images.

No GPU needed. Uses:
  - rembg: foreground/background separation for parallax (CPU-friendly)
  - OpenCV: frame rendering, Ken Burns pan/zoom
  - ffmpeg: final video assembly with crossfade transitions

Output: 1080x1920 vertical MP4, ready for Instagram Reels / TikTok.

Usage:
    python3 video_pipeline.py                    # 15 best images, 3s each
    python3 video_pipeline.py --count 10 --duration 4  # 10 images, 4s each
    python3 video_pipeline.py --room Pool --parallax     # Pool only, parallax mode
    python3 video_pipeline.py --ken-burns-only           # Skip parallax, pan/zoom only
    python3 video_pipeline.py --no-parallax              # Same as above
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import orjson
from PIL import Image

DB_PATH = "./output/searchable_database.json"
OUTPUT_DIR = "./output/videos"

# Reel/TikTok vertical dimensions
VIDEO_W = 1080
VIDEO_H = 1920
FPS = 30


# ── Image loading ──────────────────────────────────────────────────


def pick_top_images(database: list[dict], count: int, room: str | None = None,
                    min_social: float = 7.0) -> list[dict]:
    """Pick top images from database, best-per-cluster first to avoid duplicates."""
    seen_clusters = set()
    picks = []
    extras = []

    # Sort by social media score
    sorted_docs = sorted(database, key=lambda d: d["social_media_score"], reverse=True)

    for doc in sorted_docs:
        if room and doc.get("room", "").lower() != room.lower():
            continue
        if doc.get("social_media_score", 0) < min_social:
            continue

        cid = doc.get("cluster_id", -1)
        if cid == -1 or cid not in seen_clusters:
            # First from each cluster → best unique picks
            picks.append(doc)
            if cid != -1:
                seen_clusters.add(cid)
        else:
            extras.append(doc)

    # Combine: best-per-cluster first, then extras
    result = picks + extras
    return result[:count]


# ── Depth / parallax ───────────────────────────────────────────────


def get_foreground_mask(img_array: np.ndarray) -> np.ndarray:
    """
    Use rembg to separate foreground from background.
    Returns a mask: 0=background, 255=foreground.
    Works on CPU — ~2-4s per image.
    """
    from rembg import remove
    import cv2

    # Convert to PIL, run rembg
    pil_img = Image.fromarray(img_array)
    # rembg returns RGBA with alpha channel
    result = remove(pil_img, only_mask=False)
    result = np.array(result)

    if result.shape[-1] == 4:
        mask = result[:, :, 3]  # alpha channel
    else:
        # Fall back to simple edge-detect mask
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 30, 100)
        mask = cv2.dilate(edges, np.ones((5, 5), np.uint8), iterations=2)
        mask = cv2.GaussianBlur(mask.astype(np.float32), (31, 31), 0)
        mask = (mask / mask.max() * 255).astype(np.uint8)

    return mask


# ── Frame generation ───────────────────────────────────────────────


def load_and_resize_image(file_path: str) -> np.ndarray | None:
    """Load image and resize to cover video frame (vertical crop)."""
    import cv2

    if not os.path.exists(file_path):
        return None

    img = cv2.imread(file_path)
    if img is None:
        return None

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]

    # Scale to fill 1080x1920 vertically, then center-crop width
    scale = VIDEO_H / h
    new_w = int(w * scale)
    img = cv2.resize(img, (new_w, VIDEO_H))

    if new_w > VIDEO_W:
        x0 = (new_w - VIDEO_W) // 2
        img = img[:, x0:x0 + VIDEO_W]

    return img


def generate_parallax_frames(img: np.ndarray, mask: np.ndarray,
                              num_frames: int) -> list[np.ndarray]:
    """
    Create a subtle parallax effect by shifting foreground and background
    at different speeds.
    """
    import cv2

    h, w = img.shape[:2]
    mask_3ch = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR) / 255.0

    # Slightly scale up BG and separate from FG
    bg = img.copy()
    fg = img.copy()

    # Blur background slightly for depth cue
    bg_blurred = cv2.GaussianBlur(bg, (15, 15), 0)

    frames = []
    for i in range(num_frames):
        # Smooth oscillation: -1 → 0 → +1 → 0 → -1 (ease in/out)
        t = i / max(num_frames - 1, 1)
        # Parabolic motion: go one way then back
        if t < 0.5:
            offset = (t * 2) ** 2  # 0 → 1
        else:
            offset = (2 - t * 2) ** 2  # 1 → 0
        offset = offset * 2 - 1  # Map to -1 → 1

        # Foreground shift (more movement) — horizontal only
        fg_shift_x = int(offset * 15)  # 15px max
        fg_shift_y = int(offset * 5)

        # Background shift (less movement, opposite direction for parallax)
        bg_shift_x = int(-offset * 8)
        bg_shift_y = int(-offset * 3)

        # Build frame
        frame = np.zeros_like(img)

        # Composite BG
        M_bg = np.float32([[1, 0, bg_shift_x], [0, 1, bg_shift_y]])
        bg_shifted = cv2.warpAffine(bg_blurred, M_bg, (w, h), borderMode=cv2.BORDER_REFLECT)
        frame = bg_shifted * (1 - mask_3ch) + frame * mask_3ch

        # Composite FG
        M_fg = np.float32([[1, 0, fg_shift_x], [0, 1, fg_shift_y]])
        fg_shifted = cv2.warpAffine(fg, M_fg, (w, h), borderMode=cv2.BORDER_REFLECT)
        frame = frame * (1 - mask_3ch * 0.5) + fg_shifted * (mask_3ch * 0.5)
        frame = frame * (1 - mask_3ch) + fg_shifted * mask_3ch

        frame = np.clip(frame, 0, 255).astype(np.uint8)
        frames.append(frame)

    return frames


def generate_ken_burns_frames(img: np.ndarray, num_frames: int,
                                zoom_in: bool = True) -> list[np.ndarray]:
    """
    Classic Ken Burns pan-and-zoom effect. No AI needed.
    Looks polished and always works.
    """
    import cv2

    h, w = img.shape[:2]

    # Random pan direction
    directions = [
        (0, 0, 1.0, 1.15),     # top-left → bottom-right zoom in
        (1, 0, 1.0, 1.12),     # top-right → bottom-left zoom in
        (0, 1, 1.0, 1.10),     # bottom-left → top-right zoom in
        (1, 1, 1.0, 1.08),     # bottom-right → top-left zoom in
        (0, 0.5, 1.0, 1.12),   # top → center zoom in
        (0.5, 0, 1.0, 1.10),   # left → center zoom in
        (0.5, 0.5, 1.15, 1.0), # center zoom out
    ]
    start_cx, start_cy, start_zoom, end_zoom = directions[hash(str(h * w)) % len(directions)]

    frames = []
    for i in range(num_frames):
        t = i / max(num_frames - 1, 1)
        # Ease in-out
        t = t * t * (3 - 2 * t)

        cx = start_cx * (1 - t) + 0.5 * t  # pan to center
        cy = start_cy * (1 - t) + 0.5 * t
        zoom = start_zoom * (1 - t) + end_zoom * t

        crop_w = int(w / zoom)
        crop_h = int(h / zoom)
        x0 = int((w - crop_w) * cx)
        y0 = int((h - crop_h) * cy)
        x0 = max(0, min(x0, w - crop_w))
        y0 = max(0, min(y0, h - crop_h))

        cropped = img[y0:y0 + crop_h, x0:x0 + crop_w]
        frame = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)
        frames.append(frame)

    return frames


# ── Video assembly ──────────────────────────────────────────────────


def frames_to_video_segment(frames: list[np.ndarray], output_path: str, fps: int = FPS):
    """Write frames to a temporary MP4 segment via ffmpeg pipe."""
    import cv2

    h, w = frames[0].shape[:2]
    tmp_dir = Path(output_path).parent

    # Write frames to pipe for ffmpeg
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{w}x{h}",
        "-pix_fmt", "rgb24",
        "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "23",
        "-pix_fmt", "yuv420p",
        output_path,
    ]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    for frame in frames:
        proc.stdin.write(frame.tobytes())

    proc.stdin.close()
    proc.wait()


def create_crossfade(segments: list[str], output_path: str, duration: float,
                     fade_duration: float = 0.5):
    """
    Concatenate video segments with crossfade transitions using ffmpeg.
    Each segment gets trimmed by fade_duration at start/end for the crossfade.
    """
    if len(segments) == 1:
        shutil.copy(segments[0], output_path)
        return

    # Build ffmpeg filter complex for crossfades
    # Approach: use xfade filter
    inputs = []
    for seg in segments:
        inputs.extend(["-i", seg])

    # For N segments, we need N-1 xfade filters
    filter_parts = []

    for i in range(1, len(segments)):
        # Each xfade compounds the overlap, so offsets accumulate
        # After j xfades, output is: j * duration - j * fade_duration shorter
        offset = i * duration - i * fade_duration
        if i == 1:
            # First xfade: [0:v][1:v] -> [v1]
            filter_parts.append(
                f"[0:v][1:v]xfade=transition=fade:duration={fade_duration}:offset={offset}[v1]"
            )
        else:
            # Subsequent: [v{i-1}][{i}:v] -> [v{i}]
            filter_parts.append(
                f"[v{i-1}][{i}:v]xfade=transition=fade:duration={fade_duration}:offset={offset}[v{i}]"
            )

    last_label = f"[v{len(segments) - 1}]"
    filter_str = ";".join(filter_parts)

    cmd = [
        "ffmpeg", "-y",
        *inputs,
        "-filter_complex", filter_str,
        "-map", last_label,
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "23",
        "-pix_fmt", "yuv420p",
        output_path,
    ]

    subprocess.run(cmd, stderr=subprocess.DEVNULL, check=True)


# ── Main ────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="Generate Reel/TikTok videos from villa images")
    parser.add_argument("--db", default=DB_PATH, help="Path to searchable database")
    parser.add_argument("--output-dir", default=OUTPUT_DIR, help="Output directory")
    parser.add_argument("--count", type=int, default=15, help="Number of images to include")
    parser.add_argument("--duration", type=float, default=3.0, help="Seconds per image")
    parser.add_argument("--room", help="Filter by room type")
    parser.add_argument("--min-social", type=float, default=7.0, help="Min social media score")
    parser.add_argument("--parallax", action="store_true", default=True, help="Use parallax (default)")
    parser.add_argument("--no-parallax", dest="parallax", action="store_false", help="Skip parallax, use Ken Burns only")
    parser.add_argument("--output-name", default=None, help="Custom output filename")
    args = parser.parse_args()

    # Check rembg availability
    if args.parallax:
        try:
            from rembg import remove  # noqa: F401
        except ImportError:
            print("rembg not installed — falling back to Ken Burns mode")
            print("  To enable parallax: pip install 'rembg[cpu]' or 'rembg[gpu]'")
            print()
            args.parallax = False

    # Load database
    if not os.path.exists(args.db):
        print(f"Database not found: {args.db}")
        sys.exit(1)

    with open(args.db, "rb") as f:
        database = orjson.loads(f.read())

    print(f"Loaded {len(database)} images from database")

    # Pick images
    images = pick_top_images(database, args.count, args.room, args.min_social)
    if len(images) < 3:
        print(f"Not enough images! Found {len(images)}. Need at least 3.")
        sys.exit(1)

    print(f"Selected {len(images)} images for video:")
    for i, doc in enumerate(images):
        fname = os.path.basename(doc.get("file_path", "?"))
        print(f"  {i+1}. [{doc['social_media_score']:.1f}] {doc['room']}: {fname}")

    # Setup output
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = output_dir / "tmp"
    tmp_dir.mkdir(exist_ok=True)

    name = args.output_name or f"villa_reel_{int(time.time())}"
    output_path = output_dir / f"{name}.mp4"

    num_frames = int(args.duration * FPS)
    segments = []

    print(f"\nGenerating {num_frames} frames per image ({args.duration}s each)...")
    print(f"Mode: {'parallax' if args.parallax else 'Ken Burns only'}")
    print()

    for i, doc in enumerate(images):
        file_path = doc.get("file_path", "")
        fname = os.path.basename(file_path)
        print(f"[{i+1}/{len(images)}] {fname}...", end=" ", flush=True)

        start_t = time.time()

        img = load_and_resize_image(file_path)
        if img is None:
            print("SKIP (file not found)")
            continue

        if args.parallax:
            try:
                mask = get_foreground_mask(img)
                # Only use parallax if mask has meaningful variation
                mask_std = float(np.std(mask))
                if mask_std > 20:  # Enough detail for parallax
                    frames = generate_parallax_frames(img, mask, num_frames)
                    print(f"parallax ({time.time() - start_t:.1f}s)", end="")
                else:
                    frames = generate_ken_burns_frames(img, num_frames)
                    print(f"ken-burns ({time.time() - start_t:.1f}s)", end="")
            except Exception:
                frames = generate_ken_burns_frames(img, num_frames)
                print(f"ken-burns (fallback, {time.time() - start_t:.1f}s)", end="")
        else:
            frames = generate_ken_burns_frames(img, num_frames)
            print(f"ken-burns ({time.time() - start_t:.1f}s)", end="")

        # Write segment
        seg_path = str(tmp_dir / f"seg_{i:03d}.mp4")
        frames_to_video_segment(frames, seg_path)
        segments.append(seg_path)
        print(" ✓")

    if len(segments) < 2:
        print("Not enough valid segments to create video")
        sys.exit(1)

    # Crossfade assembly
    print(f"\nAssembling {len(segments)} segments with crossfades...")
    create_crossfade(segments, str(output_path), args.duration, fade_duration=0.5)

    # Cleanup
    shutil.rmtree(tmp_dir)

    size_mb = os.path.getsize(output_path) / 1024 / 1024
    # Real duration accounts for crossfade overlaps
    real_dur = args.duration * len(segments) - (len(segments) - 1) * 0.5
    print(f"\n{'='*60}")
    print(f"Video ready!")
    print(f"  {output_path}")
    print(f"  {real_dur:.0f}s | {VIDEO_W}x{VIDEO_H} | {FPS}fps | {size_mb:.1f}MB")
    print(f"  {len(segments)} images | {args.duration}s each | 0.5s crossfades")
    print(f"\nUpload ready for: Instagram Reels, TikTok, YouTube Shorts")


if __name__ == "__main__":
    main()
