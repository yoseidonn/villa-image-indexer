"""
Villa Image Indexer — Phase 1: Vision Analysis

Scans villa image folders and uses a vision model (GPT-4.1 Mini or Gemini 2.5 Flash)
to analyze every image and produce structured JSON metadata.

Usage:
    python index_phase1.py                          # Index all images
    python index_phase1.py --folder "Villa Casa Luna"  # Index one folder
    python index_phase1.py --limit 10               # Test with first 10 images
    python index_phase1.py --resume                  # Resume from last checkpoint
    python index_phase1.py --provider gemini          # Use Gemini instead of GPT
"""

import argparse
import base64
import hashlib
import io
import json
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Optional

import orjson
from PIL import Image
from tqdm import tqdm

import config

# ── Resolve API client ──────────────────────────────────────────────


def get_openai_client():
    """Lazy-load OpenAI client."""
    from openai import OpenAI
    if not config.OPENAI_API_KEY:
        raise RuntimeError(
            "OpenAI API key not set. Export VILLA_OPENAI_API_KEY or OPENAI_API_KEY."
        )
    return OpenAI(api_key=config.OPENAI_API_KEY)


def get_gemini_client():
    """Lazy-load Gemini client."""
    import google.genai as genai
    if not config.GEMINI_API_KEY:
        raise RuntimeError(
            "Gemini API key not set. Export VILLA_GEMINI_API_KEY or GEMINI_API_KEY."
        )
    return genai.Client(api_key=config.GEMINI_API_KEY)


def get_anthropic_client():
    """Lazy-load Anthropic client."""
    if not config.ANTHROPIC_API_KEY:
        raise RuntimeError(
            "Anthropic API key not set. Export VILLA_ANTHROPIC_API_KEY or ANTHROPIC_API_KEY."
        )
    from anthropic import Anthropic
    return Anthropic(api_key=config.ANTHROPIC_API_KEY)


# ── Image utilities ─────────────────────────────────────────────────


def discover_images(root_dir: str) -> list[Path]:
    """Recursively find all image files under root_dir."""
    root = Path(root_dir)
    images = []
    for ext in config.IMAGE_EXTENSIONS:
        images.extend(root.rglob(f"*{ext}"))
        images.extend(root.rglob(f"*{ext.upper()}"))
    # Deduplicate and sort
    seen = set()
    unique = []
    for p in sorted(images):
        if str(p) not in seen:
            seen.add(str(p))
            unique.append(p)
    return unique


def image_to_base64(image_path: Path, max_dim: int = config.MAX_IMAGE_DIMENSION) -> str:
    """Load, resize and encode an image to base64 data URL."""
    img = Image.open(image_path)

    # Convert to RGB if necessary (handles RGBA, P, etc.)
    if img.mode in ("RGBA", "P", "LA"):
        img = img.convert("RGB")

    # Resize if needed
    w, h = img.size
    if max(w, h) > max_dim:
        ratio = max_dim / max(w, h)
        new_size = (int(w * ratio), int(h * ratio))
        img = img.resize(new_size, Image.LANCZOS)

    # Encode to JPEG in memory
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85, optimize=True)
    data = base64.b64encode(buf.getvalue()).decode("ascii")

    return f"data:image/jpeg;base64,{data}"


def compute_image_id(image_path: Path) -> str:
    """Generate a stable ID from the relative path."""
    rel = str(image_path).replace("/", "_").replace(" ", "_")
    # Truncate and hash if too long
    if len(rel) > 80:
        h = hashlib.md5(rel.encode()).hexdigest()[:12]
        stem = Path(image_path).stem[:50]
        return f"{stem}_{h}"
    return rel.rsplit(".", 1)[0].replace(".", "_")


def extract_folder_name(image_path: Path, root_dir: str) -> str:
    """Extract the top-level villa folder name from the image path."""
    root = Path(root_dir)
    try:
        rel = image_path.relative_to(root)
        return rel.parts[0] if rel.parts else "unknown"
    except ValueError:
        return "unknown"


def get_image_metadata(image_path: Path) -> dict:
    """Get basic file metadata for an image."""
    stat = image_path.stat()
    try:
        img = Image.open(image_path)
        w, h = img.size
        fmt = img.format
    except Exception:
        w, h = 0, 0
        fmt = "unknown"

    return {
        "file_path": str(image_path),
        "file_name": image_path.name,
        "file_size_bytes": stat.st_size,
        "width": w,
        "height": h,
        "format": fmt,
        "orientation": "landscape" if w >= h else "portrait" if h > w else "square",
        "folder_name": "",
    }


# ── Prompt ──────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a professional real-estate photography analyst specializing in luxury villas.
Your task is to analyze villa images and produce STRICT JSON output with no additional text.

RULES:
1. `description`: Factual, architectural description. NO marketing language.
   Example: "Modern infinity pool overlooking the sea with four sun loungers and palm trees during golden hour."
   NOT: "Beautiful relaxing luxury villa."

2. `villa_guess`: Infer a villa identifier from visual cues (furniture style, flooring, wall colors,
   pool shape, architecture, landscape features, decorations).

3. `room`: MUST be exactly one of the allowed values. Never invent a room type.
   Allowed: Exterior, Pool, Living Room, Kitchen, Dining Room, Bedroom, Bathroom, Terrace, Garden,
            Balcony, Sea View, Mountain View, Aerial, Amenities, Unknown

4. `scene_type`: One of: interior, exterior, aerial, detail, twilight, night, pool_area, garden_view,
                  terrace_view, entrance, hallway, stairway, bathroom_detail, kitchen_detail, amenity

5. `camera_angle`: One of: wide_angle, standard, telephoto, aerial, low_angle, eye_level,
                    top_down, corner_shot, centered, dutch_angle

6. `time_of_day`: One of: morning, midday, afternoon, golden_hour, blue_hour, night, indoor_artificial, dawn

7. `weather`: One of: sunny, partly_cloudy, cloudy, overcast, rainy, stormy, indoor, not_applicable

8. `lighting`: One of: natural_bright, natural_soft, natural_golden, natural_twilight,
               artificial_warm, artificial_cool, mixed, low_light, backlit, hdr

9. `contains`: List of objects/features visible. Be specific. Examples: ["infinity pool", "sun lounger",
   "palm tree", "outdoor shower", "pergola", "dining table", "king bed", "marble countertop",
   "rainfall shower", "jacuzzi", "fireplace", "wine rack", "bbq grill", "hammock", "outdoor sofa"]

10. `architectural_style`: One of: modern, contemporary, mediterranean, traditional, minimalist,
                            rustic, industrial, boho, scandinavian, colonial, aegean, mixed

11. `dominant_colors`: List of 2-5 hex color codes that dominate the image. e.g. ["#4A90D9", "#FFFFFF", "#2C3E50"]

12. `mood`: 2-4 words from: peaceful, energetic, romantic, luxurious, cozy, airy, dramatic, warm,
             cool, inviting, elegant, rustic, tropical, sophisticated, serene, vibrant, moody

13. `marketing_tags`: 5-15 tags from the vocabulary. Choose relevant ones. Include villa features,
                      atmosphere, target audience hints.

14. `guest_type`: 1-3 from: family, couples, honeymooners, friends_group, solo_traveler,
                   business, remote_worker, nature_lover, luxury_seeker, budget_traveler, pet_owner

15. `quality_score`: 0-10 score. Rate sharpness, exposure, composition, lighting, resolution, visual appeal.
    - Below 5: blurry, badly exposed, poorly composed, low resolution
    - 5-7: decent, usable but not outstanding
    - 8-9: excellent professional quality
    - 10: perfect in every way (rare)

16. `social_media_score`: 0-10. Would this image work as the main image in a Facebook or Instagram post?
    Consider: eye-catching, tells a story, aspirational, good for engagement.
    - Pool at sunset: 9.8
    - Dark bathroom: 2.3

17. `duplicate_probability`: 0-1. Your best guess of likelihood this is a near-duplicate of other images
    in the same folder (different angle of same scene, burst shot, slight reframing).

Respond with ONLY valid JSON, no markdown fences, no explanations.
The JSON object must have exactly these keys."""

USER_PROMPT_TEMPLATE = """Analyze this villa image and return a JSON object with the following fields:

{{
  "image_id": "auto_filled",
  "description": "factual description here",
  "villa_guess": "villa identifier guess based on visual cues",
  "room": "one of allowed room types",
  "scene_type": "scene type",
  "camera_angle": "camera angle",
  "time_of_day": "time of day",
  "weather": "weather condition",
  "lighting": "lighting type",
  "contains": ["item1", "item2"],
  "architectural_style": "style",
  "dominant_colors": ["#HEX1", "#HEX2"],
  "mood": ["mood1", "mood2"],
  "marketing_tags": ["tag1", "tag2"],
  "guest_type": ["type1"],
  "quality_score": 7.5,
  "social_media_score": 8.0,
  "duplicate_probability": 0.3
}}

IMAGE FOLDER (for villa context): {folder_name}

IMPORTANT: Return ONLY the JSON object. No markdown fences, no explanatory text."""


# ── API Calling ─────────────────────────────────────────────────────


def call_openai_vision(image_b64: str, folder_name: str) -> dict:
    """Call GPT-4.1 Mini vision API."""
    client = get_openai_client()

    model = config.MODELS["openai"]
    prompt = USER_PROMPT_TEMPLATE.format(folder_name=folder_name)

    for attempt in range(config.MAX_RETRIES):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": image_b64, "detail": "low"}},
                        ],
                    },
                ],
                max_tokens=1024,
                temperature=0.3,
                response_format={"type": "json_object"},
            )
            raw = response.choices[0].message.content
            return _parse_response(raw)

        except Exception as e:
            if attempt < config.MAX_RETRIES - 1:
                wait = config.RETRY_DELAY_SECONDS * (attempt + 1)
                print(f"  ⚠ Retry {attempt + 1}/{config.MAX_RETRIES} after {wait}s: {e}")
                time.sleep(wait)
            else:
                raise


def call_gemini_vision(image_b64: str, folder_name: str) -> dict:
    """Call Gemini 2.5 Flash vision API."""
    client = get_gemini_client()

    model = config.MODELS["gemini"]
    prompt = USER_PROMPT_TEMPLATE.format(folder_name=folder_name)

    # Extract raw base64 from data URL
    b64_data = image_b64.split(",", 1)[1] if "," in image_b64 else image_b64

    for attempt in range(config.MAX_RETRIES):
        try:
            response = client.models.generate_content(
                model=model,
                contents=[
                    {"role": "user", "parts": [
                        {"text": SYSTEM_PROMPT + "\n\n" + prompt},
                        {"inline_data": {"mime_type": "image/jpeg", "data": b64_data}},
                    ]},
                ],
                config={
                    "temperature": 0.3,
                    "max_output_tokens": 1024,
                    "response_mime_type": "application/json",
                },
            )
            raw = response.text
            return _parse_response(raw)

        except Exception as e:
            if attempt < config.MAX_RETRIES - 1:
                wait = config.RETRY_DELAY_SECONDS * (attempt + 1)
                print(f"  ⚠ Retry {attempt + 1}/{config.MAX_RETRIES} after {wait}s: {e}")
                time.sleep(wait)
            else:
                raise


def call_anthropic_vision(image_b64: str, folder_name: str) -> dict:
    """Call Anthropic Claude vision API."""
    client = get_anthropic_client()

    model = config.MODELS["anthropic"]
    prompt = USER_PROMPT_TEMPLATE.format(folder_name=folder_name)

    for attempt in range(config.MAX_RETRIES):
        try:
            response = client.messages.create(
                model=model,
                max_tokens=1024,
                system=SYSTEM_PROMPT,
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image", "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": image_b64.split(",", 1)[1] if "," in image_b64 else image_b64,
                        }},
                    ],
                }],
                temperature=0.3,
            )
            raw = response.content[0].text
            return _parse_response(raw)

        except Exception as e:
            if attempt < config.MAX_RETRIES - 1:
                wait = config.RETRY_DELAY_SECONDS * (attempt + 1)
                print(f"  ⚠ Retry {attempt + 1}/{config.MAX_RETRIES} after {wait}s: {e}")
                time.sleep(wait)
            else:
                raise


def _parse_response(raw: str) -> dict:
    """Parse JSON from API response, stripping markdown fences if present."""
    raw = raw.strip()
    if raw.startswith("```"):
        # Strip markdown code fences
        lines = raw.split("\n")
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        raw = "\n".join(lines)

    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        # Try orjson
        return orjson.loads(raw)


VISION_CALLERS = {
    "openai": call_openai_vision,
    "gemini": call_gemini_vision,
    "anthropic": call_anthropic_vision,
}


# ── Checkpoint management ───────────────────────────────────────────


class Checkpoint:
    """Persist progress so we can resume interrupted runs."""

    def __init__(self, output_dir: str, root_dir: str):
        self.path = Path(output_dir) / ".checkpoint.json"
        self.root_dir = root_dir
        self.processed: set[str] = set()
        self._load()

    def _load(self):
        if self.path.exists():
            data = json.loads(self.path.read_text())
            self.processed = set(data.get("processed", []))
            print(f"📋 Checkpoint loaded: {len(self.processed)} images already processed")

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({
            "root_dir": self.root_dir,
            "processed": sorted(self.processed),
            "updated_at": datetime.now().isoformat(),
        }))

    def mark_done(self, image_path: str):
        self.processed.add(image_path)

    def is_done(self, image_path: str) -> bool:
        return image_path in self.processed


# ── Main processing ─────────────────────────────────────────────────


def analyze_image(
    image_path: Path,
    root_dir: str,
    caller,
    rate_limiter: "RateLimiter",
) -> Optional[dict]:
    """Analyze a single image and return the enriched metadata dict, or None on failure."""
    image_id = compute_image_id(image_path)
    folder_name = extract_folder_name(image_path, root_dir)

    try:
        # Encode image
        b64 = image_to_base64(image_path)

        # Rate limit
        rate_limiter.wait()

        # Call vision API
        result = caller(b64, folder_name)

        # Enrich with computed fields
        file_meta = get_image_metadata(image_path)
        result["image_id"] = image_id
        result["file_path"] = str(image_path)
        result["file_name"] = image_path.name
        result["folder_name"] = folder_name
        result["file_size_bytes"] = file_meta["file_size_bytes"]
        result["width"] = file_meta["width"]
        result["height"] = file_meta["height"]
        result["format"] = file_meta["format"]
        result["orientation"] = file_meta["orientation"]
        result["analyzed_at"] = datetime.now().isoformat()
        result["provider"] = config.PROVIDER
        result["model"] = config.MODELS[config.PROVIDER]

        return result

    except Exception as e:
        print(f"  ❌ Error analyzing {image_path.name}: {e}")
        traceback.print_exc()
        return None


class RateLimiter:
    """Simple token-bucket-style rate limiter."""

    def __init__(self, rpm: int):
        self.min_interval = 60.0 / rpm
        self.last_call = 0.0

    def wait(self):
        now = time.monotonic()
        elapsed = now - self.last_call
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)
        self.last_call = time.monotonic()


def main():
    parser = argparse.ArgumentParser(description="Villa Image Indexer — Phase 1")
    parser.add_argument(
        "--image-dir",
        default="/home/yusuf/Software/villa-images",
        help="Root directory containing villa image folders",
    )
    parser.add_argument(
        "--output-dir",
        default="./output",
        help="Directory for output files",
    )
    parser.add_argument(
        "--folder",
        default=None,
        help="Process only this specific villa folder (subfolder name)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Limit processing to first N images (for testing)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from last checkpoint (skip already-processed images)",
    )
    parser.add_argument(
        "--start-from",
        type=int,
        default=0,
        metavar="N",
        help="Start processing from the Nth image (1-indexed). Useful after a crash — "
             "check the last successful image number in the output and restart from there.",
    )
    parser.add_argument(
        "--provider",
        choices=["openai", "gemini", "anthropic"],
        default=config.PROVIDER,
        help="Vision model provider to use",
    )
    parser.add_argument(
        "--rpm",
        type=int,
        default=config.REQUESTS_PER_MINUTE,
        help="Max API requests per minute",
    )
    parser.add_argument(
        "--no-save-intermediate",
        action="store_true",
        help="Don't save partial results after each image",
    )
    args = parser.parse_args()

    # Override config provider
    config.PROVIDER = args.provider

    # Validate API key
    if config.PROVIDER == "openai" and not config.OPENAI_API_KEY:
        print("❌ OpenAI API key not set. Export VILLA_OPENAI_API_KEY or OPENAI_API_KEY.")
        sys.exit(1)
    if config.PROVIDER == "gemini" and not config.GEMINI_API_KEY:
        print("❌ Gemini API key not set. Export VILLA_GEMINI_API_KEY or GEMINI_API_KEY.")
        sys.exit(1)
    if config.PROVIDER == "anthropic" and not config.ANTHROPIC_API_KEY:
        print("❌ Anthropic API key not set. Export VILLA_ANTHROPIC_API_KEY or ANTHROPIC_API_KEY.")
        sys.exit(1)

    # Setup
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"🔍 Discovering images in: {args.image_dir}")
    all_images = discover_images(args.image_dir)

    # Filter by folder if specified
    if args.folder:
        target_folder = args.folder
        all_images = [p for p in all_images if extract_folder_name(p, args.image_dir) == target_folder]
        print(f"📁 Filtered to folder '{target_folder}': {len(all_images)} images")

    print(f"🖼️  Total images found: {len(all_images)}")

    if args.start_from > 0:
        start_idx = args.start_from - 1  # Convert to 0-indexed
        if start_idx >= len(all_images):
            print(f"❌ --start-from {args.start_from} is beyond total images ({len(all_images)})")
            sys.exit(1)
        all_images = all_images[start_idx:]
        print(f"⏭️  Starting from image #{args.start_from}, {len(all_images)} remaining")

    if args.limit and args.limit > 0:
        all_images = all_images[:args.limit]
        print(f"🔢 Limited to first {args.limit} images")

    # Setup checkpoint
    checkpoint = Checkpoint(str(output_dir), args.image_dir)

    # Filter out already-processed if resuming
    if args.resume:
        pending = [p for p in all_images if not checkpoint.is_done(str(p))]
        print(f"📋 Resuming: {len(pending)} remaining out of {len(all_images)} total")
    else:
        pending = all_images
        checkpoint.processed.clear()

    if not pending:
        print("✅ All images already processed!")
        return

    # Setup caller and rate limiter
    caller = VISION_CALLERS[config.PROVIDER]
    rate_limiter = RateLimiter(args.rpm)

    # Setup output file (append mode)
    index_path = output_dir / config.INDEX_FILE
    temp_path = output_dir / f"{config.INDEX_FILE}.tmp"

    print(f"🤖 Using {config.PROVIDER} → {config.MODELS[config.PROVIDER]}")
    print(f"⏱️  Rate limit: {args.rpm} RPM")
    print(f"📤 Output: {index_path}")
    print(f"{'='*60}")

    # Process images
    results = []
    success_count = 0
    fail_count = 0

    try:
        for i, img_path in enumerate(tqdm(pending, desc="Analyzing images", unit="img")):
            tqdm.write(f"  [{i+1}/{len(pending)}] {img_path.name}")

            result = analyze_image(img_path, args.image_dir, caller, rate_limiter)

            if result:
                results.append(result)
                success_count += 1
                checkpoint.mark_done(str(img_path))

                # Print summary
                tqdm.write(
                    f"    ✅ room={result.get('room', '?')} | "
                    f"quality={result.get('quality_score', '?')} | "
                    f"social={result.get('social_media_score', '?')}"
                )
            else:
                fail_count += 1
                # Still mark as done so we don't get stuck on broken images
                checkpoint.mark_done(str(img_path))

            # Save intermediate results every 10 images
            if not args.no_save_intermediate and (i + 1) % 10 == 0:
                _save_results(results, temp_path)
                checkpoint.save()
                tqdm.write(f"    💾 Saved {len(results)} results to checkpoint")

    except KeyboardInterrupt:
        print("\n⚠️  Interrupted! Saving progress...")
        _save_results(results, temp_path)
        checkpoint.save()
        print(f"✅ Saved {len(results)} results. Resume with --resume")
        return

    # Final save
    _save_results(results, index_path)
    checkpoint.save()

    # Clean up temp
    if temp_path.exists():
        temp_path.unlink()

    print(f"\n{'='*60}")
    print(f"✅ Phase 1 complete!")
    print(f"   ✅ Successful: {success_count}")
    print(f"   ❌ Failed:     {fail_count}")
    print(f"   📤 Output:     {index_path}")
    print(f"   📋 Checkpoint: {checkpoint.path}")


def _save_results(results: list[dict], path: Path):
    """Save results to JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(orjson.dumps(results, option=orjson.OPT_INDENT_2))


if __name__ == "__main__":
    main()
