"""
Content Swiper — Pick unused images, generate captions + hashtags.
No API calls. No models. Just smart templates from metadata.

Usage:
    python3 content_swiper.py              # Any room, high social score
    python3 content_swiper.py --room Pool  # Pool only
    python3 content_swiper.py --mood romantic --guest couples
    python3 content_swiper.py --reset      # Clear used-images history
"""

import argparse
import os
import random
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import orjson

DB_PATH = "./output/searchable_database.json"
USED_PATH = "./output/used_images.json"

# ── Caption templates ──────────────────────────────────────────────

ROOM_OPENERS = {
    "Pool": [
        "Infinity edge, endless horizon. 🌊",
        "Your private oasis under the Turkish sun. ☀️",
        "Pool days are the best days.",
        "Dip in, zone out. Repeat.",
        "Where the water meets the sky.",
        "No filter needed for this shade of blue. 💙",
    ],
    "Exterior": [
        "First impressions matter. Welcome to your villa. 🏡",
        "This view never gets old.",
        "Arrive. Breathe. Unpack. Relax.",
        "Your home in paradise awaits.",
        "From the outside looking in — it's even better inside.",
    ],
    "Bedroom": [
        "Where dreams meet daylight. 🛏️",
        "Wake up to this. Every single morning.",
        "The hardest part? Getting out of this bed.",
        "Rest like royalty. You've earned it.",
        "Soft linens. Quiet mornings. Zero alarms.",
    ],
    "Living Room": [
        "Space to breathe. Room to live. 🛋️",
        "Evenings made for gathering.",
        "Open plan, open mind, open bottle.",
        "Where conversations last until midnight.",
        "Modern comfort meets Mediterranean style.",
    ],
    "Kitchen": [
        "Cook with a view. Dine with a sunset. 🍳",
        "Farm-fresh ingredients meet a kitchen like this.",
        "Where morning coffee becomes a ritual.",
        "Fully equipped. Barely used — because you're on holiday.",
    ],
    "Dining Room": [
        "Dinner for two, view for miles. 🍷",
        "Every meal is an occasion here.",
        "Al fresco or indoors — the choice is yours.",
        "Setting the table, setting the mood.",
    ],
    "Bathroom": [
        "Rainfall showers and marble dreams. 🚿",
        "Soak the day away.",
        "A spa, but make it your en-suite.",
        "Where getting ready feels like a ritual.",
    ],
    "Terrace": [
        "Sunset spot. Cocktail hour. Repeat. 🍸",
        "Your front-row seat to the Mediterranean.",
        "Terrace life is the best life.",
        "Breeze in the trees, drink in hand.",
    ],
    "Garden": [
        "Nature, curated. 🌿",
        "Green spaces, calm places.",
        "Mediterranean gardens, morning dew included.",
        "Pick a lemon. Smell the jasmine. Stay awhile.",
    ],
    "Sea View": [
        "Blue as far as the eye can see. 🌊",
        "The Mediterranean, from your window.",
        "Worth the trip. Every time.",
        "That shade of turquoise doesn't exist anywhere else.",
    ],
    "Balcony": [
        "Morning coffee. Evening wine. Same spot. ☕🍷",
        "Step out. Look up. Breathe deep.",
        "The smallest room with the biggest view.",
    ],
    "Aerial": [
        "From up here, everything looks peaceful. 🚁",
        "The villa, the coast, the mountains. All yours.",
        "A different perspective on paradise.",
    ],
}

CLOSERS = {
    "romantic": [
        "Tag the one you'd share this with. 💕",
        "Date night just got an upgrade.",
        "Romance, redefined.",
    ],
    "luxurious": [
        "This is what premium feels like. ✨",
        "Luxury isn't a price tag. It's a feeling.",
        "Treat yourself. You know you want to.",
    ],
    "peaceful": [
        "Silence sounds like this. 🕊️",
        "Peace. Quiet. Repeat.",
        "Find your calm.",
    ],
    "energetic": [
        "Let's go! Adventure starts here. 🚀",
        "Summer mode: ACTIVATED.",
        "Make every day count.",
    ],
    "cozy": [
        "Home feels like this. 🏠",
        "Cozy corners and warm light.",
        "Stay in. It's worth it.",
    ],
    "tropical": [
        "Palm trees and sea breeze. 🌴",
        "Island vibes, Mediterranean style.",
        "Tropical state of mind.",
    ],
    "elegant": [
        "Timeless design. Modern comfort.",
        "Elegance in every detail.",
        "Sophisticated, not stuffy.",
    ],
}

CLOSER_FALLBACK = [
    "Your next getaway starts here. ✈️",
    "Save this for your travel inspiration. 📌",
    "Would you stay here? Drop a 🌴 below.",
    "This could be your view. DM to book. 📩",
    "Holiday dreaming? Start here.",
    "One week here changes everything.",
]

# ── Hashtag generation ─────────────────────────────────────────────

HASHTAG_GROUPS = {
    "luxury": ["#LuxuryVilla", "#LuxuryTravel", "#VillaLife", "#LuxuryLiving"],
    "sea view": ["#SeaView", "#OceanView", "#MediterraneanViews", "#TurquoiseCoast"],
    "sunset": ["#SunsetLovers", "#GoldenHour", "#SunsetView", "#SkyOnFire"],
    "pool": ["#InfinityPool", "#PoolVibes", "#PoolDay", "#SwimSpot"],
    "private pool": ["#PrivatePool", "#PoolVilla", "#JustKeepSwimming"],
    "family": ["#FamilyHoliday", "#FamilyTravel", "#TravelWithKids", "#FamilyTime"],
    "honeymoon": ["#HoneymoonVilla", "#RomanticGetaway", "#CouplesTravel", "#JustMarried"],
    "romantic": ["#RomanticEscape", "#CoupleGoals", "#DateNightVibes"],
    "modern": ["#ModernArchitecture", "#ModernVilla", "#DesignLovers"],
    "nature": ["#NatureVibes", "#NatureLovers", "#OutdoorLiving"],
    "mountain view": ["#MountainViews", "#MountainVibes", "#NatureEscape"],
    "summer": ["#SummerVibes", "#SummerHoliday", "#EndlessSummer"],
    "garden": ["#GardenVilla", "#MediterraneanGarden", "#OutdoorLiving"],
    "jacuzzi": ["#JacuzziTime", "#SpaVibes", "#WellnessTravel"],
    "peaceful": ["#PeacefulPlace", "#RelaxMode", "#SlowLiving"],
    "cozy": ["#CozyVibes", "#HomeAwayFromHome", "#CozyCorner"],
    "terrace": ["#TerraceViews", "#RooftopVibes", "#AlFrescoDining"],
    "bbq": ["#BBQVibes", "#OutdoorCooking", "#GrillTime"],
    "minimalist": ["#MinimalistDesign", "#LessIsMore", "#CleanDesign"],
    "mediterranean": ["#MediterraneanLife", "#TurkishRiviera", "#AegeanVibes"],
    "traditional": ["#TraditionalArchitecture", "#StoneHouse", "#TurkishStyle"],
}

BASE_HASHTAGS = ["#VillaHoliday", "#VisitTurkey", "#Kalkan", "#Kas", "#Antalya",
                 "#TurkishCoast", "#LuxuryVacationTurkey", "#VillaRental"]

LOCATION_TAGS = {
    "kalkan": ["#KalkanTurkey", "#KalkanHoliday"],
    "kas": ["#KasTurkey", "#KasHoliday"],
    "fethiye": ["#Fethiye", "#FethiyeHoliday"],
    "antalya": ["#Antalya", "#AntalyaHoliday"],
    "patara": ["#Patara", "#PataraBeach"],
    "kördere": ["#Kordere"],
    "çavdır": ["#Cavdir"],
    "islamlar": ["#Islamlar"],
    "sarıbelen": ["#Saribelen"],
    "yeşilköy": ["#Yesilkoy"],
    "üzümlü": ["#Uzumlu"],
}


def generate_hashtags(doc: dict, count: int = 20) -> list[str]:
    """Generate hashtags from image metadata. No AI needed."""
    tags = []
    seen = set()

    # From marketing tags
    for tag in doc.get("marketing_tags", []):
        key = tag.lower().strip()
        if key in HASHTAG_GROUPS:
            for h in HASHTAG_GROUPS[key]:
                if h not in seen:
                    tags.append(h)
                    seen.add(h)

    # From room type
    room = doc.get("room", "").lower()
    if room == "pool" or "pool" in room:
        for h in HASHTAG_GROUPS["pool"]:
            if h not in seen:
                tags.append(h)
                seen.add(h)

    # From time of day
    tod = doc.get("time_of_day", "").lower()
    if "golden" in tod or "sunset" in doc.get("description", "").lower():
        for h in HASHTAG_GROUPS["sunset"]:
            if h not in seen:
                tags.append(h)
                seen.add(h)

    # From architectural style
    style = doc.get("architectural_style", "").lower()
    if style in HASHTAG_GROUPS:
        for h in HASHTAG_GROUPS[style]:
            if h not in seen:
                tags.append(h)
                seen.add(h)

    # Location-based tags from folder or description
    text = (doc.get("folder_name", "") + " " + doc.get("description", "") + " " +
            " ".join(doc.get("contains", []))).lower()
    for loc, loc_tags in LOCATION_TAGS.items():
        if loc in text:
            for h in loc_tags:
                if h not in seen:
                    tags.append(h)
                    seen.add(h)
                    break

    # Add base tags to fill up
    random.shuffle(BASE_HASHTAGS)
    for h in BASE_HASHTAGS:
        if h not in seen:
            tags.append(h)
            seen.add(h)
            if len(tags) >= count:
                break

    # Mix and trim
    random.shuffle(tags)
    # Push a couple strong ones to the front
    strong = [t for t in tags if any(k in t.lower() for k in ["luxury", "villa", "infinity", "sunset", "golden", "sea"])]
    rest = [t for t in tags if t not in strong]
    tags = (strong[:5] + rest)[:count]

    return tags


def generate_caption(doc: dict) -> tuple[str, list[str]]:
    """Generate an Instagram caption from image metadata using templates."""
    room = doc.get("room", "Exterior")
    moods = [m.lower() for m in doc.get("mood", [])]
    tags = doc.get("marketing_tags", [])
    description = doc.get("description", "")
    time_of_day = doc.get("time_of_day", "")

    # Pick room opener
    openers = ROOM_OPENERS.get(room, ROOM_OPENERS["Exterior"])
    opener = random.choice(openers)

    # Pick closer based on mood
    closer = None
    for mood in moods:
        if mood in CLOSERS:
            closer = random.choice(CLOSERS[mood])
            break
    if closer is None:
        closer = random.choice(CLOSER_FALLBACK)

    # Add description hook
    desc_hooks = [
        f"\n\n{description.capitalize()}.",
        f"\n\nPicture this: {description.lower()}",
        f"\n\nThe scene: {description.lower()}",
        "",
        "",
        f"\n\n📍 {description[:80]}...",
    ]

    # Skip the long description hook 40% of the time (keep it snappy)
    if random.random() < 0.4:
        desc_hook = ""
    else:
        desc_hook = random.choice(desc_hooks)

    # Build caption
    caption = opener + desc_hook + f"\n\n{closer}"

    # Generate hashtags
    hashtags = generate_hashtags(doc)

    return caption, hashtags


# ── Image selection ────────────────────────────────────────────────


def load_database(db_path: str) -> list[dict]:
    with open(db_path, "rb") as f:
        return orjson.loads(f.read())


def load_used(used_path: str) -> set[str]:
    if os.path.exists(used_path):
        with open(used_path, "rb") as f:
            return set(orjson.loads(f.read()))
    return set()


def save_used(used_path: str, used: set[str]):
    with open(used_path, "wb") as f:
        f.write(orjson.dumps(sorted(used)))


def pick_image(database: list[dict], used: set[str], filters: dict) -> dict | None:
    """Pick a random unused image matching filters, biased toward high social scores."""
    candidates = []
    for doc in database:
        if doc["image_id"] in used:
            continue
        if doc["social_media_score"] < filters.get("min_social", 7.0):
            continue
        if filters.get("room") and doc["room"].lower() != filters["room"].lower():
            continue
        if filters.get("mood"):
            doc_moods = [m.lower() for m in doc.get("mood", [])]
            if filters["mood"].lower() not in doc_moods:
                continue
        if filters.get("guest"):
            doc_guests = [g.lower() for g in doc.get("guest_type", [])]
            if filters["guest"].lower() not in doc_guests:
                continue
        candidates.append(doc)

    if not candidates:
        return None

    # Weight by social media score — higher scores get picked more often
    candidates.sort(key=lambda d: d["social_media_score"], reverse=True)
    # Pick from top 30% weighted randomly
    pool_size = max(5, len(candidates) // 3)
    pool = candidates[:pool_size]

    return random.choice(pool)


# ── Display ─────────────────────────────────────────────────────────


def display_post(doc: dict, caption: str, hashtags: list[str], index: int, total_used: int):
    """Pretty-print a post to the terminal."""
    print()
    print("╔" + "═" * 58 + "╗")
    print(f"║  📸 CONTENT CARD #{index}  —  {total_used} used so far" + " " * (26 - len(str(total_used))) + "║")
    print("╠" + "═" * 58 + "╣")

    # Image info
    path = doc.get("file_path", "")
    fname = os.path.basename(path)
    print(f"║  📷 {fname[:52]:<52} ║")
    print(f"║  🏘️  {doc.get('folder_name', '')[:52]:<52} ║")
    print(f"║  🏷️  Room: {doc.get('room', '?'):<16}  ⭐ Social: {doc['social_media_score']:.1f}/10   ║")
    print(f"║  🕐 {doc.get('time_of_day', '?'):<16}  🌤️  {doc.get('weather', '?'):<16}  📐 {doc.get('orientation', '?'):<10} ║")
    tags_str = ", ".join(doc.get("marketing_tags", [])[:6])
    print(f"║  🏷️  {tags_str[:52]:<52} ║")
    print(f"║  📝 {doc.get('description', '')[:100]:<52} ║" if len(doc.get('description', '')) <= 52 else
          f"║  📝 {doc.get('description', '')[:52]:<52} ║")

    print("╠" + "═" * 58 + "╣")
    print("║  CAPTION" + " " * 50 + "║")
    print("╠" + "═" * 58 + "╣")

    # Print caption with line wrapping
    for line in caption.split("\n"):
        line = line.strip()
        if not line:
            print("║" + " " * 58 + "║")
        else:
            # Wrap long lines
            while len(line) > 52:
                print(f"║  {line[:52]} ║")
                line = line[52:]
            if line:
                print(f"║  {line:<52} ║")

    print("╠" + "═" * 58 + "╣")
    print("║  HASHTAGS" + " " * 49 + "║")
    print("╠" + "═" * 58 + "╣")

    # Print hashtags in groups of 4
    for i in range(0, len(hashtags), 4):
        chunk = "  ".join(hashtags[i:i+4])
        while len(chunk) > 52:
            split_at = chunk[:52].rfind(" ")
            print(f"║  {chunk[:split_at]:<52} ║")
            chunk = chunk[split_at+1:]
        if chunk:
            print(f"║  {chunk:<52} ║")

    print("╚" + "═" * 58 + "╝")
    print()

    # Quick copy-paste block
    print("─" * 60)
    print("📋 COPY-PASTE READY:")
    print("─" * 60)
    print(caption)
    print()
    ht_str = " ".join(hashtags)
    print(ht_str)
    print("─" * 60)


def copy_to_clipboard(text: str):
    """Try to copy to clipboard (Linux)."""
    try:
        import subprocess
        subprocess.run(["xclip", "-selection", "clipboard"], input=text.encode(), check=False)
    except Exception:
        pass


# ── Main ────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="Content Swiper — Generate posts from indexed villa images")
    parser.add_argument("--db", default=DB_PATH, help="Path to searchable database")
    parser.add_argument("--used", default=USED_PATH, help="Path to used-images tracking file")
    parser.add_argument("--room", help="Filter by room type (Pool, Bedroom, Exterior, etc.)")
    parser.add_argument("--mood", help="Filter by mood (romantic, peaceful, luxurious, etc.)")
    parser.add_argument("--guest", help="Filter by guest type (couples, family, honeymooners, etc.)")
    parser.add_argument("--min-social", type=float, default=7.0, help="Minimum social media score (default: 7.0)")
    parser.add_argument("--reset", action="store_true", help="Clear used-images history and start fresh")
    args = parser.parse_args()

    # Reset if requested
    if args.reset:
        if os.path.exists(args.used):
            os.remove(args.used)
        print("Used-images history cleared. Starting fresh.")

    # Load
    if not os.path.exists(args.db):
        print(f"Database not found: {args.db}")
        print("Run index_phase1.py and index_phase2.py first.")
        sys.exit(1)

    database = load_database(args.db)
    used = load_used(args.used)

    available = len(database) - len(used)
    print(f"Loaded {len(database)} images ({available} unused, {len(used)} used)")
    print(f"Filters: room={args.room or 'any'}, mood={args.mood or 'any'}, "
          f"guest={args.guest or 'any'}, min-social={args.min_social}")

    filters = {
        "room": args.room,
        "mood": args.mood,
        "guest": args.guest,
        "min_social": args.min_social,
    }

    print()
    print("ENTER = next post  |  C = copy to clipboard  |  S = skip (don't mark used)")
    print("U = undo last  |  Q = quit")
    print()

    last_used_id = None
    last_caption = ""
    last_hashtags = ""

    card_index = len(used) + 1

    while True:
        doc = pick_image(database, used, filters)

        if doc is None:
            print("\nNo more unused images matching your filters!")
            print(f"Try lowering --min-social (currently {args.min_social}) or resetting with --reset")
            break

        caption, hashtags = generate_caption(doc)
        display_post(doc, caption, hashtags, card_index, len(used))

        while True:
            cmd = input("> ").strip().lower()

            if cmd == "":
                # Accept — mark as used, move on
                used.add(doc["image_id"])
                save_used(args.used, used)
                last_used_id = doc["image_id"]
                last_caption = caption
                last_hashtags = " ".join(hashtags)
                card_index += 1
                break

            elif cmd == "c":
                # Copy to clipboard
                full_text = caption + "\n\n" + " ".join(hashtags)
                copy_to_clipboard(full_text)
                print("  📋 Copied to clipboard!")
                used.add(doc["image_id"])
                save_used(args.used, used)
                last_used_id = doc["image_id"]
                last_caption = caption
                last_hashtags = " ".join(hashtags)
                card_index += 1
                break

            elif cmd == "s":
                # Skip — don't mark used, get another
                print("  ⏭️  Skipped (not marked as used)")
                break

            elif cmd == "u":
                # Undo last used
                if last_used_id and last_used_id in used:
                    used.remove(last_used_id)
                    save_used(args.used, used)
                    card_index -= 1
                    print(f"  ↩️  Undone — {last_used_id} is back in the pool")
                    last_used_id = None
                else:
                    print("  Nothing to undo")
                break

            elif cmd == "q":
                save_used(args.used, used)
                print(f"\nDone! {len(used)} images marked as used.")
                print(f"Run again later to continue. Use --reset to start fresh.")
                sys.exit(0)

            else:
                print("  ENTER=accept, C=copy, S=skip, U=undo, Q=quit")


if __name__ == "__main__":
    main()
