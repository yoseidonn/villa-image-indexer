#!/usr/bin/env python3
"""
Generate a video creative brief / shot list from the image database.
Outputs a markdown file you can hand to an editor or feed to an AI video tool.

Usage:
    python3 video_brief.py                          # 12 shots, saves to output/
    python3 video_brief.py --count 8 --room Pool    # Pool shots only
    python3 video_brief.py --style tiktok           # Fast-paced TikTok version
"""

import argparse, os, random, sys, time
import orjson

DB = "./output/searchable_database.json"

STYLES = {
    "reel": {
        "shot_duration": "2.5s",
        "total": "~30 seconds",
        "transitions": "Smooth crossfade (0.5s), match on action where possible",
        "audio": "Soft acoustic guitar or melodic house, 95-105 BPM, build to drop at shot 8",
        "color": "Warm grade: +10% saturation, +5% warmth, slight vignette",
        "vibe": "Calm, aspirational, cinematic",
        "text_style": "Clean sans-serif (Montserrat), white with 60% opacity black backdrop, fade in/out",
    },
    "tiktok": {
        "shot_duration": "1.5s",
        "total": "~15-20 seconds",
        "transitions": "Quick cuts with occasional whip-pan transitions, beat-synced",
        "audio": "Trending upbeat track, 120-130 BPM, cuts on the beat",
        "color": "Punchy: +15% contrast, slight teal shift in shadows",
        "vibe": "Fast, energetic, high-energy holiday vibes",
        "text_style": "Bold sans-serif (Bebas Neue), large center-screen titles, quick flash in/out",
    },
    "cinematic": {
        "shot_duration": "4s",
        "total": "~45-50 seconds",
        "transitions": "Slow dissolves (1s), letterbox bars, film grain overlay",
        "audio": "Cinematic orchestral or piano, slow build, emotional arc",
        "color": "Film emulation: slight desaturation, lifted blacks, teal-orange split tone",
        "vibe": "Slow, emotional, luxury cinema commercial",
        "text_style": "Elegant serif (Playfair Display), small lower-third placement, slow fade",
    },
}

TEXT_OVERLAYS = [
    "WELCOME TO PARADISE",
    "YOUR PRIVATE ESCAPE",
    "THIS IS THE VIEW",
    "UNWIND",
    "ARRIVE",
    "STAY AWHILE",
    "EVERY SUNSET IS YOURS",
    "WAKE UP TO THIS",
    "DIVE IN",
    "MEDITERRANEAN DREAMS",
    "FIND YOUR CALM",
    "HOME, BUT BETTER",
]

MOTIONS = {
    "Exterior":    ["Slow zoom in from wide shot", "Tilt up from ground to sky", "Static hold — let it breathe"],
    "Pool":        ["Glide forward toward the water", "Pan across the pool edge", "Zoom out revealing the full vista"],
    "Living Room": ["Pan across the space left to right", "Zoom in on a focal point (fireplace/sofa)", "Slow dolly sideways"],
    "Kitchen":     ["Zoom in on island/counter detail", "Pan across countertops", "Tilt down from ceiling to floor"],
    "Bedroom":     ["Push in toward the bed", "Pan from window to bed", "Slow zoom out from bedside detail"],
    "Bathroom":    ["Reveal from doorway", "Pan across vanity/mirror", "Zoom in on freestanding tub"],
    "Terrace":     ["Push out toward the view", "Sweep across the seating area", "Tilt from sky down to terrace"],
    "Garden":      ["Glide through greenery", "Tilt down from canopy", "Slow orbit around focal plant/tree"],
    "Sea View":    ["Slow zoom toward the horizon", "Pan across the coastline", "Tilt from sea to sky"],
    "Balcony":     ["Push out from railing to reveal view", "Pan across balcony length", "Static — let the view speak"],
    "default":     ["Slow Ken Burns zoom in", "Gentle pan across frame", "Hold and breathe"],
}


def pick_images(db, n, room=None, min_score=7.0):
    db = sorted(db, key=lambda d: d["social_media_score"], reverse=True)
    seen, picks = set(), []
    for d in db:
        if room and d.get("room", "").lower() != room.lower():
            continue
        if d.get("social_media_score", 0) < min_score:
            continue
        cid = d.get("cluster_id", -1)
        if cid == -1 or cid not in seen:
            picks.append(d)
            if cid != -1:
                seen.add(cid)
        if len(picks) >= n:
            break
    return picks


def generate_brief(images, style="reel"):
    s = STYLES.get(style, STYLES["reel"])
    lines = []
    lines.append(f"# 🎬 Villa Video Brief — {style.upper()} Style")
    lines.append(f"**Generated:** {time.strftime('%Y-%m-%d %H:%M')}")
    lines.append(f"**Total runtime:** {s['total']}")
    lines.append(f"**Export:** 1080×1920 vertical, 30fps, H.264")
    lines.append("")
    lines.append("## 🎵 Audio & Color")
    lines.append(f"- **Track vibe:** {s['audio']}")
    lines.append(f"- **Color grade:** {s['color']}")
    lines.append(f"- **Overall mood:** {s['vibe']}")
    lines.append(f"- **Text style:** {s['text_style']}")
    lines.append(f"- **Transitions:** {s['transitions']}")
    lines.append("")
    lines.append(f"## 🎞️  Shot List ({len(images)} shots, {s['shot_duration']} each)")
    lines.append("")

    for i, d in enumerate(images):
        room = d["room"]
        motions_list = MOTIONS.get(room, MOTIONS["default"])
        motion = random.choice(motions_list)
        text = random.choice(TEXT_OVERLAYS)
        score = d["social_media_score"]
        fname = os.path.basename(d["file_path"])
        desc = d["description"]
        mood = " · ".join(d.get("mood", [])[:3])
        tags = ", ".join(d.get("marketing_tags", [])[:5])
        tod = d["time_of_day"].replace("_", " ").title()

        lines.append(f"### Shot {i+1} — ⏱ {s['shot_duration']} — ⭐ {score}/10")
        lines.append("")
        lines.append(f"| | |")
        lines.append(f"|---|---|")
        lines.append(f"| **File** | `{fname}` |")
        lines.append(f"| **Room** | {room} |")
        lines.append(f"| **Time** | {tod} |")
        lines.append(f"| **Mood** | {mood} |")
        lines.append(f"| **Tags** | {tags} |")
        lines.append(f"| **Visual** | {desc} |")
        lines.append(f"| **Camera** | {motion} |")
        lines.append(f"| **Text overlay** | \"{text}\" |")
        lines.append("")

    lines.append("---")
    lines.append("")
    lines.append("## 📋 Production Notes")
    lines.append("")
    lines.append("- **Opening:** Start on black, fade in to Shot 1 with audio fade-in")
    lines.append("- **Pacing:** Cut on the beat where possible. Hold longer on wide vista shots")
    lines.append("- **End card:** Final shot fade to black + logo or booking URL, hold 3s")
    lines.append("- **Caption overlay:** Optional subtitles describing the villa features (1-2 words per shot)")
    lines.append("- **Safe zone:** Keep all text within center 80% of frame (Instagram crops edges)")
    lines.append("")
    lines.append("## 🏷️  Suggested Hashtags")
    lines.append("")
    tags = set()
    for d in images:
        for t in d.get("marketing_tags", [])[:3]:
            tags.add(f"#{t.replace(' ', '').title()}")
    tags.update([
        "#VillaLife", "#LuxuryTravel", "#VisitTurkey",
        "#MediterraneanVibes", "#TravelReel", "#VillaHoliday",
        "#Kalkan", "#TurkishRiviera"
    ])
    lines.append(" ".join(sorted(tags)[:25]))
    lines.append("")

    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description="Generate video creative brief from villa images")
    p.add_argument("--count", type=int, default=12, help="Number of shots")
    p.add_argument("--room", default=None, help="Filter by room type")
    p.add_argument("--style", choices=list(STYLES.keys()), default="reel")
    p.add_argument("--min-score", type=float, default=7.0)
    p.add_argument("--db", default=DB)
    p.add_argument("--out-dir", default="./output/videos")
    args = p.parse_args()

    if not os.path.exists(args.db):
        sys.exit(f"No database at {args.db}")

    db = orjson.loads(open(args.db, "rb").read())
    print(f"📂 {len(db)} images in database")

    images = pick_images(db, args.count, args.room, args.min_score)
    if len(images) < 2:
        sys.exit(f"Only {len(images)} found. Lower --min-score or try different --room.")

    print(f"🎬 Picked {len(images)} images for a {STYLES[args.style]['total']} {args.style} video")
    for i, d in enumerate(images):
        print(f"  {i+1}. [{d['social_media_score']:.1f}] {d['room']:15s} {os.path.basename(d['file_path'])}")

    brief = generate_brief(images, args.style)

    out_dir = os.path.join(args.out_dir, "")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"video_brief_{args.style}_{int(time.time())}.md")
    with open(out_path, "w") as f:
        f.write(brief)

    print(f"\n✅ Brief saved: {out_path}")


if __name__ == "__main__":
    main()
