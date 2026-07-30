#!/usr/bin/env bash
# ────────────────────────────────────────────────────────────────────
# Villa Image Indexer — Full Pipeline Runner
#
# Usage:
#   ./run_all.sh                          # Full pipeline
#   ./run_all.sh --provider gemini         # Use Gemini
#   ./run_all.sh --phase1-only             # Only Phase 1
#   ./run_all.sh --phase2-only             # Only Phase 2
#   ./run_all.sh --limit 10                # Test with 10 images
#   ./run_all.sh --resume                  # Resume Phase 1
# ────────────────────────────────────────────────────────────────────

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

IMAGE_DIR="${IMAGE_DIR:-/home/yusuf/Software/villa-images}"
OUTPUT_DIR="${OUTPUT_DIR:-./output}"
PROVIDER="${PROVIDER:-openai}"
LIMIT="${LIMIT:-0}"
START_FROM="${START_FROM:-0}"
PHASE1_ONLY=false
PHASE2_ONLY=false
RESUME=false

while [[ $# -gt 0 ]]; do
    case "$1" in
        --provider) PROVIDER="$2"; shift 2 ;;
        --limit) LIMIT="$2"; shift 2 ;;
        --start-from) START_FROM="$2"; shift 2 ;;
        --phase1-only) PHASE1_ONLY=true; shift ;;
        --phase2-only) PHASE2_ONLY=true; shift ;;
        --resume) RESUME=true; shift ;;
        --image-dir) IMAGE_DIR="$2"; shift 2 ;;
        --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

echo "═══════════════════════════════════════════════════════"
echo "  Villa Image Indexer — Full Pipeline"
echo "═══════════════════════════════════════════════════════"
echo "  Image dir:  $IMAGE_DIR"
echo "  Output dir: $OUTPUT_DIR"
echo "  Provider:   $PROVIDER"
echo "  Test limit: $LIMIT"
echo "═══════════════════════════════════════════════════════"
echo ""

if [[ "$PROVIDER" == "openai" ]]; then
    if [[ -z "${VILLA_OPENAI_API_KEY:-}" ]] && [[ -z "${OPENAI_API_KEY:-}" ]]; then
        echo "OpenAI API key not set!"
        echo "   Run: export VILLA_OPENAI_API_KEY='sk-...'"
        exit 1
    fi
fi

if [[ "$PROVIDER" == "gemini" ]]; then
    if [[ -z "${VILLA_GEMINI_API_KEY:-}" ]] && [[ -z "${GEMINI_API_KEY:-}" ]]; then
        echo "Gemini API key not set!"
        echo "   Run: export VILLA_GEMINI_API_KEY='...'"
        exit 1
    fi
fi

# ── Create/activate virtual environment ──────────────────────────
VENV_DIR="$SCRIPT_DIR/.venv"
if [[ ! -d "$VENV_DIR" ]]; then
    echo "Creating Python virtual environment..."
    virtualenv "$VENV_DIR"
    echo "Virtual environment created at $VENV_DIR"
fi

# Activate venv
source "$VENV_DIR/bin/activate"
echo "Using Python: $(which python3)"

if [[ ! -f ".deps_installed" ]]; then
    echo "Installing Python dependencies..."
    pip install -r requirements.txt --quiet
    touch .deps_installed
    echo "Dependencies installed"
    echo ""
fi

if [[ "$PHASE2_ONLY" != "true" ]]; then
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "  PHASE 1 — Vision Analysis"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

    PHASE1_ARGS=(--image-dir "$IMAGE_DIR" --output-dir "$OUTPUT_DIR" --provider "$PROVIDER")
    [[ "$LIMIT" -gt 0 ]] && PHASE1_ARGS+=(--limit "$LIMIT")
    [[ "$START_FROM" -gt 0 ]] && PHASE1_ARGS+=(--start-from "$START_FROM")
    [[ "$RESUME" == "true" ]] && PHASE1_ARGS+=(--resume)

    python3 index_phase1.py "${PHASE1_ARGS[@]}"
    echo ""
    echo "Phase 1 complete!"
    echo ""
fi

if [[ "$PHASE1_ONLY" != "true" ]]; then
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "  PHASE 2 — Embeddings, Clustering & Database"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

    python3 index_phase2.py \
        --index-file "$OUTPUT_DIR/villa_index.json" \
        --output-dir "$OUTPUT_DIR"

    echo ""
    echo "Phase 2 complete!"
    echo ""
fi

echo "═══════════════════════════════════════════════════════"
echo "  Pipeline complete!"
echo ""
echo "  Next steps:"
echo "    source .venv/bin/activate"
echo "    python3 search.py --stats"
echo "    python3 search.py --room Pool --min-social 8"
echo "    python3 search.py --best-per-cluster --limit 20"
echo ""
echo "  Output files:"
echo "    $OUTPUT_DIR/villa_index.json           — Phase 1 results"
echo "    $OUTPUT_DIR/searchable_database.json   — Full searchable DB"
echo "    $OUTPUT_DIR/best_per_cluster.json      — Best from each cluster"
echo "    $OUTPUT_DIR/clusters.json              — Cluster groupings"
echo "    $OUTPUT_DIR/index_report.md            — Summary report"
echo "    $OUTPUT_DIR/index_report.html          — Visual HTML report"
echo "═══════════════════════════════════════════════════════"
