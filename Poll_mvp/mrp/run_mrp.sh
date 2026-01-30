#!/usr/bin/env bash
set -Eeuo pipefail

# -------- Config (env-driven; keep your values) --------
WAVE="${WAVE:-2025-05-20}"
PRIORS="${PRIORS:-./data/priors/CES24_Common.csv}"

# App & tileserver
APP_PY="${APP_PY:-src/Poll_mvp/mrp/mrp_app_streamlit.py}"
TILESERVER_PORT="${TILESERVER_PORT:-8090}"
TILESERVER_PATH="${TILESERVER_PATH:-/services}"        # mbtileserver uses /services
TILESERVER_TILE_SUBPATH="${TILESERVER_TILE_SUBPATH:-/tiles}"
TILESET_SUFFIX="${TILESET_SUFFIX:-_mrp}"

# Toggle app launch (true/false)
LAUNCH_APP="${LAUNCH_APP:-true}"

# Optional knobs for issues post-strat memory use
export DRAW_BATCH="${DRAW_BATCH:-10}"
export CHUNK_ROWS="${CHUNK_ROWS:-30000}"

# -------- Paths we expect to exist --------
PS_FRAME="data/acs/ps_frame_bg.parquet"
PARTY_PROBS="outputs/ps/ps_party_probs_cells.parquet"
GEOM_BG="data/tiger/bg_2022.parquet"
WAVE_CONS="outputs/waves/${WAVE}/constraints.json"

# -------- Helpers --------
log(){ printf "\n\033[1;34m[%s]\033[0m %s\n" "$(date '+%H:%M:%S')" "$*"; }
die(){ printf "\n\033[1;31m[ERROR]\033[0m %s\n" "$*"; exit 1; }
run(){ log "$*"; time "$@"; }

# -------- Preflight --------
[ -f "$PRIORS" ]     || die "PRIORS not found: $PRIORS"
[ -f "$PS_FRAME" ]   || die "Missing $PS_FRAME"
[ -f "$PARTY_PROBS" ]|| die "Missing $PARTY_PROBS"
[ -f "$GEOM_BG" ]    || die "Missing $GEOM_BG"
[ -f "$WAVE_CONS" ]  || log "Warning: $WAVE_CONS not found (auto-flip still works but target calibration may not)."

export WAVE PRIORS
export PYTHONPATH=.

log "=== 31: Fit approval model ==="
run python src/Poll_mvp/mrp/31_mrp_fit_approval.py

log "=== 31b: Fit issues model ==="
run python src/Poll_mvp/mrp/31b_mrp_fit_issues.py

log "=== 32: Post-strat approval (BG) ==="
run python src/Poll_mvp/mrp/32_mrp_poststrat.py

log "=== 32b: Post-strat issues (BG/tract/county + cells) ==="
run python src/Poll_mvp/mrp/32b_mrp_poststrat_issues.py

log "=== 33b: Publish projections for app ==="
run python src/Poll_mvp/mrp/33b_publish_projections.py

log "=== 33: Build tiles (GeoJSON + MBTiles) ==="
run python src/Poll_mvp/mrp/33_mrp_to_tiles.py

log "Restart tileserver on :${TILESERVER_PORT}"
pkill -f mbtileserver >/dev/null 2>&1 || true
nohup ~/go/bin/mbtileserver -d "$(pwd)/tiles" -p "${TILESERVER_PORT}" --host 127.0.0.1 \
  > /tmp/mbtileserver.log 2>&1 & disown
sleep 1
log "Tiles available: http://127.0.0.1:${TILESERVER_PORT}/services (tileset: bg_${WAVE}${TILESET_SUFFIX})"

if [ "$LAUNCH_APP" = "true" ]; then
  log "=== Launch Streamlit app (background) ==="
  export TILESERVER_PORT TILESERVER_PATH TILESERVER_TILE_SUBPATH TILESET_SUFFIX
  nohup python -m streamlit run "${APP_PY}" \
    --server.headless true --server.port 8501 \
    > /tmp/mrp_app.log 2>&1 & disown
  log "App: http://localhost:8501"
else
  log "Skip app launch (LAUNCH_APP=false)."
fi

log "Done."
