#!/usr/bin/env bash
# Full pipeline used for the report. Run from jev-arena/. Stages can be run separately:
#   scripts/reproduce.sh train | tetris | backgammon | shared
set -euo pipefail
PY=${PY:-../.venv/bin/python}
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
TETRIS_RUN=${TETRIS_RUN:-main-search2}
BG_RUN=${BG_RUN:-main2}
mkdir -p runs/logs results figures

stage_train() {      # ~hours on an M4; each generation is saved, runs can be stopped and resumed
  # The first (failed) Backgammon run runs/backgammon/main used the defaults and was stopped after gen 5:
  #   $PY -m jev_arena.rsl.backgammon_rsl --run-id main --generations 20 --final-check 2000
  $PY -m jev_arena.rsl.tetris_rsl --run-id main-search2 --generations 12 --teacher search2 --final-check 256
  $PY -m jev_arena.rsl.tetris_rsl --run-id main-deep --generations 10 --teacher deep --final-check 256
  $PY -m jev_arena.rsl.backgammon_rsl --run-id main2 --generations 10 --alpha 0.01 --alpha-decay 0.7 --league-frac 0 --final-check 2000
}
stage_tetris() {     # needs a Tetris champion
  $PY -m jev_arena.experiments.e1_latency --games tetris --run-tetris "$TETRIS_RUN"
  $PY -m jev_arena.experiments.e5_router --run-tetris "$TETRIS_RUN"
  $PY -m jev_arena.experiments.e5_router --board garbage --run-tetris "$TETRIS_RUN"
  $PY -m jev_arena.experiments.e2_realtime --run-tetris "$TETRIS_RUN" --tau auto
}
stage_backgammon() { # needs a Backgammon champion
  $PY -m jev_arena.experiments.e1_latency --games backgammon --run-backgammon "$BG_RUN"
  $PY -m jev_arena.experiments.e6_blitz --run-backgammon "$BG_RUN"
}
stage_shared() {     # needs both
  $PY -m jev_arena.experiments.e7_interface --run-tetris "$TETRIS_RUN" --run-backgammon "$BG_RUN"
  $PY -m jev_arena.experiments.e3_curves --runs tetris/main-search2,tetris/main-deep,backgammon/main2,backgammon/main
  $PY -m jev_arena.experiments.bg_diagnosis
  $PY -m jev_arena.experiments.e4_calibration
  $PY -m jev_arena.experiments.demo --run-tetris "$TETRIS_RUN" --run-backgammon "$BG_RUN" --metric mixed
}
for s in "${@:-train tetris backgammon shared}"; do for x in $s; do "stage_$x"; done; done
