#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)

if [[ $# -ne 1 ]]; then
  echo "Usage: bash tools/check_experiment.sh RQ1-E2|RQ1-E3|RQ1-E4|RQ2-E1|RQ2-E2|RQ2-E3|RQ2-E4|RQ2-E5|RQ2-E6|RQ2-E7|RQ3-E1|RQ3-E2|RQ3-E3|RQ3-E4" >&2
  exit 2
fi

EXPERIMENT_ID=$1
RUNTIME=$(mktemp -d "${TMPDIR:-/tmp}/gt-paper-runtime.XXXXXX")
rmdir "$RUNTIME"
trap '[[ -n "${RUNTIME:-}" && -d "$RUNTIME" ]] && rm -rf -- "$RUNTIME"' EXIT

bash "$REPO_ROOT/tools/create_runtime_view.sh" "$RUNTIME" >/dev/null
cd "$RUNTIME"

run_tests() {
  local package=$1
  if [[ -d "$package/tests" ]]; then
    python -m unittest discover -s "$package/tests" -v
  else
    echo "No unit-test directory is archived for $EXPERIMENT_ID."
  fi
}

case "$EXPERIMENT_ID" in
  RQ1-E2) run_tests game_theory_experiments_v8_3_causal_audit ;;
  RQ1-E3) run_tests game_theory_experiments_v8_5_shortlist_game ;;
  RQ1-E4) run_tests game_theory_experiments_v15_final_dynamic_paj ;;
  RQ2-E1)
    run_tests game_theory_experiments_v4
    run_tests game_theory_experiments_v5_full
    ;;
  RQ2-E2) run_tests game_theory_experiments_v11_5_sequential_router ;;
  RQ2-E3) run_tests game_theory_experiments_v11_8_multiguard ;;
  RQ2-E4)
    run_tests game_theory_experiments_v13_bonded_paj
    run_tests game_theory_experiments_v13_3_score_gated_paj
    run_tests game_theory_experiments_v13_4_dual_action_paj
    ;;
  RQ2-E5) run_tests game_theory_experiments_v15_1_hetero_selector ;;
  RQ2-E6) run_tests game_theory_experiments_v15_2_selector_diagnosis ;;
  RQ2-E7) run_tests game_theory_experiments_v15_3_two_stage_selector ;;
  RQ3-E1)
    run_tests game_theory_experiments_v8_8_constrained_game
    run_tests game_theory_experiments_v8_8_test
    ;;
  RQ3-E2)
    run_tests game_theory_experiments_v15_final_dynamic_paj
    run_tests game_theory_paper_finalization
    ;;
  RQ3-E3) run_tests game_theory_experiments_v15_3_two_stage_selector ;;
  RQ3-E4) run_tests FEVER_in_domain_framework ;;
  *)
    echo "Unknown or non-test experiment ID: $EXPERIMENT_ID" >&2
    exit 2
    ;;
esac
