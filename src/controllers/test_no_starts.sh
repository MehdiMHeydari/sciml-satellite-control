#!/bin/bash
# Quick check that zubov_surrogate.py and koopman_lqr.py run WITHOUT make_starts.py.
# It makes "import make_starts" fail on purpose (nothing is moved or deleted), then
# runs both scripts in a throwaway folder so your saved models are not overwritten.
#
#   bash test_no_starts.sh        (run from this folder; takes a few minutes)

HERE="$(cd "$(dirname "$0")" && pwd)"
PY=/opt/anaconda3/bin/python
OUT="$(mktemp -d)"
cd "$OUT" || exit 1

# runs a script with make_starts blocked (None in sys.modules => ImportError on import)
run() {
  $PY -u -c "import sys, runpy; sys.modules['make_starts'] = None; \
sys.argv = sys.argv[1:]; sys.path.insert(0, '$HERE'); runpy.run_path(sys.argv[0], run_name='__main__')" "$@"
}

echo "=== koopman_lqr.py (Orekit plant, tiny run, no --starts_file)"
run "$HERE/koopman_lqr.py" --plant orbitzoo --train_hw 1 --ood_hw 3 --data_hw 3 \
  --n_samples 300 --horizon 3 --n_eval 4 --clamp 50 --conv_tol 0.1 \
  --q_pos 1 --q_vel 1 --r_u 1 --save k.npz | tee k.log | tail -8
grep -q "\[plant\] orbitzoo" k.log && grep -q "\[data\]" k.log && echo "koopman OK (Orekit)" || echo "koopman FAILED"

echo "=== zubov_surrogate.py (tiny Orekit run, no --starts_file)"
run "$HERE/zubov_surrogate.py" --no_doa --no_anchor --surr_samples 300 --surr_steps 20 \
  --horizon 3 --inner_warmup 5 --n_col 128 --batch 8 --n_outer 1 --refit_every 0 \
  --inner_steps 3 --log_every 1 --eval_starts 4 --final_eval_starts 4 | tee z.log | tail -8
grep -q "final evaluation" z.log && echo "zubov OK (always Orekit)" || echo "zubov FAILED"

echo "(outputs were written to $OUT, which you can delete)"
