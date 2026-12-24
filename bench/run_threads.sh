#!/usr/bin/env bash
# CPU thread-count runs: SC3s on the lung atlas, sklearn and E-Means CPU at 1, 4 and 8 threads.
# Thread order and variant order alternate by seed, so slow drift doesn't line up with either.
set -u
cd "$(dirname "$0")/.."
status=0
for seed in 0 1 2 3 4; do
  if (( seed % 2 == 0 )); then threads=(1 4 8); variants=(sklearn emeans-cpu)
  else threads=(8 4 1); variants=(emeans-cpu sklearn); fi
  for t in "${threads[@]}"; do
    for v in "${variants[@]}"; do
      echo "== seed $seed, $t threads, $v"
      python3 bench/run_matrix.py --pipelines hlca_sc3s --variants "$v" --seeds "$seed" --threads "$t" || status=1
      sleep 10
    done
  done
done
echo "thread runs finished, status $status"
exit $status
