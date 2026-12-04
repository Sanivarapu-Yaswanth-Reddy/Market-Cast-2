#!/usr/bin/env bash
# Entry point of a MarketCast training job on Vertex AI (Google Cloud). Runs INSIDE the job's container.
#
# What it does, in order:
#   1. copies code + caches from the Cloud Storage bucket (mounted by Vertex at /gcs/<bucket>) to local disk
#      (the feature store is memory-mapped and read randomly; local SSD is far faster than the bucket mount)
#   2. installs the few Python packages the container lacks
#   3. restores runs/<name>/ from the bucket, so a re-submitted job RESUMES from its last checkpoint
#   4. runs the requested command (normally `python -m marketcast train ...`) while a background loop copies
#      runs/ back to the bucket every 10 minutes: a job stopped by the timeout or the spend cap loses at most
#      10 minutes of work
#   5. final copy of runs/, reports/scores/ and logs/ to the bucket
#
# Usage (set by scripts/cloud_vertex.ps1, never typed by hand):
#   job_entry.sh <bucket> <run_name> -- <command ...>
set -euo pipefail
BUCKET="$1"; RUN="$2"; shift 2
[ "${1:-}" = "--" ] && shift
SRC="/gcs/${BUCKET}"
WORK=/tmp/mc
echo "[entry] $(date -u +%FT%TZ) bucket=${BUCKET} run=${RUN} cmd=$*"
nvidia-smi || echo "[entry] WARNING: nvidia-smi failed (no GPU visible?)"

mkdir -p "${WORK}/data"
tar -xzf "${SRC}/code/marketcast_code.tgz" -C "${WORK}"
for d in targets features graph; do
  echo "[entry] copying data/${d} ..."
  cp -r "${SRC}/data/${d}" "${WORK}/data/"
done
du -sh "${WORK}/data"/* || true

python -m pip install --quiet --no-cache-dir "pandas>=2.2" "pyarrow>=15" "scipy>=1.11" "pyyaml>=6" 2>&1 | tail -n 3 || true
python -c "import torch, pandas, numpy; print('[entry] torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-', 'pandas', pandas.__version__, 'numpy', numpy.__version__)"

export PYTHONPATH="${WORK}/src"
export MARKETCAST_DATA="${WORK}/data"
export MARKETCAST_NO_TORCH_PRELOAD=1
export MARKETCAST_SRC="${SRC}"          # lets train.init_from=runs/<earlier run>/ckpt_best.pt read from the bucket
cd "${WORK}"
mkdir -p runs reports/scores logs
if [ -d "${SRC}/runs/${RUN}" ]; then
  echo "[entry] restoring runs/${RUN} from the bucket (resume)"
  cp -r "${SRC}/runs/${RUN}" runs/
fi
[ -f "${SRC}/runs/registry.jsonl" ] && cp "${SRC}/runs/registry.jsonl" runs/registry.jsonl

sync_out() {
  mkdir -p "${SRC}/runs" "${SRC}/reports/scores" "${SRC}/logs"
  for r in runs/*/; do
    [ -d "$r" ] && mkdir -p "${SRC}/${r}" && cp -r "${r}." "${SRC}/${r}" 2>/dev/null || true
  done
  [ -f runs/registry.jsonl ] && cp runs/registry.jsonl "${SRC}/runs/registry.jsonl" || true
  cp -r reports/scores/. "${SRC}/reports/scores/" 2>/dev/null || true
  cp -r logs/. "${SRC}/logs/" 2>/dev/null || true
}
( while true; do sleep 600; sync_out; echo "[entry] $(date -u +%T) synced runs/ to bucket"; done ) &
SYNC_PID=$!
trap 'echo "[entry] stopping: final sync"; kill ${SYNC_PID} 2>/dev/null || true; sync_out' EXIT

set +e
"$@"
RC=$?
set -e
echo "[entry] command finished with exit code ${RC}"
exit ${RC}
