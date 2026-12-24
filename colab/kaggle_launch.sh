#!/usr/bin/env bash
# Move the unfinished jobs from Colab to Kaggle: upload the rescued checkpoint sets as a private dataset, wait until
# Kaggle has processed it, then push one GPU kernel per job.   docker exec -d aap-colab bash kaggle_launch.sh
#   log: results/kaggle.log     status: bash kg.sh kernels status trungdngl/aap-resume-<tag>
cd /workspace || exit 1
LOG=results/kaggle.log
log() { echo "[kaggle $(date -u '+%m-%d %H:%M:%S')] $*" >> "$LOG"; }
TAGS="${TAGS:-h2_rfdetr-s h2_rtdetr-l h1_yolo26s_f11}"
DS=trungdngl/aap-colab-resume
log "build dataset folder"
python3 make_kaggle_resume.py dataset >> "$LOG" 2>&1 || { log "dataset build FAILED"; exit 1; }
python3 make_kaggle_resume.py kernel $TAGS >> "$LOG" 2>&1 || { log "kernel build FAILED"; exit 1; }
if bash kg.sh datasets status "$DS" 2>/dev/null | grep -qi ready; then
  log "dataset exists -> new version"
  bash kg.sh datasets version -p kaggle_resume/dataset -m "rescued sets $(date -u +%F_%H%M)" -r zip >> "$LOG" 2>&1
else
  log "create private dataset $DS (~1.3 GB upload)"
  bash kg.sh datasets create -p kaggle_resume/dataset -r zip >> "$LOG" 2>&1
fi
rc=$?; log "upload rc=$rc"; [ $rc = 0 ] || exit 1
for i in $(seq 1 60); do                                   # Kaggle processes the upload before kernels can mount it
  s="$(bash kg.sh datasets status "$DS" 2>&1)"; log "dataset status: $s"
  echo "$s" | grep -qi ready && break; sleep 60
done
for t in $TAGS; do
  log "push kernel $t"
  bash kg.sh kernels push -p "kaggle_resume/kernels/$t" --accelerator NvidiaTeslaT4 >> "$LOG" 2>&1
  log "push $t rc=$?"
done
log "LAUNCHED"
