#!/usr/bin/env bash
# Fetch finished Kaggle kernels into results/<tag>/ (state.json, csv, preds, best weights) + the executed notebook.
#   docker exec aap-colab bash kaggle_fetch.sh [tag...]      log: results/kaggle.log
cd /workspace || exit 1
log() { echo "[fetch $(date -u '+%m-%d %H:%M:%S')] $*" | tee -a results/kaggle.log; }
TAGS="${*:-h2_rfdetr-s h2_rtdetr-l h1_yolo26s_f11}"
for t in $TAGS; do
  k="trungdngl/aap-resume-${t//_/-}"
  st="$(bash kg.sh kernels status "$k" 2>&1 | tail -1)"
  case "$st" in
    *COMPLETE*) ;;
    *) log "$t: not complete ($st)"; continue ;;
  esac
  d="kaggle_resume/output/$t"; rm -rf "$d"; mkdir -p "$d"
  bash kg.sh kernels output "$k" -p "$d" >/dev/null 2>&1 || { log "$t: output download failed"; continue; }
  out="$(dirname "$(find "$d" -name state.json -path '*out*' | head -1)")"
  if [ -z "$out" ] || [ "$out" = . ]; then log "$t: no out/state.json in the kernel output"; continue; fi
  mkdir -p "results/$t"
  cp -f "$out"/* "results/$t/" 2>/dev/null
  nb="$(find "$d" -maxdepth 1 -name '*.ipynb' | head -1)"; [ -n "$nb" ] && cp -f "$nb" "notebooks/${t}_kaggle_output.ipynb"
  find "$d" -maxdepth 1 -name '*.log' -exec cp -f {} "results/${t}_kaggle.log" \;
  log "$t: fetched $(ls "$out" | wc -l) files -> results/$t ($(python3 -c "import json;print(list(json.load(open('results/$t/state.json'))))"))"
done
