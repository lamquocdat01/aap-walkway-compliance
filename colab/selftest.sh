#!/usr/bin/env bash
# Offline checks of the runner scripts (no Colab calls): syntax, progress parser, CURRENT_RUN parsing, prune.
cd /workspace || exit 1
ok=0; bad=0
t() { if eval "$2"; then echo "  ok   $1"; ok=$((ok + 1)); else echo "  FAIL $1"; bad=$((bad + 1)); fi; }
echo "== syntax"
for f in rescue_lib.sh run_colab.sh watch_session.sh fleet.sh fleet_status.sh run_until_done.sh; do
  t "$f" "bash -n $f"
done
echo "== progress_epochs.py"
d=$(mktemp -d)
printf 'epoch,time,train/box_loss,metrics/mAP50(B)\n1,200,1.5,0.3\n2,400,1.4,0.4\n3,600,1.3,0.45\n' > "$d/r.csv"
t "ultralytics results.csv -> 3" '[ "$(python3 progress_epochs.py $d/r.csv)" = 3 ]'
printf ' epoch, time\n' > "$d/e.csv"
t "header only -> 0" '[ "$(python3 progress_epochs.py $d/e.csv)" = 0 ]'
printf 'epoch,step,train/lr,val/mAP_50\n0,49,0.1,\n0,905,,0.67\n1,949,0.1,\n1,1811,,0.70\n2,1849,0.1,\n' > "$d/m.csv"
t "rfdetr metrics.csv (2 val rows) -> 2" '[ "$(python3 progress_epochs.py $d/m.csv)" = 2 ]'
t "missing file -> error" '! python3 progress_epochs.py $d/nope.csv 2>/dev/null'
echo "== read_current"
log() { :; }; . ./rescue_lib.sh
RES="$d"
printf 'k1\n/content/work/runs/k1\nresults.csv\nweights/last.pt\nweights/best.pt\nresults.csv\n' > "$d/CURRENT_RUN.txt"
t "new format" 'read_current && [ "$KEY $RDIR $PROG ${RELS[0]} ${#RELS[@]}" = "k1 /content/work/runs/k1 results.csv weights/last.pt 3" ]'
printf 'k2\n/content/work/runs/k2/weights/last.pt\n' > "$d/CURRENT_RUN.txt"
t "old ultralytics format" 'read_current && [ "$RDIR $PROG ${RELS[1]}" = "/content/work/runs/k2 results.csv weights/best.pt" ]'
printf 'k3\n/content/work/runs/k3/last.ckpt\n' > "$d/CURRENT_RUN.txt"
t "old rfdetr format" 'read_current && [ "$RDIR $PROG ${RELS[0]}" = "/content/work/runs/k3 metrics.csv last.ckpt" ]'
echo "== local name mapping (shell) == notebook mapping (python)"
rel="weights/last.pt"; n="k1__${rel//\//\~}"
t "k1__weights~last.pt" '[ "$n" = "k1__weights~last.pt" ]'
t "python inverse" '[ "$(python3 -c "import sys; print(sys.argv[1][len(\"k1__\"):].replace(\"~\", \"/\"))" "$n")" = "$rel" ]'
echo "== valid_file"
python3 -c "import zipfile; zipfile.ZipFile('$d/a.pt','w').writestr('x','y')"
head -c 100 "$d/a.pt" > "$d/torn.pt"
t "zip ok" 'valid_file $d/a.pt x.pt'
t "torn zip rejected" '! valid_file $d/torn.pt x.pt'
echo '{"a": 1}' > "$d/s.json"; echo '{"a": ' > "$d/b.json"
t "json ok / torn json rejected" 'valid_file $d/s.json state.json && ! valid_file $d/b.json state.json'
echo "== prune_finished"
mkdir -p "$d/resume"; touch "$d/resume/kA__weights~last.pt" "$d/resume/kB__weights~last.pt"
echo 5 > "$d/resume/kA.epoch"; echo 3 > "$d/resume/kB.epoch"; echo '{"kA": {}}' > "$d/state.json"
prune_finished
t "finished kA removed, kB kept" '[ ! -e $d/resume/kA__weights~last.pt ] && [ -e $d/resume/kB__weights~last.pt ]'
rm -rf "$d"
echo "== $ok ok, $bad failed"; [ "$bad" = 0 ]
