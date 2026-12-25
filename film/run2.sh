#!/bin/bash
# run2.sh WORKERS (on the machine): renders everything listed in /content/h/jobs.txt, one shot after the other: "part first last PCT SAMPLES SHUTTER"  (SHUTTER 0 = no motion blur)
# finished frames are kept, gaps are filled, each part is inspected when its last shot is done. New lines may be added at the end while it runs. "touch stop_after" ends it after the current shot
cd /content/h; K=${1:-2}; mkdir -p fin log; echo -600 > /proc/self/oom_score_adj 2>/dev/null; i=0
while :; do
 i=$((i+1)); q=$(sed -n ${i}p jobs.txt | tr -d '\r'); [ -z "$q" ] && { [ -f more_jobs ] && { i=$((i-1)); sleep 10; continue; }; break; }; [ -f stop_after ] && { echo STOPPED; break; }
 read p a b pc n mb <<< "$q"; t0=$(date +%s); [ "$mb" = 0 ] && unset MB || export MB=$mb
 one() { /content/b45/blender -b film/$p.blend --python-exit-code 1 --python gpu.py -- /content/h/fin/$p $n $pc $1 > log/r_${p}_${a}_$2.log 2>&1; }
 for k in $(seq 0 $((K-1))); do (for t in 1 2 3; do one $((a+k)):$b:$K $k && break; sleep 5; done) & done; wait; one $a:$b:1 fill
 c=$(ls fin/$p | grep -c '^[0-9]*\.png$'); echo "SHOT $p $a-$b done in $(( ($(date +%s)-t0)/60 )) min, $p has $c frames" >> log/run2.txt
 grep -q "^$p " <(sed -n "$((i+1)),\$p" jobs.txt) || python3 film/qa.py /content/h/fin $p >> log/run2.txt 2>&1
done; echo ALL_PARTS >> log/run2.txt
