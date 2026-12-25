#!/bin/bash
# cook.sh PART... (runs on the machine, in /content/h): builds each part, writes out its motion, tests hand against phone, solves the folds. Waits for free memory, says clearly when something died
cd /content/h; mkdir -p log fin/cache film/test
room() { for i in $(seq 1 200); do [ $(free -m | awk 'NR==2{print $7}') -gt ${1:-5500} ] && return; sleep 4; done; echo "MEMORY stayed low"; }
for p in "$@"; do ok=1
 if [ -z "$NOBUILD" ]; then room 5500; rm -f film/$p.blend; /content/b36/blender -b --python-exit-code 1 --python film/$p.py > log/build_$p.log 2>&1; c=$?; grep -a '^SET\|rror\|line ' log/build_$p.log; [ $c = 0 ] && [ -f film/$p.blend ] || { echo "BUILD FAILED $p (code $c, 137 = out of memory)"; ok=0; }; fi
 [ $ok = 1 ] || continue; [ -n "$NOFOLD" ] && { echo "BUILT $p"; continue; }
 l=$(python3 -c "print(dict(act1=580,act2a=300,act2b=456,act3a=252,act3b=350)['$p'])"); room 3500
 /content/b36/blender -b film/$p.blend --python-exit-code 1 --python film/motion_out.py -- film/test/${p}_motion.npz 1 $l 2>&1 | grep -a 'MOTION\|rror\|NOTE'
 python3 film/hand_check.py film/test/${p}_motion.npz 3; python3 film/fold_part.py film/test/${p}_motion.npz fin/cache $p && python3 film/fold_check.py film/test/${p}_motion.npz fin/cache $p | grep CHECK && echo "COOKED $p"
done
