#!/bin/bash
# render_film.sh [WORKERS] : the whole film. Builds the five parts, renders all 1,938 frames in final quality (jobs.txt), then edits picture and sound -> my_COME_HERE.mp4
# WORKERS = Blenders at the same time: 3 on a Colab L4 (12 cores, 52 GB), 1 on the free T4. It may be stopped and started again: finished frames are kept.
cd /content/h || exit 1; K=${1:-1}
for p in act1 act2a act2b act3a act3b; do [ -f film/$p.blend ] && [ -f fin/cache/${p}_Hood.pc2 ] || bash film/cook.sh $p; [ -f film/$p.blend ] || { echo "$p could not be built, see log/build_$p.log"; exit 1; }; done
rm -f log/run2.txt stop_after more_jobs; echo "rendering, progress: ls fin/act*/*.png | wc -l"; bash film/run2.sh $K; cat log/run2.txt
python3 film/cut.py /content/h/fin /content/h/my_COME_HERE.mp4 816 && python3 film/final_check.py my_COME_HERE.mp4 fin && ls -la my_COME_HERE.mp4
