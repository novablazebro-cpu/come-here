#!/bin/bash
# setup.sh : gets everything the film needs. Made for Google Colab with a graphics card (the free T4 is enough); any Linux with an NVIDIA card works too.
# The repository has to lie in /content/h, because the original scripts use that path.   Log files: /content/h/log
cd /content/h 2>/dev/null || { echo "Please clone the repository to /content/h first"; exit 1; }
REL=${REL:-https://github.com/novablazebro-cpu/come-here/releases/download/v2.0}; T0=$(date +%s); say() { echo "[$(( $(date +%s)-T0 )) s] $*"; }
SUDO=""; [ "$(id -u)" != 0 ] && SUDO=sudo
nvidia-smi -L || { echo "No NVIDIA graphics card found. On Colab: Runtime > Change runtime type > T4 GPU"; exit 1; }
mkdir -p ghost_work man_work textures/ghost textures/real assets human log fin/cache film/test media renders /content/b36 /content/b45

# ---- programs: Blender 3.6 builds the scenes, Blender 4.5 renders them
blender() { [ -x /content/$1/blender ] && return; wget -q --tries=4 "https://download.blender.org/release/$2" -O /content/$1.txz && tar xf /content/$1.txz -C /content/$1 --strip-components=1; rm -f /content/$1.txz; }
blender b36 Blender3.6/blender-3.6.23-linux-x64.tar.xz & blender b45 Blender4.5/blender-4.5.18-linux-x64.tar.xz &
($SUDO apt-get -qq update; $SUDO apt-get -qq install -y wget unzip ffmpeg libxi6 libxxf86vm1 libxfixes3 libxrender1 libgl1 libxkbcommon0 libsm6 libegl1) > log/apt.log 2>&1 &
python3 -c "import torch, scipy, cv2, numpy, PIL" 2>/dev/null || pip install -q torch scipy opencv-python-headless numpy pillow

# ---- files of this film from the release page: painted skins, night sky, sound, and the published film itself for the comparison
get() { for k in 1 2 3; do [ -f "$1" ] && [ "$(sha256sum "$1" | cut -c1-64)" = "$2" ] && return 0; wget -q --tries=3 "$REL/$(basename "$1")" -O "$1"; done; echo "DOWNLOAD FAILED $1"; return 1; }
sum() { grep " $1\$" CHECKSUMS.sha256 | cut -c1-64; }
get come-here-data.tar "$(sum come-here-data.tar)" & get media/COME_HERE_v2.mp4 "$(sum COME_HERE_v2.mp4)" & wait
/content/b36/blender --version | head -1; /content/b45/blender --version | head -1; say "programs and film files are here"

# ---- free (CC0) photos and models from Poly Haven and the Blender Foundation; if a server is down: my copy from the release page
cat > log/photos.py <<'P'
import os, hashlib, concurrent.futures as cf
def g(l):
    u, n, m = l.split()[:3]; p = 'textures/real/'+n
    for _ in range(3):
        if os.path.exists(p) and hashlib.md5(open(p, 'rb').read()).hexdigest() == m: return 1
        os.system("wget -q --tries=2 -O '%s' '%s'" % (p, u))
    return int(os.path.exists(p) and hashlib.md5(open(p, 'rb').read()).hexdigest() == m)
L = [l for l in open('tex_list.txt') if l.strip()]
with cf.ThreadPoolExecutor(6) as e: n = sum(e.map(g, L))
print('photos', n, 'of', len(L)); raise SystemExit(n != len(L))
P
(python3 log/photos.py > log/photos.log 2>&1; echo $? > log/photos.rc) & (python3 fetch_assets.py > log/assets.log 2>&1; echo $? > log/assets.rc) & wait; tail -qn 1 log/photos.log log/assets.log
if [ "$(cat log/photos.rc)$(cat log/assets.rc)" != 00 ]; then echo "taking the copy from the release page"; get come-here-cc0-assets.tar "$(sum come-here-cc0-assets.tar)" && tar xf come-here-cc0-assets.tar && rm -f come-here-cc0-assets.tar; fi
[ -d human/human-base-meshes-bundle-v1.1.0 ] || unzip -qo human/bundle.zip -d human; tar xf come-here-data.tar; say "photos and models are here"

# ---- the two bodies are sculpted, her clothes are cut, skins and cloth are painted
B=/content/b36/blender; $B -b --python-exit-code 1 --python man_body.py > log/body.log 2>&1 & P1=$!; $B -b --python-exit-code 1 --python ghost_body.py > log/body2.log 2>&1 & P2=$!
wait $P1 || { echo "FAILED: man_body.py, see log/body.log"; exit 1; }; wait $P2 || { echo "FAILED: ghost_body.py, see log/body2.log"; exit 1; }; say "both bodies are sculpted"
TRUST_DRAPE=1 python3 gown.py > log/gown.log 2>&1 || { echo "FAILED: gown.py, see log/gown.log"; exit 1; }
python3 paint.py hands eye nail lace gown skirt over ruffle strip man_hands > log/paint.log 2>&1 || { echo "FAILED: paint.py, see log/paint.log"; exit 1; }
tar xf come-here-data.tar; say "SETUP DONE. Next: bash film/cook.sh act2b   (or act1, act2a, act3a, act3b)"
