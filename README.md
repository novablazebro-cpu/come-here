# COME HERE

A 91-second horror film in which every picture is rendered from code. This repository holds all of it: the scripts, the assets, the sound, the finished film, and a check with which **anyone can render the film themselves and see that it is the same one**.

[![The moving preview: message, mirror, scream, phone](media/preview.webp)](https://github.com/novablazebro-cpu/come-here/releases/tag/v2.0)

**[▶ Watch the film (1920 × 816, 145 MB)](https://github.com/novablazebro-cpu/come-here/releases/download/v2.0/COME_HERE_v2.mp4)** · [small version (16 MB)](https://github.com/novablazebro-cpu/come-here/releases/download/v2.0/COME_HERE_v2_phone.mp4) · [poster](media/poster.jpg) · [how it was made](MAKING_OF.md)

> A man sleeps through a thunderstorm. At 3:07 his phone lights up: *Come here.*

| | |
|---|---|
| ![He reads the message](media/still_act2b_0190.jpg) | ![I see you](media/still_act2b_0440.jpg) |
| ![The mirror](media/still_act2b_0235.jpg) | ![She comes closer](media/still_act3a_0240.jpg) |
| ![Asleep in the storm](media/still_act1_0153.jpg) | ![The phone types by itself](media/still_act3b_0300.jpg) |

## Render it yourself

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/novablazebro-cpu/come-here/blob/main/COME_HERE.ipynb)

Open the notebook in Google Colab, choose a graphics card (*Runtime → Change runtime type → T4 GPU*, the free one is enough) and run the cells from top to bottom:

1. **Get the code**
2. **Set up**: Blender, the free photos and models, the two bodies, her dress
3. **Build one part** of the film: the scene is put together and the cloth gets its folds
4. **Render frames and compare them** with the published film
5. *(if you like)* **Render the whole film**

Without the notebook, on Colab or on any Linux computer with an NVIDIA card (the scripts expect the folder `/content/h`):

```bash
sudo mkdir -p /content && sudo chown $USER /content      # not needed on Colab
git clone https://github.com/novablazebro-cpu/come-here /content/h && cd /content/h
bash setup.sh                     # everything it needs
bash film/cook.sh act2b           # build one part: act1, act2a, act2b, act3a or act3b
python3 verify.py act2b 440       # render picture 440 ("I see you") and compare it with the film
bash render_film.sh 1             # the whole film; 3 instead of 1 on a machine with 12 cores
```

## Is it really the same film?

`verify.py` renders the pictures you choose, gives them the finish of the film and measures how alike they are. It also searches all 2,184 pictures of the published film for the one that fits your render best. That has to be exactly the right moment.

<!-- RESULTS -->

- Two renders are never equal to the last digit: noise and film grain are random and the film is compressed. That is why the check measures likeness instead of comparing files.
- The published files themselves have checksums in [CHECKSUMS.sha256](CHECKSUMS.sha256).
- **What this proves:** the film comes out of this code and these assets, not out of a camera or an AI video generator. **What it cannot prove** is who typed the code. That is told in [MAKING_OF.md](MAKING_OF.md).

## Who made it

The idea, the criticism and the decisions came from [@novablazebro-cpu](https://github.com/novablazebro-cpu). The story details, all code, the pictures, the sound and the edit were made by **Claude** (Claude Opus 5.6, an AI model by Anthropic) working in Claude Code. This is a private project, not one by Anthropic.

## What is where

| | |
|---|---|
| `COME_HERE.ipynb` | the notebook for Google Colab |
| `setup.sh`, `render_film.sh`, `verify.py` | set up, render everything, check |
| `film/act*.py` | the five parts of the film |
| `film/` | acting, cloth, materials, phone, sound, edit, checks |
| `house.py`, `human.py`, `ghost.py`, `gown.py`, `hair.py`, `paint.py` … | the house and the two characters |
| [Release v2.0](https://github.com/novablazebro-cpu/come-here/releases/tag/v2.0) | the film, the painted skins, the sound, a copy of all free assets |

## Licences

The code is under the [MIT licence](LICENSE). The photos and models from Poly Haven and the Blender Foundation are CC0. Sources and details: [CREDITS.md](CREDITS.md).
