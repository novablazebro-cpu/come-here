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

`verify.py` renders the pictures you choose, gives them the finish of the film and measures how alike they are. It also searches all 2,184 pictures of the published film for the one that fits your render best. That has to be the right moment; in slow shots the picture right before or after it may fit just as well.

Tested on 27 December 2026 on a fresh Google Colab machine with a T4 card, using nothing but this public repository and its release:

![Left the published film, right the same moments rendered on the test machine](media/render_check.jpg)

| Part, picture | Moment in the film | Likeness (SSIM, 1 = identical) | Best other scene | Result |
|---|---|---|---|---|
| act1, 541 | 24.0 s | 0.989 | 0.36 | same picture |
| act2a, 60 | 28.7 s | 0.985 | 0.46 | same picture |
| act2b, 285 | 50.6 s | 0.985 | 0.66 | same picture |
| act2b, 440 | 57.0 s | 0.979 | 0.56 | same picture |
| act3a, 190 | 65.6 s | 0.980 | 0.65 | same picture |
| act3b, 300 | 82.2 s | 0.983 | 0.63 | same picture |

Setting up took 6 minutes, building a part 2 to 7 minutes, and the check 1 to 5 minutes. All 1,938 pictures were not rendered again in this test; that was done once, for the film itself.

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
