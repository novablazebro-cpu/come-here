# How the film was made

*COME HERE* is a 91-second horror film (24 pictures per second, 1920 × 816). Every picture is rendered from code: there is no filmed footage, no motion capture and no AI video in it.

The idea came from a person: a man asleep in a thunderstorm gets the message "Come here", wakes up in a mansion, gets "I see you", and then she comes. Claude, an AI model by Anthropic working in Claude Code, wrote the story details, the shot list, all scripts, the sound and the edit, looked at the results and corrected them. The person watched, criticised and decided. Version 2 exists because of two of their remarks: the textures did not look real enough, and in one shot a finger went through the phone.

## The steps, and where to find them

| Step | Script |
|---|---|
| Two bodies, sculpted from the free Human Base Meshes | `man_body.py`, `ghost_body.py`, `human.py`, `ghost.py` |
| Her dress: cut, sewn and draped; her hair | `gown.py`, `hair.py`, `film/real.py` (`locks`, `single`, `strings`) |
| His hoodie and jeans | `clothes.py`, `film/bind_clothes.py` |
| Painted cloth, hands, eyes | `paint.py`, `film/eye_paint.py` |
| Photo-like skin (see below) | `film/skin_views.py` → `skin_ai.py` → `skin_even.py` → `skin_lid.py` → `skin_finish.py`, `fix_stubble.py` |
| The stormy night behind the window | `film/backdrop.py` |
| Eyelids, lashes, brows, fear | `film/eyelids.py`, `lids_solve.py`, `face_shapes.py`, `man_hair.py` |
| The mansion and the bedroom | `house.py`, `film/mansion.py`, `film/set_bedroom.py`, `film/real.py` |
| Walking, sitting up, being lifted | `film/anim_man.py`, `film/anim_bed.py`, `film/kill.py` |
| His grip on the phone, solved and tested | `film/grip_solve.py`, `film/hand_check.py` |
| Real folds in all cloth (own solver on the graphics card) | `film/fold.py`, `fold_part.py`, `folds.py`, `crumple.py` |
| The phone screens | `film/ui3.py` |
| The five parts of the film: cameras, light, acting | `film/act1.py`, `act2a.py`, `act2b.py`, `act3a.py`, `act3b.py` |
| Rendering | `gpu.py`, `film/run2.sh`, `jobs.txt` |
| Sound, made from nothing but maths | `film/sound_film.py` |
| Edit, motion blur, film look, title | `film/timeline.py`, `cut.py`, `blur2d.py`, `grade.py`, `title.py` |
| Poster | `film/poster_cam.py`, `film/poster.py` |

**The skin** is the only place where a picture model helped. Flat views of the sculpted faces and hands were painted by RealVisXL V5.0, led by depth and surface direction, then the painted light was taken out and the result was projected back onto the sculpture. The stormy landscape behind the bedroom window was painted by the same model. The finished textures are in the release (`come-here-data.tar`), so nobody has to run the model again.

## What made it look real

- **Contact.** Eyes forgive a lot, but not a finger inside a phone. Every frame in which he holds it is measured (`hand_check.py`), and so is every frame with the blanket (`drape_check.py`).
- **Text people know.** A flat blue screen with one white box looks fake at once. A photo as wallpaper, a second notification and the right font look like a phone. In the last shot the keys go down by themselves.
- **Focus on the thing that moves.** The camera now focuses on the phone, not on the point where the phone was planned to be.
- **Clean glass.** A roughness of only 0.06 blurred the mirror by about 9 pixels. At 0 you see her standing behind him.
- **Hair in strings.** More samples made her hair smoother, not more real. Wet hair sticks together: about 8 strands per string, each string with its own waves and its own shade.
- **Creases.** The blanket has 520 single creases as real relief, and faint lines where it lay folded in the cupboard.
- **Round things need many sides.** A drinking glass with 48 sides shows spikes as soon as the lens is sharp. The one in the film has 288, and the water touches the glass.

## Numbers

| | |
|---|---|
| Length | 2,184 pictures, 1,938 of them rendered in 3D |
| Camera shots | 16 |
| Rendered with | Blender 4.5 Cycles (built in Blender 3.6), full size, 48 to 112 samples |
| Machine | one NVIDIA L4 on Google Colab, three renderers at once |
| Time per picture | about 4 to 11 seconds |

## Known weak spots

- From behind, the bottom edge of his hood is a little stiff.
- The sound was built and checked by measuring. Claude cannot hear it.
