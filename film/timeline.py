"""The edit. One place for the order and length of everything, used by the cutter and by the sound."""
FPS = 24
EDIT = [('black', 36), ('act1', 1, 580), ('black', 14), ('act2a', 1, 300), ('act2b', 1, 456), ('act3a', 1, 252), ('black', 6), ('act3b', 1, 92), ('black', 20), ('act3b', 93, 216), ('black', 10), ('act3b', 217, 350), ('black', 24), ('title', 112), ('black', 24)]
def length(e): return e[1] if len(e) == 2 else e[2]-e[1]+1
TOTAL = sum(length(e) for e in EDIT)
def at(part, frame):
    """film frame (0 = first) where this source frame is shown"""
    t = 0
    for e in EDIT:
        if e[0] == part and (len(e) == 2 or e[1] <= frame <= e[2]): return t+(frame-e[1] if len(e) == 3 else frame)
        t += length(e)
    raise ValueError((part, frame))
def frames():
    """[(part or None, source frame)] for every film frame"""
    out = []
    for e in EDIT: out += [(e[0], e[1]+i) if len(e) == 3 else (('title', i) if e[0] == 'title' else (None, 0)) for i in range(length(e))]
    return out
if __name__ == '__main__': print('film', TOTAL, 'frames', round(TOTAL/FPS, 1), 's; to render', sum(length(e) for e in EDIT if len(e) == 3))
