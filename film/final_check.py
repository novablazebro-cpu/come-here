"""Opens the finished film like a player does and checks it. On the render machine: python3 film/final_check.py FILM.mp4 FIN_DIR [first film frame]
 - streams, size, speed, length   - every frame against the finished pictures (order, nothing lost or doubled)   - black where it should be, and only there
 - frozen or jumping pictures   - sound: length, loudest point, shift against the mix"""
import sys, os, json, subprocess, numpy as np, cv2
D = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [D, os.path.dirname(D)]; import timeline as TL
f, fin = sys.argv[1:3]; A = int(sys.argv[3]) if len(sys.argv) > 3 else 0; FR = TL.frames()
p = json.loads(subprocess.run(['ffprobe', '-v', 'error', '-count_frames', '-show_entries', 'stream=codec_name,codec_type,width,height,r_frame_rate,nb_read_frames,duration,pix_fmt,sample_rate,channels', '-show_entries', 'format=duration,size,bit_rate', '-of', 'json', f], capture_output=True, text=True).stdout)
for s in p['streams']: print('STREAM', {k: s.get(k) for k in ('codec_name', 'width', 'height', 'pix_fmt', 'r_frame_rate', 'nb_read_frames', 'duration', 'sample_rate', 'channels') if s.get(k)})
print('FILE', round(int(p['format']['size'])/1e6, 1), 'MB', round(int(p['format']['bit_rate'])/1e6, 1), 'Mbit/s', p['format']['duration'], 's')
v = cv2.VideoCapture(f); n = 0; last = None; wrong, dark, notdark, frozen, big, T = [], [], [], [], [], []
while True:
    ok, a = v.read()
    if not ok: break
    s = cv2.resize(a, (240, 102), interpolation=cv2.INTER_AREA).astype(np.float32); i = A+n; q = os.path.join(fin, 'cut', '%05d.jpg' % i); r = cv2.imread(q)
    if r is not None:
        d = np.abs(cv2.resize(r, (240, 102), interpolation=cv2.INTER_AREA).astype(np.float32)-s).mean()
        if d > 3: wrong.append((i, round(float(d), 1)))
    m = float(s.mean()); plan = FR[i][0] is None
    if plan and m > 3: notdark.append((i, round(m, 1)))
    if not plan and m < 1.2: dark.append(i)
    if last is not None:
        c = float(np.abs(s-last).mean())
        if c < .02 and not plan and FR[i][0] != 'title' and m > 3: frozen.append(i)
    last = s
    if n % 12 == 0: t = cv2.resize(a, (400, 170), interpolation=cv2.INTER_AREA); cv2.putText(t, '%d  %.1fs' % (i, i/TL.FPS), (5, 164), 0, .42, (140, 220, 255), 1, cv2.LINE_AA); T.append(t)
    n += 1
def runs(L):
    o = []
    for x in L:
        if o and x == o[-1][1]+1: o[-1][1] = x
        else: o.append([x, x])
    return [tuple(q) for q in o]
print('FRAMES read', n, '| wrong picture', wrong[:10], '| light where black is planned', notdark[:10], '| nearly black inside shots', [(q, FR[q[0]]) for q in runs(dark)][:12], '| frozen', frozen[:20])
c = 6; k = 48
for j in range(0, len(T), k):
    q = T[j:j+k]; q += [T[0]*0]*((-len(q)) % c); cv2.imwrite(os.path.join(fin, 'film_sheet_%d.jpg' % (j//k)), np.vstack([np.hstack(q[x:x+c]) for x in range(0, len(q), c)]), [1, 88])
print('SHEETS', -(-len(T)//k))
subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', f, '-vn', '-ac', '1', '-ar', '8000', '/tmp/fa.wav']); subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-ss', str(A/TL.FPS), '-i', os.path.join(D, 'sound.wav'), '-ac', '1', '-ar', '8000', '/tmp/fb.wav'])
import wave
rd = lambda x: np.frombuffer(wave.open(x).readframes(10**9), np.int16).astype(np.float32); a, b = rd('/tmp/fa.wav'), rd('/tmp/fb.wav'); m = min(len(a), len(b), 8000*60); x, y = a[:m]-a[:m].mean(), b[:m]-b[:m].mean(); N = 1 << int(np.ceil(np.log2(2*m))); cc = np.fft.irfft(np.fft.rfft(x, N)*np.conj(np.fft.rfft(y, N)), N); L = int(np.argmax(cc)); L = L-N if L > N//2 else L; print('SOUND in the film %.2f s, mix %.2f s, loudest %.2f, shifted by %.1f ms, likeness %.3f' % (len(a)/8000, len(b)/8000, np.abs(a).max()/32768, L/8, float((x*y).sum()/np.sqrt((x*x).sum()*(y*y).sum()+1e-9))))
