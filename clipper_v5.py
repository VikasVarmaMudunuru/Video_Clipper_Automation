"""Video Clipper v5: viral-moment scoring, multi-ratio export, face reframe, watermark removal, GPU encoding.
Needs: ffmpeg (+ffprobe) on PATH, and yt-dlp for URLs (pip install -U yt-dlp).
Optional: pip install faster-whisper opencv-python   (captions/hook search, speaker reframe)
Run:   python clipper_v5.py
"""
import importlib.util, io, json, os, re, shutil, subprocess, tempfile, threading, time, uuid, webbrowser, zipfile
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs, unquote

ROOT = os.path.dirname(os.path.abspath(__file__))
UP, OUT = os.path.join(ROOT, "uploads"), os.path.join(ROOT, "clips")
os.makedirs(UP, exist_ok=True)
os.makedirs(OUT, exist_ok=True)
JOBS = {}
HAS_WHISPER = importlib.util.find_spec("faster_whisper") is not None
HAS_CV = importlib.util.find_spec("cv2") is not None
_WM = {}


def transcribe_full(job, src, dur, lo=0, hi=99):
    from faster_whisper import WhisperModel
    if "m" not in _WM:
        upd(job, "analyze", 0, "Loading speech model (first run downloads ~150 MB)")
        _WM["m"] = WhisperModel("base", device="cpu", compute_type="int8")
    out = []
    for sg in _WM["m"].transcribe(src, vad_filter=True)[0]:
        if job["cancel"]:
            raise Cancelled()
        out.append((sg.start, sg.end, sg.text))
        upd(job, "analyze", lo + (hi - lo) * min(1, sg.end / dur), "Reading the transcript")
    return out
P = subprocess


class Cancelled(Exception):
    pass


def ts(s):
    t = 0
    for x in s.strip().split(":"):
        t = t * 60 + float(x)
    return t


def duration(src):
    r = P.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", src],
              capture_output=True, text=True)
    return float(r.stdout.strip())


def tg(t):
    return f"{int(t // 60)}m{int(t % 60):02d}s"


def upd(job, stage, pct, msg=None):
    done = 0.0
    for s, w in job["plan"]:
        if s == stage:
            break
        done += w
    w = dict(job["plan"])[stage]
    job.update(stage=stage, pct=round(pct, 1), overall=round(min(100, done + w * pct / 100), 1))
    if msg is not None:
        job["msg"] = msg


def stream(job, cmd, on_line, cwd=None):
    p = P.Popen(cmd, stdout=P.PIPE, stderr=P.STDOUT, text=True, bufsize=1, errors="replace", cwd=cwd)
    job["proc"] = p
    for line in p.stdout:
        on_line(line)
    p.wait()
    if job["cancel"]:
        raise Cancelled()
    return p.returncode


def download(job, url, maxh=1080):
    folder = os.path.join(UP, uuid.uuid4().hex[:8])
    os.makedirs(folder)
    state, tail = {"pass": 0, "last": 0}, []
    cmd = ["yt-dlp", "--newline", "--no-playlist", "--restrict-filenames", "-f", f"bv*[height<={maxh}]+ba/b", "-S", "res,vcodec:h264,acodec:m4a",
           "--merge-output-format", "mp4", "-o", os.path.join(folder, "%(title).80s.%(ext)s"), url]

    def on(line):
        tail.append(line.strip())
        m = re.search(r"\[download\]\s+([\d.]+)%.*?(?:at\s+(\S+))?", line)
        if m:
            p = float(m.group(1))
            if p < state["last"] - 40:
                state["pass"] += 1
            state["last"] = p
            sp = re.search(r"at\s+(\S+)", line)
            upd(job, "download", min(99, (state["pass"] * 100 + p) / 2), "Downloading video" + (f" at {sp.group(1)}" if sp else ""))
        elif "Merger" in line:
            upd(job, "download", 99, "Merging video + audio")

    if stream(job, cmd, on) != 0:
        raise RuntimeError("Download failed: " + (tail[-1] if tail else "unknown error"))
    files = [f for f in os.listdir(folder) if not f.endswith((".part", ".ytdl"))]
    files.sort(key=lambda f: not f.endswith(".mp4"))
    return os.path.join(folder, files[0])


HOOK = re.compile(r"\?|\b(?:wait|secret|never|crazy|insane|nobody|truth|mistake|shocking|worst|best|biggest|why|how|unbelievable|omg|wow|\d{2,})\b", re.I)


def audio_rms(job, src, dur, lo, hi):
    rms = []

    def one(line):
        m = re.search(r"RMS_level=(-?[\d.]+|-inf)", line)
        if m:
            rms.append(max(-60.0, float(m.group(1))) + 60)
        m = re.match(r"out_time_(?:ms|us)=(\d+)", line)
        if m:
            upd(job, "analyze", lo + (hi - lo) * min(1, int(m.group(1)) / 1e6 / dur), "Listening for peaks and reactions")

    stream(job, ["ffmpeg", "-i", src, "-vn", "-af",
                 "aresample=16000,asetnsamples=n=16000:p=0,astats=metadata=1:reset=1,ametadata=print:key=lavfi.astats.Overall.RMS_level",
                 "-progress", "pipe:1", "-nostats", "-f", "null", "-"], one)
    return rms


def motion_curve(job, src, dur, lo, hi):
    pts, t = {}, [0.0]

    def on(line):
        m = re.search(r"pts_time:([\d.]+)", line)
        if m:
            t[0] = float(m.group(1))
        m = re.search(r"lavfi\.scene_score=([\d.]+)", line)
        if m:
            pts.setdefault(int(t[0]), []).append(float(m.group(1)))
        m = re.match(r"out_time_(?:ms|us)=(\d+)", line)
        if m:
            upd(job, "analyze", lo + (hi - lo) * min(1, int(m.group(1)) / 1e6 / dur), "Scoring visual action")

    stream(job, ["ffmpeg", "-i", src, "-vf", "fps=2,scale=160:-2,select='gte(scene,0)',metadata=print", "-an",
                 "-progress", "pipe:1", "-nostats", "-f", "null", "-"], on)
    return [sum(pts.get(s, [0])) / max(1, len(pts.get(s, [0]))) for s in range(int(dur) + 1)]


def zs(x):
    n = max(1, len(x))
    m = sum(x) / n
    sd = (sum((v - m) ** 2 for v in x) / n) ** .5 or 1
    return [max(-2.0, min(3.0, (v - m) / sd)) for v in x]


def smooth(x, k=2):
    return [sum(x[max(0, i - k):i + k + 1]) / len(x[max(0, i - k):i + k + 1]) for i in range(len(x))]


def viral(job, src, dur, d):
    """Score every second on audio energy, sudden reaction spikes, on-screen action (+ spoken hooks),
    then pick the best windows. Windows are scored on their opening seconds too (retention) and
    snapped to quiet moments so clips don't start or end mid-word."""
    n, hooks = int(dur) + 1, bool(d.get("hooks")) and HAS_WHISPER
    fit = lambda x: (list(x) + [x[-1] if x else 0.0] * n)[:n]
    rms = fit(audio_rms(job, src, dur, 0, 35 if hooks else 50))
    mot = fit(motion_curve(job, src, dur, 35 if hooks else 50, 70 if hooks else 98))
    peak = [0.0] + [max(0.0, rms[i] - rms[i - 1]) for i in range(1, n)]
    spk, hk = [0.0] * n, [0.0] * n
    if hooks:
        for st, en, tx in transcribe_full(job, src, dur, 70, 98):
            for s in range(int(st), min(n, int(en) + 1)):
                spk[s] += len(tx.split()) / max(1.0, en - st)
                hk[s] = max(hk[s], 1.0 if HOOK.search(tx) else 0.0)
    zr, zp, zm = zs(smooth(rms, 1)), zs(smooth(peak)), zs(smooth(mot))
    zk = zs(smooth(spk)) if hooks else [0.0] * n
    sig = [.5 * a + .25 * b + .25 * c + .15 * e + .35 * h for a, b, c, e, h in zip(zr, zp, zm, zk, hk)]
    L, N = max(5, min(int(float(d["blen"])), n - 1)), max(1, int(float(d["bcount"])))
    pre = [0.0]
    for v in sig:
        pre.append(pre[-1] + v)
    last = max(1, n - L + 1)
    ws = [(pre[i + L] - pre[i]) / L + .6 * (pre[min(n, i + 3)] - pre[i]) / 3 for i in range(last)]
    picks = []
    for i in sorted(range(last), key=lambda i: -ws[i]):
        if all(abs(i - j) >= L for j in picks):
            picks.append(i)
        if len(picks) == N:
            break

    def snap(t, r=2):
        return min(range(max(0, t - r), min(n - 1, t + r) + 1), key=lambda j: (rms[j], abs(j - t)))

    lo, hi = min(ws), max(ws)
    meta, segs = [], []
    for i in sorted(picks):
        a, e = snap(i), snap(min(n - 1, i + L))
        if e - a < L * .6:
            a, e = i, i + L
        pc = round(100 * sum(w < ws[i] for w in ws) / len(ws))
        why = []
        if max(zp[i:i + L]) > 1.5:
            why.append("sudden spike (laugh, shout or reaction)")
        if sum(zm[i:i + L]) / L > .4:
            why.append("lots of on-screen action")
        if sum(zr[i:i + 3]) / 3 > .4:
            why.append("strong opening seconds")
        if max(hk[i:i + L]) > 0:
            why.append("hook line in the speech")
        meta.append({"score": round((pc + 100 * (ws[i] - lo) / ((hi - lo) or 1)) / 2),
                     "why": " · ".join(why) or f"More energetic than {pc}% of the video"})
        segs.append((a, min(dur, e)))
    sm = smooth(sig, 2)
    mn, mx = min(sm), max(sm)
    job["curve"] = [round(100 * (v - mn) / ((mx - mn) or 1)) for v in sm]
    job["marks"], job["dur"], job["meta"] = [[a, b] for a, b in segs], dur, meta
    return segs or [(0, min(L, dur))]


def segments(job, src, d, dur):
    mode = d["mode"]
    if mode == "every":
        n = max(1.0, float(d["seconds"]))
        starts = [k * n for k in range(int(dur // n) + 1)]
        return [(a, min(a + n, dur)) for a in starts if a < dur - 0.5]
    if mode == "manual":
        out = []
        for line in d["ranges"].splitlines():
            if "-" in line:
                a, b = line.split("-", 1)
                out.append((ts(a), min(ts(b), dur)))
        return [s for s in out if s[1] - s[0] > 0.2]
    if mode == "search":
        if not HAS_WHISPER:
            raise RuntimeError("Search needs: pip install faster-whisper")
        ws = [(w[:-3] if len(w) > 6 else w) for w in re.findall(r"\w+", d.get("query", "").lower()) if len(w) > 2]
        if not ws:
            raise RuntimeError("Type what you want to find first")
        mg = []
        for st, en, tx in transcribe_full(job, src, dur):
            k = sum(tx.lower().count(w) for w in ws)
            if k:
                if mg and st - mg[-1][1] < 8:
                    mg[-1][1], mg[-1][2] = en, mg[-1][2] + k
                else:
                    mg.append([st, en, k])
        mg = [m for m in mg if m[1] - m[0] > 2]
        job["meta"] = [{"why": f"Mentions your search {m[2]}x"} for m in mg]
        return [(max(0, m[0] - 3), min(dur, m[1] + 4)) for m in mg]
    if mode == "best":
        return viral(job, src, dur, d)
    if mode == "pauses":
        cuts, minlen, st = [0.0], float(d["minlen"]), [0.0]

        def onp(line):
            m = re.search(r"silence_start: ([\d.]+)", line)
            if m:
                st[0] = float(m.group(1))
            m = re.search(r"silence_end: ([\d.]+)", line)
            if m:
                mid = (st[0] + float(m.group(1))) / 2
                if mid - cuts[-1] >= minlen:
                    cuts.append(mid)
            m = re.match(r"out_time_(?:ms|us)=(\d+)", line)
            if m:
                upd(job, "analyze", min(1, int(m.group(1)) / 1e6 / dur) * 100, f"Listening for pauses ({len(cuts)} found)")

        stream(job, ["ffmpeg", "-i", src, "-vn", "-af", "silencedetect=noise=-30dB:d=0.6", "-progress", "pipe:1",
                     "-nostats", "-f", "null", "-"], onp)
        cuts.append(dur)
        return [(a, b) for a, b in zip(cuts, cuts[1:]) if b - a > 0.5]
    cuts, thr, minlen = [0.0], float(d["threshold"]), float(d["minlen"])

    def on(line):
        m = re.search(r"pts_time:([\d.]+)", line)
        if m and float(m.group(1)) - cuts[-1] >= minlen:
            cuts.append(float(m.group(1)))
        m = re.match(r"out_time_(?:ms|us)=(\d+)", line)
        if m:
            f = min(1, int(m.group(1)) / 1e6 / dur)
            upd(job, "analyze", f * 100, f"Scanning for scene changes ({len(cuts)} found)")

    cmd = ["ffmpeg", "-i", src, "-vf", f"scale=320:-2,select='gt(scene,{thr})',showinfo", "-an",
           "-progress", "pipe:1", "-nostats", "-f", "null", "-"]
    stream(job, cmd, on)
    cuts.append(dur)
    return [(a, b) for a, b in zip(cuts, cuts[1:]) if b - a > 0.5]


RAT = {"9x16": (1080, 1920), "4x5": (1080, 1350), "1x1": (1080, 1080), "16x9": (1920, 1080)}
QUAL = {"fast": (23, "veryfast", 25, "p3"), "good": (18, "medium", 20, "p5"), "max": (14, "slow", 17, "p7")}
VOICE = "highpass=f=80,acompressor=threshold=-20dB:ratio=3:attack=5:release=80,loudnorm=I=-14:TP=-1.5:LRA=11"
_ENC = {}


def enc():
    """Use the NVIDIA GPU encoder when ffmpeg + driver support it (much faster), else x264."""
    if "v" not in _ENC:
        try:
            r = P.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=black:s=320x240:d=0.2",
                       "-c:v", "h264_nvenc", "-f", "null", "-"], capture_output=True, text=True)
            _ENC["v"] = "nvenc" if r.returncode == 0 else "x264"
        except Exception:
            _ENC["v"] = "x264"
    return _ENC["v"]


def venc(q):
    crf, pr, cq, npst = QUAL.get(q or "good", QUAL["good"])
    if enc() == "nvenc":
        return ["-c:v", "h264_nvenc", "-preset", npst, "-rc", "vbr", "-cq", str(cq), "-b:v", "0", "-maxrate", "40M", "-bufsize", "80M"]
    return ["-c:v", "libx264", "-preset", pr, "-crf", str(crf), "-maxrate", "40M", "-bufsize", "80M"]


def reframe_cx(src, a, b):
    """Median horizontal face position (0..1) across the clip, so vertical crops follow the speaker."""
    if not HAS_CV:
        return None
    import cv2, statistics
    try:
        cc = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        if cc.empty():
            return None
    except Exception:
        return None
    cap, xs = cv2.VideoCapture(src), []
    for k in range(12):
        cap.set(cv2.CAP_PROP_POS_MSEC, (a + (b - a) * (k + .5) / 12) * 1000)
        ok, fr = cap.read()
        if not ok:
            continue
        sm = cv2.resize(fr, (480, max(2, int(fr.shape[0] * 480 / fr.shape[1]))))
        f = cc.detectMultiScale(cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY), 1.1, 5, minSize=(28, 28))
        if len(f):
            x, y, w, h = max(f, key=lambda r: r[2] * r[3])
            xs.append((x + w / 2) / sm.shape[1])
    cap.release()
    return statistics.median(xs) if len(xs) >= 3 else None


def build_cmd(d, src, a, b, out, keep=None, music=None, ratio="orig", cx=None):
    loud, zoom, grade, wms = d.get("loud"), d.get("zoom"), d.get("grade"), d.get("wms") or []
    tail = ["-movflags", "+faststart", "-progress", "pipe:1", "-nostats", out]
    wmf, cut = [], [0, 0, 0, 0]
    if wms or cx is not None:
        sw, sh = size(src)
    for bx in wms:  # logo / watermark / object removal boxes (percent of frame)
        bw, bh = max(8, int(sw * float(bx["w"]) / 100)), max(8, int(sh * float(bx["h"]) / 100))
        x0 = max(1, min(int(sw * float(bx["x"]) / 100), sw - bw - 2))
        y0 = max(1, min(int(sh * float(bx["y"]) / 100), sh - bh - 2))
        if d.get("wmm") == "crop":  # cheapest edge crop that removes the box, if it costs <= 22% of that side
            c = {0: x0 + bw + 2, 1: sw - x0 + 2, 2: y0 + bh + 2, 3: sh - y0 + 2}
            k = min(c, key=lambda j: c[j] / (sw if j < 2 else sh))
            if c[k] / (sw if k < 2 else sh) <= .22:
                cut[k] = max(cut[k], c[k])
                continue
        wmf.append(f"delogo=x={x0}:y={y0}:w={bw}:h={bh}")
    if any(cut):
        cw, ch = (sw - cut[0] - cut[1]) // 2 * 2, (sh - cut[2] - cut[3]) // 2 * 2
        wmf.append(f"crop={cw}:{ch}:{cut[0]}:{cut[2]}")
        if cx is not None:
            cx = min(1.0, max(0.0, (cx * sw - cut[0]) / cw))
    if d.get("turbo") and ratio == "orig" and not (loud or keep or music or zoom or grade or wmf):
        return ["ffmpeg", "-y", "-ss", str(a), "-i", src, "-t", str(b - a), "-c", "copy",
                "-avoid_negative_ts", "make_zero"] + tail
    ex = "+".join(f"between(t,{x:.2f},{y:.2f})" for x, y in keep) if keep else ""
    pre = ([f"select='{ex}'", "setpts=N/FRAME_RATE/TB"] if keep else []) + wmf
    W, H = RAT.get(ratio, (0, 0))
    base, post, blur = [], [], False
    if W and d.get("fit") == "blur":
        blur = True
    elif W:
        tr, c = W / H, (0.5 if cx is None else cx)
        base = [f"crop=w='if(gt(iw/ih,{tr:.5f}),trunc(ih*{tr:.5f}/2)*2,iw)':h='if(gt(iw/ih,{tr:.5f}),ih,trunc(iw/{tr:.5f}/2)*2)'"
                f":x='max(0,min(iw-out_w,{c:.4f}*iw-out_w/2))':y='(ih-out_h)/2'", f"scale={W}:{H}:flags=lanczos"]
    if W and zoom:
        z = "(1+0.12*mod(floor(t/3.5),2))"
        post += [f"scale=w='trunc(iw*{z}/2)*2':h='trunc(ih*{z}/2)*2':eval=frame", f"crop={W}:{H}"]
    if grade:
        post.append("eq=contrast=1.06:saturation=1.15")
    post += ["setsar=1"] + ([f"fps={d.get('fps', '30')}"] if d.get("fps", "30") != "keep" else []) + ["format=yuv420p"]
    if blur:
        g = ("[0:v]" + ",".join(pre + ["split=2[a][b]"]) +
             f";[a]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},boxblur=25:5[bg];"
             f"[b]scale={W}:{H}:force_original_aspect_ratio=decrease:flags=lanczos[fg];[bg][fg]overlay=(W-w)/2:(H-h)/2," + ",".join(post) + "[v]")
    else:
        g = "[0:v]" + ",".join(pre + base + post) + "[v]"
    ach = ([f"aselect='{ex}'", "asetpts=N/SR/TB"] if keep else []) + ([VOICE] if loud else [])
    g += ";[0:a]" + (",".join(ach) if ach else "anull") + ("[voice]" if music else "[aout]")
    if music:
        g += ";[voice]asplit=2[v1][v2];[1:a]volume=0.2[m];[m][v2]sidechaincompress=threshold=0.02:ratio=10:attack=20:release=500[duck];[v1][duck]amix=inputs=2:duration=first:normalize=0[aout]"
    cmd = ["ffmpeg", "-y", "-ss", str(a), "-i", src]
    if music:
        cmd += ["-stream_loop", "-1", "-i", music]
    dur = sum(y - x for x, y in keep) if keep else b - a
    return cmd + ["-t", str(dur + 0.05 if keep else b - a), "-filter_complex", g, "-map", "[v]", "-map", "[aout]"] + \
           venc(d.get("q")) + ["-c:a", "aac", "-b:a", "192k"] + tail


def tighten(job, src, a, b):
    sil, cur, L = [], [0.0], b - a

    def on(line):
        m = re.search(r"silence_start: (-?[\d.]+)", line)
        if m:
            cur[0] = max(0.0, float(m.group(1)))
        m = re.search(r"silence_end: ([\d.]+)", line)
        if m:
            sil.append((cur[0], float(m.group(1))))

    stream(job, ["ffmpeg", "-ss", str(a), "-t", str(L), "-i", src, "-vn", "-af", "silencedetect=noise=-30dB:d=0.35",
                 "-f", "null", "-"], on)
    keep, pos, pad = [], 0.0, 0.12
    for s0, e0 in sil:
        if s0 + pad - pos > 0.2:
            keep.append((pos, s0 + pad))
        pos = max(pos, e0 - pad)
    if L - pos > 0.2:
        keep.append((pos, L))
    return keep[:200] or None


def size(p):
    r = P.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
               "-of", "csv=p=0", p], capture_output=True, text=True)
    w, h = r.stdout.strip().split(",")[:2]
    return int(w), int(h)


def transcribe(path):
    from faster_whisper import WhisperModel
    if "m" not in _WM:
        _WM["m"] = WhisperModel("base", device="cpu", compute_type="int8")
    segs, _ = _WM["m"].transcribe(path, word_timestamps=True, vad_filter=True)
    return [(w.start, w.end, w.word.strip()) for sg in segs for w in (sg.words or []) if w.word.strip()]


def make_ass(words, W, H, path, font="Arial Black", color="#FFFF00"):
    bgr = color[5:7] + color[3:5] + color[1:3]
    at = lambda t: f"{int(t // 3600)}:{int(t % 3600 // 60):02d}:{t % 60:05.2f}"
    chs, cur = [], []
    for w in words:
        if cur and (len(cur) >= 3 or w[0] - cur[-1][1] > .5 or cur[-1][2][-1:] in ".?!,"):
            chs.append(cur)
            cur = []
        cur.append(w)
    chs += [cur] if cur else []
    out = (f"[Script Info]\nScriptType: v4.00+\nPlayResX: {W}\nPlayResY: {H}\n\n[V4+ Styles]\n"
           "Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,Underline,"
           "StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding\n"
           f"Style: Default,{font},{int(H * .05)},&H00FFFFFF,&H00FFFFFF,&H00000000,&H64000000,-1,0,0,0,100,100,0,0,1,"
           f"{max(3, int(H * .004))},2,2,60,60,{int(H * .27)},1\n\n[Events]\n"
           "Format: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text\n")
    for k, c in enumerate(chs):
        st, en = c[0][0], c[-1][1]
        en = min(max(en, st + .25), chs[k + 1][0][0]) if k + 1 < len(chs) else en + .25
        ws = [re.sub(r"[{}\\]", "", x[2]).upper() for x in c]
        hi = max(range(len(ws)), key=lambda j: len(ws[j]))
        if len(ws[hi]) >= 4:
            ws[hi] = "{\\c&H" + bgr + "&}" + ws[hi] + r"{\c&HFFFFFF&}"
        out += f"Dialogue: 0,{at(st)},{at(en)},Default,,0,0,0,,{{\\fscx85\\fscy85\\t(0,90,\\fscx100\\fscy100)}}{' '.join(ws)}\n"
    open(path, "w", encoding="utf-8").write(out)


def render_clip(job, d, src, a, b, k, total, out, ratio="orig", ctx=None, label=""):
    ctx = {} if ctx is None else ctx
    caps = d.get("caps") and HAS_WHISPER
    if "keep" not in ctx:
        ctx["keep"] = tighten(job, src, a, b) if d.get("tighten") else None
        ctx["cx"] = reframe_cx(src, a, b) if d.get("reframe") else None
    keep, cx = ctx["keep"], ctx["cx"]
    dur = sum(y - x for x, y in keep) if keep else b - a
    tmp = tempfile.mkdtemp()
    first, hi = (os.path.join(tmp, "r.mp4"), .55) if caps else (out, 1)

    def prog(lo, hi_, msg):
        def on(line):
            m = re.match(r"out_time_(?:ms|us)=(\d+)", line)
            if m:
                f = lo + (hi_ - lo) * min(1, int(m.group(1)) / 1e6 / max(dur, .1))
                upd(job, "cut", 100 * ((k - 1) + f) / total, f"{label}{msg}")
        return on

    try:
        music = os.path.join(UP, *[os.path.basename(x) for x in d["music"].split("/")]) if d.get("music") else None
        rc = stream(job, build_cmd(d, src, a, b, first, keep, music, ratio, cx), prog(0, hi, "editing"))
        if rc != 0 and enc() == "nvenc":  # GPU encoder refused something: fall back to CPU once
            _ENC["v"] = "x264"
            rc = stream(job, build_cmd(d, src, a, b, first, keep, music, ratio, cx), prog(0, hi, "editing"))
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed ({label.strip(': ') or 'clip'})")
        if caps:
            upd(job, "cut", 100 * ((k - 1) + .55) / total, f"{label}listening to the speech (first run downloads a model)")
            if ctx.get("words") is None:
                ctx["words"] = transcribe(first)
            if not ctx["words"]:
                shutil.copy(first, out)
                return
            W, H = size(first)
            make_ass(ctx["words"], W, H, os.path.join(tmp, "cap.ass"), d.get("capfont") or "Arial Black", d.get("capcolor") or "#FFFF00")
            cmd = ["ffmpeg", "-y", "-i", first, "-vf", "ass=cap.ass"] + venc(d.get("q")) + \
                  ["-c:a", "copy", "-movflags", "+faststart", "-progress", "pipe:1", "-nostats", out]
            if stream(job, cmd, prog(.6, 1, "adding captions"), cwd=tmp) != 0:
                raise RuntimeError("Adding captions failed (your ffmpeg may lack libass)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def work(job, d):
    try:
        md = d["mode"]
        job["plan"] = ([("download", 30)] if d.get("url") else []) + \
                      [("analyze", 40 if md == "search" else 30 if md == "best" else 15 if md in ("scenes", "pauses") else 2)]
        job["plan"].append(("cut", 100 - sum(w for _, w in job["plan"])))
        src = download(job, d["url"], int(d.get("maxh") or 1080)) if d.get("url") else os.path.join(UP, *[os.path.basename(x) for x in d["file"].split("/")])
        upd(job, "analyze", 0, "Reading video info")
        dur = duration(src)
        segs = segments(job, src, d, dur)
        if not segs:
            raise RuntimeError("No clips to make. Check your settings.")
        ps, pe = float(d.get("padS") or 0), float(d.get("padE") or 0)
        segs = [(max(0, a - ps), min(dur, b + pe)) for a, b in segs]
        base = re.sub(r"[^\w\-]+", "_", d.get("name") or os.path.splitext(os.path.basename(src))[0]).strip("_") or "video"
        ratios = [r for r in (d.get("ratios") or ["orig"]) if r == "orig" or r in RAT] or ["orig"]
        n, total, k = len(segs), len(segs) * len(ratios), 0
        job["video"] = base
        for i, (a, b) in enumerate(segs, 1):
            ctx = {}
            for r in ratios:
                k += 1
                name = f"{base}_clip{i:02d}_{tg(a)}-{tg(b)}" + ("" if r == "orig" else "_" + r) + ".mp4"
                upd(job, "cut", 100 * (k - 1) / total, f"Cutting clip {i} of {n}")
                render_clip(job, d, src, a, b, k, total, os.path.join(OUT, name), r, ctx,
                            f"Clip {i} of {n}" + ("" if r == "orig" else f" ({r.replace('x', ':')})") + ": ")
                mt = job.get("meta") or []
                job["clips"].append({"name": name, "start": round(a, 1), "end": round(b, 1), "ratio": r,
                                     "size": os.path.getsize(os.path.join(OUT, name)), **(mt[i - 1] if i <= len(mt) else {})})
        job.update(stage="done", pct=100, overall=100, msg="All done", done=True)
    except Cancelled:
        job.update(error="Cancelled", done=True)
    except FileNotFoundError as e:
        tool = "yt-dlp" if "yt-dlp" in str(e) else "ffmpeg"
        job.update(error=f"{tool} isn't installed or not on PATH", done=True)
    except Exception as e:
        job.update(error=str(e), done=True)


PAGE = r"""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Video Clipper</title>
<style>
:root{--bg:#0b0d14;--card:#151824cc;--line:#262b3d;--txt:#eceef6;--mut:#8a90a8;--a:#7c5cff;--b:#22d3ee;--ok:#34d399;--err:#f87171}
*{box-sizing:border-box}body{margin:0;font:15px/1.5 system-ui,Segoe UI,sans-serif;color:var(--txt);min-height:100vh;
background:radial-gradient(900px 500px at 10% -10%,#2a1f5c55,transparent),radial-gradient(800px 500px at 100% 0,#0e4a5a55,transparent),var(--bg)}
main{max-width:920px;margin:0 auto;padding:36px 18px 80px}
h1{font-size:30px;margin:0 0 4px;background:linear-gradient(90deg,var(--a),var(--b));-webkit-background-clip:text;color:transparent}
.sub{color:var(--mut);margin:0 0 24px}
.card{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:20px;margin-bottom:18px;backdrop-filter:blur(8px)}
#drop{border:2px dashed #3a4060;border-radius:14px;padding:34px 16px;text-align:center;cursor:pointer;transition:.2s}
#drop:hover,#drop.over{border-color:var(--b);background:#22d3ee10;transform:scale(1.01)}
#drop b{display:block;font-size:17px}#drop span{color:var(--mut);font-size:13px}
.or{text-align:center;color:var(--mut);margin:12px 0;font-size:12px;letter-spacing:2px}
input,textarea{font:inherit;color:inherit;background:#0e111b;border:1px solid var(--line);border-radius:10px;padding:10px 12px;outline:none}
input:focus{border-color:var(--a)}input[type=text]{width:100%}
.modes{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px;margin:4px 0 14px}
.mode{background:#0e111b;border:1px solid var(--line);border-radius:12px;padding:12px;cursor:pointer;transition:.15s}
.mode:hover{border-color:#4a5280}.mode.on{border-color:var(--a);box-shadow:0 0 0 1px var(--a) inset,0 0 24px #7c5cff30}
.mode b{display:block}.mode small{color:var(--mut)}
.row{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin:8px 0}.row label{color:var(--mut);font-size:13px}
.est{color:var(--b);font-size:13px}
button{font:inherit;border:0;border-radius:10px;padding:10px 16px;cursor:pointer;color:#fff;background:#2a3046}
button:hover{filter:brightness(1.2)}
.go{width:100%;padding:14px;font-size:16px;font-weight:600;background:linear-gradient(90deg,var(--a),var(--b));margin-top:8px}
.go:disabled{opacity:.5;cursor:not-allowed}
video{width:100%;border-radius:12px;background:#000;max-height:320px}
.chips{display:flex;flex-wrap:wrap;gap:8px;margin:8px 0}.chip{background:#1d2236;border:1px solid var(--line);border-radius:99px;padding:4px 12px;font-size:13px;cursor:pointer}
.chip i{color:var(--err);margin-left:8px;font-style:normal}
.steps{display:flex;justify-content:space-between;margin-bottom:18px}
.step{flex:1;text-align:center;color:var(--mut);font-size:12px;position:relative}
.step:before{content:"";position:absolute;top:13px;left:-50%;width:100%;height:2px;background:var(--line);z-index:0}.step:first-child:before{display:none}
.dot{width:28px;height:28px;border-radius:50%;background:#1d2236;border:2px solid var(--line);margin:0 auto 6px;display:grid;place-items:center;position:relative;z-index:1;font-size:12px}
.step.active{color:var(--txt)}.step.active .dot{border-color:var(--b);box-shadow:0 0 14px var(--b);animation:pulse 1.2s infinite}
.step.done{color:var(--ok)}.step.done .dot{background:var(--ok);border-color:var(--ok);color:#06241a}.step.done:before,.step.active:before{background:var(--ok)}
@keyframes pulse{50%{box-shadow:0 0 4px var(--b)}}
.bar{height:16px;background:#0e111b;border-radius:99px;overflow:hidden;border:1px solid var(--line)}
.fill{height:100%;width:0;border-radius:99px;transition:width .4s;background:linear-gradient(90deg,var(--a),var(--b),var(--a));background-size:200% 100%;animation:sh 1.5s linear infinite}
@keyframes sh{to{background-position:-200% 0}}
.stats{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin:14px 0 6px;text-align:center}
.stats div{background:#0e111b;border-radius:10px;padding:10px}.stats b{display:block;font-size:20px}.stats small{color:var(--mut)}
#msg{text-align:center;color:var(--mut);margin:8px 0}.err{color:var(--err)!important}
.clips{display:grid;grid-template-columns:repeat(auto-fill,minmax(240px,1fr));gap:14px}
.clip{background:#0e111b;border:1px solid var(--line);border-radius:12px;padding:10px;animation:pop .35s}
@keyframes pop{from{opacity:0;transform:translateY(10px) scale(.96)}}
.clip video{max-height:150px}.clip small{color:var(--mut);display:block;margin:6px 0}
.clip a{display:block;text-align:center;background:#2a3046;border-radius:8px;padding:6px;color:#fff;text-decoration:none;font-size:13px}
.hd{display:flex;justify-content:space-between;align-items:center;margin-bottom:12px}
.opt{margin:12px 0}.opt>label{display:block;color:var(--txt);font-size:14px;font-weight:600;margin-bottom:4px}
.opt input[type=range]{width:100%;accent-color:var(--a)}.hint{display:flex;justify-content:space-between;color:var(--mut);font-size:12px}
select{font:inherit;color:inherit;background:#0e111b;border:1px solid var(--line);border-radius:10px;padding:10px 12px;width:100%}
.pre{padding:4px 12px;font-size:13px;border-radius:99px}.row input[type=checkbox]{accent-color:var(--a);margin-right:6px}
.ck{display:block;margin:7px 0;color:var(--txt);font-size:14px}.ck small{color:var(--mut)}.ck input[type=checkbox]{accent-color:var(--a);margin-right:8px}
.badge{display:inline-block;background:linear-gradient(90deg,var(--a),var(--b));border-radius:99px;padding:2px 10px;font-size:12px;font-weight:700;margin-top:4px}
[hidden]{display:none!important}
#toast{position:fixed;bottom:24px;left:50%;transform:translateX(-50%);background:#331a1f;border:1px solid var(--err);padding:10px 18px;border-radius:10px}
.top{display:flex;justify-content:space-between;align-items:flex-end;flex-wrap:wrap;gap:10px;margin-bottom:6px}
.ver{font-size:12px;background:var(--a);-webkit-text-fill-color:#fff;padding:2px 9px;border-radius:99px;vertical-align:middle}
#badges span{display:inline-block;margin-left:6px;padding:3px 10px;border-radius:99px;font-size:12px;background:#1d2236;border:1px solid var(--line);color:var(--mut)}
#badges .on{color:var(--ok);border-color:#34d39966}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(112px,1fr));gap:10px;margin:6px 0 10px}
.tile{display:flex;flex-direction:column;align-items:center;gap:5px;background:#0e111b;border:1px solid var(--line);border-radius:12px;padding:12px 6px;cursor:pointer;transition:.15s;font-weight:600}
.tile input{display:none}.tile i{display:block;border:2px solid #4a5280;border-radius:4px;transition:.15s}
.tile small{color:var(--mut);font-size:11px;font-weight:400;text-align:center}
.tile:hover{border-color:#4a5280}.tile:has(input:checked){border-color:var(--a);box-shadow:0 0 0 1px var(--a) inset,0 0 22px #7c5cff30}
.tile:has(input:checked) i{border-color:var(--b);background:#22d3ee22}
#wlayer{position:absolute;pointer-events:none;z-index:3}#wlayer.draw{pointer-events:auto;cursor:crosshair;outline:2px dashed var(--b)}
.wbx{position:absolute;border:2px solid #f43;background:#f432;border-radius:3px}
#curve{width:100%;height:110px;border-radius:12px;background:#0e111b;border:1px solid var(--line);margin-bottom:14px;cursor:pointer;display:block}
.cap{color:var(--mut);font-size:12px;margin:-8px 0 12px}
</style>
<main>
<div class=top><div><h1>🎬 Video Clipper <span class=ver>v5</span></h1><p class=sub>Find the moments people actually watch, then export them for every platform.</p></div><div id=badges></div></div>

<div class=card id=input>
 <div id=drop><b>Drop a video here</b><span id=fname>or click to browse</span><input id=f type=file accept="video/*" hidden></div>
 <div class=or>OR</div>
 <input type=text id=url placeholder="Paste a video URL (YouTube, etc.)">
 <div id=pvw hidden style="position:relative;margin-top:14px"><video id=pv controls></video><div id=wlayer></div></div>
</div>

<div class=card>
 <button class=pre id=preset style="margin-bottom:12px;background:linear-gradient(90deg,var(--a),var(--b))">🚀 One-click viral preset: top moments, vertical, captions, tight cuts</button>
 <div class=modes>
  <div class="mode on" data-m=every><b>⏱ Equal parts</b><small>Every N seconds</small></div>
  <div class=mode data-m=scenes><b>🎞 Smart scenes</b><small>Cut on picture changes</small></div>
  <div class=mode data-m=manual><b>✂ Manual</b><small>You pick the ranges</small></div>
  <div class=mode data-m=best><b>🔥 Viral moments</b><small>Scores audio spikes, action and hooks</small></div>
  <div class=mode data-m=search><b>🔎 Search</b><small>Find every part about a topic</small></div>
  <div class=mode data-m=pauses><b>🎙 On pauses</b><small>Cut when talking stops</small></div>
 </div>
 <div id=o_every class=row><label>Clip length (seconds)</label><input id=seconds type=number min=1 value=30 style="width:90px">
  <button class=pre onclick="$('seconds').value=15;est()">15s</button><button class=pre onclick="$('seconds').value=30;est()">30s</button><button class=pre onclick="$('seconds').value=45;est()">45s</button><button class=pre onclick="$('seconds').value=59;est()">59s Shorts</button><span class=est id=est></span></div>
 <div id=o_search class=opt hidden><label>What should I look for?</label><input type=text id=query placeholder="e.g. fundraising, my first job, AI"><div class=est>Finds every moment where those words are spoken and clips around them. It matches your words, not the meaning. Needs faster-whisper.</div></div>
 <div id=o_best class=opt hidden><label>Find my top <input id=bcount type=number value=5 min=1 max=20 style="width:70px"> moments, each <input id=blen type=number value=45 min=10 style="width:70px"> seconds long</label><div class=est>Scores every second on loudness, sudden reaction spikes (laughs, shouts) and on-screen action, weights the opening seconds (where viewers decide to stay), and trims to clean quiet points. A strong guess, so skim the results.</div><label class=ck><input type=checkbox id=hooks __CAPSDIS__>🪝 Also read the transcript for hook lines <small>questions, big claims, numbers. Slower__CAPSHINT__</small></label></div>
 <div id=o_scenes hidden>
  <div id=o_sens class=opt><label>How many clips do you want?</label><input id=sens type=range min=1 max=9 value=5><div class=hint><span>Fewer, longer</span><span>More, shorter</span></div><div class=est id=sensd></div></div>
  <div class=opt><label>Shortest clip allowed: <span id=minv>5s</span></label><input id=minlen type=range min=1 max=30 value=5><div class=est id=mind></div></div>
 </div>
 <div id=o_manual hidden>
  <div class=row><button id=ms>📍 Mark start</button><button id=me>🏁 Mark end &amp; add</button><span class=est id=mk>Play the video above and use these</span></div>
  <div class=row><input type=text id=rt placeholder="Or type a range like 0:30-1:15 and press Enter" style="flex:1"></div>
  <div class=chips id=chips></div>
 </div>
 <div class=row><label>Breathing room: start</label><input id=padS type=number step=.1 value=0 style="width:70px"><label>end</label><input id=padE type=number step=.1 value=0 style="width:70px"><small style="color:var(--mut)">seconds added before/after every clip, to fix clipped starts and endings</small></div>
 <div class=row><label>Frame rate</label><select id=fps style="width:auto"><option>30</option><option>60</option><option value=keep>Keep original</option></select><label>Caption font</label><input type=text id=capfont value="Arial Black" style="width:130px"><label>Highlight color</label><input type=color id=capcolor value="#ffff00" style="padding:0;width:44px;height:34px"></div>
 <div class=opt><label>Aspect ratios <small style="color:var(--mut);font-weight:400">pick several to export every size at once</small></label>
 <div id=ratios class=tiles>
  <label class=tile><input type=checkbox value=orig checked><i style="width:28px;height:16px"></i>Original</label>
  <label class=tile><input type=checkbox value=9x16><i style="width:14px;height:25px"></i>9:16<small>Shorts · Reels · TikTok</small></label>
  <label class=tile><input type=checkbox value=4x5><i style="width:18px;height:22px"></i>4:5<small>Instagram / Facebook feed</small></label>
  <label class=tile><input type=checkbox value=1x1><i style="width:20px;height:20px"></i>1:1<small>Square</small></label>
  <label class=tile><input type=checkbox value=16x9><i style="width:30px;height:17px"></i>16:9<small>YouTube / landscape</small></label>
 </div>
 <div class=row><label>Fit</label><select id=fit style="width:auto"><option value=crop>Crop to fill</option><option value=blur>Keep whole frame, blurred sides</option></select><label>Quality</label><select id=q style="width:auto"><option value=fast>Fast</option><option value=good selected>High</option><option value=max>Maximum</option></select><label>Download up to</label><select id=maxh style="width:auto"><option value=1080>1080p</option><option value=1440>1440p</option><option value=2160>4K</option></select></div>
 <label class=ck><input type=checkbox id=reframe __CVDIS__>🎯 Follow the speaker <small>centres vertical/square crops on the face instead of the middle__CVHINT__</small></label></div>
 <div class=opt><label>Pro polish</label><div class=opt2>
  <label class=ck><input type=checkbox id=caps __CAPSDIS__>💬 Auto captions <small>pop-style, max 3 words, key word in yellow, kept out of the app-button zones__CAPSHINT__</small></label>
  <label class=ck><input type=checkbox id=tighten>✂ Tighten pauses <small>cuts dead air and long silences</small></label>
  <label class=ck><input type=checkbox id=zoom>🔍 Punch-in zooms <small>zooms in and out every few seconds (vertical/square only)</small></label>
  <label class=ck><input type=checkbox id=grade>🎨 Pop color grade <small>a little more contrast and saturation for phone screens</small></label>
  <label class=ck><input type=checkbox id=loud>🔊 Studio voice <small>rumble filter, compressor, social-media loudness</small></label>
  <label class=ck>🎵 Background music <input type=file id=mus accept="audio/*"> <small>mixed quietly under the voice</small></label>
  <div class=ck>🧽 Remove logos, watermarks or objects <small>draw a box over each one</small><div class=row><button id=wdraw class=pre>✏ Draw box on video</button><button class=pre data-wc=tl>↖ corner</button><button class=pre data-wc=tr>↗ corner</button><button class=pre data-wc=bl>↙ corner</button><button class=pre data-wc=br>↘ corner</button><select id=wmm style="width:auto"><option value=smooth>Smooth over it (any spot)</option><option value=crop>Crop it out (cleanest near edges)</option></select></div><div class=chips id=wchips></div><small>Smooth works best on small, static marks. Use it on your own videos or with the owner's permission.</small></div>
  <label class=ck><input type=checkbox id=turbo>⚡ Turbo <small>instant, but cuts can be 1-2s off (works only with no other options)</small></label>
 </div></div>
 <div class=row style="margin-top:14px"><label>Clip name (optional)</label><input type=text id=cname placeholder="Leave empty to use the video's own name" style="flex:1"></div>
 <button class=go id=go>Make clips</button>
</div>

<div class=card id=prog hidden>
 <div class=steps id=steps></div>
 <div class=bar><div class=fill id=fill></div></div>
 <div class=stats><div><b id=pct>0%</b><small>Progress</small></div><div><b id=el>0s</b><small>Elapsed</small></div><div><b id=eta>...</b><small>Time left</small></div></div>
 <div id=msg>Starting...</div>
 <div style="text-align:center"><button id=cancel>Cancel</button></div>
</div>

<div class=card id=res hidden>
 <div class=hd><b id=rc></b><a id=zip><button>⬇ Download all (.zip)</button></a></div>
 <canvas id=curve hidden></canvas><div class=cap id=curvecap hidden>Viral-score timeline: taller = more watchable. Shaded blocks are the picked clips. Click to jump (file uploads).</div><div class=clips id=grid></div>
</div>
</main><div id=toast hidden></div>
<script>
const $=id=>document.getElementById(id);
const fmt=s=>{s=Math.max(0,Math.round(s));const m=Math.floor(s/60);return m?m+'m '+String(s%60).padStart(2,'0')+'s':s+'s'};
const mm=t=>Math.floor(t/60)+':'+(t%60).toFixed(1).padStart(4,'0');
let gotCurve=false,wms=[],file=null,dur=0,ranges=[],cs=null,mode='every',jid=null,xhr=null,timer=null,tick=null,t0=0,eta=null,shown=0;
const toast=t=>{$('toast').textContent=t;$('toast').hidden=false;setTimeout(()=>$('toast').hidden=true,3000)};

document.querySelectorAll('.mode').forEach(m=>m.onclick=()=>{mode=m.dataset.m;
 document.querySelectorAll('.mode').forEach(x=>x.classList.toggle('on',x===m));
 $('o_every').hidden=mode!=='every';$('o_scenes').hidden=!(mode==='scenes'||mode==='pauses');$('o_manual').hidden=mode!=='manual';$('o_best').hidden=mode!=='best';$('o_search').hidden=mode!=='search';$('o_sens').hidden=mode!=='scenes';opts();est()});
function opts(){const s=+$('sens').value;$('sensd').textContent=s<=2?'Only big scene changes, so a few long clips':s<=4?'Cuts on clear scene changes, a few clips':s===5?'Balanced: a good starting point':s<=7?'Cuts on smaller changes, lots of clips':'Cuts on almost every change. Expect a LOT of clips';
 $('minv').textContent=$('minlen').value+'s';$('mind').textContent=(mode==='pauses'?'Cuts happen in natural pauses when someone stops talking. ':'')+'Pieces shorter than this get merged into the next clip.'}
$('sens').oninput=$('minlen').oninput=opts;opts();
function turboOk(){const vf=getRatios().some(r=>r!=='orig');$('zoom').disabled=!vf;if(!vf)$('zoom').checked=false;
 const bad=vf||['loud','tighten','zoom','grade','caps','reframe'].some(k=>$(k).checked)||wms.length||$('mus').files.length;$('turbo').disabled=!!bad;if(bad)$('turbo').checked=false}
document.querySelectorAll('.opt2 input,.opt2 select,#ratios input,#fit').forEach(x=>x.onchange=turboOk);turboOk();
function preset(){document.querySelector('[data-m=best]').click();setRatios(['9x16']);['loud','tighten','zoom','grade'].forEach(k=>$(k).checked=true);['caps','reframe','hooks'].forEach(k=>{if(!$(k).disabled)$(k).checked=true});turboOk();toast('Preset applied. Add your video and hit Make clips')}
$('preset').onclick=preset;
function vrect(){const v=$('pv'),W=v.clientWidth,H=v.clientHeight,r=(v.videoWidth/v.videoHeight)||W/H;let w=W,h=W/r;if(h>H){h=H;w=H*r}return{l:(W-w)/2,t:(H-h)/2,w,h}}
function wb(){const L=$('wlayer'),r=vrect();Object.assign(L.style,{left:r.l+'px',top:r.t+'px',width:r.w+'px',height:r.h+'px'});
 L.innerHTML=wms.map(b=>`<div class=wbx style="left:${b.x}%;top:${b.y}%;width:${b.w}%;height:${b.h}%"></div>`).join('');L.classList.toggle('draw',draw)}
function wlist(){$('wchips').innerHTML=wms.map((b,i)=>`<span class=chip>box ${i+1}: ${Math.round(b.w)}×${Math.round(b.h)}%<i onclick="wms.splice(${i},1);wb();wlist();turboOk()">✕</i></span>`).join('')}
let draw=false;
$('wdraw').onclick=()=>{if($('pvw').hidden)return toast('Drop a video file to draw on it, or use the corner buttons');draw=!draw;$('wdraw').textContent=draw?'✋ Done drawing':'✏ Draw box on video';wb()};
document.querySelectorAll('[data-wc]').forEach(b=>b.onclick=()=>{const p=b.dataset.wc;wms.push({x:p[1]==='l'?2:80,y:p[0]==='t'?3:87,w:18,h:10});wb();wlist();turboOk()});
$('wlayer').onmousedown=e=>{if(!draw)return;const R=$('wlayer').getBoundingClientRect(),px=x=>Math.max(0,Math.min(100,(x-R.left)/R.width*100)),py=y=>Math.max(0,Math.min(100,(y-R.top)/R.height*100));
 const x0=px(e.clientX),y0=py(e.clientY),b={x:x0,y:y0,w:0,h:0};wms.push(b);
 const mv=ev=>{const x1=px(ev.clientX),y1=py(ev.clientY);b.x=Math.min(x0,x1);b.y=Math.min(y0,y1);b.w=Math.abs(x1-x0);b.h=Math.abs(y1-y0);wb()};
 const up=()=>{document.removeEventListener('mousemove',mv);document.removeEventListener('mouseup',up);if(b.w<1||b.h<1)wms.pop();wb();wlist();turboOk()};
 document.addEventListener('mousemove',mv);document.addEventListener('mouseup',up)};
$('pv').addEventListener('loadedmetadata',wb);addEventListener('resize',wb);
function est(){$('est').textContent=dur&&mode==='every'?`≈ ${Math.ceil(dur/(+$('seconds').value||30))} clips from a ${fmt(dur)} video`:''}
$('seconds').oninput=est;

$('drop').onclick=()=>$('f').click();$('f').onchange=e=>pick(e.target.files[0]);
['dragover','dragenter'].forEach(ev=>$('drop').addEventListener(ev,e=>{e.preventDefault();$('drop').classList.add('over')}));
$('drop').ondragleave=()=>$('drop').classList.remove('over');
$('drop').ondrop=e=>{e.preventDefault();$('drop').classList.remove('over');pick(e.dataTransfer.files[0])};
$('url').oninput=()=>{if($('url').value){file=null;dur=0;$('pvw').hidden=true;$('fname').textContent='or click to browse';est()}};
function pick(f){if(!f)return;file=f;$('url').value='';$('fname').textContent='✔ '+f.name+' ('+(f.size/1e6).toFixed(1)+' MB)';
 $('pv').src=URL.createObjectURL(f);$('pvw').hidden=false;$('pv').onloadedmetadata=()=>{dur=$('pv').duration;est()}}

function chips(){$('chips').innerHTML=ranges.map((r,i)=>`<span class=chip onclick="$('pv').currentTime=ts0('${r[0]}')">${r[0]} → ${r[1]}<i onclick="event.stopPropagation();ranges.splice(${i},1);chips()">✕</i></span>`).join('')}
const ts0=s=>s.split(':').reduce((a,x)=>a*60+ +x,0);
$('ms').onclick=()=>{if($('pvw').hidden)return toast('Drop a video file first to use the player');cs=$('pv').currentTime;$('mk').textContent='Start set at '+mm(cs)+'. Now mark the end.'};
$('me').onclick=()=>{if(cs===null)return toast('Mark a start first');const e=$('pv').currentTime;if(e<=cs)return toast('End must be after start');ranges.push([mm(cs),mm(e)]);cs=null;$('mk').textContent='Added. Mark another or hit Make clips';chips()};
$('rt').onkeydown=e=>{if(e.key!=='Enter')return;const p=$('rt').value.split('-');if(p.length!==2)return toast('Use the format 0:30-1:15');ranges.push([p[0].trim(),p[1].trim()]);$('rt').value='';chips()};

function steps(list,cur){const names={upload:'Upload',download:'Download',analyze:'Analyze',cut:'Cut clips',done:'Done'};const ci=list.indexOf(cur);
 $('steps').innerHTML=list.map((s,i)=>`<div class="step ${i<ci?'done':i===ci?'active':''}"><div class=dot>${i<ci?'✓':i+1}</div>${names[s]}</div>`).join('')}
function show(p,msg,e){$('fill').style.width=p+'%';$('pct').textContent=Math.round(p)+'%';$('msg').textContent=msg;$('eta').textContent=e==null?'...':fmt(e)}
function upload(){return new Promise((res,rej)=>{xhr=new XMLHttpRequest();xhr.open('POST','/upload');xhr.setRequestHeader('X-Filename',encodeURIComponent(file.name));const t=Date.now();
 xhr.upload.onprogress=e=>{const sp=e.loaded/((Date.now()-t)/1000||1);show(e.loaded/e.total*100,`Uploading ${(sp/1e6).toFixed(1)} MB/s`,(e.total-e.loaded)/sp)};
 xhr.onload=()=>res(JSON.parse(xhr.responseText).file);xhr.onerror=()=>rej(new Error('Upload failed'));xhr.onabort=()=>rej(new Error('Cancelled'));xhr.send(file)})}

$('go').onclick=async()=>{
 const url=$('url').value.trim();
 if(!url&&!file)return toast('Add a video or paste a URL first');
 if(mode==='manual'&&!ranges.length)return toast('Add at least one range first');
 const body={name:$('cname').value.trim(),mode,seconds:$('seconds').value,query:$('query').value,padS:$('padS').value,padE:$('padE').value,wms,wmm:$('wmm').value,ratios:getRatios(),fit:$('fit').value,q:$('q').value,maxh:$('maxh').value,reframe:$('reframe').checked,hooks:$('hooks').checked,fps:$('fps').value,capfont:$('capfont').value,capcolor:$('capcolor').value,bcount:$('bcount').value,blen:$('blen').value,caps:$('caps').checked,tighten:$('tighten').checked,zoom:$('zoom').checked,grade:$('grade').checked,threshold:(0.55-$('sens').value*0.05).toFixed(2),loud:$('loud').checked,turbo:$('turbo').checked,minlen:$('minlen').value,ranges:ranges.map(r=>r.join('-')).join('\n')};
 const list=url?['download','analyze','cut','done']:['upload','analyze','cut','done'];
 $('go').disabled=true;$('prog').hidden=false;$('res').hidden=true;$('grid').innerHTML='';shown=0;eta=null;gotCurve=false;$('curve').hidden=true;$('curvecap').hidden=true;$('msg').className='';$('cancel').hidden=false;
 $('prog').scrollIntoView({behavior:'smooth'});t0=Date.now();clearInterval(tick);tick=setInterval(()=>$('el').textContent=fmt((Date.now()-t0)/1000),500);
 try{
  if(url)body.url=url;else{steps(list,'upload');show(0,'Uploading...',null);body.file=await upload();xhr=null}
  if($('mus').files[0]){const m=$('mus').files[0];$('msg').textContent='Uploading music...';body.music=(await (await fetch('/upload',{method:'POST',headers:{'X-Filename':encodeURIComponent(m.name)},body:m})).json()).file}
  const r=await fetch('/start',{method:'POST',body:JSON.stringify(body)});jid=(await r.json()).id;
  steps(list,list[0]);timer=setInterval(()=>poll(list),600);
 }catch(e){fail(e.message)}};
async function poll(list){
 const j=await (await fetch('/status?id='+jid)).json();
 steps(list,j.stage||list[0]);if(j.hascurve&&!gotCurve){gotCurve=true;drawCurve()}
 if(j.overall>3){const rem=(Date.now()-t0)/1000*(100-j.overall)/j.overall;eta=eta==null?rem:eta*.7+rem*.3}
 show(j.overall||0,j.msg||'Working...',j.overall>3?eta:null);
 for(;shown<j.clips.length;shown++){const c=j.clips[shown];$('res').hidden=false;
  $('grid').insertAdjacentHTML('beforeend',`<div class=clip><video src="/clips/${c.name}" preload=metadata controls></video><small>${fmt(c.start)} → ${fmt(c.end)} · ${(c.size/1e6).toFixed(1)} MB · ${(c.ratio||'orig').replace('x',':')}</small>${c.score!=null?`<span class=badge>🔥 ${c.score}/100</span>`:''}<small>${c.why||''}</small><a href="/clips/${c.name}" download>⬇ Download</a></div>`)}
 $('rc').textContent=(j.video?j.video+' · ':'')+j.clips.length+' clip'+(j.clips.length===1?'':'s')+' ready';
 if(j.done){clearInterval(timer);clearInterval(tick);$('go').disabled=false;$('cancel').hidden=true;
  if(j.error)return fail(j.error);
  steps(list,'done');show(100,'All done in '+fmt((Date.now()-t0)/1000)+'. Clips are also in the clips/ folder.',0);$('eta').textContent='0s';$('zip').href='/zip?id='+jid}}
function fail(m){clearInterval(timer);clearInterval(tick);$('go').disabled=false;$('cancel').hidden=true;$('msg').textContent='⚠ '+m;$('msg').className='err'}
$('cancel').onclick=()=>{if(xhr)xhr.abort();else if(jid)fetch('/cancel?id='+jid,{method:'POST'})};
function getRatios(){const r=[...document.querySelectorAll('#ratios input:checked')].map(x=>x.value);return r.length?r:['orig']}
function setRatios(a){document.querySelectorAll('#ratios input').forEach(x=>x.checked=a.includes(x.value));turboOk()}
async function drawCurve(){const j=await (await fetch('/curve?id='+jid)).json();if(!j.curve)return;const c=$('curve'),dp=devicePixelRatio||1;$('res').hidden=false;c.hidden=false;$('curvecap').hidden=false;
 const w=c.width=c.clientWidth*dp,h=c.height=110*dp,x=c.getContext('2d'),n=j.curve.length;
 x.fillStyle='#22d3ee26';(j.marks||[]).forEach(m=>x.fillRect(m[0]/j.dur*w,0,(m[1]-m[0])/j.dur*w,h));
 const g=x.createLinearGradient(0,0,0,h);g.addColorStop(0,'#7c5cffcc');g.addColorStop(1,'#22d3ee11');
 x.beginPath();x.moveTo(0,h);j.curve.forEach((v,i)=>x.lineTo(i/(n-1||1)*w,h-v/100*(h-22*dp)-2));x.lineTo(w,h);x.fillStyle=g;x.fill();
 x.fillStyle='#fff';x.font=(12*dp)+'px system-ui';(j.marks||[]).forEach((m,i)=>x.fillText(i+1,m[0]/j.dur*w+4*dp,14*dp));
 c.onclick=e=>{if(!file)return;$('pv').currentTime=e.offsetX/c.clientWidth*j.dur;$('pv').play()}}
fetch('/info').then(r=>r.json()).then(i=>{$('badges').innerHTML=`<span class="${i.enc==='nvenc'?'on':''}">${i.enc==='nvenc'?'⚡ GPU encoding':'CPU encoding'}</span><span class="${i.whisper?'on':''}">${i.whisper?'💬 captions':'no captions'}</span><span class="${i.cv?'on':''}">${i.cv?'🎯 reframe':'no reframe'}</span>`}).catch(()=>{});
</script>"""


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype="application/json", extra=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        if u.path == "/":
            return self.send(200, PAGE.replace("__CVDIS__", "" if HAS_CV else "disabled").replace("__CVHINT__", "" if HAS_CV else " (needs: pip install opencv-python)").replace("__CAPSDIS__", "" if HAS_WHISPER else "disabled").replace("__CAPSHINT__", "" if HAS_WHISPER else " (needs: pip install faster-whisper)").encode(), "text/html; charset=utf-8")
        if u.path == "/info":
            return self.send(200, json.dumps({"enc": enc(), "whisper": HAS_WHISPER, "cv": HAS_CV}).encode())
        if u.path == "/curve":
            j = JOBS.get(q.get("id")) or {}
            return self.send(200, json.dumps({k: j.get(k) for k in ("curve", "marks", "dur")}).encode())
        if u.path == "/status":
            j = JOBS.get(q.get("id"))
            if not j:
                return self.send(404, b"{}")
            keys = ("stage", "pct", "overall", "msg", "clips", "done", "error", "video")
            return self.send(200, json.dumps({**{k: j.get(k) for k in keys}, "hascurve": bool(j.get("curve"))}).encode())
        if u.path == "/zip":
            j = JOBS.get(q.get("id"))
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
                for c in (j or {}).get("clips", []):
                    z.write(os.path.join(OUT, c["name"]), c["name"])
            return self.send(200, buf.getvalue(), "application/zip",
                             {"Content-Disposition": 'attachment; filename="clips.zip"'})
        if u.path.startswith("/clips/"):
            p = os.path.join(OUT, os.path.basename(unquote(u.path[7:])))
            if os.path.exists(p):
                return self.send(200, open(p, "rb").read(), "video/mp4")
        self.send(404, b"{}")

    def do_POST(self):
        u = urlparse(self.path)
        n = int(self.headers.get("Content-Length", 0))
        if u.path == "/upload":
            uid, fn = uuid.uuid4().hex[:6], os.path.basename(unquote(self.headers["X-Filename"]))
            os.makedirs(os.path.join(UP, uid))
            with open(os.path.join(UP, uid, fn), "wb") as f:
                while n > 0:
                    chunk = self.rfile.read(min(1 << 20, n))
                    f.write(chunk)
                    n -= len(chunk)
            return self.send(200, json.dumps({"file": uid + "/" + fn}).encode())
        if u.path == "/start":
            d = json.loads(self.rfile.read(n))
            jid = uuid.uuid4().hex[:8]
            JOBS[jid] = {"stage": "analyze", "pct": 0, "overall": 0, "msg": "Starting", "clips": [],
                         "done": False, "error": None, "cancel": False, "proc": None, "plan": [("analyze", 100)]}
            threading.Thread(target=work, args=(JOBS[jid], d), daemon=True).start()
            return self.send(200, json.dumps({"id": jid}).encode())
        if u.path == "/cancel":
            j = JOBS.get(parse_qs(u.query).get("id", [""])[0])
            if j:
                j["cancel"] = True
                if j["proc"]:
                    j["proc"].kill()
            return self.send(200, b"{}")
        self.send(404, b"{}")


if __name__ == "__main__":
    for port in range(8765, 8776):
        try:
            srv = ThreadingHTTPServer(("127.0.0.1", port), H)
            break
        except OSError:
            continue
    print(f"Video Clipper v5 running at http://localhost:{port}  (Ctrl+C to stop)")
    webbrowser.open(f"http://localhost:{port}")
    srv.serve_forever()
