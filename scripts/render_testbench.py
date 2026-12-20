"""Technical 16:9 test-bench video for streaming Darija ASR.  usage: render2.py config.json out.mp4"""
import json, subprocess, sys, re
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1920, 1080, 30
BG = (17, 18, 20); PANEL = (25, 27, 30); BORDER = (46, 49, 54)
TXT = (228, 229, 231); DIM = (190, 192, 197); MUTED = (132, 137, 146); ACC = (122, 162, 200); GOOD = (128, 184, 140)
F = "/usr/share/fonts/opentype/inter/"; AR = "/usr/share/fonts/truetype/noto/"; MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
def font(p, s): return ImageFont.truetype(p, s, layout_engine=ImageFont.Layout.RAQM)
f_h = font(F + "Inter-SemiBold.otf", 28); f_mono = font(MONO, 19); f_mono_s = font(MONO, 16)
f_title = font(F + "Inter-Bold.otf", 34); f_lab = font(MONO, 15); f_val = font(F + "Inter-Regular.otf", 21)
f_val_ar = font(AR + "NotoSansArabicUI-Regular.ttf", 21)
f_ar = font(AR + "NotoNaskhArabic-Bold.ttf", 40); f_lat = font(F + "Inter-SemiBold.otf", 33)
f_tok_ar = font(AR + "NotoSansArabicUI-Regular.ttf", 20); f_tok = font(MONO, 16)
f_ref = font(AR + "NotoNaskhArabic-Regular.ttf", 28)

VX, VY, VW, VH = 40, 100, 1120, 630
RX, RY, RW, RH = 1190, 100, 690, 630
WY, WH = 745, 50
TX, TY, TW, TH = 40, 810, 1840, 225

def rmask(w, h, r):
    m = Image.new("L", (w, h), 0); ImageDraw.Draw(m).rounded_rectangle([0, 0, w - 1, h - 1], r, fill=255); return m

def header(d, right):
    d.text((40, 32), "Voxtral Mini 4B Realtime Arabic  —  streaming ASR test bench", font=f_h, fill=TXT)
    d.text((W - 40, 38), right, font=f_mono, fill=MUTED, anchor="ra")
    d.line([40, 84, W - 40, 84], fill=BORDER, width=1)

def footer(d, credit):
    d.text((40, H - 34), "Model: Mistral AI × MTNRA (Morocco) · Apache-2.0 · ONNX q4 (onnx-community) · transformers.js on CPU", font=f_lab, fill=MUTED)
    d.text((W - 40, H - 34), credit, font=f_lab, fill=MUTED, anchor="ra")

def has_ar(s): return re.search(r"[\u0600-\u06FF]", s) is not None
def text_mixed(d, xy, s, fill, anchor="la"):
    d.text(xy, s, font=f_val_ar if has_ar(s) else f_val, fill=fill, anchor=anchor, direction="rtl" if has_ar(s) and not re.search(r"[A-Za-z]", s) else None)

def wrap(s, f, maxw):
    out, cur = [], ""
    for w in s.split():
        c = (cur + " " + w).strip()
        if f.getlength(c) > maxw and cur: out.append(cur); cur = w
        else: cur = c
    if cur: out.append(cur)
    return out

# ---- transcript ----
LAT = re.compile(r"[A-Za-z\u00C0-\u024F]")
def words_from(tr):
    words, cur = [], None
    for g in tr["gen"]:
        tok = g["tok"]
        if tok.startswith("[") and tok.endswith("]"): continue
        if tok.startswith(" ") or cur is None:
            cur = {"steps": []}; words.append(cur); text = tok.strip()
        else: text = cur["steps"][-1][1] + tok
        cur["steps"].append((g["t"], text))
    return words
def word_at(w, t):
    s = None
    for tt, txt in w["steps"]:
        if tt <= t: s = txt
        else: break
    return s
_wc = {}
def word_img(text, color):
    k = (text, color)
    if k in _wc: return _wc[k]
    lat = bool(LAT.search(text)) and not re.search(r"[\u0621-\u064A]", text)
    if lat: text = text.replace("\u060C", ",").replace("\u061F", "?").replace("\u061B", ";")
    f, dr = (f_lat, "ltr") if lat else (f_ar, "rtl")
    bb = f.getbbox(text, direction=dr)
    im = Image.new("RGBA", (bb[2] - bb[0] + 4, 84), (0, 0, 0, 0))
    ImageDraw.Draw(im).text((2 - bb[0], 22 if lat else 10), text, font=f, fill=color, direction=dr)
    _wc[k] = (im, lat); return _wc[k]
def layout(items, maxw, space=14):
    runs = []
    for im, lat in items:
        if lat and runs and runs[-1][0] and sum(i.width for i in runs[-1][1]) < maxw * 0.6: runs[-1][1].append(im)
        else: runs.append([lat, [im]])
    lines, line, used = [], [], 0
    for lat, ims in runs:
        rw = sum(i.width for i in ims) + space * (len(ims) - 1)
        if line and used + space + rw > maxw: lines.append(line); line, used = [], 0
        x = used + (space if line else 0); left = x + rw
        for im in ims: line.append((im, left)); left -= im.width + space
        used = x + rw
    if line: lines.append(line)
    return lines

_tc = {}
def tok_chip(tok):
    if tok in _tc: return _tc[tok]
    if tok == "[STREAMING_PAD]": lab, f, fg, bg = "pad", f_tok, (95, 99, 108), (32, 34, 38)
    elif tok == "[STREAMING_WORD]": lab, f, fg, bg = "<w>", f_tok, ACC, (30, 40, 52)
    else:
        lab = tok.strip() or "␣"; ar = has_ar(lab)
        f, fg, bg = (f_tok_ar if ar else f_tok), TXT, (40, 43, 48)
    dr = "rtl" if has_ar(lab) else None
    w = int(f.getlength(lab, direction=dr)) + 16
    im = Image.new("RGBA", (w, 30), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle([0, 0, w - 1, 29], 6, fill=bg)
    d.text((w // 2, 15), lab, font=f, fill=fg, anchor="mm", direction=dr)
    _tc[tok] = im; return im

def video_reader(path, start, dur):
    p = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-ss", str(start), "-t", str(dur), "-i", path, "-vf",
                          f"scale={VW}:{VH}:force_original_aspect_ratio=increase,crop={VW}:{VH},fps={FPS}",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    n = VW * VH * 3
    while True:
        b = p.stdout.read(n)
        if len(b) < n: break
        yield np.frombuffer(b, np.uint8).reshape(VH, VW, 3)

def load_audio(path, start, dur):
    b = subprocess.run(["ffmpeg", "-loglevel", "error", "-ss", str(start), "-t", str(dur), "-i", path, "-ac", "1", "-ar", "16000",
                        "-f", "f32le", "-"], capture_output=True).stdout
    return np.frombuffer(b, np.float32)

def fade(a, fi):
    if fi < 6: return (a.astype(np.uint16) * (fi + 1) // 7).astype(np.uint8)
    return a

def scene_base(sc):
    im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
    header(d, sc["num"]); footer(d, sc["credit"])
    d.rounded_rectangle([RX, RY, RX + RW, RY + RH], 10, fill=PANEL, outline=BORDER)
    d.rounded_rectangle([TX, TY, TX + TW, TY + TH], 10, fill=PANEL, outline=BORDER)
    d.text((TX + 18, TY + 12), "MODEL OUTPUT (streamed)", font=f_lab, fill=MUTED)
    if sc.get("kind") == "audio": d.rounded_rectangle([VX, VY, VX + VW, VY + VH], 10, fill=PANEL, outline=BORDER)
    x, y = RX + 28, RY + 24
    d.text((x, y), sc["num"].split("·")[0].strip(), font=f_lab, fill=ACC); y += 26
    d.text((x, y), sc["title"], font=f_title, fill=TXT); y += 58
    for lab, val in sc["spec"]:
        d.text((x, y), lab.upper(), font=f_lab, fill=MUTED); y += 22
        for ln in wrap(val, f_val, RW - 56):
            text_mixed(d, (x, y), ln, DIM); y += 29
        y += 10
    d.line([x, y, RX + RW - 28, y], fill=BORDER); y += 14
    return im, y

def render_scene(sc, out):
    start, end = sc.get("start", 0), sc["end"]; dur = end - start
    tr = json.load(open(sc["transcript"])); gen = [g for g in tr["gen"] if g["t"] >= start - 0.3]
    words = [w for w in words_from({"gen": gen})]
    audio = load_audio(sc["media"], start, dur)
    env = np.abs(audio[: len(audio) // 160 * 160]).reshape(-1, 160).max(1); env = env / (np.percentile(env, 99) + 1e-6)
    base, ly = scene_base(sc)
    vm = rmask(VW, VH, 10)
    vr = video_reader(sc["media"], start, dur) if sc.get("kind", "video") == "video" else None
    refs = json.load(open(sc["refs"])) if sc.get("refs") else None
    spec = None
    if sc.get("kind") == "audio" and not refs:
        x = np.concatenate([audio, np.zeros(400, np.float32)])
        nfrm = (len(x) - 400) // 160
        idx = np.arange(400)[None, :] + 160 * np.arange(nfrm)[:, None]
        S = np.abs(np.fft.rfft(x[idx] * np.hanning(400), axis=1)).T  # 201 x frames
        S = 20 * np.log10(S + 1e-5); S = np.clip((S - (S.max() - 70)) / 70, 0, 1)[::-1]
        g = (S * 255).astype(np.int32)
        spec = np.stack([(g * ACC[0] // 255), (g * ACC[1] // 255), (g * ACC[2] // 255)], -1).astype(np.uint8)
    nfr = int(dur * FPS); last = None
    for fi in range(nfr):
        t = fi / FPS
        fr = base.copy(); d = ImageDraw.Draw(fr)
        if vr is not None:
            try: last = next(vr)
            except StopIteration: pass
            if last is not None: fr.paste(Image.fromarray(last), (VX, VY), vm)
            ov = sc.get("overlay", "")
            if ov:
                w = f_lab.getlength(ov)
                d.rectangle([VX + 12, VY + VH - 36, VX + 28 + w, VY + VH - 12], fill=(0, 0, 0))
                d.text((VX + 20, VY + VH - 31), ov, font=f_lab, fill=(210, 210, 210))
        elif refs:
            d.text((VX + 20, VY + 16), "HUMAN REFERENCE TRANSCRIPT", font=f_lab, fill=MUTED)
            lines = []
            for r, (b0, b1) in zip(refs["refs"], refs["bounds"]):
                if b0 <= t: lines += wrap(r, f_ref, VW - 60) + [""]
            y = VY + 52
            for ln in lines[-12:]:
                if ln: d.text((VX + VW - 24, y), ln, font=f_ref, fill=DIM, direction="rtl", anchor="ra")
                y += 46 if ln else 10
        else:
            i0 = int(t * 100) - 600
            seg = np.zeros((spec.shape[0], 800, 3), np.uint8)
            a0, a1 = max(0, i0), min(spec.shape[1], i0 + 800)
            if a1 > a0: seg[:, a0 - i0:a1 - i0] = spec[:, a0:a1]
            sim = Image.fromarray(seg).resize((VW - 40, VH - 80), Image.NEAREST)
            fr.paste(sim, (VX + 20, VY + 50))
            d.text((VX + 20, VY + 16), "LOG SPECTROGRAM  0–8 kHz  ·  8 s window", font=f_lab, fill=MUTED)
            pxs = VX + 20 + (VW - 40) * 0.75
            d.line([pxs, VY + 50, pxs, VY + VH - 30], fill=TXT, width=1)
        if sc.get("hook") and t < sc.get("hook_secs", 3.5):
            al = min(1.0, (sc.get("hook_secs", 3.5) - t) / 0.3)
            ov = Image.new("RGBA", (VW, 150), (10, 11, 12, int(225 * al))); od = ImageDraw.Draw(ov)
            for k, ln in enumerate(sc["hook"]):
                od.text((30, 24 + k * 54), ln, font=f_title if k == 0 else f_val, fill=(TXT if k == 0 else DIM) + (int(255 * al),))
            fr.paste(ov, (VX, VY + VH - 150), ov)
        for (b0, b1, btxt) in sc.get("badges", []):
            if b0 <= t < b1:
                bw = f_mono.getlength(btxt)
                d.rectangle([VX + VW / 2 - bw / 2 - 18, VY + 20, VX + VW / 2 + bw / 2 + 18, VY + 58], fill=(0, 0, 0), outline=ACC)
                d.text((VX + VW / 2, VY + 39), btxt, font=f_mono, fill=TXT, anchor="mm")
        # waveform, 8 s window, playhead at 75 %
        win, i = 800, int(t * 100); ph = int(win * 0.75); bars = 230; step = win // bars
        for b in range(bars):
            j = i - ph + b * step
            if 0 <= j < len(env):
                v = float(env[j:j + step].max()); hgt = max(1, min(1, v) * WH / 2)
                x = 40 + b * (1840 / bars)
                d.rectangle([x, WY + WH / 2 - hgt, x + 3, WY + WH / 2 + hgt], fill=ACC if b * step <= ph else (58, 61, 68))
        px = 40 + ph / step * (1840 / bars)
        d.line([px + 5, WY - 4, px + 5, WY + WH + 4], fill=TXT, width=1)
        # live stats + token stream
        emitted = [g for g in gen if g["t"] <= t + start]
        ntext = sum(1 for g in emitted if not g["tok"].startswith("["))
        x, y = RX + 28, ly
        d.text((x, y), f"t_audio {t + start:6.2f} s   steps {len(emitted):4d}   text tokens {ntext:4d}", font=f_mono_s, fill=TXT); y += 30
        d.text((x, y), "TOKEN STREAM  (1 step = 80 ms, newest last)", font=f_lab, fill=MUTED); y += 24
        chips = [tok_chip(g["tok"]) for g in emitted[-60:]]
        rows, row, rw = [], [], 0
        for c in reversed(chips):
            if rw + c.width + 6 > RW - 56:
                rows.append(row); row, rw = [], 0
                if len(rows) == 4: break
            row.append(c); rw += c.width + 6
        if row and len(rows) < 4: rows.append(row)
        rows = [list(reversed(r)) for r in reversed(rows)]
        for r in rows:
            cx = x
            for c in r: fr.paste(c, (int(cx), y), c); cx += c.width + 6
            y += 36
        if t >= dur - sc.get("result_secs", 4.5) and sc.get("result"):
            ry = RY + RH - 92
            d.rectangle([RX + 1, ry, RX + RW - 1, RY + RH - 1], fill=(28, 36, 32))
            d.text((x, ry + 12), "RESULT", font=f_lab, fill=GOOD)
            for k, ln in enumerate(wrap(sc["result"], f_val, RW - 56)[:2]):
                text_mixed(d, (x, ry + 34 + k * 27), ln, TXT)
        # transcript
        vis = [(w, word_at(w, t + start)) for w in words]; vis = [(w, s) for w, s in vis if s]
        items = [word_img(s, TXT if (k == len(vis) - 1 and t + start - w["steps"][-1][0] < 0.4) else DIM) for k, (w, s) in enumerate(vis)]
        lines = layout(items, TW - 60)
        for li, line in enumerate(lines[-3:]):
            yy = TY + 26 + li * 60
            for im, off in line: fr.paste(im, (int(TX + TW - 26 - off), yy), im)
        out.write(fade(np.asarray(fr), fi).tobytes())

def static_card(out, secs, img):
    a = np.asarray(img); n = int(secs * FPS)
    for fi in range(n): out.write(fade(a, fi).tobytes())

def intro_img(cfg):
    im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
    header(d, "setup"); footer(d, "")
    d.text((80, 140), "Voxtral Mini 4B Realtime Arabic", font=font(F + "Inter-Bold.otf", 56), fill=TXT)
    d.text((80, 214), "Streaming speech-to-text for Arabic dialects. Test set: Moroccan parliament audio + controlled stress conditions.", font=f_val, fill=MUTED)
    y = 300
    d.text((80, y), "MODEL", font=f_lab, fill=ACC); y += 30
    for k, v in cfg["specs"]:
        d.text((80, y), k, font=f_mono_s, fill=MUTED); d.text((330, y - 2), v, font=f_val, fill=TXT); y += 40
    y = 300; x = 1000
    d.text((x, y), "TEST PLAN", font=f_lab, fill=ACC); y += 30
    for k, v in cfg["plan"]:
        d.text((x, y), k, font=f_mono_s, fill=MUTED); d.text((x + 70, y - 2), v, font=f_val, fill=TXT); y += 40
    return im

def table_img(cfg):
    im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
    header(d, "summary"); footer(d, "")
    d.text((80, 120), "Results", font=font(F + "Inter-Bold.otf", 44), fill=TXT)
    cols = [80, 170, 520, 1000]; y = 200
    for c, h in zip(cols, ["#", "TEST", "CONDITION", "OBSERVATION (model output, not the speaker)"]): d.text((c, y), h, font=f_lab, fill=MUTED)
    y += 30; d.line([80, y, W - 80, y], fill=BORDER); y += 14
    for row in cfg["results"]:
        for c, v in zip(cols, row):
            text_mixed(d, (c, y), v, TXT if c != 80 else MUTED)
        y += 52; d.line([80, y - 12, W - 80, y - 12], fill=(32, 34, 38))
    y += 20
    d.text((80, y), "Reference: Mistral model card, CER at 480 ms delay (lower is better)", font=f_lab, fill=MUTED); y += 32
    for name, vals in cfg["bench"]:
        d.text((80, y), name, font=f_val, fill=TXT); x = 420
        for (m, v, me) in vals:
            s = f"{m} {v:.2f}%"; d.text((x, y), s, font=f_mono_s, fill=ACC if me else MUTED); x += f_mono_s.getlength(s) + 50
        y += 38
    d.text((80, H - 120), cfg["closing"], font=f_val, fill=MUTED)
    d.text((80, H - 84), "Independent, non-commercial test. Not affiliated with or endorsed by Mistral AI, MTNRA or the House of Representatives. Scores measure the ASR model, not the speakers.", font=f_lab, fill=MUTED)
    return im

def main():
    cfg = json.load(open(sys.argv[1])); outp = sys.argv[2]
    enc = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
                            "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p", outp + ".video.mp4"],
                           stdin=subprocess.PIPE)
    out = enc.stdin
    tl = []
    if cfg["intro_secs"] > 0:
        tl.append(("card", cfg["intro_secs"])); static_card(out, cfg["intro_secs"], intro_img(cfg))
    for sc in cfg["scenes"]:
        render_scene(sc, out); tl.append(("scene", sc))
    static_card(out, cfg["outro_secs"], table_img(cfg)); tl.append(("card", cfg["outro_secs"]))
    out.close(); enc.wait()
    inputs, parts, labels, ii = [], [], [], 1
    for k, (kind, v) in enumerate(tl):
        if kind == "card":
            parts.append(f"aevalsrc=0|0:d={int(v*FPS)/FPS}:s=48000,aformat=channel_layouts=stereo[a{k}]")
        else:
            dur = int((v["end"] - v.get("start", 0)) * FPS) / FPS
            inputs += ["-ss", str(v.get("start", 0)), "-t", str(dur), "-i", v["media"]]
            parts.append(f"[{ii}:a]aresample=48000,aformat=channel_layouts=stereo,apad,atrim=0:{dur},afade=t=in:d=0.1,afade=t=out:st={dur-0.25}:d=0.25[a{k}]")
            ii += 1
        labels.append(f"[a{k}]")
    fc = ";".join(parts) + ";" + "".join(labels) + f"concat=n={len(labels)}:v=0:a=1[aout]"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", outp + ".video.mp4"] + inputs + ["-filter_complex", fc, "-map", "0:v",
                    "-map", "[aout]", "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", outp], check=True)

if __name__ == "__main__":
    main()
