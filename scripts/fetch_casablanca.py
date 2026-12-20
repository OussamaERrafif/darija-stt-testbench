"""Builds data/casa/casa.wav + refs.json from UBC-NLP/Casablanca (Morocco test split).
The dataset is CC BY-NC-ND 4.0, so its audio and transcripts are not included in this repo.
usage: python scripts/fetch_casablanca.py   (needs pyarrow, numpy, ffmpeg)"""
import io, json, os, subprocess, urllib.request
import numpy as np, pyarrow.parquet as pq
SEGS = ["14712_1", "16415_1", "54961_1", "15223_1", "16077_3", "54226_1"]
URL = "https://huggingface.co/datasets/UBC-NLP/Casablanca/resolve/main/Morocco/test-00000-of-00002.parquet"
os.makedirs("data/casa", exist_ok=True)
pqf = "data/casa/test0.parquet"
if not os.path.exists(pqf): urllib.request.urlretrieve(URL, pqf)
rows = {r["seg_id"]: r for r in pq.read_table(pqf).to_pylist() if r["seg_id"] in SEGS}
out, bounds, refs, t = [np.zeros(8000, np.float32)], [], [], 0.5
for s in SEGS:
    r = rows[s]
    a = np.frombuffer(subprocess.run(["ffmpeg", "-loglevel", "error", "-i", "-", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                                     input=r["audio"]["bytes"], capture_output=True).stdout, np.float32)
    a = a / (np.abs(a).max() + 1e-6) * 0.8
    bounds.append([round(t, 3), round(t + len(a) / 16000, 3)]); refs.append(r["transcription"])
    t += len(a) / 16000 + 0.8; out += [a, np.zeros(12800, np.float32)]
y = np.concatenate(out); y.tofile("data/casa/casa.f32")
subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "f32le", "-ar", "16000", "-ac", "1", "-i", "data/casa/casa.f32", "data/casa/casa.wav"])
json.dump({"refs": refs, "bounds": bounds, "seg_ids": SEGS}, open("data/casa/refs.json", "w"), ensure_ascii=False)
print("ok", round(len(y) / 16000, 2), "s")
