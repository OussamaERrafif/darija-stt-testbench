"""Simple CER between concatenated references and the model transcript (light Arabic normalization)."""
import json, re, sys

def norm(s):
    s = re.sub(r"[\u064B-\u0652\u0640]", "", s)          # diacritics, tatweel
    s = re.sub(r"[إأآا]", "ا", s); s = s.replace("ى", "ي").replace("ة", "ه")
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()

def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]

if __name__ == "__main__":
  refs = json.load(open(sys.argv[1]))["refs"]; hyp = json.load(open(sys.argv[2]))["text"]
  r, h = norm(" ".join(refs)), norm(hyp)
  print(json.dumps({"cer": round(100 * lev(r, h) / len(r), 2), "ref": r, "hyp": h}, ensure_ascii=False))
