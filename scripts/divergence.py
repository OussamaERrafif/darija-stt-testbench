"""Character divergence between the model's transcript of a stressed clip and of the same clip with clean audio.
Both strings are cut at a shared anchor phrase so that clip-boundary words don't count.
usage: python scripts/divergence.py clean.json stressed.json "<anchor phrase, normalized>" """
import json, sys
sys.argv, args = sys.argv[:1], sys.argv[1:]
from cer import norm, lev  # noqa: E402  (run from scripts/ or with PYTHONPATH=scripts)
clean, test, anchor = args
c, h = norm(json.load(open(clean))["text"]), norm(json.load(open(test))["text"])
c = c[: c.index(anchor) + len(anchor)]; h = h[: h.index(anchor) + len(anchor)] if anchor in h else h
print(f"{100 * lev(c, h) / len(c):.1f}% divergence over {len(c)} chars")
