"""Reproduction check (no API calls): the toolkit applies the paper's mined HUPD rulebook to the 1,500 HUPD
test items and must give exactly the paper's 0.600, read from the paper's response cache.

  LLM_CACHE_DB=<repo>/results/llm_cache.sqlite python tests/test_reproduce.py <repo>
"""
import sys, os, json
repo = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from rulebook_mining import Rulebook, evaluate
from rulebook_mining._paper import oaillm
def _no(*a, **k): raise RuntimeError("cache miss: the check must not call the API")
oaillm._or_req = _no; oaillm.balance = lambda: None

d = json.load(open(os.path.join(repo, "results", "hupd_split.json"), encoding="utf-8"))
test = d["test"] + d.get("test_dup", [])
labels = sorted({r["label"] for r in d["pool"] + d["test"] + d.get("test_dup", [])})
rb = Rulebook.load(os.path.join(repo, "results", "train_art_hupd_2000.json"), labels=labels,
                   item="patent", label="technical classification code")
r = evaluate(rb.classify([x["text"] for x in test]), [x["label"] for x in test])
print(r)
assert abs(r["accuracy"] - 0.600) < 1e-9, r["accuracy"]
print("PASS: toolkit reproduces the paper's HUPD rulebook accuracy (0.600) exactly")
