"""Reproduction check, no API calls: the toolkit rebuilds the paper's railroad rulebook from the 2,000 labelled
reports and classifies the 2,000 test reports, both from the released response cache. It must give the paper's
rulebook word for word and its accuracy of 0.465 (930 of 2,000).

  LLM_CACHE_DB=<repo>/results/llm_cache.sqlite python tests/test_reproduce.py <repo>
"""
import sys, os, json
repo = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from rulebook_mining import build, evaluate
from rulebook_mining._paper import oaillm
def _no(*a, **k): raise RuntimeError("cache miss: the check must not call the API")
oaillm._or_req = _no; oaillm.balance = lambda: None

J = lambda *p: json.load(open(os.path.join(repo, "results", *p), encoding="utf-8")); d = J("fra_split.json")
rb = build(d["pool"], item="railroad accident report", label="accident cause code")
assert rb.entries == J("fra", "book.json"), "the rebuilt rulebook differs from the paper's"
r = evaluate(rb.classify([x["text"] for x in d["test"]]), [x["label"] for x in d["test"]]); print(r)
assert abs(r["accuracy"] - 0.465) < 1e-9, r["accuracy"]
print("PASS: the toolkit rebuilds the paper's railroad rulebook and reproduces its accuracy (0.465)")
