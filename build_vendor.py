"""Vendor the paper's exact mining and classification code into the package (src/rulebook_mining/_paper/).
The prompts and control flow are copied byte-for-byte so a rulebook mined or applied by the toolkit matches the
paper's; only imports, default file locations and API-key lookup are patched. Re-run after changing the
paper code:  python toolkit/build_vendor.py
(Maintainer script: it runs inside the paper repository, where the source files live.)"""
import os, re
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DST = os.path.join(REPO, "toolkit", "src", "rulebook_mining", "_paper")
HOME = 'os.path.join(os.path.expanduser("~"), ".cache", "rulebook_mining", '

def patch(name, s):
    s = s.replace("from oaillm import", "from .oaillm import")
    s = s.replace("import semclf, triggers", "from . import semclf, triggers")
    s = re.sub(r"^import semclf$", "from . import semclf", s, flags=re.M)
    s = s.replace("from semclf import", "from .semclf import")
    s = re.sub(r"^import llmcache$", "from . import llmcache", s, flags=re.M)
    s = s.replace("__import__('oaillm')", "__import__(__package__ + '.oaillm', fromlist=['_'])")
    s = s.replace("    import oaillm\n", "    from . import oaillm\n")
    if name == "semclf.py":
        s, n = re.subn(r"TASKS = \{k: v for k, v in \{.*?\}\.items\(\) if v is not None\}", "TASKS = {}", s, flags=re.S)
        assert n == 1
        s = s.replace('os.environ.get("SEMCLF_TRACE", "results/mining_trace.jsonl")',
                      'os.environ.get("SEMCLF_TRACE", ' + HOME + '"mining_trace.jsonl"))')
    if name == "oaillm.py":
        # the paper code reads its key from a local file; the package reads OPENROUTER_API_KEY instead
        m = re.search(r'        from or_batch import _key as k\n        _or_key = k\(r"[^"]*"\)', s)
        assert m
        s = s.replace(m.group(0), '        _or_key = os.environ.get("OPENROUTER_API_KEY") or ""\n'
                           '        if not _or_key: raise RuntimeError("set OPENROUTER_API_KEY to call models")')
        s = s.replace('os.environ.get("LLM_LEDGER", "results/spend.jsonl")', 'os.environ.get("LLM_LEDGER", ' + HOME + '"spend.jsonl"))')
    if name == "llmcache.py":
        s = s.replace('os.environ.get("LLM_CACHE_DB", "results/llm_cache.sqlite")', 'os.environ.get("LLM_CACHE_DB", ' + HOME + '"llm_cache.sqlite"))')
    return s

os.makedirs(DST, exist_ok=True)
for f in ("semclf.py", "train.py", "triggers.py", "oaillm.py", "llmcache.py"):
    src = open(os.path.join(REPO, f), encoding="utf-8").read()
    open(os.path.join(DST, f), "w", encoding="utf-8", newline="\n").write(patch(f, src))
open(os.path.join(DST, "__init__.py"), "w").write('"""Vendored paper code (see toolkit/build_vendor.py). Not a public API."""\n')
bad = [(f, l) for f in os.listdir(DST) if f.endswith(".py") for l in open(os.path.join(DST, f), encoding="utf-8")
       if re.match(r"\s*(import|from) (semclf|oaillm|llmcache|triggers|or_batch)\b", l)]
assert not bad, bad
print("vendored to", DST)
