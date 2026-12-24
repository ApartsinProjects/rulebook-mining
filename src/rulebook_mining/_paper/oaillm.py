"""gpt-4o-mini / gpt-4.1 chat helper with a persistent response cache, routed through OpenRouter (default)
or the OpenAI native Batch API (LLM_PROVIDER=openai).

Efficiency measures:
  * CACHE: every (model, messages, max_tokens, temperature) response is stored in SQLite and reused,
    so reruns and cross-script duplicates (e.g. zero-shot on the fixed test set) cost nothing. Keys use
    the bare model id, so responses are shared across providers.
  * chat_many only issues API calls for cache MISSES, preserving input order.
  * PREFIX CACHING (OpenRouter path): gpt-4o-mini has no OpenRouter batch endpoint, so we use normal
    calls and let the vendor's automatic prefix cache give the discount instead (measured: 2688/2754
    prompt tokens cached, cost per call halved). Callers put the static rulebook in the SYSTEM message;
    chat_many sends ONE warm-up call per distinct system prompt before fanning out the rest, so the
    parallel calls hit a warm cache.
  * BUDGET GUARD (OpenRouter path): real per-call cost (usage.cost) is summed into results/spend.jsonl.
    Before each wave the account balance is checked and the wave's cost is estimated; the wave is refused
    (SpendCapReached) if it would push the balance below LLM_MIN_BALANCE or this process past
    LLM_SPEND_CAP. Mid-wave, workers stop issuing calls once the cap is hit. Everything already answered
    is cached, so a re-launch resumes instead of repaying.
"""
import os, time, json, ssl, threading, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed
from . import llmcache

MODEL = "gpt-4o-mini"
_stats = {"hit": 0, "miss": 0}
SYNC = os.environ.get("LLM_SYNC", "") == "1"   # OpenAI path: LLM_SYNC=1 forces threaded calls
PROVIDER = os.environ.get("LLM_PROVIDER", "openrouter")
if PROVIDER != "openrouter":   # direct OpenAI is forbidden (global rule); no other provider is allowed
    raise RuntimeError(f"LLM_PROVIDER={PROVIDER} is not allowed; only OpenRouter may be used.")
SPEND_CAP = float(os.environ.get("LLM_SPEND_CAP", "0") or 0)        # $ for this process; 0 = no per-run cap
MIN_BALANCE = float(os.environ.get("LLM_MIN_BALANCE", "1.5"))       # never let the account fall below this
LEDGER = os.environ.get("LLM_LEDGER", os.path.join(os.path.expanduser("~"), ".cache", "rulebook_mining", "spend.jsonl"))
_batch_seq = 0
_lock = threading.Lock()
_spend = {"usd": 0.0, "calls": 0, "prompt_tok": 0, "cached_tok": 0}


class SpendCapReached(RuntimeError):
    pass


def _is_reasoning(model):
    return model.split("/")[-1].startswith(("gpt-5", "o1", "o3", "o4"))


# ======================= OpenRouter path =======================
_OR_URL = "https://openrouter.ai/api/v1"
_ctx = ssl.create_default_context(); _ctx.check_hostname = False; _ctx.verify_mode = ssl.CERT_NONE
_or_key = None
_prices = {}


def _key():
    global _or_key
    if _or_key is None:
        _or_key = os.environ.get("OPENROUTER_API_KEY") or ""
        if not _or_key: raise RuntimeError("set OPENROUTER_API_KEY to call models")
    return _or_key


def _or_req(path, payload=None, timeout=120):
    data = json.dumps(payload).encode() if payload is not None else None
    r = urllib.request.Request(_OR_URL + path, data=data, method="POST" if data else "GET",
                               headers={"Authorization": f"Bearer {_key()}", "Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=timeout, context=_ctx) as resp:
        return json.loads(resp.read().decode("utf-8", "replace"))


def _or_model(model):
    return model if "/" in model else f"openai/{model}"


def balance():
    """Spendable $ = min(account credit left, this key's own limit_remaining). None if unreachable."""
    vals = []
    try:
        d = _or_req("/credits")["data"]; vals.append(float(d["total_credits"]) - float(d["total_usage"]))
    except Exception:
        pass
    try:
        lr = _or_req("/key")["data"].get("limit_remaining")
        if lr is not None: vals.append(float(lr))
    except Exception:
        pass
    return min(vals) if vals else None


def _price(model):
    """$/token for (prompt, completion, cached prompt), from OpenRouter's model list (fetched once)."""
    m = _or_model(model)
    if m not in _prices:
        try:
            for x in _or_req("/models")["data"]:
                p = x.get("pricing", {})
                _prices[x["id"]] = (float(p.get("prompt", 0)), float(p.get("completion", 0)),
                                    float(p.get("input_cache_read", p.get("prompt", 0)) or p.get("prompt", 0)))
        except Exception:
            pass
        _prices.setdefault(m, (2e-6, 8e-6, 1e-6))   # conservative fallback (gpt-4.1-class pricing)
    return _prices[m]


def estimate_cost(msg_list, model, max_tokens):
    """Conservative wave estimate: system prompt cached after its first use, ~4 chars/token."""
    pin, pout, pcache = _price(model)
    seen, usd = set(), 0.0
    for m in msg_list:
        sys_ = m[0]["content"] if m and m[0]["role"] == "system" else ""
        rest = sum(len(x["content"]) for x in m) - len(sys_)
        st = len(sys_) / 4
        usd += st * (pcache if (sys_ in seen and st >= 1024) else pin) + rest / 4 * pin + max_tokens * pout
        seen.add(sys_)
    return usd


def _or_call(messages, model, max_tokens, temperature):
    body = {"model": _or_model(model), "messages": messages, "usage": {"include": True}}
    if _is_reasoning(model):
        body["max_tokens"] = max_tokens + 6000
    else:
        body["max_tokens"] = max_tokens; body["temperature"] = temperature
    for a in range(5):
        try:
            o = _or_req("/chat/completions", body, timeout=180)
            u = o.get("usage") or {}
            with _lock:
                _spend["usd"] += float(u.get("cost") or 0); _spend["calls"] += 1
                _spend["prompt_tok"] += int(u.get("prompt_tokens") or 0)
                _spend["cached_tok"] += int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
            return (o["choices"][0]["message"]["content"] or "").strip()
        except urllib.error.HTTPError as e:
            if e.code == 402:                      # out of credit: stop now, never hammer
                raise SpendCapReached("OpenRouter returned 402 (insufficient credits)")
            time.sleep(2 * (a + 1))
        except Exception:
            time.sleep(2 * (a + 1))
    return ""


def _over_cap():
    return SPEND_CAP and _spend["usd"] >= SPEND_CAP


def _or_many(msg_list, todo, keys, out, model, max_tokens, temperature, workers, verbose):
    est = estimate_cost([msg_list[i] for i in todo], model, max_tokens)
    bal = balance()
    if bal is not None and bal - est < MIN_BALANCE:
        raise SpendCapReached(f"wave est ${est:.3f} would take balance ${bal:.2f} below floor ${MIN_BALANCE}")
    if SPEND_CAP and _spend["usd"] + est > SPEND_CAP:
        raise SpendCapReached(f"wave est ${est:.3f} would exceed run cap ${SPEND_CAP} (spent ${_spend['usd']:.3f})")
    before = dict(_spend)
    # warm-up: one call per distinct system prompt that is shared by several items, then the rest
    first, groups = [], {}
    for i in todo:
        s = msg_list[i][0]["content"] if msg_list[i][0]["role"] == "system" else None
        groups.setdefault(s, []).append(i)
    first = [g[0] for s, g in groups.items() if s is not None and len(g) > 1]
    rest = [i for i in todo if i not in set(first)]
    stop = {"hit": False}

    def one(i):
        if _over_cap():
            stop["hit"] = True; return i, None
        return i, _or_call(msg_list[i], model, max_tokens, temperature)

    retry = lambda: [i for i in todo if out[i] in (None, "")]   # failed (empty) calls are not cached:
    for phase in (first, rest, "retry1", "retry2"):           # retry them in-wave so a replay can't diverge
        if isinstance(phase, str):
            if stop["hit"]: break
            phase = retry()
            if phase and verbose: print(f"    [retry] {len(phase)} empty responses")
        if not phase: continue
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for f in as_completed([ex.submit(one, i) for i in phase]):
                i, o = f.result()
                if o is None: continue
                out[i] = o
                if o: llmcache.put(keys[i], model, o)
    d_usd = _spend["usd"] - before["usd"]; d_pt = _spend["prompt_tok"] - before["prompt_tok"]
    d_ct = _spend["cached_tok"] - before["cached_tok"]
    try:
        os.makedirs(os.path.dirname(LEDGER) or ".", exist_ok=True)
        with open(LEDGER, "a") as f:
            f.write(json.dumps({"t": time.time(), "model": model, "n": len(todo), "usd": round(d_usd, 6),
                                "est": round(est, 6), "prompt_tok": d_pt, "cached_tok": d_ct}) + "\n")
    except Exception:
        pass
    if verbose:
        print(f"    [spend] {len(todo)} calls ${d_usd:.4f} (est ${est:.4f}) cached {d_ct}/{d_pt} tok; "
              f"run total ${_spend['usd']:.3f}")
    if stop["hit"]:
        raise SpendCapReached(f"run cap ${SPEND_CAP} reached mid-wave (spent ${_spend['usd']:.3f}); answers so far are cached")
    return out


# ======================= OpenAI native path =======================
def _body(messages, model, max_tokens, temperature):
    """Per-request body for the Batch API, with the same reasoning-model handling as _api."""
    b = {"messages": messages}
    if _is_reasoning(model):
        b["max_completion_tokens"] = max_tokens + 6000
    else:
        b["max_tokens"] = max_tokens; b["temperature"] = temperature
    return b


def _api(messages, model, max_tokens, temperature):
    from openai_batch import client
    reasoning = _is_reasoning(model)
    for a in range(4):
        try:
            kw = dict(model=model, messages=messages, timeout=180)
            if reasoning:
                kw["max_completion_tokens"] = max_tokens + 6000
            else:
                kw["temperature"] = temperature
                kw["max_tokens"] = max_tokens
            r = client.chat.completions.create(**kw)
            return (r.choices[0].message.content or "").strip()
        except Exception:
            time.sleep(1.5 * (a + 1))
    return ""


def _call(messages, model=MODEL, max_tokens=20, temperature=0):
    """Single call routed through the SAME cache path as chat_many."""
    return chat_many([messages], model=model, max_tokens=max_tokens, temperature=temperature)[0]


def chat_many(msg_list, model=MODEL, max_tokens=20, workers=16, temperature=0, verbose=False):
    """Cache-aware; order preserved. OpenRouter (default): prefix-cached normal calls under the budget
    guard. LLM_PROVIDER=openai: one async Batch job for the misses (LLM_SYNC=1 -> threaded)."""
    global _batch_seq
    workers = int(os.environ.get("LLM_WORKERS", workers))   # parallel real-time calls (OpenRouter allows far more than 16)
    out = [None] * len(msg_list)
    keys = [llmcache.key(model, m, max_tokens, temperature) for m in msg_list]
    todo = []
    for i, k in enumerate(keys):
        c = llmcache.get(k)
        if c is not None: out[i] = c
        else: todo.append(i)
    _stats["hit"] += len(msg_list) - len(todo); _stats["miss"] += len(todo)
    if verbose:
        print(f"    [cache] {len(msg_list)-len(todo)} hit / {len(todo)} miss")
    if not todo:
        return out

    if PROVIDER == "openrouter":
        return _or_many(msg_list, todo, keys, out, model, max_tokens, temperature, workers, verbose)

    if SYNC:
        def one(i): return _api(msg_list[i], model, max_tokens, temperature)
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(one, i): i for i in todo}
            for f in as_completed(futs):
                i = futs[f]; out[i] = f.result()
                if out[i]: llmcache.put(keys[i], model, out[i])
        return out

    from openai_batch import run_chat_batch
    _batch_seq += 1
    tag = f"cm_{_batch_seq}"
    items = [(str(i), _body(msg_list[i], model, max_tokens, temperature)) for i in todo]
    res = run_chat_batch(model, items, tag=tag, verbose=verbose, interval=20, max_wait=7200)
    if res is None:
        if verbose: print(f"    [batch {tag}] not finished in window -> threaded fallback")
        def one(i): return _api(msg_list[i], model, max_tokens, temperature)
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(one, i): i for i in todo}
            for f in as_completed(futs):
                i = futs[f]; out[i] = f.result()
                if out[i]: llmcache.put(keys[i], model, out[i])
        return out
    for i in todo:
        o = (res.get(str(i)) or "").strip()
        if o.startswith("ERR:"): o = ""
        out[i] = o
        if o: llmcache.put(keys[i], model, o)
    return out


def cache_stats():
    return dict(_stats)


def spend_stats():
    return dict(_spend)
