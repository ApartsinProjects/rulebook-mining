"""Public API over the vendored paper code. Defaults reproduce the paper's HUPD setting."""
import json, os
from collections import defaultdict

from ._paper import semclf, train as _train, triggers as _triggers, oaillm as _llm

PAPER_MINE_MODEL = "gpt-4.1"        # OpenRouter ids; a bare name means openai/<name>
PAPER_CLASSIFY_MODEL = "gpt-4o-mini"


def set_models(mine_model=None, classify_model=None):
    """Set the rule-writing and the classifying model (any OpenRouter model id)."""
    for m in (semclf, _train, _triggers):
        if mine_model and hasattr(m, "MINE_MODEL"): m.MINE_MODEL = mine_model
        if classify_model and hasattr(m, "CLF_MODEL"): m.CLF_MODEL = classify_model


def _set_caps(max_pos, max_neg, max_tie_breakers):
    semclf.MAXPOS, semclf.MAXNEG, semclf.MAXDISAMB = max_pos, max_neg, max_tie_breakers


def make_task(records, item="item", label="category", labels=None, budget=None, seed=0):
    """Build the task object the mining code expects from [{"text": ..., "label": ...}].
    budget: if given, a class-stratified sample of this size is used (the paper uses 2,000)."""
    T = semclf.Task.__new__(semclf.Task)
    T.name = "custom"; T.item = item; T.label = label
    T.pool = [{"text": r["text"], "label": r["label"]} for r in records]; T.test = []; T.test_dup = []
    T.LBL = sorted(labels) if labels else sorted({r["label"] for r in T.pool})
    T.budget = semclf.stratified_budget(T.pool, budget, seed=seed) if budget else list(T.pool)
    T.by = defaultdict(list)
    for r in T.budget: T.by[r["label"]].append(r["text"])
    return T


class Rulebook:
    """A mined rulebook: per-class conditions ("pos"), exclusions/overrides ("neg") and tie-breakers."""

    def __init__(self, D, labels, item="item", label="category", max_pos=5, max_neg=4, max_tie_breakers=12,
                 classify_model=PAPER_CLASSIFY_MODEL, meta=None):
        self.D, self.labels, self.item, self.label = D, list(labels), item, label
        self.max_pos, self.max_neg, self.max_tie_breakers = max_pos, max_neg, max_tie_breakers
        self.classify_model = classify_model; self.meta = meta or {}

    def _task(self):
        return make_task([{"text": "", "label": l} for l in self.labels], self.item, self.label, self.labels)

    def prompt(self):
        """The exact system prompt the classifier receives (instructions + rendered rulebook)."""
        _set_caps(self.max_pos, self.max_neg, self.max_tie_breakers)
        return semclf._desc_msgs(self._task(), ["x"], self.D)[0][0]["content"]

    def text(self):
        """The rulebook alone, as readable text."""
        _set_caps(self.max_pos, self.max_neg, self.max_tie_breakers)
        return semclf._render_book(self._task(), self.D)

    def classify(self, texts, model=None):
        """One LLM call per text; returns a label per text ("UNPARSED" if the reply names no label)."""
        _set_caps(self.max_pos, self.max_neg, self.max_tie_breakers)
        set_models(classify_model=model or self.classify_model)
        return semclf._desc_classify(self._task(), list(texts), self.D)

    def save(self, path):
        json.dump({"format": "rulebook-mining/1", "D": self.D, "labels": self.labels, "item": self.item,
                   "label": self.label, "max_pos": self.max_pos, "max_neg": self.max_neg,
                   "max_tie_breakers": self.max_tie_breakers, "classify_model": self.classify_model,
                   "meta": self.meta}, open(path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)

    @classmethod
    def load(cls, path, labels=None, item=None, label=None):
        """Load a toolkit file, or a paper artifact ({"D": ...}; then pass labels/item/label)."""
        d = json.load(open(path, encoding="utf-8"))
        if d.get("format") == "rulebook-mining/1":
            return cls(d["D"], d["labels"], d["item"], d["label"], d["max_pos"], d["max_neg"],
                       d["max_tie_breakers"], d["classify_model"], d.get("meta"))
        D = d["D"]
        return cls(D, labels or sorted(k for k in D if k != "__disamb__"), item or "item", label or "category")


def mine(records, item="item", label="category", budget=2000, val_frac=0.3, epochs=2, tie_breakers=True,
         mine_model=PAPER_MINE_MODEL, classify_model=PAPER_CLASSIFY_MODEL, max_pos=5, max_neg=4,
         max_tie_breakers=12, seed=0, spend_cap=None, trace=None):
    """Mine a rulebook from labelled records [{"text", "label"}].

    item / label: plain nouns used in the prompts (e.g. "patent", "technical classification code").
    budget: labelled examples used (class-stratified sample; None = all). val_frac: share held out to
    accept or reject each revision. epochs: revise-and-gate rounds. spend_cap: stop above this many USD.
    """
    if spend_cap is not None: _llm.SPEND_CAP = float(spend_cap)
    if trace: semclf.set_trace(trace)
    set_models(mine_model, classify_model); _set_caps(max_pos, max_neg, max_tie_breakers)
    T = make_task(records, item, label, budget=budget, seed=seed)
    bud = T.budget; nm = int((1 - val_frac) * len(bud)); m, v = bud[:nm], bud[nm:]
    D, val_acc = _train.train(T, m, v, epochs=epochs)
    if tie_breakers:
        D = _train.add_disambiguation(T, D, m, v)
    return Rulebook(D, T.LBL, item, label, max_pos, max_neg, max_tie_breakers, classify_model,
                    meta={"budget": len(bud), "val_accuracy_before_tie_breakers": val_acc, "epochs": epochs,
                          "mine_model": mine_model, "spend_usd": _llm.spend_stats()["usd"]})


def evaluate(preds, gold, n_boot=2000, seed=0):
    """Accuracy with a 95% bootstrap interval, and the share of unparsed replies."""
    import numpy as np
    c = np.array([p == g for p, g in zip(preds, gold)])
    bs = c[np.random.RandomState(seed).randint(0, len(c), (n_boot, len(c)))].mean(1)
    return {"accuracy": float(c.mean()), "ci95": (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))),
            "unparsed": float(np.mean([p == "UNPARSED" for p in preds])), "n": len(c)}
