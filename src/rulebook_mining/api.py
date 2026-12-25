"""Build a rulebook in one pass and classify with it. Defaults reproduce the paper's railroad setting
(use excerpt=160 for short texts such as titles)."""
import json, re
from collections import Counter, defaultdict

from ._paper import semclf, oaillm as _llm
from ._paper.semclf import norm, chat_many, _diverse_demos

PAPER_WRITER = "gpt-4.1"            # OpenRouter ids; a bare name means openai/<name>
PAPER_CLASSIFIER = "gpt-4o-mini"
PARTS = {"covers": "", "wording": "Typical wording: ", "versus": "Versus: ", "default": "If unclear: "}


def make_task(records, item="item", label="category", labels=None, budget=None, seed=0):
    """Task object from [{"text", "label"}]. budget: size of a class-stratified sample (None = all)."""
    T = semclf.Task.__new__(semclf.Task)
    T.name = "custom"; T.item = item; T.label = label
    T.pool = [{"text": r["text"], "label": r["label"]} for r in records]; T.test = []; T.test_dup = []
    T.LBL = sorted(labels) if labels else sorted({r["label"] for r in T.pool})
    T.budget = semclf.stratified_budget(T.pool, budget, seed=seed) if budget else list(T.pool)
    T.by = defaultdict(list)
    for r in T.budget: T.by[r["label"]].append(r["text"])
    return T


def evidence(T):
    """Rivals, odd texts, typical phrases, groups of rival labels, and a nearest-text lookup. No model calls."""
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    X = [r["text"] for r in T.budget]; L = np.array([r["label"] for r in T.budget]); keys = [norm(x) for x in X]
    v = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, max_features=40000)
    M = v.fit_transform(X); S = (M @ M.T).toarray()
    rivals, odd = defaultdict(Counter), defaultdict(list)
    for i in range(len(X)):
        nn = [j for j in np.argsort(-S[i]) if keys[j] != keys[i]][:12]; w = Counter(L[j] for j in nn)
        if not w: continue
        for c, k in w.items():
            if c != L[i]: rivals[L[i]][c] += k
        top, k = w.most_common(1)[0]
        if top != L[i] and k >= 5: odd[L[i]].append((X[i], top))
    B = (M > 0).astype(float); names = v.get_feature_names_out(); tot = np.asarray(B.sum(0)).ravel(); phrases = {}
    for c in T.LBL:
        m = L == c; a = np.asarray(B[np.where(m)[0]].sum(0)).ravel()
        lo = np.log((a + .5) / (m.sum() + 1)) - np.log((tot - a + .5) / ((~m).sum() + 1))
        phrases[c] = [names[j] for j in np.argsort(-lo * (a >= 3))[:8] if a[j] >= 3]
    left, groups = list(T.LBL), []
    while left:
        g = [left.pop(0)]
        while len(g) < 6 and left:
            s = {c: sum(rivals[c][x] + rivals[x][c] for x in g) for c in left}
            b = max(left, key=lambda c: s[c]); g.append(b); left.remove(b)
        groups.append(g)

    def near(c, r, k=3):
        a, b = np.where(L == c)[0], np.where(L == r)[0]
        return [X[b[j]] for j in np.argsort(-S[np.ix_(a, b)].max(0))[:k]]
    return rivals, odd, phrases, groups, near


def writer_messages(T, words=110, excerpt=500):
    """One request to the writer model per group of rival labels: [(labels, messages)]."""
    rivals, odd, phrases, groups, near = evidence(T); out = []
    q = lambda xs: "; ".join(f'"{x[:excerpt]}"' for x in xs)
    for g in groups:
        blocks = []
        for c in g:
            s = (f"### {c} ({len(T.by[c])} examples)\nexamples: {q(_diverse_demos(T.by[c], 12))}\n"
                 f"phrases more common here than elsewhere: {', '.join(phrases[c]) or '(none)'}")
            for r, _ in rivals[c].most_common(2): s += f"\nmost similar items filed under rival {r}: {q(near(c, r))}"
            if odd[c]:
                s += "\nfiled here although similar items are filed elsewhere: " + "; ".join(
                    f'"{x[:excerpt]}" (looks like {t})' for x, t in odd[c][:5])
            blocks.append(s)
        system = (f"You write a filing guide that a small language model will use to assign each {T.item} to ONE {T.label}. "
                  f"Describe how this organization ACTUALLY files, as the examples show, including habits that differ from "
                  f"common sense. Typical wording is legitimate evidence: name the phrases that signal a {T.label}. Only state "
                  f"what several examples support. Use only facts visible in the text of a {T.item}.")
        user = ("\n\n".join(blocks) + f"\n\nAll {T.label} names: {', '.join(T.LBL)}\n\nFor EACH of these {T.label}s: "
                f"{', '.join(g)}\nwrite four short parts, at most {words} words together:\n"
                f"covers: what belongs here. wording: 3 to 6 typical phrases or paraphrases. versus: how to tell it from its "
                f"closest rival, naming the rival. default: when an unclear or short {T.item} still belongs here.\n"
                'STRICT JSON, one key per name, exact names: {"<name>": {"covers": "", "wording": "", "versus": "", "default": ""}}')
        out.append((g, [{"role": "system", "content": system}, {"role": "user", "content": user}]))
    return out


class Rulebook:
    """One entry per label with four parts: covers, wording, versus, default. Edit `entries` freely."""

    def __init__(self, entries, labels, item="item", label="category", classifier=PAPER_CLASSIFIER, meta=None):
        self.entries, self.labels, self.item, self.label = entries, list(labels), item, label
        self.classifier, self.meta = classifier, meta or {}

    def text(self):
        """The rulebook as readable text."""
        return "Guide:\n" + "\n".join(f"{c}: " + " ".join(
            f"{h}{self.entries[c][k].strip().rstrip('.')}." for k, h in PARTS.items() if self.entries[c][k].strip())
            for c in self.labels)

    def prompt(self):
        """The fixed system prompt: instruction, list of labels, rulebook."""
        return (f"Classify the {self.item} into its single best {self.label} using the guide below. The guide shows how this "
                f"organization actually files its {self.item}s, which can differ from common sense. Reply with ONLY one "
                f"{self.label} name.\nAllowed {self.label}s: {', '.join(self.labels)}.\n\n{self.text()}")

    def classify(self, texts, model=None):
        """One call per text; returns a label per text ("UNPARSED" if the reply names no label)."""
        T = make_task([{"text": "", "label": c} for c in self.labels], self.item, self.label, self.labels); p = self.prompt()
        msgs = [[{"role": "system", "content": p}, {"role": "user", "content":
                 f"{self.item.capitalize()}: {t[:semclf.TRUNC]}\n{self.label.capitalize()}:"}] for t in texts]
        return [T.parse(x) for x in chat_many(msgs, model=model or self.classifier, max_tokens=24)]

    def save(self, path):
        json.dump({"format": "rulebook-mining/2", "entries": self.entries, "labels": self.labels, "item": self.item,
                   "label": self.label, "classifier": self.classifier, "meta": self.meta},
                  open(path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        d = json.load(open(path, encoding="utf-8"))
        if d.get("format") != "rulebook-mining/2": raise ValueError("not a rulebook file of this toolkit version")
        return cls(d["entries"], d["labels"], d["item"], d["label"], d["classifier"], d.get("meta"))


def build(records, item="item", label="category", budget=2000, words=110, excerpt=500, writer=PAPER_WRITER,
          classifier=PAPER_CLASSIFIER, seed=0, spend_cap=None):
    """Write a rulebook from labelled records [{"text", "label"}] in one pass.

    item / label: plain nouns used in the prompts (e.g. "patent", "technical classification code").
    budget: labelled texts used (class-stratified sample; None = all). words: longest entry per label.
    excerpt: characters of each text shown to the writer. spend_cap: stop above this many USD.
    """
    if spend_cap is not None: _llm.SPEND_CAP = float(spend_cap)
    T = make_task(records, item, label, budget=budget, seed=seed); req = writer_messages(T, words, excerpt); E = {}
    for (g, m), x in zip(req, chat_many([m for _, m in req], model=writer, max_tokens=3000)):
        d = json.loads(re.search(r"\{.*\}", x, re.S)[0]); missing = set(g) - set(d)
        if missing: raise ValueError(f"the writer model left out {sorted(missing)}")
        E.update({c: {k: str(d[c].get(k, "")) for k in PARTS} for c in g})
    return Rulebook(E, T.LBL, item, label, classifier, {"labelled_texts": len(T.budget), "writer": writer,
                                                       "writer_calls": len(req), "words": words, "excerpt": excerpt, "seed": seed})


def evaluate(preds, gold, n_boot=2000, seed=0):
    """Accuracy with a 95% bootstrap interval, and the share of unreadable replies."""
    import numpy as np
    c = np.array([p == g for p, g in zip(preds, gold)])
    bs = c[np.random.RandomState(seed).randint(0, len(c), (n_boot, len(c)))].mean(1)
    return {"accuracy": float(c.mean()), "ci95": (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))),
            "unparsed": float(np.mean([p == "UNPARSED" for p in preds])), "n": len(c)}
