"""TRAIN: rule mining framed as batched mini-batch training.

  weights   = per-class rulebook (pos/neg rules)
  forward   = classify all train items with the current rulebook        (1 batch)
  loss      = diagnostic LLM over ALL confusion pairs at once            (1 batch)
  backprop  = reshuffle diagnostics by GOLD class (route error signal)
  optimizer = one refiner call per class, rewriting its rules            (1 batch)
  epoch     = forward -> diagnose -> refine
  val gate  = keep the epoch only if held-out accuracy improved (else revert)  [SGD step accept]
  test      = fixed hold-out, scored once at the end

3 batched LLM calls per epoch (vs ~16 sequential diagnose->refine pairs before).

  python train.py [budget] [epochs]
"""
import sys, os, json, re, copy
import numpy as np
from collections import defaultdict, Counter
from . import semclf, triggers
from .semclf import (TASKS, CLF_MODEL, MINE_MODEL, score, paired_test, stratified_budget,
                    _rules_json, _freq_examples, _desc_classify, apply_update, chat_many, _trace)


# ---------- LOSS: diagnose every confusion pair in ONE batch ----------
def diagnose_batch(T, pairs, exs_by, contrast_by, D):
    msgs, keys = [], []
    for (gt, pr) in pairs:
        errs = _freq_examples(exs_by[(gt, pr)]); cb = _freq_examples(contrast_by.get((gt, pr), []), 6) or "(none)"
        sysm = (
            f"You analyze why a classifier confuses two {T.label}s. Find the UNDERLYING DIMENSION that truly "
            f"separates them, not the surface words. Real distinctions are usually about intent, action vs "
            f"object, stage of a process, severity, who is responsible, or a defining attribute -- while both "
            f"classes may share the same surface vocabulary. A {T.label}'s true membership rule can be narrower, "
            f"broader, or different from what its name suggests; infer it from the examples, not the name. "
            f"Diagnose only; do not write rules yet.")
        usr = (f"{len(exs_by[(gt, pr)])} {T.item}s whose true {T.label} is '{gt}' were misclassified as '{pr}'.\n\n"
               f"Rules for '{gt}': {_rules_json(D, gt)}\nRules for '{pr}': {_rules_json(D, pr)}\n\n"
               f"MISCLASSIFIED (truly '{gt}'):\n{errs}\n\nCORRECTLY '{pr}' (must stay correct):\n{cb}\n\n"
               'Output STRICT JSON: {'
               '"dimension":"the underlying axis that separates these two classes (not surface words)",'
               '"gt_signal":"what marks an item as \'' + gt + '\' on that axis",'
               '"pr_signal":"what marks an item as \'' + pr + '\' on that axis",'
               '"culprit":"which current rule/word caused the error, or none",'
               '"fix":"the general distinction the rulebook must add, one sentence"}')
        msgs.append([{"role": "system", "content": sysm}, {"role": "user", "content": usr}]); keys.append((gt, pr))
    outs = chat_many(msgs, model=MINE_MODEL, max_tokens=350)
    diags = {}
    for k, o in zip(keys, outs):
        m = re.search(r"\{.*\}", o or "", re.S)
        try: diags[k] = json.loads(m.group(0)) if m else {}
        except Exception: diags[k] = {}
        _trace("diagnose_batch", gt=k[0], pred=k[1], response=o)
    return diags


NVAR = int(__import__("os").environ.get("TRAIN_NVAR", "1"))     # candidate rewrites proposed per class
MARGIN = float(__import__("os").environ.get("TRAIN_MARGIN", "0"))        # acceptance margin on the ACC val half
MINE_TEMP = float(__import__("os").environ.get("TRAIN_MINE_TEMP", "0"))  # refiner temperature (search noise)
# COST KNOBS (defaults reproduce the original prompts exactly, so cached runs stay valid):
RULE_WORDS = int(os.environ.get("TRAIN_RULE_WORDS", "25"))      # word limit stated to the refiner
RULE_CHARS = int(os.environ.get("TRAIN_RULE_CHARS", "260"))     # hard truncation of each rule
if os.environ.get("TRAIN_MAXPOS"): semclf.MAXPOS = int(os.environ["TRAIN_MAXPOS"])
if os.environ.get("TRAIN_MAXNEG"): semclf.MAXNEG = int(os.environ["TRAIN_MAXNEG"])
COMPACT_EPOCH = os.environ.get("TRAIN_COMPACT_EPOCH", "1") == "1"  # 0 = compact only at the end
STAGE2_N = int(os.environ.get("TRAIN_STAGE2_N", "0"))           # >0: stage-2 scores a fixed random subsample of outside items
# TRAINING-DYNAMICS KNOBS (defaults reproduce the original behaviour and prompts exactly):
SEQ_MERGE = os.environ.get("TRAIN_SEQ_MERGE", "0") == "1"      # guard fallback: greedy one-at-a-time merge
FOCUS_TOPK = int(os.environ.get("TRAIN_FOCUS_TOPK", "0"))      # >0: from FOCUS_FROM on, refine only the classes of the top-k TRAIN confusion pairs
FOCUS_FROM = int(os.environ.get("TRAIN_FOCUS_FROM", "2"))
FOCUS_NVAR = int(os.environ.get("TRAIN_FOCUS_NVAR", "3"))       # competing proposals per class in focused epochs
FINAL_COMPACT = os.environ.get("TRAIN_FINAL_COMPACT", "1") == "1"
COMPACT_UNTIL = int(os.environ.get("TRAIN_COMPACT_UNTIL", "999"))  # per-epoch compaction only up to this epoch
DISAMB_MIN_GAIN = int(os.environ.get("TRAIN_DISAMB_MIN_GAIN", "1"))  # tie-breaker needs >= this many net val items; runs before 2026-12-23 used 0 (set 0 to reproduce them)
STALL = 0          # consecutive epochs with no accepted change; varies refiner prompts so a rejected epoch is not replayed
LAST_DELTA = {}    # per-class full-val ACC-half gain from the last gate (orders the sequential merge)


# ---------- OPTIMIZER: NVAR refiner variants per GOLD class, all in ONE batch ----------
def refine_batch(T, class_diags, exs_by, contrast_by, D, base, recall=None, nvar=None):
    """Returns {class: [candidate_update, ...]} -- NVAR proposals per class (population search).
    class_diags[c] = list of (other_class, role, diag) where role='gt' (c true) or 'pr' (c wrong pick)."""
    msgs, keys = [], []
    for c, items in class_diags.items():
        blocks = []
        for other, role, dg in items:
            dim = dg.get("dimension", ""); fix = dg.get("fix", "")
            if role == "gt":
                ex = _freq_examples(exs_by[(c, other)], 5)
                blocks.append(f"* vs '{other}' -- these are truly '{c}' but were lost to '{other}'.\n"
                              f"    axis: {dim}\n    '{c}' side: {dg.get('gt_signal','')}\n    fix: {fix}\n    examples:\n{ex}")
            else:
                ex = _freq_examples(exs_by[(other, c)], 5)
                blocks.append(f"* vs '{other}' -- these are truly '{other}' but leaked INTO '{c}'.\n"
                              f"    axis: {dim}\n    '{other}' side: {dg.get('gt_signal','')}\n    fix: {fix}\n    examples of the leak:\n{ex}")
        if recall and recall.get(c):
            blocks.append(f"* RECALL GAPS (missed '{c}' items incl. rare phrasings) -- add general pos "
                          f"coverage for these WITHOUT over-widening:\n    " + "\n    ".join(recall[c]))
        rate = base.get(c, 0) / (sum(base.values()) or 1) * 100
        confusers = sorted({other for other, _, _ in items})
        pos_ex = _freq_examples(T.by.get(c, [])[:40], 6)
        sysm = (
            f"You write the COMPLETE, self-contained definition of ONE {T.label}: '{c}'.\n"
            f"A compact set of general rules can capture everything needed to recognize a class. Write that set "
            f"so it classifies UNSEEN {T.item}s correctly, not just the examples shown.\n\n"
            f"PRINCIPLES (domain-independent):\n"
            f"1. MEANING OVER NAME. The name is just a label; infer the ACTUAL membership criterion from the "
            f"examples. It may be narrower, broader, or qualitatively different from what the name connotes. If "
            f"the name is misleading, state the real criterion explicitly.\n"
            f"2. GENERALIZE, DON'T MEMORIZE. Turn the specific examples into the underlying principle. Each rule "
            f"should decide cases you have not seen; never encode one instance.\n"
            f"3. DISCRIMINATE ON THE UNDERLYING AXIS. For every class '{c}' is confused with, give the ONE "
            f"decisive difference on the axis that truly separates them (intent, action vs object, stage, "
            f"severity, responsible party, defining attribute). Never rely on a surface word both classes use.\n"
            f"4. CAPTURE COUNTERINTUITIVE CASES. Where surface features point elsewhere but the true label is "
            f"'{c}' (or the reverse), make that an explicit conditional -- these are the rules that carry weight.\n"
            f"5. MUTUAL EXCLUSIVITY + DEFAULT. If a shared feature belongs to '{c}' only under a condition, state "
            f"the condition precisely. If wording is generic, decide by base rate.\n\n"
            f"Output two kinds of rules (max {semclf.MAXPOS} pos, {semclf.MAXNEG} remap), each a sharp "
            f"general condition under {RULE_WORDS} words, no redundancy, no contradiction:\n"
            f"- pos: what BELONGS to '{c}'. State only the condition; do NOT append '-> {c}' or any class "
            f"name (it is understood).\n"
            f"- remap: IMPERATIVE overrides for look-alikes -- {T.item}s whose wording fits '{c}' but which "
            f"the organization actually files elsewhere. Write each as 'if <narrow condition>, classify as "
            f"<CLASS> instead'. Keep the condition NARROW so it fires only on the real exception, never on "
            f"ordinary '{c}' items. These are how '{c}' gives up cases it would otherwise wrongly capture.")
        usr = (
            f"{T.label.upper()} TO DEFINE: '{c}'  (base rate {rate:.0f}%; confused with: {', '.join(confusers)})\n\n"
            f"Current rules: {_rules_json(D, c)}\n\n"
            f"Representative '{c}' {T.item}s:\n{pos_ex}\n\n"
            f"ERROR EVIDENCE (each must be handled):\n" + "\n".join(blocks) + "\n\n"
            f"Infer what '{c}' TRULY is, then write pos rules and narrow remap overrides.\n"
            f'STRICT JSON: {{"pos":["condition that makes it {c}"],"remap":["if <narrow condition>, classify as <CLASS> instead"]}}.')
        # emit NVAR variant proposals for this class (distinct prompts -> distinct, cacheable rewrites;
        # combined with MINE_TEMP this samples the rule space)
        nv = nvar or NVAR
        for k in range(nv):
            vk = k + STALL * nv        # after a rejected epoch, ask for new variants instead of replaying old ones
            vhint = usr if vk == 0 else (usr + f"\n\nProposal variant #{vk+1}: offer a DIFFERENT valid "
                                        f"formulation than an obvious first attempt -- rephrase the axis, "
                                        f"try alternative narrow conditions -- while staying correct.")
            msgs.append([{"role": "system", "content": sysm}, {"role": "user", "content": vhint}])
            keys.append((c, k))
    outs = chat_many(msgs, model=MINE_MODEL, max_tokens=700, temperature=MINE_TEMP)
    cands = defaultdict(list)
    for (c, k), o in zip(keys, outs):
        m = re.search(r"\{.*\}", o or "", re.S)
        if not m: continue
        def _clean(x, c=c):
            x = str(x).strip()
            x = re.sub(r"\s*-+>\s*" + re.escape(c) + r"\b.*$", "", x).strip()
            return x[:RULE_CHARS]
        try:
            j = json.loads(m.group(0))
            pos = [_clean(x) for x in j.get("pos", []) if str(x).strip()]
            pos = [x for x in pos if x][:semclf.MAXPOS]
            rem = j.get("remap", j.get("neg", []))
            rem = [str(x).strip()[:RULE_CHARS] for x in rem if str(x).strip()][:semclf.MAXNEG]
            if pos: cands[c].append({"pos": pos, "neg": rem})
        except Exception:
            pass
    _trace("refine_variants", n_classes=len(cands), n_proposals=sum(len(v) for v in cands.values()))
    return dict(cands)


RULEBOOK_MAX = int(__import__("os").environ.get("TRAIN_RULEBOOK_MAX", "6000"))  # target chars for the whole book


def _book_chars(T, D):
    return sum(len(semclf._dline(T, c, D)) for c in T.LBL)


def compact_batch(T, D, over_frac=1.3):
    """COMPACTER: when the rendered rulebook exceeds RULEBOOK_MAX, ask the LLM to rewrite the LONGEST
    classes' rules more tightly -- merge redundant rules, drop low-value ones, shorten wording -- WITHOUT
    losing the discriminative pos rules or the remap overrides. Returns {class: compacted_update}; each is
    gated on val by the caller exactly like a refine candidate, so a lossy compaction is rejected."""
    sizes = {c: len(semclf._dline(T, c, D)) for c in T.LBL}
    total = sum(sizes.values())
    if total <= RULEBOOK_MAX:
        return {}
    fair = RULEBOOK_MAX / max(len(T.LBL), 1)
    targets = [c for c in T.LBL if sizes[c] > fair * over_frac and (D[c]["pos"] or D[c]["neg"])]
    targets = sorted(targets, key=lambda c: -sizes[c])[:12]
    if not targets:
        return {}
    msgs = []
    for c in targets:
        budget_words = max(int(fair / 6), 25)          # ~6 chars/word
        sysm = (f"You COMPACT the rulebook for ONE {T.label}: '{c}', to fit a tight length budget WITHOUT "
                f"losing accuracy. Merge redundant rules, delete low-value ones, and shorten wording, but KEEP "
                f"every discriminating condition and every REMAP override (the 'if ... classify as X instead' "
                f"rules that route look-alikes elsewhere -- these carry the most weight). Prefer fewer, sharper "
                f"rules. Do not add new content. Target about {budget_words} words total across pos+remap.")
        usr = (f"Current rules for '{c}' (too long): {_rules_json(D, c)}\n\n"
               f"Rewrite them shorter.\n"
               f'STRICT JSON: {{"pos":["..."],"remap":["if <condition>, classify as <CLASS> instead"]}}.')
        msgs.append([{"role": "system", "content": sysm}, {"role": "user", "content": usr}])
    outs = chat_many(msgs, model=MINE_MODEL, max_tokens=600)
    upd = {}
    for c, o in zip(targets, outs):
        m = re.search(r"\{.*\}", o or "", re.S)
        if not m: continue
        try:
            j = json.loads(m.group(0))
            pos = [str(x).strip()[:RULE_CHARS] for x in j.get("pos", []) if str(x).strip()][:semclf.MAXPOS]
            rem = [str(x).strip()[:RULE_CHARS] for x in j.get("remap", j.get("neg", [])) if str(x).strip()][:semclf.MAXNEG]
            if pos: upd[c] = {"pos": pos, "neg": rem}
        except Exception:
            pass
    _trace("compact", n_targets=len(targets), book_before=total, target=RULEBOOK_MAX)
    return upd


RECALL_OFF = __import__("os").environ.get("RECALL_OFF") == "1"


def recall_batch(T, m_txt, m_gold, pred, D, min_missed=3):
    """IDEA 2: per-class RECALL loss. The pair loss (min_err>=2) is blind to the ~75% of errors that are
    unique-phrasing singletons. For each gold class, gather ALL its missed items (regardless of predicted
    class, incl. singletons) and ask the miner what phrasing families the pos rules fail to cover. Returns
    {class: coverage_text} to inject into refine_batch as extra evidence."""
    if RECALL_OFF: return {}
    missed = defaultdict(list)
    for i in range(len(m_txt)):
        if pred[i] != m_gold[i] and pred[i] != "UNPARSED":
            missed[m_gold[i]].append(m_txt[i])
    targets = [c for c in T.LBL if len(missed[c]) >= min_missed]
    if not targets: return {}
    msgs = []
    for c in targets:
        sysm = (f"You improve the RECALL of ONE {T.label}: '{c}'. Below are {T.item}s that TRULY are '{c}' "
                f"but the current rules missed (they include one-off phrasings, not just repeated patterns). "
                f"Identify the phrasing FAMILIES the current pos rules fail to cover, and output 2-3 GENERAL "
                f"coverage conditions that would catch them WITHOUT over-widening to other classes. Each must "
                f"be a general principle (not one instance), under 25 words.")
        usr = (f"Current pos rules for '{c}': {_rules_json(D, c)}\n\n"
               f"MISSED '{c}' {T.item}s (incl. rare phrasings):\n{_freq_examples(missed[c], 12)}\n\n"
               f'STRICT JSON: {{"coverage": ["also counts as {c} when <general condition>", ...]}}')
        msgs.append([{"role": "system", "content": sysm}, {"role": "user", "content": usr}])
    outs = chat_many(msgs, model=MINE_MODEL, max_tokens=300)
    rec = {}
    for c, o in zip(targets, outs):
        m = re.search(r"\{.*\}", o or "", re.S)
        if not m: continue
        try:
            cov = [str(x).strip() for x in json.loads(m.group(0)).get("coverage", []) if str(x).strip()]
            if cov: rec[c] = cov
        except Exception:
            pass
    return rec


LOCAL_GATE = os.environ.get("TRAIN_LOCAL_GATE", "1") == "1"


def _named_classes(T, rules):
    """Classes named inside rule text (remap targets): a rewrite that routes items there touches them."""
    txt = " ".join(str(x) for x in rules).lower()
    return {l for l in T.LBL if l.lower() in txt}


def _neigh(T, c, cand, confusers):
    """Val neighbourhood of a class-c rewrite: c itself, the classes it is confused with this epoch, and
    the classes its rules route to. Only items whose gold OR current prediction lies here can change."""
    return {c} | set(confusers) | _named_classes(T, cand.get("neg", []) + cand.get("pos", []))


def _gate(T, D, cands, neigh, v_txt, v_gold, base_pred, sel, acc_i, tol):
    """PER-CLASS ACCEPTANCE, all candidates in ONE wave. A candidate for class c is scored on the val items
    in its neighbourhood (LOCAL_GATE=1) or on all of val (LOCAL_GATE=0); items outside the neighbourhood
    are assumed to keep their base prediction, so comparing candidate vs base on the slice gives the same
    decision as on full val. Picks the best variant per class on SEL, accepts it if its ACC-half
    accuracy change is >= tol. Returns ({c: cand}, {c: slice_idx}, n_calls)."""
    n = len(v_gold); sel_s, acc_s = set(sel), set(acc_i)
    msgs, spans = [], []
    for c, variants in cands.items():
        for vi, cand in enumerate(variants):
            nb = neigh[(c, vi)]
            idx = [i for i in range(n) if v_gold[i] in nb or base_pred[i] in nb] if LOCAL_GATE else list(range(n))
            if not idx: continue
            trial = copy.deepcopy(D); apply_update(trial, {c: cand})
            s0 = len(msgs); msgs += semclf._desc_msgs(T, [v_txt[i] for i in idx], trial)
            spans.append((c, vi, idx, s0, len(msgs)))
    outs = chat_many(msgs, model=CLF_MODEL, max_tokens=24) if msgs else []
    best = {}
    for c, vi, idx, s0, s1 in spans:
        preds = [T.parse(o) for o in outs[s0:s1]]
        d_sel = sum((preds[k] == v_gold[i]) - (base_pred[i] == v_gold[i]) for k, i in enumerate(idx) if i in sel_s)
        d_acc = sum((preds[k] == v_gold[i]) - (base_pred[i] == v_gold[i]) for k, i in enumerate(idx) if i in acc_s)
        if c not in best or d_sel > best[c][0]:
            best[c] = (d_sel, d_acc, vi, idx)
    acc_n = max(len(acc_i), 1)
    ncalls = len(msgs)
    if not LOCAL_GATE:
        keep = {c: cands[c][vi] for c, (ds, da, vi, idx) in best.items() if da / acc_n >= tol}
        return keep, {c: best[c][3] for c in keep}, ncalls
    # TWO-STAGE (the local slice alone is NOT sufficient: a remap naming class Y can pull items from
    # anywhere into Y -- measured on hupd: 40 of 52 outside-slice flips went to the remap target).
    # Stage 1 rejected every locally-harmful candidate above (always safe). Stage 2: survivors are scored
    # on the REST of val, so every ACCEPTED candidate is judged on the full ACC half, exactly as the
    # original full gate would.
    surv = {c: v for c, v in best.items() if v[1] / acc_n >= tol}
    msgs2, spans2 = [], []
    for c, (ds, da, vi, idx) in surv.items():
        sidx = set(idx); rest = [i for i in range(n) if i not in sidx]
        if STAGE2_N and len(rest) > STAGE2_N:      # fixed seed: every candidate sees the same subsample
            rest = sorted(np.random.RandomState(1).permutation(rest)[:STAGE2_N].tolist())
        if not rest: continue
        trial = copy.deepcopy(D); apply_update(trial, {c: cands[c][vi]})
        s0 = len(msgs2); msgs2 += semclf._desc_msgs(T, [v_txt[i] for i in rest], trial)
        spans2.append((c, rest, s0, len(msgs2)))
    outs2 = chat_many(msgs2, model=CLF_MODEL, max_tokens=24) if msgs2 else []
    tot = {c: v[1] for c, v in surv.items()}
    for c, rest, s0, s1 in spans2:
        preds = [T.parse(o) for o in outs2[s0:s1]]
        tot[c] += sum((preds[k] == v_gold[i]) - (base_pred[i] == v_gold[i]) for k, i in enumerate(rest) if i in acc_s)
    keep = {c: cands[c][surv[c][2]] for c in surv if tot[c] / acc_n >= tol}
    LAST_DELTA.clear(); LAST_DELTA.update({c: tot[c] for c in keep})
    print(f"    [gate] stage1 {len(best)} cands -> {len(surv)} survive locally -> {len(keep)} accepted on full val "
          f"(calls {ncalls}+{len(msgs2)})")
    _trace("gate", stage1=len(best), survivors=len(surv), accepted=len(keep), calls1=ncalls, calls2=len(msgs2))
    return keep, {c: list(range(n)) for c in keep}, ncalls + len(msgs2)


def _gate_check(T, D, cands, neigh, v_txt, v_gold, base_pred, k):
    """INVARIANT TEST of the local gate (run once, epoch 1): for k sampled candidates, classify the val
    items OUTSIDE their slice too and count prediction flips vs base. The local gate is sound iff this is
    ~0; any flip is a decision the local gate could not see."""
    rng = np.random.RandomState(0); n = len(v_gold)
    keys = [(c, vi) for c, vs in cands.items() for vi in range(len(vs))]
    pick = [keys[j] for j in rng.permutation(len(keys))[:k]]
    msgs, spans = [], []
    for c, vi in pick:
        nb = neigh[(c, vi)]
        out = [i for i in range(n) if not (v_gold[i] in nb or base_pred[i] in nb)]
        trial = copy.deepcopy(D); apply_update(trial, {c: cands[c][vi]})
        s0 = len(msgs); msgs += semclf._desc_msgs(T, [v_txt[i] for i in out], trial)
        spans.append((c, out, s0, len(msgs)))
    outs = chat_many(msgs, model=CLF_MODEL, max_tokens=24) if msgs else []
    for c, out, s0, s1 in spans:
        p = [T.parse(o) for o in outs[s0:s1]]
        flips = [i for k2, i in enumerate(out) if p[k2] != base_pred[i]]
        harm = sum(base_pred[i] == v_gold[i] for i in flips) - sum(p[out.index(i)] == v_gold[i] for i in flips)
        print(f"    [gate-check] '{c}': outside-slice items={len(out)} flips={len(flips)} net_harm={harm}")
        _trace("gate_check", cls=c, outside=len(out), flips=len(flips), net_harm=int(harm))


def _guarded_merge(T, D, keep, slices, v_txt, v_gold, base_pred, tag):
    """Apply all accepted per-class updates, then score the merged book on FULL val (the pass we need for
    the epoch's val number anyway). Invariant check of the local gate: items outside every accepted slice
    should not change prediction; we log how many did. If merged val fell below base, revert the classes
    that stole correct items outside their slice (>=2), and if still below, revert the whole step."""
    n = len(v_gold)
    base_acc = np.mean([base_pred[i] == v_gold[i] for i in range(n)])
    if not keep:
        return D, base_acc, base_pred
    newD = copy.deepcopy(D); apply_update(newD, keep)
    new_pred = _desc_classify(T, v_txt, newD); new_acc = np.mean([new_pred[i] == v_gold[i] for i in range(n)])
    covered = set().union(*[set(s) for s in slices.values()]) if slices else set()
    outside = [i for i in range(n) if i not in covered]
    flips = sum(new_pred[i] != base_pred[i] for i in outside)
    _trace("gate_guard", tag=tag, accepted=len(keep), base_acc=float(base_acc), merged_acc=float(new_acc),
           outside_items=len(outside), outside_flips=int(flips))
    print(f"    [guard {tag}] accepted={len(keep)} base={base_acc:.4f} merged={new_acc:.4f} "
          f"outside-slice flips={flips}/{len(outside)}")
    if new_acc >= base_acc:
        return newD, new_acc, new_pred
    harm = Counter(new_pred[i] for i in outside if base_pred[i] == v_gold[i] and new_pred[i] != v_gold[i])
    bad = {c for c in keep if harm.get(c, 0) >= 2}
    if bad:
        keep2 = {c: u for c, u in keep.items() if c not in bad}
        newD = copy.deepcopy(D); apply_update(newD, keep2)
        new_pred = _desc_classify(T, v_txt, newD); new_acc = np.mean([new_pred[i] == v_gold[i] for i in range(n)])
        print(f"    [guard {tag}] reverted {len(bad)} classes that stole outside items -> {new_acc:.4f}")
        if new_acc >= base_acc:
            return newD, new_acc, new_pred
    if SEQ_MERGE:
        # greedy sequential merge: add accepted updates one at a time (largest gate gain first), keeping each
        # only if full val strictly improves; recovers the good edits that the merged step cancelled
        cur, ca, cp, taken = D, base_acc, base_pred, []
        for c in sorted(keep, key=lambda c: -LAST_DELTA.get(c, 0)):
            tD = copy.deepcopy(cur); apply_update(tD, {c: keep[c]})
            tp = _desc_classify(T, v_txt, tD); ta = np.mean([tp[i] == v_gold[i] for i in range(n)])
            if ta > ca: cur, ca, cp = tD, ta, tp; taken.append(c)
        print(f"    [guard {tag}] sequential merge kept {len(taken)}/{len(keep)} -> {ca:.4f}")
        _trace("seq_merge", tag=tag, kept=taken, tried=list(keep), acc=float(ca))
        if taken: return cur, ca, cp
    print(f"    [guard {tag}] merged step still below base -> reverted")
    return D, base_acc, base_pred


def train(T, mine, val, epochs=6, min_err=2, patience=2):
    m_txt = [r["text"] for r in mine]; m_gold = [r["label"] for r in mine]
    v_txt = [r["text"] for r in val]; v_gold = [r["label"] for r in val]
    n = len(v_txt)
    sel = list(range(0, n, 2)); acc_i = list(range(1, n, 2))   # SEL picks the variant, ACC gates it
    base = {c: len(T.by[c]) for c in T.LBL}
    D = semclf._seed(T)
    v_pred = _desc_classify(T, v_txt, D)
    best_v = float(np.mean([v_pred[i] == v_gold[i] for i in range(n)])); best_D = copy.deepcopy(D)
    print(f"  [epoch 0] seed val={best_v:.4f}  (local gate={'on' if LOCAL_GATE else 'off'})")
    bad = 0
    for ep in range(1, epochs + 1):
        # FORWARD (1 wave)
        pred = _desc_classify(T, m_txt, D)
        tr_acc = np.mean([pred[i] == m_gold[i] for i in range(len(mine))])
        conf = Counter((m_gold[i], pred[i]) for i in range(len(mine)) if pred[i] != m_gold[i] and pred[i] != "UNPARSED")
        pairs = [p for p, k in conf.most_common() if k >= min_err]
        focused = FOCUS_TOPK > 0 and ep >= FOCUS_FROM
        if focused: pairs = pairs[:FOCUS_TOPK]                 # top error-mass pairs on TRAIN only
        if not pairs:
            print(f"  [epoch {ep}] train={tr_acc:.3f} no recurring errors -> stop"); break
        exs_by = {(gt, pr): [m_txt[i] for i in range(len(mine)) if m_gold[i] == gt and pred[i] == pr] for (gt, pr) in pairs}
        contrast_by = {(gt, pr): [m_txt[i] for i in range(len(mine)) if m_gold[i] == pr and pred[i] == pr] for (gt, pr) in pairs}
        # LOSS (1 wave)
        diags = diagnose_batch(T, pairs, exs_by, contrast_by, D)
        # BACKPROP: route diagnostics to each class by GOLD (and as neg-signal to the wrong pick)
        class_diags = defaultdict(list)
        for (gt, pr) in pairs:
            class_diags[gt].append((pr, "gt", diags[(gt, pr)]))
            class_diags[pr].append((gt, "pr", diags[(gt, pr)]))
        # IDEA 2: per-class RECALL signal from ALL missed items (incl. singletons)
        recall = recall_batch(T, m_txt, m_gold, pred, D)
        if focused:
            fc = {x for p in pairs for x in p}; recall = {c: v for c, v in recall.items() if c in fc}
        for c in recall:
            class_diags.setdefault(c, [])
        # OPTIMIZER (1 wave) + PER-CLASS ACCEPTANCE (1 wave, local slices) + guarded merge (full val)
        cands = refine_batch(T, class_diags, exs_by, contrast_by, D, base, recall=recall, nvar=FOCUS_NVAR if focused else None)
        # the classes c was confused with on TRAIN, plus where its missed items went
        confusers = defaultdict(set)
        for (gt, pr) in conf:
            confusers[gt].add(pr); confusers[pr].add(gt)
        neigh = {(c, vi): _neigh(T, c, cand, confusers[c]) for c, vs in cands.items() for vi, cand in enumerate(vs)}
        if ep == 1 and LOCAL_GATE and int(os.environ.get("TRAIN_GATE_CHECK", "0")) > 0:
            _gate_check(T, D, cands, neigh, v_txt, v_gold, v_pred, int(os.environ.get("TRAIN_GATE_CHECK", "0")))
        keep, slices, ncalls = _gate(T, D, cands, neigh, v_txt, v_gold, v_pred, sel, acc_i, MARGIN)
        Dprev = D
        D, v, v_pred = _guarded_merge(T, D, keep, slices, v_txt, v_gold, v_pred, f"ep{ep}")
        global STALL
        STALL = 0 if D is not Dprev else STALL + 1
        accepted = len(keep) if D is not Dprev else 0; nprop = sum(len(vs) for vs in cands.values())
        # COMPACTER: same local gate, small tolerance, guarded
        comp_upd = compact_batch(T, D) if (COMPACT_EPOCH and ep <= COMPACT_UNTIL) else {}; comp_acc = 0
        if comp_upd:
            cn = {(c, 0): _neigh(T, c, D[c], confusers[c]) for c in comp_upd}
            ck, cs, _ = _gate(T, D, {c: [u] for c, u in comp_upd.items()}, cn, v_txt, v_gold, v_pred, sel, acc_i, -0.005)
            D2, v2, p2 = _guarded_merge(T, D, ck, cs, v_txt, v_gold, v_pred, f"ep{ep}-compact")
            if v2 >= v - 0.005:
                D, v, v_pred, comp_acc = D2, v2, p2, len(ck)
        nchars = _book_chars(T, D)
        print(f"  [epoch {ep}] train={tr_acc:.3f} pairs={len(pairs)} classes={len(cands)} proposals={nprop} "
              f"gate_calls={ncalls} accepted={accepted} compacted={comp_acc} book={nchars}c "
              f"val={v:.4f} (best {max(v, best_v):.4f}) spent=${__import__(__package__ + '.oaillm', fromlist=['_']).spend_stats()['usd']:.2f}")
        if v > best_v:
            best_v, best_D = v, copy.deepcopy(D); bad = 0
        else:
            bad += 1
            if bad >= patience:
                print(f"  [early stop] no val gain for {patience} epochs"); break
    # FINAL compaction of the returned artifact: local gate on full val, tolerance 0.005, guarded
    allv = list(range(n))
    bp = _desc_classify(T, v_txt, best_D)
    for _ in range(4 if FINAL_COMPACT else 0):
        if _book_chars(T, best_D) <= RULEBOOK_MAX: break
        cu = compact_batch(T, best_D)
        if not cu: break
        cn = {(c, 0): _neigh(T, c, best_D[c], set()) for c in cu}
        ck, cs, _ = _gate(T, best_D, {c: [u] for c, u in cu.items()}, cn, v_txt, v_gold, bp, allv, allv, -0.005)
        if not ck: break
        D2, v2, p2 = _guarded_merge(T, best_D, ck, cs, v_txt, v_gold, bp, "final-compact")
        if D2 is best_D or v2 < best_v - 0.005:     # guard reverted (or lossy): retrying repeats the same step
            print(f"  [final compact] reverted by guard; book stays {_book_chars(T, best_D)}c"); break
        best_D, bp = D2, p2
        print(f"  [final compact] book={_book_chars(T, best_D)}c kept={len(ck)} val={v2:.4f}")
    vf = float(np.mean([bp[i] == v_gold[i] for i in range(n)]))
    return best_D, vf


def add_disambiguation(T, D, mine, val, min_err=2):
    """IDEA 1: turn the diagnostic axes into persistent pairwise TIE-BREAKER lines rendered at the end of
    the prompt, val-gated greedily. A 'g vs p' line can only change items whose gold or current
    prediction is g or p, so each line is scored on that slice (LOCAL_GATE=1); the full-val score is
    re-checked once at the end and the section dropped if it hurt."""
    m_txt = [r["text"] for r in mine]; m_gold = [r["label"] for r in mine]
    v_txt = [r["text"] for r in val]; v_gold = [r["label"] for r in val]; n = len(v_gold)
    pred = _desc_classify(T, m_txt, D)
    conf = Counter((m_gold[i], pred[i]) for i in range(len(mine)) if pred[i] != m_gold[i] and pred[i] != "UNPARSED")
    pairs = [p for p, k in conf.most_common(semclf.MAXDISAMB * 2) if k >= min_err]
    if not pairs: return D
    exs_by = {(g, p): [m_txt[i] for i in range(len(mine)) if m_gold[i] == g and pred[i] == p] for (g, p) in pairs}
    contrast_by = {(g, p): [m_txt[i] for i in range(len(mine)) if m_gold[i] == p and pred[i] == p] for (g, p) in pairs}
    diags = diagnose_batch(T, pairs, exs_by, contrast_by, D)
    D0 = copy.deepcopy(D); D = copy.deepcopy(D); D.setdefault("__disamb__", [])
    cur_pred = _desc_classify(T, v_txt, D); a0 = np.mean([cur_pred[i] == v_gold[i] for i in range(n)])
    kept = 0
    for (g, p) in pairs:
        if len(D["__disamb__"]) >= semclf.MAXDISAMB: break
        dg = diags.get((g, p), {})
        line = f"{g} vs {p}: decide by {dg.get('dimension','the key difference')} -- {g} if {dg.get('gt_signal','')}; {p} if {dg.get('pr_signal','')}"[:240]
        trial = copy.deepcopy(D); trial["__disamb__"] = D["__disamb__"] + [line]
        idx = [i for i in range(n) if {v_gold[i], cur_pred[i]} & {g, p}] if LOCAL_GATE else list(range(n))
        tp = _desc_classify(T, [v_txt[i] for i in idx], trial)
        delta = sum((tp[k] == v_gold[i]) - (cur_pred[i] == v_gold[i]) for k, i in enumerate(idx))
        if delta >= DISAMB_MIN_GAIN:
            D = trial; kept += 1
            for k, i in enumerate(idx): cur_pred[i] = tp[k]
    full = _desc_classify(T, v_txt, D); a1 = np.mean([full[i] == v_gold[i] for i in range(n)])
    drift = sum(full[i] != cur_pred[i] for i in range(n))
    print(f"  [disambig] kept {kept}/{len(pairs)} tie-breakers, val {a0:.4f} -> {a1:.4f} (tracked-vs-actual drift {drift}/{n})")
    _trace("disambig", kept=kept, pairs=len(pairs), val_before=float(a0), val_after=float(a1), drift=int(drift))
    return D if a1 >= a0 else D0


def main():
    task = sys.argv[3] if len(sys.argv) > 3 else "bloom"
    b = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    T = TASKS[task]
    SPLIT = int(os.environ.get("TRAIN_SPLIT_SEED", "0"))   # >0: a different train/val split of the SAME budget
    sfx = f"_s{SPLIT}" if SPLIT else ""
    semclf.set_trace(f"results/train_trace_{task}_{b}{sfx}.jsonl")
    bud = stratified_budget(T.pool, b, seed=0)
    T.budget = bud; T.by = defaultdict(list)
    for r in bud: T.by[r["label"]].append(r["text"])
    if SPLIT: bud = [bud[j] for j in np.random.RandomState(SPLIT).permutation(len(bud))]
    nm = int(0.7 * b); mine, val = bud[:nm], bud[nm:]
    test = T.test + T.test_dup
    txt = [r["text"] for r in test]; gold = [r["label"] for r in test]
    print(f"TRAIN b={b} epochs={epochs}: train={len(mine)} val={len(val)} test={len(test)}")

    D, vfin = train(T, mine, val, epochs=epochs)
    # IDEA 1: post-training pairwise tie-breakers (unless DISAMB_OFF=1)
    a_before = None
    if os.environ.get("DISAMB_OFF") != "1":
        preds0 = _desc_classify(T, txt, D); a_before, _, _ = score(T, preds0, gold)
        D = add_disambiguation(T, D, mine, val)
    json.dump({"D": D, "val": vfin}, open(f"results/train_art_{task}_{b}{sfx}.json", "w"), indent=2, ensure_ascii=False)
    # SINGLE-PASS: the richer rulebook (pos + REMAP overrides + tie-breakers) IS the whole method.
    preds = _desc_classify(T, txt, D); a0, ci0, _ = score(T, preds, gold)
    zs = semclf.zero_shot(T, txt); azs, _, _ = score(T, zs, gold)
    ptz = paired_test(preds, zs, gold)
    rag = semclf.lexical_rag(T, txt); ar, _, _ = score(T, rag, gold); ptr = paired_test(rag, preds, gold)
    print(f"\n=== RESULTS (test n={len(test)}, single-pass rulebook w/ remaps+tie-breakers) ===")
    print(f"  zero-shot           {azs:.4f}")
    if a_before is not None: print(f"  rulebook (no disambig) {a_before:.4f}")
    print(f"  rulebook FINAL      {a0:.4f} CI=({ci0[0]:.3f},{ci0[1]:.3f})  vs zero-shot {ptz['delta']:+.4f} p={ptz['p_mcnemar']:.1e}")
    print(f"  RAG {ar:.4f}  gap={ar-a0:+.4f} p={ptr['p_mcnemar']:.3f} RAG_better={ptr['significant']}")
    json.dump({"budget": b, "epochs": epochs, "zero_shot": azs, "rulebook_no_disambig": a_before,
               "rulebook": a0, "rag": ar, "vs_zs": ptz, "rag_vs_ours": ptr},
              open(f"results/train_{task}_{b}{sfx}.json", "w"), indent=2)
    print(f"wrote results/train_{task}_{b}{sfx}.json")
    from . import oaillm
    print(f"spend this run: {oaillm.spend_stats()}  balance now: {oaillm.balance()}")


if __name__ == "__main__":
    main()
