# rulebook-mining

Turn labelled examples into a written rulebook once. A small LLM then classifies new texts with the
rulebook as its prompt: no example store, no retrieval step, no trained weights.

A larger LLM drafts per-class conditions, override rules and tie-breakers from the examples, then revises
them from the errors they cause. A revision is kept only if it raises accuracy on held-out validation items.
The rulebook is the same for every input, so providers serve it from their prompt cache.

Method and evaluation: Apartsin and Aperstein, *Rules or Neighbours? A Mined Rulebook Matches Retrieval on
Patent Codes Without an Example Store* (2026). Data, results and response cache: https://doi.org/10.5281/zenodo.25600963

## Install

    pip install git+https://github.com/ApartsinProjects/rulebook-mining
    # or, from a clone:  pip install .
    export OPENROUTER_API_KEY=...  # models are called through OpenRouter

## Use

```python
from rulebook_mining import mine, Rulebook, evaluate

records = [{"text": "Lithium battery electrode with ...", "label": "H01M"}, ...]   # labelled examples
rb = mine(records, item="patent", label="technical classification code",
          budget=2000, epochs=2, spend_cap=5.0)
rb.save("rulebook.json")
print(rb.text())                                  # the readable rulebook

preds = rb.classify(["A method for encoding video frames ..."])
print(evaluate(preds, ["H04N"]))
```

Command line (JSONL files with `text` and `label` fields):

    rulebook-mining mine train.jsonl -o rulebook.json --item patent --label "technical classification code"
    rulebook-mining show rulebook.json
    rulebook-mining classify rulebook.json test.jsonl -o predictions.jsonl

## Settings

| Argument | Default (paper) | Meaning |
|---|---|---|
| `mine_model` | `gpt-4.1` | model that writes and revises the rules (any OpenRouter id) |
| `classify_model` | `gpt-4o-mini` | model that applies the rulebook |
| `budget` | 2000 | labelled examples used (class-stratified sample) |
| `val_frac` | 0.3 | share held out to accept or reject revisions |
| `epochs` | 2 | revise-and-check rounds |
| `max_pos`, `max_neg` | 5, 4 | conditions and overrides kept per class (the paper used 3, 2 for 77 classes) |
| `tie_breakers` | True | add pairwise tie-breakers, each kept only if it helps validation accuracy |
| `spend_cap` | none | stop once this many USD have been spent |

Every model response is cached in SQLite (`LLM_CACHE_DB`, default `~/.cache/rulebook_mining/llm_cache.sqlite`),
so an interrupted run resumes and a repeated run is free. The mining trace (every prompt and response) is
written to `~/.cache/rulebook_mining/mining_trace.jsonl`. `LLM_MIN_BALANCE` (default 1.5 USD) stops calls
before the OpenRouter balance falls below it.

## Reproducing the paper

`tests/test_reproduce.py` applies the paper's mined HUPD rulebook to the 1,500 test items from the released
response cache, with no API calls, and checks the paper's accuracy of 0.600 exactly. Download and unzip the
Zenodo deposit (all `rulebook_*.zip` files into one folder), then run:

    LLM_CACHE_DB=<deposit>/results/llm_cache.sqlite python tests/test_reproduce.py <deposit>

The mining and classification code in `src/rulebook_mining/_paper/` is copied from the paper's code by
`build_vendor.py` (a maintainer script that runs inside the paper repository) with only imports, file locations and API-key lookup changed, so the prompts are identical.

## Licence

MIT. See `LICENSE`.
