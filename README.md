# rulebook-mining

Turn labelled examples into one fixed, readable prompt for text classification. A language model reads evidence
drawn from the examples once and writes a short entry for each label. After that, a hosted model classifies each
text with this one prompt: no fine-tuning, and no labelled dataset stored or sent at run time.

The prompt is the same for every text, so providers can serve it from their prompt cache.

Method and evaluation: Apartsin and Aperstein, *From Labelled Examples to One Fixed Prompt: Rulebooks Written by a
Language Model for Text Classification* (2026). The archive at https://doi.org/10.5281/zenodo.25600963
still holds the data and results of version 0.1.0; those of version 0.2.0 will be added when the paper is final.

## Install

    pip install git+https://github.com/ApartsinProjects/rulebook-mining
    # or, from a clone:  pip install .
    export OPENROUTER_API_KEY=...  # models are called through OpenRouter

## Use

```python
from rulebook_mining import build, evaluate

records = [{"text": "Lithium battery electrode with ...", "label": "H01M"}, ...]   # labelled examples
rb = build(records, item="patent", label="technical classification code", excerpt=160, spend_cap=1.0)
rb.save("rulebook.json")
print(rb.text())                                  # the readable rulebook

rb.entries["H01M"]["default"] = "..."             # edit any entry by hand
preds = rb.classify(["A method for encoding video frames ..."])
print(evaluate(preds, ["H04N"]))
```

Command line (JSONL files with `text` and `label` fields):

    rulebook-mining build train.jsonl -o rulebook.json --item patent --label "technical classification code"
    rulebook-mining show rulebook.json
    rulebook-mining classify rulebook.json test.jsonl -o predictions.jsonl

## Settings

| Argument | Default | Meaning |
|---|---|---|
| `writer` | `gpt-4.1` | model that writes the rulebook (any OpenRouter id, open models included) |
| `classifier` | `gpt-4o-mini` | model that applies it |
| `budget` | 2000 | labelled texts used (class-stratified sample) |
| `words` | 110 | longest entry per label (the paper used 65 for 77 labels) |
| `excerpt` | 500 | characters of each text shown to the writer (160 for patent titles) |
| `spend_cap` | none | stop once this many USD have been spent |

Every response is cached in SQLite (`LLM_CACHE_DB`, default `~/.cache/rulebook_mining/llm_cache.sqlite`), so a
repeated run is free. `LLM_MIN_BALANCE` (default 1.5 USD) stops calls before the OpenRouter balance falls below it.

## Reproducing the paper

`tests/test_reproduce.py` rebuilds the paper's railroad rulebook word for word from the 2,000 labelled reports and
classifies the 2,000 test reports, all from the released response cache with no API calls. It checks the paper's
accuracy of 0.465. Unzip the Zenodo deposit into one folder, then run:

    LLM_CACHE_DB=<deposit>/results/llm_cache.sqlite python tests/test_reproduce.py <deposit>

The code in `src/rulebook_mining/_paper/` is copied from the paper's code by `build_vendor.py`, a maintainer script
that runs inside the paper repository.

## Licence

MIT. See `LICENSE`.
