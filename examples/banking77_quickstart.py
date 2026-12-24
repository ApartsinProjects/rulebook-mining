"""Mine a rulebook for BANKING77 intents from 2,000 labelled examples and score it on held-out items.
Needs OPENROUTER_API_KEY and the datasets package (pip install datasets). Costs a few USD."""
from datasets import load_dataset
from rulebook_mining import mine, evaluate

ds = load_dataset("PolyAI/banking77")
names = ds["train"].features["label"].names
train = [{"text": r["text"], "label": names[r["label"]]} for r in ds["train"]]
test = [{"text": r["text"], "label": names[r["label"]]} for r in ds["test"]]

rb = mine(train, item="customer banking query", label="intent", budget=2000, epochs=1,
          max_pos=3, max_neg=2, spend_cap=8.0)
rb.save("banking77_rulebook.json")
print(evaluate(rb.classify([r["text"] for r in test]), [r["label"] for r in test]))
