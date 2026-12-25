"""Write a rulebook for BANKING77 intents from 2,000 labelled questions and score it on held-out questions.
Needs OPENROUTER_API_KEY and the datasets package (pip install datasets). Costs about USD 2."""
from datasets import load_dataset
from rulebook_mining import build, evaluate

ds = load_dataset("PolyAI/banking77")
names = ds["train"].features["label"].names
train = [{"text": r["text"], "label": names[r["label"]]} for r in ds["train"]]
test = [{"text": r["text"], "label": names[r["label"]]} for r in ds["test"]]

rb = build(train, item="customer banking query", label="intent", words=65, excerpt=160, spend_cap=4.0)
rb.save("banking77_rulebook.json")
print(evaluate(rb.classify([r["text"] for r in test]), [r["label"] for r in test]))
