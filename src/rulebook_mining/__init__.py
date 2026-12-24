"""rulebook-mining: turn labelled examples into a readable rulebook that a small LLM applies with no examples.

    from rulebook_mining import mine, Rulebook
    rb = mine(records, item="patent", label="technical classification code")   # records: [{"text", "label"}]
    rb.save("rulebook.json"); print(rb.text())
    preds = rb.classify(["A battery electrode with ..."])

Models are called through OpenRouter (set OPENROUTER_API_KEY). Responses are cached in SQLite
(LLM_CACHE_DB, default ~/.cache/rulebook_mining/llm_cache.sqlite), so re-runs are free.
Method: Apartsin and Aperstein, "Rules or Neighbours? A Mined Rulebook Matches Retrieval on Patent Codes
Without an Example Store" (2026).
"""
from .api import Rulebook, mine, evaluate, make_task, set_models

__all__ = ["Rulebook", "mine", "evaluate", "make_task", "set_models"]
__version__ = "0.1.0"
