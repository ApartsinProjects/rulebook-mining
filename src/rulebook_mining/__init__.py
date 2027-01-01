"""rulebook-mining: turn labelled examples into one fixed, readable prompt for text classification.

    from rulebook_mining import build, Rulebook
    rb = build(records, item="patent", label="technical classification code")   # records: [{"text", "label"}]
    rb.save("rulebook.json"); print(rb.text())
    preds = rb.classify(["A battery electrode with ..."])

Models are called through OpenRouter (set OPENROUTER_API_KEY). Responses are cached in SQLite
(LLM_CACHE_DB, default ~/.cache/rulebook_mining/llm_cache.sqlite), so re-runs are free.
Method: Apartsin and Aperstein, "Rulebook Prompts: Turning Labelled Examples into
One Fixed Prompt for Text Classification with Large Language Models" (2026).
"""
from .api import Rulebook, build, evaluate, make_task, writer_messages

__all__ = ["Rulebook", "build", "evaluate", "make_task", "writer_messages"]
__version__ = "0.2.0"
