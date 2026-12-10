"""Claude Haiku in the helper roles: reviser, validator, placebo.

Qwen stays the grader, because Qwen is the model under test. Haiku only does
the jobs around it. Haiku never sees a score or a promised gain.

Claude models do not take a temperature setting, so two runs can give slightly
different edits. That is why every edit is saved with the record: the saved
edits, not a fresh call, are what a result stands on.

The key is read from the file .env in the project folder (never committed).
"""

import json
import os
import threading

import anthropic

from common import ROOT, read_prompt

MODEL = "claude-haiku-5-5"

_client = None
_lock = threading.Lock()
usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "failed": 0}


def client():
    global _client
    with _lock:
        if _client is None:
            env = ROOT / ".env"
            if "ANTHROPIC_API_KEY" not in os.environ and env.exists():
                for line in env.read_text().splitlines():
                    if "=" in line and not line.startswith("#"):
                        key, value = line.split("=", 1)
                        os.environ.setdefault(key.strip(), value.strip())
            _client = anthropic.Anthropic(max_retries=5)
        return _client


def ask_json(system, user, schema):
    """One Haiku call whose reply must match the schema. Returns a dict, or None if the call failed."""
    try:
        r = client().messages.create(
            model=MODEL,
            max_tokens=8000,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"format": {"type": "json_schema", "schema": schema}},
        )
    except anthropic.RateLimitError as e:
        return _fail(f"rate limited: {e.message}")
    except anthropic.APIStatusError as e:
        return _fail(f"API error {e.status_code}: {e.message}")
    except anthropic.APIConnectionError as e:
        return _fail(f"network error: {e}")
    with _lock:
        usage["calls"] += 1
        usage["input_tokens"] += r.usage.input_tokens
        usage["output_tokens"] += r.usage.output_tokens
    if r.stop_reason != "end_turn":          # refusal, or cut off at max_tokens
        return _fail(f"stopped early: {r.stop_reason}")
    text = next((b.text for b in r.content if b.type == "text"), None)
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return _fail("reply was not JSON")


def _fail(why):
    with _lock:
        usage["failed"] += 1
    print(f"   Haiku call failed: {why}", flush=True)
    return None


def _obj(properties):
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


EDITS = _obj({"edits": {"type": "array", "items": _obj({"old": {"type": "string"}, "new": {"type": "string"}})}})
EXACT_EDITS = _obj({"edits": {"type": "array", "items": _obj({
    "change": {"type": "integer"}, "possible": {"type": "boolean"},
    "old": {"type": "string"}, "new": {"type": "string"}})}})
FREE_DECISIONS = _obj({
    "decisions": {"type": "array", "items": _obj({"index": {"type": "integer"}, "keep": {"type": "boolean"}})},
    "followed": {"type": "boolean"}})
EXACT_DECISIONS = _obj({"decisions": {"type": "array", "items": _obj({"change": {"type": "integer"}, "keep": {"type": "boolean"}})}})


def _quote(text):
    return json.dumps(text, ensure_ascii=False)


def revise_free(trait, action, essay, thorough=False):
    """Free-form suggestion -> a list of {old, new} edits.

    thorough=False: the first reviser prompt (as few changes as possible, at most 15).
    thorough=True:  fix every place in the essay where the suggestion applies.
    """
    prompt = "dt_revise_thorough.txt" if thorough else "revise_system.txt"
    data = ask_json(read_prompt(prompt), f"Suggestion ({trait}): {action}\n\nEssay:\n{essay}", EDITS)
    return None if data is None else [e for e in data["edits"] if e["old"] and e["old"] != e["new"]]


def validate_free(trait, action, edits):
    """Keep or drop each edit. Returns (keep list, followed)."""
    lines = "\n".join(f"[{i}] {_quote(e['old'])} -> {_quote(e['new'])}" for i, e in enumerate(edits))
    data = ask_json(read_prompt("validate_system.txt"), f"Suggestion ({trait}): {action}\n\nChanges:\n{lines}", FREE_DECISIONS)
    if data is None:
        return None, False
    keep = [False] * len(edits)
    for d in data["decisions"]:
        if 0 <= d["index"] < len(edits):
            keep[d["index"]] = d["keep"]
    return keep, data["followed"]


def revise_exact(changes, essay):
    """A numbered list of requested changes -> one edit per change (or possible=False)."""
    listed = "\n".join(f"{i}. {c}" for i, c in enumerate(changes, start=1))
    data = ask_json(read_prompt("dt_revise_exact.txt"), f"Requested changes:\n{listed}\n\nEssay:\n{essay}", EXACT_EDITS)
    return None if data is None else data["edits"]


def validate_exact(changes, edits):
    """edits[i] was made for changes[i]. Returns a keep list, one per change."""
    lines = "\n".join(f"{i}. Requested: {c}\n   Edit made: {_quote(e['old'])} -> {_quote(e['new'])}"
                      for i, (c, e) in enumerate(zip(changes, edits), start=1))
    data = ask_json(read_prompt("dt_validate_exact.txt"), lines, EXACT_DECISIONS)
    if data is None:
        return None
    keep = [False] * len(changes)
    for d in data["decisions"]:
        if 1 <= d["change"] <= len(changes):
            keep[d["change"] - 1] = d["keep"]
    return keep


def placebo(essay, kind="reword"):
    """A change that is not meant to improve the essay.

    "reword":  three sentences said in different words (the placebo used so far).
    "synonym": three single words swapped for words of the same meaning and
               difficulty. A much smaller and more neutral change.
    """
    prompt = "placebo_synonym.txt" if kind == "synonym" else "placebo_system.txt"
    data = ask_json(read_prompt(prompt), f"Essay:\n{essay}", EDITS)
    return None if data is None else [e for e in data["edits"] if e["old"] and e["old"] != e["new"]]
