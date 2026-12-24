"""Verdict-Nano prompt rendering, rereading fallback, schema validation, and calibrated softmax."""
from __future__ import annotations

import json
import math
import string
from typing import Any

# Exact constants from theohmwo/Verdict-Nano lock.json
PREFIX: tuple[int, ...] = (1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 2358, 23665, 37, 3)
SUFFIX: tuple[int, ...] = (4, 34, 35)
LETTERS: tuple[int, ...] = (1065, 1066, 1067, 1068, 1069, 1070, 1071)
TEMPS: dict[str, float] = {
    "choice": 1.6614641216745327,
    "noul": 1.6328218538267985,
    "score": 1.537160448386587,
}
SEPARATOR = "\n\nRead the same task again.\n\n"
MAX_INPUT_TOKENS = 8192
MAX_BATCH_ITEMS = 500
DEFAULT_COPIES = 3


def parse_verdict_items(payload: Any) -> tuple[list[dict], bool]:
    """Parse a single Verdict-Nano request dict, a JSON array, or `{"items": [...]}`.

    Returns `(items, is_batch)`. Raises `ValueError` on any invalid field or schema.
    """
    if isinstance(payload, list):
        raw_items = payload
        is_batch = True
    elif isinstance(payload, dict) and "items" in payload:
        raw_items = payload["items"]
        if not isinstance(raw_items, list):
            raise ValueError("items: expected a list of verdict questions")
        is_batch = True
    elif isinstance(payload, dict):
        raw_items = [payload]
        is_batch = False
    else:
        raise ValueError("send a JSON object or array")

    if not 1 <= len(raw_items) <= MAX_BATCH_ITEMS:
        raise ValueError(f"Provide between 1 and {MAX_BATCH_ITEMS} questions.")

    out: list[dict] = []
    seen_ids: set[str] = set()
    for idx, x in enumerate(raw_items):
        if not isinstance(x, dict):
            raise ValueError(f"item {idx}: expected a JSON object")
        kind = x.get("type", "choice")
        if kind not in ("choice", "noul", "score"):
            raise ValueError("Supported question types are choice, noul and score.")
        if "evidence" not in x:
            raise ValueError(f"item {idx}: missing 'evidence'")
        evidence = x["evidence"]
        if not isinstance(evidence, str):
            # Reject unserializable objects early; matches features.py json.dumps(state, ensure_ascii=False)
            json.dumps(evidence, ensure_ascii=False)

        question = x.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Provide a question.")

        if kind == "noul" and "choices" not in x:
            criteria: Any = {"true": "True", "false": "False"}
        else:
            if "choices" not in x:
                raise ValueError(f"item {idx}: missing 'choices'")
            criteria = x["choices"]

        if kind == "choice":
            if not isinstance(criteria, dict) or not 2 <= len(criteria) <= 7:
                raise ValueError("Supply two through seven named choices.")
            labels = list(criteria.keys())
            descs = list(criteria.values())
        elif kind == "noul":
            if not isinstance(criteria, dict) or set(criteria.keys()) != {"true", "false"}:
                raise ValueError("Use true and false as option names.")
            labels = ["yes", "no"]
            descs = [criteria["true"], criteria["false"]]
        else:  # score
            if not isinstance(criteria, list) or not 2 <= len(criteria) <= 7:
                raise ValueError("List two through seven ordered levels.")
            labels = [str(i) for i in range(len(criteria))]
            descs = criteria

        if not all(isinstance(s, str) and s.strip() for s in descs):
            raise ValueError("Provide a description for every option.")
        if not all(isinstance(s, str) and s.strip() for s in labels):
            raise ValueError("Label names must be nonempty strings.")

        copies = x.get("copies", DEFAULT_COPIES)
        if isinstance(copies, bool) or not isinstance(copies, int) or not 1 <= copies <= 3:
            raise ValueError("copies: expected an integer from 1 to 3")

        has_id = "id" in x and x["id"] is not None
        item_id = str(x["id"]) if has_id else str(idx)
        if item_id in seen_ids:
            raise ValueError("Each ID must be unique.")
        seen_ids.add(item_id)

        out.append({
            "id": item_id,
            "has_id": has_id,
            "kind": kind,
            "state": evidence,
            "labels": labels,
            "question": {"type": kind, "instructions": question, "criteria": criteria},
            "copies": copies,
        })
    return out, is_batch


def render_verdict_prompt(item: dict) -> tuple[str, list[str]]:
    """Render a Verdict-Nano question body (exact match to features.py:render with trailing `\\nAnswer:` stripped)."""
    q = item["question"]
    criteria = q.get("criteria") or {}
    kind = q["type"]
    if kind == "noul":
        choices = [("yes", criteria.get("true") or "True"), ("no", criteria.get("false") or "False")]
    elif kind == "choice":
        choices = list(criteria.items()) if isinstance(criteria, dict) else [(str(x), x) for x in criteria]
    elif kind == "score":
        choices = [(str(i), c) for i, c in enumerate(criteria)]
    else:
        raise ValueError(f"Unsupported question type: {kind}")
    names = [str(x[0]) for x in choices]
    state = item["state"]
    if not isinstance(state, str):
        state = json.dumps(state, ensure_ascii=False)
    options = "\n".join(
        f"{letter}) {key} \u2014 {text}"
        for letter, (key, text) in zip(string.ascii_uppercase, choices)
    )
    body = (
        f"Read the evidence and choose the best matching answer.\n\nEvidence:\n{state}\n\n"
        f"Question:\n{q['instructions']}\n\n{options}\n\nReply with the option letter only."
    )
    return body, names


def encode_verdict_ids(tok, item: dict) -> tuple[list[int], list[str], int]:
    """Encode a Verdict-Nano item with rereading fallback (`copies -> ... -> 1` while `4 <= len(ids) < 8192`).

    Returns `(token_ids, names, copies_used)`.
    """
    body, names = render_verdict_prompt(item)
    copies = int(item.get("copies", DEFAULT_COPIES))
    for count in range(copies, 0, -1):
        content = SEPARATOR.join([body] * count)
        ids = list(PREFIX) + list(tok.encode(content, parse_special=False)) + list(SUFFIX)
        if 4 <= len(ids) < MAX_INPUT_TOKENS:
            return ids, names, count
    raise ValueError(f"Question {item['id']} exceeds the {MAX_INPUT_TOKENS - 1:,} token input limit.")


def calibrate(names: list[str], kind: str, logprobs_by_id: dict[int, float]) -> dict:
    """Apply Verdict-Nano's per-type temperature softmax over the option letter tokens."""
    if kind not in TEMPS:
        raise ValueError(f"Unsupported question type: {kind}")
    missing = [LETTERS[i] for i in range(len(names)) if LETTERS[i] not in logprobs_by_id]
    if missing:
        raise ValueError(f"engine did not return logprobs for Verdict letter token(s): {missing}")
    allowed = [float(logprobs_by_id[LETTERS[i]]) for i in range(len(names))]
    top = max(allowed)
    temp = TEMPS[kind]
    weights = [math.exp((s - top) / temp) for s in allowed]
    total = sum(weights)
    probs = {k: v / total for k, v in zip(names, weights)}
    pick = ("yes" if probs["yes"] >= 0.5 else "no") if kind == "noul" else max(sorted(probs), key=probs.get)
    return {"choice": pick, "probs": probs}


def common_prefix_len(seqs: list[list[int]]) -> int:
    """Exact longest common token-ID prefix across `seqs`, strictly capped at `min_len - 2`."""
    if len(seqs) < 2:
        return 0
    min_len = min(len(s) for s in seqs)
    cap = min_len - 2
    if cap <= 0:
        return 0
    first = seqs[0]
    for i in range(cap):
        tok = first[i]
        for s in seqs[1:]:
            if s[i] != tok:
                return i
    return cap


def batch_prefix_checkpoint(seqs: list[list[int]], min_prefix: int = 64, min_saved: int = 512) -> int:
    """Return a shared-evidence prefix checkpoint position when batch reuse pays off, else 0."""
    if len(seqs) < 2:
        return 0
    lcp = common_prefix_len(seqs)
    if lcp < min_prefix:
        return 0
    if (len(seqs) - 1) * lcp < min_saved:
        return 0
    return lcp


def group_verdict_prefixes(seqs: list[list[int]], min_prefix: int = 64, min_saved: int = 512) -> list[tuple[list[int], int]]:
    """Group item indices by exact leading token prefix and compute per-group checkpoint positions.

    Prevents a single unrelated document in a mixed batch from disabling prefix reuse for other groups.
    Returns `[(indices, prefix_ck), ...]` preserving first-seen bucket order.
    """
    if not seqs:
        return []
    buckets: dict[tuple[int, ...], list[int]] = {}
    short: list[int] = []
    for i, s in enumerate(seqs):
        if len(s) >= min_prefix + 2:
            key = tuple(s[:min_prefix])
            buckets.setdefault(key, []).append(i)
        else:
            short.append(i)
    groups: list[tuple[list[int], int]] = []
    for idxs in buckets.values():
        ck = batch_prefix_checkpoint([seqs[i] for i in idxs], min_prefix=min_prefix, min_saved=min_saved)
        groups.append((idxs, ck))
    if short:
        groups.append((short, 0))
    return groups
