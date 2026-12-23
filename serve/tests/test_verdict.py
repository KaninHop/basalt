"""Unit tests for Verdict-Nano support: schema, rendering, rereading fallback, calibration, routing, and HTTP API."""
from __future__ import annotations

import http.client
import json
import math
import os
import threading
import unittest

from serve.api.logprobs import Token
from serve.engine.process import ProcessEngine
from serve.handler import Server, make_handler
from serve.router import Router
from serve.service import Service
from serve.verdict import (
    LETTERS,
    MAX_INPUT_TOKENS,
    PREFIX,
    SEPARATOR,
    SUFFIX,
    TEMPS,
    calibrate,
    encode_verdict_ids,
    parse_verdict_items,
    render_verdict_prompt,
)

EXAMPLES = [
    {
        "id": "shop-1",
        "type": "choice",
        "evidence": "My card has nine stamps, but my last coffee is missing. Could you fix the balance?",
        "question": "Which team should handle this message?",
        "choices": {
            "loyalty": "Missing points, stamps or rewards",
            "billing": "Invoice or VAT question",
            "sales": "New contract inquiry",
        },
    },
    {
        "id": "shop-2",
        "type": "noul",
        "evidence": "Le client a effectué huit achats. La carte prévoit un cadeau à partir de dix achats.",
        "question": "Le client peut-il déjà retirer son cadeau ?",
        "choices": {
            "true": "Le seuil est atteint",
            "false": "Il manque encore des achats",
        },
    },
    {
        "id": "shop-3",
        "type": "score",
        "evidence": "The terminal is offline and no customers can pay at either checkout.",
        "question": "How urgent is the service request?",
        "choices": [
            "An optional improvement",
            "A minor issue affecting one customer",
            "A failure blocking the whole store",
        ],
    },
]


class _FakeTokenizer:
    def encode(self, text: str, parse_special: bool = False):
        # One token per 4 characters so length tests are deterministic.
        return [100] * max(1, (len(text) + 3) // 4)

    def decode(self, ids):
        mapping = {LETTERS[i]: f" {chr(ord('A') + i)}" for i in range(len(LETTERS))}
        return "".join(mapping.get(i, f"<{i}>") for i in ids)

    def token_bytes(self, tid: int) -> bytes:
        return self.decode([tid]).encode("utf-8")


class _FakeEngine:
    def __init__(self, scores_by_call=None):
        self.model_path = "/models/Nano.basalt"
        self.verdict_adapter = "/models/verdict_nano.safetensors"
        self.dwm_bank = "/models/nano.dwm"
        self.max_context = 32768
        self.batch = 0
        self.last = {}
        self.calls: list[tuple[list[int], int, dict]] = []
        self._scores_by_call = list(scores_by_call or [])

    def alive(self) -> bool:
        return True

    def generate(self, ids, max_new, sampling, cancel, **_):
        self.calls.append((ids, max_new, dict(sampling)))
        if self._scores_by_call:
            scores = self._scores_by_call.pop(0)
        else:
            scores = [10.0, -5.0, -6.0, -10.0, -11.0, -12.0, -13.0]
        alts = [(LETTERS[i], float(scores[i])) for i in range(len(LETTERS))]
        best_i = max(range(len(scores)), key=lambda i: scores[i])
        tok = Token(LETTERS[best_i])
        tok.lp = (float(scores[best_i]), alts)
        self.last = {"finish": "length", "reused": 0, "prompt_ms": 1.0, "decode_ms": 1.0}
        yield tok


class VerdictUnitTests(unittest.TestCase):
    def test_parse_single_and_batch(self):
        items, is_batch = parse_verdict_items(EXAMPLES[0])
        self.assertFalse(is_batch)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["labels"], ["loyalty", "billing", "sales"])

        items_b, is_batch_b = parse_verdict_items(EXAMPLES)
        self.assertTrue(is_batch_b)
        self.assertEqual([x["id"] for x in items_b], ["shop-1", "shop-2", "shop-3"])
        self.assertEqual(items_b[1]["labels"], ["yes", "no"])
        self.assertEqual(items_b[2]["labels"], ["0", "1", "2"])

        with self.assertRaises(ValueError):
            parse_verdict_items([EXAMPLES[0], {**EXAMPLES[0]}])  # duplicate id
        with self.assertRaises(ValueError):
            parse_verdict_items({"type": "noul", "evidence": "x", "question": "q?", "choices": {"a": "1", "b": "2"}})
        with self.assertRaises(ValueError):
            parse_verdict_items({"type": "choice", "evidence": "x", "question": "q?", "choices": {"only": "one"}})
        with self.assertRaises(ValueError):
            parse_verdict_items({"type": "score", "evidence": "x", "question": "q?", "choices": ["one"]})
        with self.assertRaises(ValueError):
            parse_verdict_items({**EXAMPLES[0], "copies": 4})

    def test_render_exact_format(self):
        body, names = render_verdict_prompt(parse_verdict_items(EXAMPLES[0])[0][0])
        expected = (
            "Read the evidence and choose the best matching answer.\n\n"
            "Evidence:\nMy card has nine stamps, but my last coffee is missing. Could you fix the balance?\n\n"
            "Question:\nWhich team should handle this message?\n\n"
            "A) loyalty \u2014 Missing points, stamps or rewards\n"
            "B) billing \u2014 Invoice or VAT question\n"
            "C) sales \u2014 New contract inquiry\n\n"
            "Reply with the option letter only."
        )
        self.assertEqual(body, expected)
        self.assertEqual(names, ["loyalty", "billing", "sales"])

    def test_reread_fallback_and_limit(self):
        tok = _FakeTokenizer()
        short_item = parse_verdict_items(EXAMPLES[0])[0][0]
        ids, names, used = encode_verdict_ids(tok, short_item)
        self.assertEqual(used, 3)
        self.assertEqual(tuple(ids[: len(PREFIX)]), PREFIX)
        self.assertEqual(tuple(ids[-len(SUFFIX) :]), SUFFIX)
        self.assertEqual(names, ["loyalty", "billing", "sales"])

        # Long enough to exceed 8192 with 3 copies, fits with 2 copies
        med_ev = "a" * (4 * 3000)
        med_item = parse_verdict_items({**EXAMPLES[0], "evidence": med_ev})[0][0]
        ids2, _, used2 = encode_verdict_ids(tok, med_item)
        self.assertEqual(used2, 2)
        self.assertLess(len(ids2), MAX_INPUT_TOKENS)

        # Too long even for 1 copy
        huge_item = parse_verdict_items({**EXAMPLES[0], "evidence": "a" * (4 * 9000)})[0][0]
        with self.assertRaises(ValueError):
            encode_verdict_ids(tok, huge_item)

    def test_calibrate_matches_formula(self):
        # Verify exact temperature softmax & noul threshold
        raw = {LETTERS[0]: 0.0, LETTERS[1]: -18.85, LETTERS[2]: -19.05}
        cal = calibrate(["loyalty", "billing", "sales"], "choice", raw)
        self.assertEqual(cal["choice"], "loyalty")
        self.assertAlmostEqual(sum(cal["probs"].values()), 1.0, places=12)
        expected_ratio = math.exp((-18.85 - 0.0) / TEMPS["choice"])
        self.assertAlmostEqual(cal["probs"]["billing"] / cal["probs"]["loyalty"], expected_ratio, places=12)

        # noul tie breaks to "yes" (>= 0.5)
        tie = calibrate(["yes", "no"], "noul", {LETTERS[0]: -1.0, LETTERS[1]: -1.0})
        self.assertEqual(tie["choice"], "yes")
        self.assertAlmostEqual(tie["probs"]["yes"], 0.5, places=12)

    def test_sampling_keys_verdict(self):
        self.assertEqual(ProcessEngine.verdict_key({"verdict": True}), " verdict=1")
        self.assertEqual(ProcessEngine.verdict_key({"verdict": False}), "")
        self.assertEqual(ProcessEngine.verdict_key({}), "")
        sk = ProcessEngine.sampling_keys({"verdict": True, "derisked": False, "temperature": 0.0})
        self.assertIn(" cvec=0", sk)
        self.assertIn(" verdict=1", sk)


class _FakeTemplate:
    def render(self, messages, tools=None, **_):
        return "".join(str(m.get("content", "")) for m in messages)


class VerdictHttpTests(unittest.TestCase):
    def setUp(self):
        self._old_env = os.environ.pop("BASALT_VERDICT_ALIAS", None)
        self.engine = _FakeEngine()
        self.tok = _FakeTokenizer()
        self.svc = Service(self.engine, self.tok, template=_FakeTemplate(), model_name="Nano")
        self.svc.stop_ids = set()
        self.router = Router([self.svc])
        self.server = Server(("127.0.0.1", 0), make_handler(self.router))
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)
        if self._old_env is not None:
            os.environ["BASALT_VERDICT_ALIAS"] = self._old_env

    def _post(self, path: str, payload):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        body = json.dumps(payload).encode("utf-8")
        conn.request("POST", path, body=body, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        data = json.loads(resp.read().decode("utf-8"))
        conn.close()
        return resp.status, data

    def test_models_and_served_names(self):
        self.assertIn("Verdict-Nano", self.svc.served_names())
        ids = [m["id"] for m in self.router.models()]
        self.assertIn("Nano", ids)
        self.assertIn("Nano-Derisked", ids)
        self.assertIn("Verdict-Nano", ids)

    def test_post_verdict_single_and_batch(self):
        self.engine._scores_by_call = [[12.0, -6.0, -6.5, -20.0, -20.0, -20.0, -20.0]]
        status, data = self._post("/v1/verdict", EXAMPLES[0])
        self.assertEqual(status, 200)
        self.assertEqual(data["id"], "shop-1")
        self.assertEqual(data["choice"], "loyalty")
        self.assertGreater(data["probs"]["loyalty"], 0.9999)
        self.assertTrue(self.engine.calls[-1][2]["verdict"])
        self.assertFalse(self.engine.calls[-1][2]["derisked"])

        self.engine._scores_by_call = [
            [12.0, -6.0, -6.5, -20.0, -20.0, -20.0, -20.0],
            [-6.0, 12.0, -20.0, -20.0, -20.0, -20.0, -20.0],
            [-6.0, -6.5, 12.0, -20.0, -20.0, -20.0, -20.0],
        ]
        status_b, data_b = self._post("/v1/verdict", EXAMPLES)
        self.assertEqual(status_b, 200)
        self.assertEqual(len(data_b), 3)
        self.assertEqual([r["choice"] for r in data_b], ["loyalty", "no", "2"])

    def test_openai_completions_alias(self):
        self.engine._scores_by_call = [[8.0, -2.0, -3.0, -4.0, -5.0, -6.0, -7.0]]
        status, data = self._post(
            "/v1/completions",
            {"model": "Verdict-Nano", "prompt": "test\nAnswer:", "logprobs": 7},
        )
        self.assertEqual(status, 200)
        self.assertEqual(data["model"], "Verdict-Nano")
        self.assertEqual(self.engine.calls[-1][1], 1)  # default max_tokens=1
        self.assertTrue(self.engine.calls[-1][2]["verdict"])
        self.assertFalse(self.engine.calls[-1][2]["derisked"])
        lp = data["choices"][0]["logprobs"]
        self.assertEqual(lp["tokens"], [" A"])
        self.assertEqual(len(lp["top_logprobs"][0]), 7)


if __name__ == "__main__":
    unittest.main()
