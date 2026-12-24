"""Raw completions: a prompt run as given, without the chat template or the output parser."""
from __future__ import annotations

import collections
import contextlib
import inspect
import os
import threading
import time
from pathlib import Path
from typing import Iterator

from serve.api.logprobs import REQUEST_KEY as LOGPROBS_KEY, Token as LogprobToken
from serve.engine.errors import EngineDied, EngineError, EngineSilent, KvRoomRefused
from serve.prompt import PromptText
from serve.util.text import Detokenizer, StopMatcher, stop_strings
from serve.service_core import (KEEPALIVE_S, KV_GROW_ERR, QUEUE_BEAT_S, RATE_SAMPLES, done_line, pass_effective,
                                prompt_tokens_seen, request_timings)


class ServiceRaw:
    """Service's raw run: the request loop of /v1/completions and the KoboldAI routes."""


    def run_raw(self, text, max_new, sampling, cancel, session=None, live=None,
                pin_session=False, on_checkpoint=None, generated=None) -> Iterator[tuple[str, object]]:
        """The raw-completion path (/v1/completions, /api/v1/generate): `text` is the model's prompt as sent -
        no template, no thinking, no tool parsing; what the model writes is what the client gets.  Yields
        ("piece", str) per decoded piece, ("ping", None) as heartbeat, ("done", {...}) last (finish,
        completion_tokens, prompt_tokens, reused, timings).  `text` may be a PromptText (the engine tokenizes)
        or a list of ids.  The server's sampling defaults fill the fields the request leaves out, as on the chat path.
        `generated`, when a list, collects the reply's token ids (the stop token excluded) as they are generated -
        the streaming session continues its context with them."""
        sampling = self.with_defaults(sampling)
        par = bool(getattr(self.engine, "batch", 0))
        st = {} if par else self.status
        rate = collections.deque(maxlen=RATE_SAMPLES) if par else self.rate
        wait_key = object()
        ids = text
        detok, n, finish = Detokenizer(self.tok), 0, "length"
        stop_list = stop_strings(sampling)
        stops = StopMatcher(stop_list) if stop_list else None
        timings, before, reused0, prompt_ms0 = None, None, None, None
        engine_last0 = getattr(self.engine, "last", None)
        counted_last = engine_last0
        path = getattr(self.request_ctx, "path", None) or "/v1/completions"
        arrived = getattr(self.request_ctx, "arrived", None) or time.time()
        params = inspect.signature(self.engine.generate).parameters
        stamps, takes_stamps = {}, "stamps" in params
        kv_refused = None
        emb = getattr(self.embeddings, "path", None)
        with self.status_lock:
            self.status["queued"] += 1
            if not par:
                self.waiting[id(wait_key)] = {"api": "completions", "model": self.model,
                                              "prompt_tokens": len(ids), "started": time.time()}
        try:
            try:
                open_gate = yield from self._vram_gate(cancel)
            except BaseException:
                with self.status_lock:
                    self.status["queued"] -= 1
                    self.waiting.pop(id(wait_key), None)
                raise
            if not open_gate:
                with self.status_lock:
                    self.status["queued"] -= 1
                    self.waiting.pop(id(wait_key), None)
                yield "done", {"finish": "cancel", "completion_tokens": 0, "reused": 0, "timings": None,
                               "prompt_tokens": len(ids)}
                return
            turn = contextlib.ExitStack()
            if not par:
                got = False
                try:
                    while not got and not cancel.is_set():
                        got = self.fifo.acquire(timeout=QUEUE_BEAT_S)
                        if got:
                            turn.callback(self.fifo.release)
                        elif cancel.is_set():
                            break
                        else:
                            yield "ping", None
                except BaseException:
                    with self.status_lock:
                        self.status["queued"] -= 1
                        self.waiting.pop(id(wait_key), None)
                    raise
                if not got or cancel.is_set():
                    turn.close()                        # cancellation may win while the FIFO is acquired
                    with self.status_lock:
                        self.status["queued"] -= 1
                        self.waiting.pop(id(wait_key), None)
                    yield "done", {"finish": "cancel", "completion_tokens": 0, "reused": 0, "timings": None,
                                   "prompt_tokens": len(ids)}
                    return
            with turn:
                try:
                    with self.status_lock:
                        self.status["queued"] -= 1
                        self.waiting.pop(id(wait_key), None)
                    with (self.fifo if par else contextlib.nullcontext()):
                        self.ensure_loaded()
                    with self.status_lock:
                        st.update(busy=True, phase="reading the prompt", prompt_tokens=len(ids), generated=0,
                                  started=time.time(), first_token=None, tool=None, tail="", max_tokens=max_new,
                                  slot=None, reused=None, thread=threading.get_ident(), api="completions",
                                  model=self.model)
                        if par:
                            self.live_reqs[id(st)] = (st, rate)
                            self.status.update(st)
                        self.last_request_at = time.time()
                        rate.clear()
                    if not takes_stamps:
                        stamps["admitted"] = st["started"]
                    more = {"stamps": stamps} if takes_stamps else {}
                    if pin_session and "pin_session" in params:
                        more["pin_session"] = True
                    if on_checkpoint is not None and "on_checkpoint" in params:
                        more["on_checkpoint"] = on_checkpoint
                    before = getattr(self.engine, "last", None)
                    if live is not None:
                        live.state = "prompt"
                    prompt = ids
                    while True:
                        if isinstance(ids, PromptText) and ids.max_new:
                            max_new = ids.max_new
                        cap = max_new - n
                        pass_last0 = getattr(self.engine, "last", None)
                        gen = self.engine.generate(prompt, cap, sampling, cancel, embeddings=emb,
                                                   session=session, **more) if emb \
                            else self.engine.generate(prompt, cap, sampling, cancel, session=session, **more)
                        seg = []
                        drained = False
                        try:
                            last_out = time.monotonic()
                            for t in gen:
                                if isinstance(ids, PromptText) and ids.max_new:
                                    max_new = ids.max_new
                                if t is None:
                                    if isinstance(ids, PromptText) and ids.n is not None \
                                            and st.get("prompt_tokens") != ids.n:
                                        with self.status_lock:
                                            st.update(prompt_tokens=ids.n, max_tokens=ids.max_new or max_new)
                                    last_out = time.monotonic()
                                    yield "ping", None
                                    continue
                                if t in self.stop_ids:                 # the end token is not part of the reply
                                    finish = "stop"
                                    break
                                n += 1
                                seg.append(t)
                                if isinstance(t, LogprobToken) and t.lp is not None:
                                    yield "logprobs", t
                                piece = detok.push(t)
                                if stops is not None:
                                    piece = stops.push(piece)
                                    if stops.hit is not None:
                                        piece = piece or ""
                                if piece:
                                    self._note_text(n, piece, st, rate, par)
                                    yield "piece", piece
                                    last_out = time.monotonic()
                                elif time.monotonic() - last_out >= KEEPALIVE_S:
                                    last_out = time.monotonic()
                                    yield "ping", None
                                if st.get("reused") is None:
                                    run_last = getattr(self.engine, "last", None)
                                    if isinstance(run_last, dict) and run_last is not engine_last0 \
                                            and run_last.get("reused") is not None:
                                        with self.status_lock:
                                            st["reused"] = min(int(run_last["reused"]), len(ids))
                                if stops is not None and stops.hit is not None:
                                    finish = "stop"         # gen.close() below STOPs the engine
                                    break
                            else:
                                drained = True
                        except EngineDied as e:
                            finish = "error"
                            self._say_died(e)
                            raise
                        except ValueError as e:
                            finish = "error"
                            if isinstance(e, KvRoomRefused):
                                kv_refused = "admit"
                            print(f"[server] error: engine reported {e}", flush=True)
                            raise
                        except GeneratorExit:
                            finish = "disconnect"
                            raise
                        finally:
                            try:
                                gen.close()
                            except EngineError as e:
                                if finish != "disconnect" and not cancel.is_set():
                                    finish = "error"
                                    print(f"[server] error: engine reported {e}", flush=True)
                                    raise
                            except EngineSilent as e:
                                finish = "error"
                                self._say_died(e)
                                if not cancel.is_set():
                                    raise
                        if generated is not None:
                            generated.extend(seg)      # the reply's ids, stop excluded: a session continues with them
                        run_last = getattr(self.engine, "last", None)
                        _, _, hit_cap = pass_effective(
                            self.engine, pass_last0, cap, max_new, n, len(seg), drained=drained,
                        )
                        with self.status_lock:
                            st["run_windows"] = st["run_tokens"] = 0
                            if isinstance(run_last, dict) and run_last is not counted_last and run_last.get("windows"):
                                st["windows"] = (st.get("windows") or 0) + run_last["windows"]
                                st["window_tokens"] = (st.get("window_tokens") or 0) + n
                                counted_last = run_last
                        if isinstance(run_last, dict) and run_last is not engine_last0 \
                                and run_last.get("finish") in ("error", "room"):
                            finish = "error"
                            if run_last.get("finish") == "room":
                                kv_refused = "grow"
                                print(f"[server] error: engine reported {KV_GROW_ERR}", flush=True)
                                raise EngineError(KV_GROW_ERR)
                            raise EngineError("the engine ended the request itself (the grammar allowed no token?)")
                        if reused0 is None and isinstance(run_last, dict) and run_last is not engine_last0 \
                                and run_last.get("reused") is not None:
                            reused0 = min(int(run_last["reused"]), len(ids))
                            prompt_ms0 = run_last.get("prompt_ms")
                        if cancel.is_set():
                            finish = "cancel"
                        elif finish == "length" and not hit_cap and self.stopping.is_set():
                            finish = "error"
                            raise EngineDied("the server is stopping")
                        break
                except GeneratorExit:
                    finish = "disconnect"
                    raise
                finally:
                    if live is not None:            # generation is over: answer now hears "finished" from here on
                        live.state = "finished"
                    with self.status_lock:
                        if st.get("busy"):
                            last = dict(getattr(self.engine, "last", {}) or {}) \
                                if getattr(self.engine, "last", None) is not engine_last0 else {}
                            timings = self._finish_request(
                                st, path, ids=ids, n=n, finish=finish, cancel=cancel, last=last, before=before,
                                reused0=reused0, prompt_ms0=prompt_ms0, arrived=arrived,
                                admitted=stamps.get("admitted"), kv_refused=kv_refused,
                            )
                        st["busy"] = False
                        st.pop("tail", None)
                        if par:
                            self.live_reqs.pop(id(st), None)
                            if self.live_reqs:
                                self.status.update(list(self.live_reqs.values())[-1][0])
                            else:
                                self.status.update(busy=False)
                                self.status.pop("tail", None)
        finally:
            if emb:
                Path(emb).unlink(missing_ok=True)
        if stops is not None and stops.hit is None and stops.held:
            yield "piece", stops.flush()                # the held tail was not a stop string
        done = {"finish": finish, "completion_tokens": n, "reused": (timings or {}).get("cache_n", 0),
                "timings": timings, "prompt_tokens": len(ids)}
        if stops is not None and stops.hit is not None:
            done["stop_sequence"] = stops.hit
        yield "done", done

    def run_verdict(self, ids: list[int], cancel, live=None, prefix_ck: int = 0,
                    on_checkpoint=None) -> dict[int, float]:
        """Run a single-token Verdict-Nano pass over raw token IDs and return `{token_id: raw_logprob}`."""
        prev_path = getattr(self.request_ctx, "path", None)
        prev_model = getattr(self.request_ctx, "model", None)
        self.request_ctx.path = "/v1/verdict"
        self.request_ctx.model = getattr(self, "verdict_alias", None) or self.model
        sampling = {
            "temperature": 0.0,
            "top_p": 1.0,
            "min_p": 0.0,
            "top_k": 0,
            "repetition_penalty": 1.0,
            "frequency_penalty": 0.0,
            "presence_penalty": 0.0,
            "penalty_last_n": 0,
            "verdict": True,
            "derisked": False,
            LOGPROBS_KEY: 7,
        }
        if prefix_ck > 0:
            sampling["prefix_ck"] = int(prefix_ck)
        tok_obj = None
        try:
            for kind, x in self.run_raw(ids, 1, sampling, cancel, live=live, on_checkpoint=on_checkpoint):
                if kind == "logprobs":
                    tok_obj = x
        finally:
            self.request_ctx.path = prev_path
            self.request_ctx.model = prev_model
        if tok_obj is None or tok_obj.lp is None:
            raise EngineError("the engine returned no logprobs for the verdict request")
        pick_lp, alts = tok_obj.lp
        out = {int(tid): float(lp) for tid, lp in alts}
        out.setdefault(int(tok_obj), float(pick_lp))
        return out

    def _verdict_worker_loop(self) -> None:
        from serve.verdict import calibrate

        while True:
            with self._verdict_cond:
                while True:
                    # Prune finished/aborted jobs that have no remaining in-flight items.
                    alive_jobs = []
                    for j in self._verdict_jobs:
                        if (j["started_count"] >= len(j["items"]) or j["error"] is not None or j["cancel"].is_set()) \
                                and j["done_count"] >= j["started_count"]:
                            j["done_ev"].set()
                        else:
                            alive_jobs.append(j)
                    self._verdict_jobs = alive_jobs

                    eligible = []
                    for j in self._verdict_jobs:
                        if j["error"] is not None or j["cancel"].is_set():
                            continue
                        grp = next(
                            (g for g in j["groups"] if g["next_pos"] < len(g["indices"]) and not g["priming"]),
                            None,
                        )
                        if grp is not None:
                            eligible.append((j, grp))
                    if eligible:
                        # Token-weighted SRPT + FIFO tie-break: drain lightest active request cleanly.
                        job, grp = min(eligible, key=lambda pair: (pair[0]["rem_tokens"], pair[0]["seq"]))
                        idx = grp["indices"][grp["next_pos"]]
                        grp["next_pos"] += 1
                        is_prime = (grp["next_pos"] == 1 and grp["prefix_ck"] > 0)
                        if is_prime:
                            grp["priming"] = True
                        job["started_count"] += 1
                        item_toks = len(job["items"][idx][1])
                        job["rem_tokens"] = max(0, job["rem_tokens"] - item_toks)
                        break
                    self._verdict_cond.wait()

            item, ids, names, _ = job["items"][idx]
            err = None
            res = None
            unlocked = False

            def unlock_group() -> None:
                nonlocal unlocked
                with self._verdict_cond:
                    if not unlocked and grp["priming"]:
                        grp["priming"] = False
                        unlocked = True
                        self._verdict_cond.notify_all()

            try:
                if is_prime:
                    try:
                        lps = self.run_verdict(
                            ids, job["cancel"], live=job["live"],
                            prefix_ck=grp["prefix_ck"], on_checkpoint=unlock_group,
                        )
                    except TypeError:
                        # Compatibility with fakes/overrides that omit `on_checkpoint`.
                        lps = self.run_verdict(
                            ids, job["cancel"], live=job["live"],
                            prefix_ck=grp["prefix_ck"],
                        )
                else:
                    lps = self.run_verdict(ids, job["cancel"], live=job["live"])
                cal = calibrate(names, item["kind"], lps)
                res = {"id": item["id"], **cal}
            except BaseException as exc:
                err = exc
            finally:
                with self._verdict_cond:
                    if is_prime and grp["priming"]:
                        grp["priming"] = False
                    if err is not None:
                        if job["error"] is None:
                            job["error"] = err
                    else:
                        job["results"][idx] = res
                    job["done_count"] += 1
                    if (job["started_count"] >= len(job["items"]) or job["error"] is not None or job["cancel"].is_set()) \
                            and job["done_count"] >= job["started_count"]:
                        if job in self._verdict_jobs:
                            self._verdict_jobs.remove(job)
                        job["done_ev"].set()
                    self._verdict_cond.notify_all()

    def run_verdict_batch(self, encoded: list[tuple], cancel, live=None) -> list[dict]:
        """Run a batch of encoded Verdict-Nano items with evidence grouping, early BCK unlock, and token-weighted SRPT."""
        from serve.verdict import calibrate, group_verdict_prefixes

        env_workers = int(os.environ.get("BASALT_VERDICT_WORKERS") or 0)
        n_workers = env_workers if env_workers > 0 else max(1, int(getattr(self.engine, "batch", 1) or 1))
        if n_workers <= 1 and len(encoded) == 1:
            item, ids, names, _ = encoded[0]
            lps = self.run_verdict(ids, cancel, live=live)
            cal = calibrate(names, item["kind"], lps)
            return [{"id": item["id"], **cal}]

        eng_info = getattr(self.engine, "info", None) or {}
        engine_can_cache = bool(getattr(self.engine, "batch", 0)) and eng_info.get("prompt_cache", 1) != 0
        prefix_cache_on = os.environ.get("BASALT_VERDICT_PREFIX_CACHE", "1") != "0" and engine_can_cache
        seqs = [ids for _, ids, _, _ in encoded]
        if prefix_cache_on:
            raw_groups = group_verdict_prefixes(seqs)
        else:
            raw_groups = [(list(range(len(encoded))), 0)]
        groups = [
            {"indices": idxs, "next_pos": 0, "prefix_ck": ck, "priming": False}
            for idxs, ck in raw_groups
        ]
        total_tokens = sum(len(s) for s in seqs)

        with self._verdict_cond:
            while len(self._verdict_workers) < n_workers:
                t = threading.Thread(
                    target=self._verdict_worker_loop,
                    name=f"verdict-w{len(self._verdict_workers)}",
                    daemon=True,
                )
                self._verdict_workers.append(t)
                t.start()
            self._verdict_seq += 1
            job = {
                "items": encoded,
                "results": [None] * len(encoded),
                "groups": groups,
                "started_count": 0,
                "done_count": 0,
                "rem_tokens": total_tokens,
                "seq": self._verdict_seq,
                "cancel": cancel,
                "live": live,
                "error": None,
                "done_ev": threading.Event(),
            }
            self._verdict_jobs.append(job)
            self._verdict_cond.notify_all()

        while not job["done_ev"].wait(timeout=0.05):
            if cancel.is_set():
                with self._verdict_cond:
                    if job["done_count"] >= job["started_count"]:
                        if job in self._verdict_jobs:
                            self._verdict_jobs.remove(job)
                        job["done_ev"].set()
                    self._verdict_cond.notify_all()
        if job["error"] is not None:
            raise job["error"]
        return job["results"]

    def _note_text(self, n, piece, st, rate, par) -> None:
        """The raw path's per-piece status note (run() notes parsed events; there are none here)."""
        now = time.time()
        with self.status_lock:
            st.update(generated=n, phase="answering", tail=(st.get("tail", "") + piece)[-40:])
            if st.get("first_token") is None:
                st["first_token"] = now
            if par:
                rate.append((now, n))
