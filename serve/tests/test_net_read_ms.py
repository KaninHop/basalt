"""The net prompt read (issue #2677): a run's DONE carries its read time from the RESUME to the read's end, without
the restore's time. The server sums it over a request's engine runs and pairs it with the newly read tokens; a run of
an older engine, whose line carries no read time, leaves the figures out and sums only what was reported."""
from __future__ import annotations

import threading
import unittest

from serve.engine.process import ProcessEngine
from serve.service_core import request_timings


def engine(batch: int = 0) -> ProcessEngine:
    e = ProcessEngine("missing-executable", [], lazy=True)
    e.batch = batch
    return e


class OneDone(unittest.TestCase):
    """A request of one engine run: its DONE's read time is its own."""

    def test_read_ms_reaches_last_and_timings(self):
        e = engine()
        e._parse_done("DONE 4 20 40.0 30.0 stop 0 0 0 0 0 0 0 0.0 20 0 2 12.5")
        self.assertEqual(e.last["read_ms"], 12.5)
        self.assertEqual(e.net_read, (12.5, 20))
        self.assertEqual(e.read_ms, 40.0)                       # the summed prompt_ms, as before
        t = request_timings(20, 4, e.last)
        self.assertEqual(t["read_ms"], 12.5)
        self.assertEqual(t["read_per_second"], round(20 / 0.0125, 1))   # 20 newly read tokens over 12.5 ms
        # the figures an existing consumer reads are as they were
        self.assertEqual(t["prompt_ms"], 40.0)
        self.assertEqual(t["prompt_per_second"], round(20 / 0.040, 1))

    def test_the_rate_counts_newly_read_tokens_only(self):
        e = engine()
        e._parse_done("DONE 4 20 40.0 30.0 stop 0 0 12 0 0 0 0 0.0 8 0 2 10.0")
        t = request_timings(20, 4, e.last)
        self.assertEqual(t["cache_n"], 12)
        self.assertEqual(t["prompt_n"], 8)
        self.assertEqual(t["read_per_second"], round(8 / 0.010, 1))    # the 8 read tokens, not the 20


class YieldedResumed(unittest.TestCase):
    """A read that gave way and went on in another run: every run's read time sums over the request."""

    def test_runs_sum_over_the_request(self):
        e = engine()
        last0 = e.last
        carry = [0, 0, 0]
        first = []
        # run 1: the read gives way (cancel), 400 of the 800 tokens read, 250.0 ms of net read
        e._parse_done("DONE 0 800 300.0 0.0 cancel 0 0 100 0 0 0 0 0.0 400 0 0 250.0")
        e._carry_run(carry, first, last0, False)
        # The resumed run reads some tokens again after restoring an earlier position.
        e._parse_done("DONE 3 800 120.0 20.0 stop 0 0 450 0 0 0 0 0.0 350 0 1 80.0")
        e._carry_run(carry, first, last0, True)
        self.assertEqual(e.net_read, (330.0, 750))
        self.assertEqual(e.read_ms, 420.0)                       # the summed prompt_ms, as before
        self.assertEqual(e.last["read_ms"], 330.0)               # the sum, not the last run's alone
        self.assertEqual(e.last["prompt_ms"], 420.0)
        self.assertEqual(e.last["reused"], 100)                  # the first run's reuse, as before
        t = request_timings(800, 3, e.last)
        self.assertEqual(t["read_ms"], 330.0)
        self.assertEqual(t["prompt_n"], 700)
        self.assertEqual(t["read_per_second"], round(750 / 0.330, 1))

    def test_batch_threads_keep_their_own_sum(self):
        e = engine(batch=2)
        e.net_read = (5.0, 9)
        seen = []

        def other():
            seen.append(e.net_read)

        t = threading.Thread(target=other)
        t.start()
        t.join()
        self.assertEqual(seen, [None])
        self.assertEqual(e.net_read, (5.0, 9))


class OlderEngine(unittest.TestCase):
    """A DONE line of an older engine carries no read time: no figure appears, and none is invented."""

    def test_a_line_without_read_ms_leaves_the_figures_out(self):
        e = engine()
        e._parse_done("DONE 4 20 40.0 30.0 stop 0 0 0 0 0 0 0 0.0 20 0 2")   # 17 fields: no read time
        self.assertNotIn("read_ms", e.last)
        self.assertIsNone(e.net_read)
        t = request_timings(20, 4, e.last)
        self.assertNotIn("read_ms", t)
        self.assertNotIn("read_per_second", t)
        self.assertEqual(t["prompt_ms"], 40.0)                       # the older engine's figures are as they were

    def test_mixed_records_sum_what_was_reported(self):
        e = engine()
        last0 = e.last
        carry = [0, 0, 0]
        first = []
        # run 1 of an older engine (no read time), run 2 of the new one
        e._parse_done("DONE 0 800 300.0 0.0 cancel 0 0 100 0 0 0 0 0.0 400 0 0")
        e._carry_run(carry, first, last0, False)
        e._parse_done("DONE 3 800 120.0 20.0 stop 0 0 500 0 0 0 0 0.0 300 0 1 80.0")
        e._carry_run(carry, first, last0, True)
        self.assertEqual(e.net_read, (80.0, 300))
        self.assertEqual(e.last["read_ms"], 80.0)
        self.assertEqual(e.last["prompt_ms"], 420.0)                # prompt_ms sums over both runs, as before
        self.assertEqual(request_timings(800, 3, e.last)["read_per_second"], 3750.0)

    def test_a_reported_zero_survives_a_later_record_without_timing(self):
        e = engine()
        last0, carry, first = e.last, [0, 0, 0], []
        e._parse_done("DONE 0 800 300.0 0.0 cancel 0 0 100 0 0 0 0 0.0 0 0 0 0.0")
        e._carry_run(carry, first, last0, False)
        e._parse_done("DONE 3 800 120.0 20.0 stop 0 0 100 0 0 0 0 0.0 700 0 1")
        e._carry_run(carry, first, last0, True)
        timing = request_timings(800, 3, e.last)
        self.assertEqual(timing["read_ms"], 0.0)
        self.assertIsNone(timing["read_per_second"])


class EmptyRead(unittest.TestCase):
    """A read with no tokens in it (the prompt fully reused, or a zero-time read): a time, but never a rate."""

    def test_no_tokens_read_gives_no_rate(self):
        e = engine()
        e._parse_done("DONE 4 20 40.0 30.0 stop 0 0 20 0 0 0 0 0.0 0 0 1 0.0")
        t = request_timings(20, 4, e.last)
        self.assertEqual(t["read_ms"], 0.0)
        self.assertIsNone(t["read_per_second"])
        self.assertEqual(t["prompt_n"], 0)

    def test_a_zero_time_gives_no_rate(self):
        e = engine()
        e._parse_done("DONE 4 20 40.0 30.0 stop 0 0 0 0 0 0 0 0.0 20 0 1 0.0")
        t = request_timings(20, 4, e.last)
        self.assertEqual(t["read_ms"], 0.0)
        self.assertIsNone(t["read_per_second"])
        self.assertEqual(t["prompt_n"], 20)


class DeferredBatchRead(unittest.TestCase):
    """A deferred ragged batch prefill: DONE reports pre-admit work only; BDONE carries the slot's deferred timing."""

    def test_deferred_bdone_accumulates_prompt_and_net_read_ms(self):
        e = engine(batch=4)
        e.read_ms = 0.0
        e.net_read = None
        last0 = e.last
        carry, first = [0, 0, 0], []
        # DONE before deferred prefill runs: 1.0 ms setup, 0 tokens read, 0.0 ms net read
        e._parse_done("DONE 0 80000 1.0 0.0 length 0 0 0 0 0 0 0 0.0 0 0 0 0.0")
        e._carry_run(carry, first, last0, False)
        # BDONE after deferred prefill finishes: 12000.0 ms prompt, 11950.0 ms net read, 80000 tokens
        e._bdone_last("BDONE 0 64 stop 450.0 30 60 12 100 200 10 0 12000.0 11950.0 80000".split())
        e._carry_run(carry, first, last0, True)
        self.assertEqual(e.read_ms, 12001.0)
        self.assertEqual(e.net_read, (11950.0, 80000))
        self.assertEqual(e.last["prompt_ms"], 12001.0)
        self.assertEqual(e.last["read_ms"], 11950.0)
        self.assertEqual(e.last["read_n"], 80000)
        self.assertEqual(e.last["prompt_read"], 80000)
        t = request_timings(80000, 64, e.last)
        self.assertEqual(t["prompt_ms"], 12001.0)
        self.assertEqual(t["prompt_per_second"], round(80000 / 12.001, 1))
        self.assertEqual(t["read_ms"], 11950.0)
        self.assertEqual(t["read_per_second"], round(80000 / 11.950, 1))

    def test_yielded_solo_then_deferred_batch_sums_both_runs(self):
        e = engine(batch=4)
        e.read_ms = 0.0
        e.net_read = None
        last0 = e.last
        carry, first = [0, 0, 0], []
        # run 1: yielded solo read (40000 tokens in 6000 ms, net 5900 ms, reused 1000)
        e._parse_done("DONE 0 80000 6000.0 0.0 cancel 0 0 1000 0 0 0 0 0.0 40000 0 0 5900.0")
        e._carry_run(carry, first, last0, False)
        # run 2: resumed into deferred batch admission (pre-admit 0 read, 2.0 ms setup)
        e._parse_done("DONE 0 80000 2.0 0.0 length 0 0 41000 0 0 0 0 0.0 0 0 0 0.0")
        e._carry_run(carry, first, last0, False)
        e._bdone_last("BDONE 0 50 stop 300.0 20 40 10 50 100 5 0 6500.0 6400.0 39000".split())
        e._carry_run(carry, first, last0, True)
        self.assertEqual(e.read_ms, 12502.0)
        self.assertEqual(e.net_read, (12300.0, 79000))
        self.assertEqual(e.last["reused"], 1000)
        self.assertEqual(e.last["prompt_ms"], 12502.0)
        self.assertEqual(e.last["read_ms"], 12300.0)
        self.assertEqual(e.last["read_n"], 79000)

    def test_legacy_bdone_without_deferred_fields_unchanged(self):
        e = engine(batch=4)
        e.read_ms = 0.0
        e.net_read = None
        e._parse_done("DONE 1 1000 200.0 10.0 length 0 0 0 0 0 0 0 0.0 1000 0 1 190.0")
        e._bdone_last("BDONE 0 30 stop 90.0 10 20 5 50 100 5 0".split())
        self.assertEqual(e.read_ms, 200.0)
        self.assertEqual(e.net_read, (190.0, 1000))
        self.assertEqual(e.last["prompt_ms"], 200.0)
        self.assertEqual(e.last["read_ms"], 190.0)
        self.assertEqual(e.last["prompt_read"], 1000)

    def test_bpl_counts_as_slot_progress(self):
        from serve.engine.process_control import slot_progress
        self.assertTrue(slot_progress("BPL 0 4096 8192 600 6800.0"))
        self.assertFalse(slot_progress("BPL 0 4096"))


if __name__ == "__main__":
    unittest.main()
