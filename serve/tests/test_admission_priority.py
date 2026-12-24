"""Tests for remaining-uncached-token admission priority (Step 2B / PR #3961 concept)."""
import unittest

from serve.engine.process import ProcessEngine
from serve.engine.slots import AdmissionQueue


class AdmissionPriorityTest(unittest.TestCase):
    def _engine(self, n: int = 4) -> ProcessEngine:
        e = ProcessEngine("missing-executable", [], lazy=True)
        e.batch = n
        e.slot_order = list(range(n))
        e.slot_busy = [False] * n
        e.slot_held = [0] * n
        e.slot_used = [0.0] * n
        e.slot_epoch = [0] * n
        e.slot_variant = [None] * n
        e.slot_cancelled = [False] * n
        e.slot_owner = {}
        e.slot_thread = [None] * n
        return e

    def test_fifo_preserved_when_remaining_omitted(self):
        q = AdmissionQueue(starve_s=0.0)
        a = q.join()
        b = q.join()
        c = q.join()
        self.assertTrue(q.may_go(a))
        self.assertFalse(q.may_go(b))
        self.assertFalse(q.may_go(c))
        q.leave(a)
        self.assertTrue(q.may_go(b))

    def test_warm_tail_beats_cold_medium_prompt(self):
        q = AdmissionQueue(starve_s=10.0)
        cold_8k = q.join(remaining=8000, prompt_size=8000, now=100.0)
        warm_200k = q.join(remaining=300, prompt_size=200300, now=100.1)
        self.assertFalse(q.may_go(cold_8k, now=100.5))
        self.assertTrue(q.may_go(warm_200k, now=100.5))
        q.leave(warm_200k)
        self.assertTrue(q.may_go(cold_8k, now=100.5))

    def test_anti_starvation_aging(self):
        q = AdmissionQueue(starve_s=5.0)
        old_big = q.join(remaining=16000, prompt_size=16000, now=10.0)
        new_small = q.join(remaining=200, prompt_size=200, now=14.0)
        self.assertTrue(q.may_go(new_small, now=14.9))
        self.assertFalse(q.may_go(old_big, now=14.9))
        # Once oldest waiter hits starve_s, it goes first.
        self.assertTrue(q.may_go(old_big, now=15.0))
        self.assertFalse(q.may_go(new_small, now=15.0))

    def test_stale_epoch_courtesy_yield(self):
        q = AdmissionQueue(starve_s=10.0)
        w_stale = q.join(remaining=200000, prompt_size=200300, seen_epoch=(0, 0), now=1.0)
        w_cold = q.join(remaining=4000, prompt_size=4000, seen_epoch=(0, 1), now=1.1)
        # While w_stale needs a PMATCH refresh on a newly-freed slot, w_cold yields.
        self.assertFalse(q.may_go(w_cold, now=1.2, stale_check=lambda w: w is w_stale))
        self.assertFalse(q.may_go(w_stale, now=1.2, stale_check=lambda w: w is w_stale))
        # After w_stale refreshes its estimate, normal remaining-token order resumes.
        q.update(w_stale, remaining=300, seen_epoch=(1, 1))
        self.assertTrue(q.may_go(w_stale, now=1.3, stale_check=lambda w: False))
        self.assertFalse(q.may_go(w_cold, now=1.3, stale_check=lambda w: False))

    def test_reusable_prefix_isolation_and_eviction(self):
        e = self._engine(4)
        # Slot 0: owned by sess_a, Base variant, holds 5000 tokens
        e.claim_slot(0, "sess_a", variant=e.request_variant({"derisked": False}))
        e.slot_held[0] = 5000
        # Slot 1: unowned, Verdict variant, holds 4000 tokens
        e.slot_variant[1] = e.request_variant({"verdict": True})
        e.slot_held[1] = 4000
        # Slot 2: unowned, Derisked variant, holds 3000 tokens (busy)
        e.slot_variant[2] = e.request_variant({"derisked": True})
        e.slot_held[2] = 3000
        e.slot_busy[2] = True
        # Slot 3: unowned, Base variant, holds 2000 tokens
        e.slot_variant[3] = e.request_variant({"derisked": False})
        e.slot_held[3] = 2000

        base_var = e.request_variant({"derisked": False})
        derisked_var = e.request_variant({"derisked": True})
        verdict_var = e.request_variant({"verdict": True})

        # sess_a Base matches slot 0 continuation (5000) and slot 3 (2000) -> 5000.
        self.assertEqual(e.reusable_prefix([5000, 4000, 3000, 2000], 6000, "sess_a", variant=base_var), 5000)
        # sess_b Base cannot reuse sess_a's slot 0, Verdict slot 1, or busy slot 2 -> only slot 3 (2000).
        self.assertEqual(e.reusable_prefix([5000, 4000, 3000, 2000], 6000, "sess_b", variant=base_var), 2000)
        # sess_a Derisked cannot reuse Base slot 0 or Base slot 3 or busy slot 2 -> 0.
        self.assertEqual(e.reusable_prefix([5000, 4000, 3000, 2000], 6000, "sess_a", variant=derisked_var), 0)
        # Verdict only matches Verdict slot 1 -> 4000.
        self.assertEqual(e.reusable_prefix([5000, 4000, 3000, 2000], 6000, "sess_b", variant=verdict_var), 4000)
        # Divergent prefix smaller than held and below SHARED_HEAD_MIN (1024) without turn checkpoint -> 0.
        self.assertEqual(e.reusable_prefix([500, 0, 0, 0], 6000, "sess_a", variant=base_var), 0)
        # Same divergent prefix with own turn checkpoint -> 500.
        self.assertEqual(e.reusable_prefix([500, 0, 0, 0], 6000, "sess_a", turns={0}, variant=base_var), 500)
        # _hold(slot, 0) clears cached variant metadata.
        e._hold(3, 0)
        self.assertIsNone(e.slot_variant[3])

        # _hold(slot, 0) followed by completion with variant= restores slot_variant
        # so Base is never credited with Verdict's cached prefix tokens.
        e.claim_slot(1, "sess_v", variant=verdict_var)
        e._hold(1, 0)
        self.assertIsNone(e.slot_variant[1])
        e._hold(1, 4000, variant=verdict_var)
        self.assertEqual(e.slot_variant[1], verdict_var)
        self.assertEqual(e.reusable_prefix([0, 4000, 0, 0], 6000, "sess_v", variant=base_var), 0)
        self.assertEqual(e.reusable_prefix([0, 4000, 0, 0], 6000, "sess_v", variant=e.request_variant({})), 0)
        self.assertEqual(e.reusable_prefix([0, 4000, 0, 0], 6000, "sess_v", variant=verdict_var), 4000)

        # Omitted derisked ({}) resolves to Base and is incompatible with Derisked.
        self.assertFalse(e.variant_compatible(e.request_variant({}), derisked_var))
        self.assertTrue(e.variant_compatible(e.request_variant({}), e.request_variant({"derisked": False})))
        e.claim_slot(2, "sess_d", variant=derisked_var)
        e._hold(2, 3000, variant=derisked_var)
        e.slot_busy[2] = False
        self.assertEqual(e.reusable_prefix([0, 0, 3000, 0], 6000, "sess_d", variant=e.request_variant({})), 0)
        self.assertEqual(e.reusable_prefix([0, 0, 3000, 0], 6000, "sess_d", variant=derisked_var), 3000)

    def test_pick_slot_respects_variant_compatibility(self):
        e = ProcessEngine("unused", [], lazy=True)
        e.batch = 4
        e.slot_order = [0, 1, 2, 3]
        e.slot_busy = [False, False, False, False]
        e.slot_held = [9000, 8000, 0, 0]
        e.slot_used = [1, 2, 3, 4]
        e.slot_owner = {}
        e.slot_variant = [
            e.request_variant({"derisked": True}),
            e.request_variant({"derisked": False}),
            None,
            None,
        ]
        base_var = e.request_variant({"derisked": False})
        derisked_var = e.request_variant({"derisked": True})
        self.assertEqual(e.pick_slot([9000, 8000, 0, 0], 10000, variant=base_var), 1)
        self.assertEqual(e.pick_slot([9000, 8000, 0, 0], 10000, variant=derisked_var), 0)
        self.assertIsNone(e.slot_choice_note(1, [9000, 8000, 0, 0], 10000, variant=base_var))
        self.assertEqual(e.pick_slot([9000, 0, 0, 0], 10000, prefer=0, variant=base_var), 2)

    def test_initial_rem_size_credits_available_prefix_flight(self):
        from types import SimpleNamespace
        import threading
        e = ProcessEngine("unused", [], lazy=True)
        e.batch = 2
        e.gen = 1
        e.slot_order = [0, 1]
        e.slot_busy = [True, False]
        e.slot_held = [0, 0]
        e.slot_used = [1, 2]
        e.slot_epoch = [0, 0]
        e.slot_owner = {}
        e.slot_variant = [None, None]
        e.info = {"prefix_min": 2048}
        e.alive = lambda: True
        flight = SimpleNamespace(born=1, available=9000)
        seen = {}
        e._hold_prompt = lambda ids, emb=None, expected_gen=None: (1, len(ids), 1)
        e._begin_prefix = lambda ids, emb, sampling, session, pin, expected_gen=None: ({"handle": 1, "gen": 1, "flight": flight}, len(ids))
        e._wait_prefix = lambda fl, cancel: (yield from ()) or True
        e._prefix_release = lambda held: None
        e._free_prompt = lambda held: None
        e._release_control = lambda: None
        e._meet = lambda h, g: ([0, 0], set())

        def capture_take(cancel, rem, held, *args, **kwargs):
            seen["rem"] = rem
            if False:
                yield None
            return False

        e._take_prefix_control = capture_take
        list(e._generate_batched([1] * 10000, {"handle": 1, "gen": 1, "flight": flight}, 10000, 16, {}, threading.Event(), None, None, None))
        self.assertEqual(seen.get("rem"), 1000)


if __name__ == "__main__":
    unittest.main()
