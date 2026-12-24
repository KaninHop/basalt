"""Admission to the batch slots among eligible requests (remaining uncached tokens with aging)."""
from __future__ import annotations

import itertools
import os
import time
from collections.abc import Set


def _default_starve_s() -> float:
    raw = os.environ.get("BASALT_ADMIT_STARVE_S", "10.0")
    try:
        return max(0.0, float(raw))
    except ValueError:
        return 10.0


class Waiter:
    __slots__ = ("ticket", "pinned_session", "remaining", "enqueued_at", "prompt_size", "session", "variant", "seen_epoch")

    def __init__(self, ticket: int, pinned_session: str | None, remaining: int | None = None,
                 enqueued_at: float | None = None, prompt_size: int | None = None,
                 session: str | None = None, variant=None, seen_epoch: tuple[int, ...] | None = None):
        self.ticket = ticket
        self.pinned_session = pinned_session
        self.remaining = remaining
        self.enqueued_at = time.monotonic() if enqueued_at is None else float(enqueued_at)
        self.prompt_size = prompt_size
        self.session = session
        self.variant = variant
        self.seen_epoch = seen_epoch


class RoomWaiter:
    """A request's place in the line for KV room: `arrival` orders it, `ends` is the slot-end count when it last asked."""
    __slots__ = ("arrival", "ends")

    def __init__(self, arrival: int):
        self.arrival, self.ends = arrival, None


class AdmissionQueue:
    """Eligible waiters are ordered by remaining uncached prompt tokens with anti-starvation aging.
    Waiters without a remaining-token estimate fall back to FIFO. All calls are made under the caller's lock."""

    def __init__(self, starve_s: float | None = None):
        self.waiters, self._tickets = [], itertools.count()
        self.room, self._arrivals = [], itertools.count()
        self.starve_s = _default_starve_s() if starve_s is None else max(0.0, float(starve_s))

    def join(self, pinned_session: str | None = None, *, remaining: int | None = None,
             prompt_size: int | None = None, session: str | None = None, variant=None,
             seen_epoch: tuple[int, ...] | None = None, now: float | None = None) -> Waiter:
        w = Waiter(next(self._tickets), pinned_session, remaining=remaining, enqueued_at=now,
                   prompt_size=prompt_size, session=session, variant=variant, seen_epoch=seen_epoch)
        self.waiters.append(w)
        return w

    def update(self, w: Waiter, *, remaining: int | None = None,
               seen_epoch: tuple[int, ...] | None = None) -> None:
        if remaining is not None:
            w.remaining = remaining
        if seen_epoch is not None:
            w.seen_epoch = seen_epoch

    def leave(self, w: Waiter) -> None:
        if w in self.waiters:
            self.waiters.remove(w)

    def may_go(self, w: Waiter, busy_sessions: Set[str] = frozenset(), *,
               now: float | None = None, stale_check=None) -> bool:
        """Waiters pinned to a busy session keep their place without blocking free slots."""
        if not self.waiters:
            return True
        elig = [waiter for waiter in self.waiters if waiter.pinned_session not in busy_sessions]
        if not elig or w not in elig:
            return False
        if all(waiter.remaining is None for waiter in elig):
            return elig[0] is w
        oldest = elig[0]
        t_now = time.monotonic() if now is None else float(now)
        if self.starve_s > 0.0 and (t_now - oldest.enqueued_at) >= self.starve_s:
            return oldest is w
        if stale_check is not None and any(waiter is not w and stale_check(waiter) for waiter in elig):
            return False
        best = min(elig, key=lambda waiter: (waiter.remaining if waiter.remaining is not None else float("inf"),
                                             waiter.ticket))
        return best is w

    def arrive(self) -> RoomWaiter:
        """A request's place for KV room, fixed for its life: older requests are served first."""
        return RoomWaiter(next(self._arrivals))

    def _room_enter(self, w: RoomWaiter) -> None:
        if w not in self.room:
            self.room.append(w)
            self.room.sort(key=lambda x: x.arrival)

    def room_may_ask(self, w: RoomWaiter, ends: int, idle: bool) -> bool:
        """Whether `w` may ask the engine for room now. With nobody waiting for room any request may; once one waits,
        only the oldest asks, and only after a slot ended since its last ask (or when no slot runs)."""
        if not self.room:
            return True
        self._room_enter(w)
        return self.room[0] is w and (w.ends is None or w.ends != ends or idle)

    def room_refused(self, w: RoomWaiter, ends: int) -> None:
        """The engine had no room for `w`: it keeps its place and asks again after the next slot end."""
        self._room_enter(w)
        w.ends = ends

    def room_leave(self, w: RoomWaiter) -> None:
        """`w` was admitted, or gave up; the next oldest asks at once."""
        if w not in self.room:
            return
        head = self.room[0] is w
        self.room.remove(w)
        if head and self.room:
            self.room[0].ends = None

    def __len__(self) -> int:
        return len(self.waiters)
