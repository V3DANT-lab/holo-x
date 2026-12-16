"""Gesture recognition with temporal smoothing and cooldown.

The raw per-frame gesture is voted on over a short rolling window and a
gesture is only "committed" once it has been stable for enough frames and
the cooldown has elapsed. This prevents flicker between similar gestures.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional

from holo.geometry import distance, midpoint
from holo.tracker import HandData

import config

# ---------------------------------------------------------------------------
# Gesture catalogue
# ---------------------------------------------------------------------------
GESTURE_OPEN_PALM = "Open Palm"
GESTURE_FIST = "Fist"
GESTURE_THUMBS_UP = "Thumbs Up"
GESTURE_PEACE = "Peace"
GESTURE_POINT = "Pointing"
GESTURE_OK = "OK Sign"
GESTURE_PINCH = "Pinch"
GESTURE_THREE_FINGER = "Three Finger"
GESTURE_NONE = "None"

ALL_GESTURES = [
    GESTURE_OPEN_PALM,
    GESTURE_FIST,
    GESTURE_THUMBS_UP,
    GESTURE_PEACE,
    GESTURE_POINT,
    GESTURE_OK,
    GESTURE_PINCH,
    GESTURE_THREE_FINGER,
    GESTURE_NONE,
]


@dataclass
class GestureResult:
    """Outcome of gesture recognition for a single hand."""

    name: str                 # committed (smoothed) gesture
    raw: str                  # this-frame raw guess
    confidence: float         # 0..1, fraction of agreeing votes in the window
    last_change: float        # timestamp of the last committed change


class GestureRecognizer:
    """Stateful per-hand gesture recogniser.

    One instance should be kept per tracked hand. Because the number of
    hands can change between frames, the :meth:`recognize` method accepts
    a *hand_id* so multiple histories can coexist in a single instance.
    """

    def __init__(self) -> None:
        self._cooldown = config.GESTURE_COOLDOWN
        self._window = config.GESTURE_VOTE_WINDOW
        self._histories: dict = {}   # hand_id -> deque[str]
        self._committed: dict = {}   # hand_id -> GestureResult

    # -- public API ---------------------------------------------------------

    def recognize(self, hand: HandData, hand_id: str = "default") -> GestureResult:
        """Return the committed gesture for *hand*.

        *hand_id* lets a single instance track several hands in parallel
        without their histories interfering.
        """
        raw = self._classify(hand)
        history = self._histories.setdefault(hand_id, deque(maxlen=self._window))
        history.append(raw)

        voted = _majority_vote(list(history))
        committed_result = self._committed.get(hand_id)
        now = time.monotonic()

        if committed_result is None:
            committed_result = GestureResult(
                name=voted.name,
                raw=raw,
                confidence=voted.confidence,
                last_change=now,
            )
            self._committed[hand_id] = committed_result
            return committed_result

        committed_result.raw = raw

        # Only switch the committed gesture if the voted gesture is
        # different AND the cooldown has elapsed since the last change.
        if voted.name != committed_result.name:
            if (now - committed_result.last_change) >= self._cooldown:
                committed_result.name = voted.name
                committed_result.last_change = now
        committed_result.confidence = voted.confidence
        return committed_result

    def reset(self, hand_id: Optional[str] = None) -> None:
        """Drop history for one hand (or all hands when *hand_id* is None)."""
        if hand_id is None:
            self._histories.clear()
            self._committed.clear()
        else:
            self._histories.pop(hand_id, None)
            self._committed.pop(hand_id, None)

    # -- classification -----------------------------------------------------

    @staticmethod
    def _classify(hand: HandData) -> str:
        ext = hand.finger_extended
        n_extended = sum(ext)
        palm = hand.palm_size

        # Pinch / OK rely on thumb-index tip distance.
        thumb_index_tip_dist = distance(hand.thumb_tip, hand.fingertips[1])
        pinching = thumb_index_tip_dist < palm * 0.35

        # Discriminator between a true pinch (loop formed away from the
        # palm) and a fist where the curled thumb happens to graze the
        # index tip: in a pinch the thumb-index meeting point sits well
        # away from the wrist; in a fist it is huddled near the palm.
        meet = midpoint(hand.thumb_tip, hand.fingertips[1])
        meet_to_wrist = distance(meet, hand.wrist)
        pinch_loop_out = meet_to_wrist > palm * 1.2

        middle_ring_pinky_up = ext[2] and ext[3] and ext[4]

        # --- Fist: nothing extended (checked BEFORE pinch so a tightly ---
        # --- curled hand is never misread as a pinch) -------------------
        if n_extended == 0 and not (pinching and pinch_loop_out):
            return GESTURE_FIST

        # --- Pinch: thumb+index touch away from palm, others folded -----
        if pinching and pinch_loop_out and not ext[2] and not ext[3] and not ext[4]:
            return GESTURE_PINCH

        # --- OK sign: thumb+index touch, middle/ring/pinky extended -----
        if pinching and middle_ring_pinky_up:
            return GESTURE_OK

        # --- Open palm: all five extended --------------------------------
        if n_extended == 5 and hand.spread > 1.1:
            return GESTURE_OPEN_PALM

        # --- Thumbs up: only thumb extended and pointing upward ---------
        if ext[0] and not ext[1] and not ext[2] and not ext[3] and not ext[4]:
            # "Up" in image coords means small y; thumb tip above wrist.
            if hand.thumb_tip[1] < hand.wrist[1] - palm * 0.3:
                return GESTURE_THUMBS_UP

        # --- Peace: index + middle extended, ring + pinky folded --------
        if ext[1] and ext[2] and not ext[3] and not ext[4]:
            return GESTURE_PEACE

        # --- Three finger: index + middle + ring, pinky folded ----------
        if ext[1] and ext[2] and ext[3] and not ext[4]:
            return GESTURE_THREE_FINGER

        # --- Pointing: only index extended ------------------------------
        if ext[1] and not ext[2] and not ext[3] and not ext[4]:
            return GESTURE_POINT

        return GESTURE_NONE


# ---------------------------------------------------------------------------
# Voting
# ---------------------------------------------------------------------------

@dataclass
class _VoteResult:
    name: str
    confidence: float


def _majority_vote(items: List[str]) -> _VoteResult:
    """Return the most common gesture and its fraction of the votes."""
    if not items:
        return _VoteResult(GESTURE_NONE, 0.0)
    counts: dict = {}
    for it in items:
        counts[it] = counts.get(it, 0) + 1
    name, count = max(counts.items(), key=lambda kv: kv[1])
    return _VoteResult(name, count / len(items))
