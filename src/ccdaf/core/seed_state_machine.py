"""
SeedStateMachine
================

Pure-logic layer for the 6-seed selection workflow. No VTK, no PyVista,
no numpy geometry calls. The class is fully unit-testable in isolation.

Responsibilities
----------------
* Enforce SEED_ORDER (LSPV, LIPV, RSPV, RIPV, LAA, MV) strictly.
* Track the next expected seed slot (the queue is derived, never mutated
  by external callers).
* Accept/reject candidate commits:
    - OUT_OF_ORDER     — commit name does not match next expected slot
    - DUPLICATE_VID    — vertex id already used by an earlier seed
    - NO_ACTIVE_SLOT   — state machine is already complete
    - OK               — committed; history snapshot pushed
* Remember the order seeds were placed in; undo removes the most recent
  one. reset() clears every seed.

Working on some seeds only
--------------------------
:meth:`SeedStateMachine.select` names the seeds the user is working on
(all of them by default). The queue, undo and :meth:`clear` then act on
those seeds only, and the others stay where they are. Re-picking the
appendage and one vein of a finished set is: select the two, clear them,
pick them again. A seed that is cleared and not picked again is simply
absent; whether the set can be used that way is the caller's decision
(see :attr:`ccdaf.core.seed_profiles.SeedProfile.optional_names`).

Each seed is stored as its own copy, so the state never shares an array
with the caller.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


SEED_ORDER: Tuple[str, ...] = ("LSPV", "LIPV", "RSPV", "RIPV", "LAA", "MV")
PV_NAMES: Tuple[str, ...] = ("LSPV", "LIPV", "RSPV", "RIPV")


@dataclass
class Seed:
    name: str
    vertex_id: int
    xyz: np.ndarray  # shape (3,), float64


class CommitResult(Enum):
    OK = "ok"
    OUT_OF_ORDER = "out_of_order"
    DUPLICATE_VID = "duplicate_vid"
    NO_ACTIVE_SLOT = "no_active_slot"


class SeedStateMachine:
    """Pure state machine for sequential seed acquisition."""

    def __init__(self, order: Sequence[str] = SEED_ORDER) -> None:
        self._order: Tuple[str, ...] = tuple(order)
        self._seeds: Dict[str, Seed] = {}
        # Names in the order they were placed: what undo walks back.
        self._placed: List[str] = []
        self._selected: Tuple[str, ...] = self._order

    # -- queries --------------------------------------------------------
    @property
    def order(self) -> Tuple[str, ...]:
        return self._order

    @property
    def seeds(self) -> Dict[str, Seed]:
        # Return a shallow copy so external mutation cannot corrupt state.
        return dict(self._seeds)

    @property
    def is_complete(self) -> bool:
        return all(n in self._seeds for n in self._order)

    @property
    def history_depth(self) -> int:
        return len(self._placed)

    @property
    def selected(self) -> Tuple[str, ...]:
        """The seeds being worked on, in canonical order."""
        return self._selected

    @property
    def selection_done(self) -> bool:
        """Every selected seed is placed: nothing left to pick."""
        return self.next_name() is None

    def next_name(self) -> Optional[str]:
        for n in self._selected:
            if n not in self._seeds:
                return n
        return None

    def queue(self) -> List[str]:
        """Selected seeds still to place, in canonical order: derived, never stored."""
        return [n for n in self._selected if n not in self._seeds]

    def committed_names(self) -> List[str]:
        return [n for n in self._order if n in self._seeds]

    # -- mutations ------------------------------------------------------
    def try_commit(self, seed: Seed) -> CommitResult:
        expected = self.next_name()
        if expected is None:
            return CommitResult.NO_ACTIVE_SLOT
        if seed.name != expected:
            return CommitResult.OUT_OF_ORDER
        for existing in self._seeds.values():
            if existing.vertex_id == seed.vertex_id:
                return CommitResult.DUPLICATE_VID

        # A copy: the state must not change when the caller edits its array.
        self._seeds[seed.name] = copy.deepcopy(seed)
        self._placed.append(seed.name)
        return CommitResult.OK

    def select(self, names: Optional[Sequence[str]] = None) -> None:
        """Work on *names* only (``None``: every seed). Unknown names are ignored."""
        wanted = set(self._order if names is None else names)
        self._selected = tuple(n for n in self._order if n in wanted)

    def undo(self) -> Optional[str]:
        """Remove the most recently placed selected seed.

        Returns its name, or ``None`` if no selected seed is placed.
        Seeds outside the selection are never touched.
        """
        for i in range(len(self._placed) - 1, -1, -1):
            name = self._placed[i]
            if name in self._selected:
                del self._placed[i]
                self._seeds.pop(name, None)
                return name
        return None

    def clear(self, names: Optional[Sequence[str]] = None) -> List[str]:
        """Remove the seeds *names* (``None``: the selected ones).

        Returns the names that were placed and are now gone.
        """
        names = self._selected if names is None else names
        gone = [n for n in self._order if n in names and n in self._seeds]
        for n in gone:
            del self._seeds[n]
        self._placed = [n for n in self._placed if n not in gone]
        return gone

    def reset(self) -> None:
        """Remove every seed and select them all again."""
        self._seeds.clear()
        self._placed.clear()
        self._selected = self._order


__all__ = [
    "Seed",
    "SeedStateMachine",
    "CommitResult",
    "SEED_ORDER",
    "PV_NAMES",
]
