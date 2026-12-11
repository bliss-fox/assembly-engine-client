"""L0 Software Transactional Memory (STM) Atomic State Machine with Crash-Recovery Checkpoint.

Every mutating assembly operation executes inside an atomic transaction:
- On success: commits an immutable serialized snapshot, advances revision, clears redo stack,
  and atomically flushes the crash-recovery checkpoint file.
- On exception: rolls back cleanly to the last committed snapshot with zero partial state mutation.
- On sidecar crash & 0.2s auto-restart: restores the exact last committed AssemblyDocument snapshot.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import json
import os
from pathlib import Path
import time
from typing import Any, Callable, TypeVar

from ..domain.scene_graph import AssemblyDocument

T = TypeVar("T")


@dataclass(frozen=True)
class TransactionEntry:
    tx_id: int
    revision: int
    label: str
    timestamp: float
    snapshot: dict[str, Any]

    def summary(self) -> dict[str, Any]:
        return {
            "tx_id": self.tx_id,
            "revision": self.revision,
            "label": self.label,
            "timestamp": self.timestamp,
        }


class STMManager:
    """Atomic transactional history manager with undo/redo and atomic disk checkpoint."""

    def __init__(
        self,
        initial_doc: AssemblyDocument | None = None,
        *,
        checkpoint_path: str | Path | None = None,
        max_history: int = 128,
    ) -> None:
        self._checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self._max_history = max_history
        self._tx_seq = 0
        self._doc = initial_doc or AssemblyDocument()
        self._undo_stack: list[TransactionEntry] = []
        self._redo_stack: list[TransactionEntry] = []

        # Record initial baseline snapshot
        self._push_snapshot("Initialize Workspace", persist=False)

    @property
    def document(self) -> AssemblyDocument:
        return self._doc

    @property
    def can_undo(self) -> bool:
        return len(self._undo_stack) > 1

    @property
    def can_redo(self) -> bool:
        return len(self._redo_stack) > 0

    def history_info(self) -> dict[str, Any]:
        return {
            "current_revision": self._doc.revision,
            "can_undo": self.can_undo,
            "can_redo": self.can_redo,
            "undo_depth": len(self._undo_stack) - 1,
            "redo_depth": len(self._redo_stack),
            "entries": [e.summary() for e in self._undo_stack[-32:]],
        }

    def execute_atomic(self, label: str, fn: Callable[[AssemblyDocument], T]) -> T:
        """Execute `fn(working_doc)` atomically; rollback completely on any exception."""
        working_doc = AssemblyDocument.from_dict(deepcopy(self._doc.to_dict()))
        try:
            result = fn(working_doc)
        except Exception:
            # Complete rollback — self._doc remains untouched!
            raise
        working_doc.revision = self._doc.revision + 1
        self._doc = working_doc
        self._redo_stack.clear()
        self._push_snapshot(label, persist=True)
        return result

    def undo(self) -> AssemblyDocument:
        if not self.can_undo:
            raise ValueError("Nothing to undo")
        current = self._undo_stack.pop()
        self._redo_stack.append(current)
        prev = self._undo_stack[-1]
        self._doc = AssemblyDocument.from_dict(deepcopy(prev.snapshot))
        self._persist_checkpoint()
        return self._doc

    def redo(self) -> AssemblyDocument:
        if not self.can_redo:
            raise ValueError("Nothing to redo")
        nxt = self._redo_stack.pop()
        self._undo_stack.append(nxt)
        self._doc = AssemblyDocument.from_dict(deepcopy(nxt.snapshot))
        self._persist_checkpoint()
        return self._doc

    def restore_from_checkpoint(self) -> bool:
        """Recover the last committed STM snapshot after a sidecar crash/restart."""
        if not self._checkpoint_path or not self._checkpoint_path.exists():
            return False
        raw = json.loads(self._checkpoint_path.read_text(encoding="utf-8"))
        doc_dict = raw.get("document")
        if not isinstance(doc_dict, dict):
            return False
        self._doc = AssemblyDocument.from_dict(doc_dict)
        self._undo_stack.clear()
        self._redo_stack.clear()
        self._push_snapshot("Recovered STM Checkpoint", persist=False)
        return True

    def _push_snapshot(self, label: str, *, persist: bool) -> None:
        self._tx_seq += 1
        entry = TransactionEntry(
            tx_id=self._tx_seq,
            revision=self._doc.revision,
            label=label,
            timestamp=time.time(),
            snapshot=deepcopy(self._doc.to_dict()),
        )
        self._undo_stack.append(entry)
        if len(self._undo_stack) > self._max_history:
            self._undo_stack.pop(0)
        if persist:
            self._persist_checkpoint()

    def _persist_checkpoint(self) -> None:
        if not self._checkpoint_path:
            return
        self._checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 1,
            "saved_at": time.time(),
            "revision": self._doc.revision,
            "document": self._doc.to_dict(),
        }
        tmp_path = self._checkpoint_path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_path, self._checkpoint_path)
