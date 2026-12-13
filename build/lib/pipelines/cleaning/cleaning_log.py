"""Audit trail for every cleaning rule applied.

Each call to :meth:`CleaningLog.record` appends one row describing the rule,
the dataset it touched and how many rows were affected. The log is written to
``logs/cleaning_log.csv`` so a reviewer can see exactly what was changed and why.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class CleaningEntry:
    """One applied cleaning rule."""

    run_id: str
    timestamp_utc: str
    dataset: str
    rule_id: str
    action: str
    description: str
    rows_affected: int


@dataclass
class CleaningLog:
    """Collects :class:`CleaningEntry` rows during a pipeline run."""

    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    entries: list[CleaningEntry] = field(default_factory=list)

    def record(self, dataset: str, rule_id: str, action: str, description: str, rows_affected: int) -> None:
        """Record that ``rule_id`` changed/removed ``rows_affected`` rows of ``dataset``."""
        entry = CleaningEntry(
            run_id=self.run_id,
            timestamp_utc=datetime.now(UTC).isoformat(timespec="seconds"),
            dataset=dataset,
            rule_id=rule_id,
            action=action,
            description=description,
            rows_affected=int(rows_affected),
        )
        self.entries.append(entry)
        log.info("[%s] %s: %s (%d rows)", dataset, rule_id, description, rows_affected)

    def to_frame(self) -> pd.DataFrame:
        """Return all entries as a DataFrame."""
        return pd.DataFrame([asdict(e) for e in self.entries])

    def write(self, file: Path) -> None:
        """Append this run's entries to a CSV file (header written once)."""
        file.parent.mkdir(parents=True, exist_ok=True)
        frame = self.to_frame()
        frame.to_csv(file, mode="a", header=not file.exists(), index=False)
