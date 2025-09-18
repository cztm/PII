"""Utility dataclasses and helpers for PII agent."""

from dataclasses import dataclass
from typing import Any, Dict


@dataclass
class EntityHit:
    text: str
    pii_type: str
    start_char: int
    end_char: int
    source_col: str
    row_index: int
    confidence: float

    def to_json(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "pii_type": self.pii_type,
            "start_char": self.start_char,
            "end_char": self.end_char,
            "source_col": self.source_col,
            "row_index": self.row_index,
            "confidence": self.confidence,
        }
