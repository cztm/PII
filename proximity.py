"""Proximity analysis for PII detection."""

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import pandas as pd

from .utils import EntityHit


@dataclass
class ProximityFinding:
    left_text: str
    right_text: str
    inferred: str
    risk: str
    row: int
    column: str

    def to_json(self) -> Dict[str, Any]:
        return {
            "left": self.left_text,
            "right": self.right_text,
            "inferred": self.inferred,
            "risk": self.risk,
            "row": self.row,
            "column": self.column,
        }


class ProximityAnalyzer:
    def __init__(self, window: int = 30) -> None:
        self.window = window

    def analyze_text(self, text: str, row_index: int, column: str, hits: List[EntityHit]) -> List[ProximityFinding]:
        findings: List[ProximityFinding] = []
        spans = [(h.start_char, h.end_char, h) for h in hits if h.source_col == column and h.row_index == row_index]
        spans.sort(key=lambda x: x[0])

        for i, (_, _, a) in enumerate(spans):
            for j in range(i + 1, len(spans)):
                _, _, b = spans[j]
                if abs(a.start_char - b.end_char) <= self.window or abs(b.start_char - a.end_char) <= self.window:
                    inferred, risk = self._infer_risk(a, b)
                    if inferred:
                        findings.append(ProximityFinding(a.text, b.text, inferred, risk, row_index, column))
        return findings

    @staticmethod
    def _infer_risk(a: EntityHit, b: EntityHit) -> Tuple[str, str]:
        pair = {a.pii_type, b.pii_type}
        if {"name", "phone"} <= pair:
            return ("name+phone linkage", "high")
        if {"name", "email"} <= pair:
            return ("name+email linkage", "high")
        if {"ssn", "name"} <= pair:
            return ("name+ssn linkage", "high")
        if {"org", "zip"} <= pair:
            return ("org+zip inference", "medium")
        if {"address", "zip"} <= pair:
            return ("address with zip", "medium")
        if len(pair & {"email", "phone", "zip", "address", "org", "name"}) == 2:
            return ("co-occurrence", "low")
        return ("", "")

    def analyze_dataframe(self, df: pd.DataFrame, text_cols: List[str], hits: List[EntityHit]) -> List[ProximityFinding]:
        findings: List[ProximityFinding] = []
        hits_by_rc: Dict[Tuple[int, str], List[EntityHit]] = {}
        for h in hits:
            hits_by_rc.setdefault((h.row_index, h.source_col), []).append(h)

        for idx, row in df.iterrows():
            for col in text_cols:
                val = str(row.get(col, ""))
                if val and val != "nan":
                    local_hits = hits_by_rc.get((idx, col), [])
                    findings.extend(self.analyze_text(val, idx, col, local_hits))
        return findings
