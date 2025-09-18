"""NER module for PII detection."""

import logging
import re
from typing import List, Optional

import pandas as pd

try:
    import spacy
    from spacy.language import Language
    from spacy.tokens import Doc
except Exception:
    spacy = None
    Language = None
    Doc = None

from .utils import EntityHit

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"\b(?:\+?1[ -]?)?(?:\(?\d{3}\)?[ -]?)?\d{3}[ -]?\d{4}\b")
SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
ZIP_RE = re.compile(r"\b\d{5}(?:-\d{4})?\b")


class PIINERDetector:
    """Detects PII using spaCy + regex."""

    def __init__(self, spacy_model: str = "en_core_web_sm") -> None:
        self.spacy_model_name = spacy_model
        self.nlp: Optional[Language] = None
        self._ensure_model()

    def _ensure_model(self) -> None:
        if spacy is None:
            logging.warning("spaCy not installed; only regex will run.")
            self.nlp = None
            return
        try:
            self.nlp = spacy.load(self.spacy_model_name)
        except Exception as exc:
            logging.warning("spaCy model unavailable (%s). Using blank.", exc)
            self.nlp = spacy.blank("en")
            if "sentencizer" not in self.nlp.pipe_names:
                self.nlp.add_pipe("sentencizer")

    def _regex_scan(self, text: str) -> List[EntityHit]:
        hits: List[EntityHit] = []
        for m in EMAIL_RE.finditer(text):
            hits.append(EntityHit(m.group(), "email", m.start(), m.end(), "", -1, 0.95))
        for m in PHONE_RE.finditer(text):
            hits.append(EntityHit(m.group(), "phone", m.start(), m.end(), "", -1, 0.9))
        for m in SSN_RE.finditer(text):
            hits.append(EntityHit(m.group(), "ssn", m.start(), m.end(), "", -1, 0.98))
        for m in ZIP_RE.finditer(text):
            hits.append(EntityHit(m.group(), "zip", m.start(), m.end(), "", -1, 0.7))
        return hits

    def detect_text(self, text: str, row_index: int, source_col: str) -> List[EntityHit]:
        hits = self._regex_scan(text)
        if self.nlp:
            doc: Doc = self.nlp(text)
            for ent in getattr(doc, "ents", []):
                label = ent.label_
                if label in ("PERSON", "GPE", "LOC", "ORG"):
                    mapped = {
                        "PERSON": "name",
                        "GPE": "address",
                        "LOC": "address",
                        "ORG": "org",
                    }[label]
                    conf = 0.8 if label == "PERSON" else 0.6
                    hits.append(EntityHit(ent.text, mapped, ent.start_char, ent.end_char, source_col, row_index, conf))
        for h in hits:
            if h.source_col == "":
                h.source_col = source_col
                h.row_index = row_index
        return hits

    def detect_dataframe(self, df: pd.DataFrame, text_cols: List[str]) -> List[EntityHit]:
        all_hits: List[EntityHit] = []
        for idx, row in df.iterrows():
            for col in text_cols:
                val = str(row.get(col, ""))
                if val and val != "nan":
                    all_hits.extend(self.detect_text(val, idx, col))
        return all_hits
