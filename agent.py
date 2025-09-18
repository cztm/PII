"""Main workflow agent combining NER, Proximity, Graph analysis."""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from .ner import PIINERDetector
from .proximity import ProximityAnalyzer
from .graph import PIIGraphBuilder
from .utils import EntityHit


class PIIWorkflowAgent:
    def __init__(self, input_csv: Path, output_masked_csv: Path, output_report_json: Path, text_cols: List[str], window: int = 30):
        self.input_csv = Path(input_csv)
        self.output_masked_csv = Path(output_masked_csv)
        self.output_report_json = Path(output_report_json)
        self.text_cols = text_cols
        self.window = window

        self.ner = PIINERDetector()
        self.prox = ProximityAnalyzer(window=window)
        self.graph = PIIGraphBuilder()

    def run(self) -> Dict[str, Any]:
        if not self.input_csv.exists():
            raise FileNotFoundError(f"CSV not found: {self.input_csv}")

        df = pd.read_csv(self.input_csv)

        # Step 1: NER
        hits = self.ner.detect_dataframe(df, self.text_cols)

        # Step 2: Proximity Analysis
        prox_findings = self.prox.analyze_dataframe(df, self.text_cols, hits)

        # Step 3: Graph Analysis
        self.graph.build_from_hits(hits, self.window)
        graph_result = self.graph.analyze()

        # Step 4: Mask PII in DataFrame
        masked_df = self._mask_dataframe(df, hits)
        masked_df.to_csv(self.output_masked_csv, index=False)

        # Step 5: Save JSON Report
        report = {
            "hits": [h.to_json() for h in hits],
            "proximity": [f.to_json() for f in prox_findings],
            "graph": graph_result.to_json(),
            "summary": {
                "total_entities": len(hits),
                "total_findings": len(prox_findings),
            },
        }
        with open(self.output_report_json, "w") as f:
            json.dump(report, f, indent=2)

        logging.info("PII workflow complete: %s entities, %s proximity findings", len(hits), len(prox_findings))
        return report

    def _mask_dataframe(self, df: pd.DataFrame, hits: List[EntityHit]) -> pd.DataFrame:
        masked_df = df.copy()
        for h in hits:
            val = str(masked_df.at[h.row_index, h.source_col])
            if h.text in val:
                masked_val = val.replace(h.text, "***")
                masked_df.at[h.row_index, h.source_col] = masked_val
        return masked_df
