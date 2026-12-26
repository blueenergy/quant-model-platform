"""Feature registry for MVP training (30–50 PIT / score columns)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Sequence

import pandas as pd


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    dtype: str = "float64"
    #: Declared point-in-time policy for the feature's *source*, not an
    #: observation about the snapshot. See registry_document().
    pit: bool = True
    missing_flag: bool = True
    source: str = "synthetic"


# MVP registry. Editing this list changes the manifest content hash either way:
# content_hash covers which columns the frame carries and the order of the
# registry entries, so appending is as visible as inserting.
DEFAULT_FEATURE_REGISTRY: List[FeatureSpec] = [
    FeatureSpec("growth_score", source="stock_scores"),
    FeatureSpec("cycle_score", source="stock_scores"),
    FeatureSpec("value_score", source="stock_scores"),
    FeatureSpec("quality_score", source="stock_scores"),
    FeatureSpec("momentum_20d", source="prices"),
    FeatureSpec("momentum_60d", source="prices"),
    FeatureSpec("volatility_20d", source="prices"),
    FeatureSpec("turnover_20d", source="fundamentals"),
    FeatureSpec("log_market_cap", source="fundamentals"),
    FeatureSpec("pe_ttm", source="fundamentals"),
    FeatureSpec("pb", source="fundamentals"),
    FeatureSpec("roe", source="fundamentals"),
    FeatureSpec("revenue_yoy", source="fundamentals"),
    FeatureSpec("profit_yoy", source="fundamentals"),
    # B6e-2 alternative channels (novelty gate 2026-10-17, llm-wiki B6e-1).
    FeatureSpec("analyst_rev_60d", source="earnings_report_rc"),
    FeatureSpec("analyst_rev_fy2_60d", source="earnings_report_rc"),
    FeatureSpec("unlock_overhang_60d", source="share_float"),
    # B6e-3 chip distribution (same gate: conc 0.071 / skew 0.270 vs scores).
    FeatureSpec("cyq_conc", source="cyq_perf"),
    FeatureSpec("cyq_skew", source="cyq_perf"),
]


#: Registry for panels built without ``stock_scores``. The four rule-score
#: columns are gone; what remains is the raw price/fundamental set plus the
#: alternative channels (analyst / unlock / chip), none of which read
#: ``finance.stock_scores``.
RAW_FEATURE_REGISTRY: List[FeatureSpec] = [
    FeatureSpec("momentum_20d", source="prices"),
    FeatureSpec("momentum_60d", source="prices"),
    FeatureSpec("volatility_20d", source="prices"),
    # Candidates under incremental A/B, not part of any live model yet.
    FeatureSpec("reversal_5d", source="prices"),
    FeatureSpec("low_vol_60d", source="prices"),
    FeatureSpec("turnover_20d", source="fundamentals"),
    FeatureSpec("log_market_cap", source="fundamentals"),
    FeatureSpec("analyst_rev_60d", source="earnings_report_rc"),
    FeatureSpec("analyst_rev_fy2_60d", source="earnings_report_rc"),
    FeatureSpec("unlock_overhang_60d", source="share_float"),
    FeatureSpec("cyq_conc", source="cyq_perf"),
    FeatureSpec("cyq_skew", source="cyq_perf"),
]

FEATURE_REGISTRIES = {
    "legacy": DEFAULT_FEATURE_REGISTRY,
    "raw": RAW_FEATURE_REGISTRY,
}


def feature_registry(name: str) -> List[FeatureSpec]:
    """Resolve a panel feature set by name."""
    key = str(name or "legacy").strip().lower()
    if key not in FEATURE_REGISTRIES:
        raise ValueError(
            f"unknown feature set {name!r}; choose one of {sorted(FEATURE_REGISTRIES)}"
        )
    return FEATURE_REGISTRIES[key]


def registry_names(registry: Sequence[FeatureSpec] | None = None) -> List[str]:
    reg = list(registry or DEFAULT_FEATURE_REGISTRY)
    return [f.name for f in reg]


def add_missing_flags(frame: pd.DataFrame, feature_names: Sequence[str]) -> pd.DataFrame:
    out = frame.copy()
    for name in feature_names:
        if name not in out.columns:
            continue
        flag = f"{name}__missing"
        out[flag] = out[name].isna().astype("int8")
    return out


def annotate_population(
    entries: Sequence[Mapping[str, object]], frame: pd.DataFrame
) -> List[Dict[str, object]]:
    """Add ``populated`` / ``fill_rate`` per entry, read off the frame itself."""
    n = int(len(frame))
    out: List[Dict[str, object]] = []
    for entry in entries:
        doc = dict(entry)
        name = str(doc.get("name") or "")
        if name and name in frame.columns and n:
            filled = int(frame[name].notna().sum())
            doc["populated"] = filled > 0
            doc["fill_rate"] = round(filled / n, 4)
        else:
            doc["populated"] = False
            doc["fill_rate"] = 0.0
        out.append(doc)
    return out


def registry_document(
    registry: Sequence[FeatureSpec] | None = None,
    frame: pd.DataFrame | None = None,
) -> List[Dict[str, object]]:
    """The feature registry, as a record when ``frame`` is given and a plan otherwise.

    ``pit`` is a declared policy about a feature's *source*; it does not mean the
    snapshot holds the column. Five of the sixteen entries (``pe_ttm`` / ``pb`` /
    ``roe`` / ``revenue_yoy`` / ``profit_yoy``) are never populated by the
    production path (``dataset/production.py``), so a manifest built without
    the frame describes the plan rather than the data. Passing ``frame`` adds the
    observed fill so the two can be read apart.
    """
    reg = registry or DEFAULT_FEATURE_REGISTRY
    docs: List[Dict[str, object]] = [
        {"name": f.name, "dtype": f.dtype, "pit": f.pit, "missing_flag": f.missing_flag, "source": f.source}
        for f in reg
    ]
    return annotate_population(docs, frame) if frame is not None else docs
