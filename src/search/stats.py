"""Arama istatistikleri ve sonuç veri yapıları."""

from dataclasses import dataclass


@dataclass(frozen=True)
class SearchStats:
    """Bir arama çalıştırmasına ait performans metriklerini tutar."""

    visited_nodes: int
    evaluated_nodes: int
    cutoffs: int
    depth: int
    elapsed_time: float


@dataclass(frozen=True)
class SearchResult:
    """Arama algoritmasının seçtiği hamleyi, puanı ve istatistikleri tutar."""

    best_move: int | None
    best_score: int
    stats: SearchStats
