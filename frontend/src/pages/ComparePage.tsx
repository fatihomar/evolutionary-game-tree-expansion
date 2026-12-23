import { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  ArrowLeft,
  Award,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Clock,
  GitFork,
  Info,
  Play,
  RefreshCw,
  ShieldAlert,
  Sparkles,
} from "lucide-react";
import { ApiError, requestComparison } from "../api/client";
import { Disc } from "../components/Disc";
import { MiniBoard } from "../components/MiniBoard";
import {
  ALGORITHM_LABELS,
  DEPTH_OPTIONS,
  type CompareApiResponse,
  type CompareEntry,
  type GameStateData,
  type SearchDepth,
} from "../types/game";

interface ComparePageProps {
  snapshotState: GameStateData;
  initialDepth: SearchDepth;
  autoRunToken: number;
  onConsumeAutoRun: () => void;
  cachedResult: CompareApiResponse | null;
  onCacheResult: (result: CompareApiResponse | null) => void;
  onBackToGame: () => void;
}

type MetricView = "expanded_nodes" | "elapsed_ms";

const trInt = new Intl.NumberFormat("tr-TR");
const trMs = new Intl.NumberFormat("tr-TR", {
  minimumFractionDigits: 2,
  maximumFractionDigits: 2,
});
const trPct = new Intl.NumberFormat("tr-TR", {
  minimumFractionDigits: 1,
  maximumFractionDigits: 1,
});

function formatOptionalReduction(value: number | null): string {
  if (value === null || Number.isNaN(value)) return "—";
  const sign = value > 0 ? "−" : value < 0 ? "+" : "";
  return `${sign}%${trPct.format(Math.abs(value))}`;
}

function formatOptionalSpeedup(value: number | null): string {
  if (value === null || Number.isNaN(value)) return "—";
  return `${trMs.format(value)}×`;
}

export function ComparePage({
  snapshotState,
  initialDepth,
  autoRunToken,
  onConsumeAutoRun,
  cachedResult,
  onCacheResult,
  onBackToGame,
}: ComparePageProps) {
  const [depth, setDepth] = useState<SearchDepth>(initialDepth);
  const [metricView, setMetricView] = useState<MetricView>("expanded_nodes");
  const [expandedRowAlgo, setExpandedRowAlgo] = useState<string | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const lastHandledAutoTokenRef = useRef<number>(0);

  // Sync depth if user changed depth in Oyun before clicking Compare CTA
  useEffect(() => {
    setDepth(initialDepth);
  }, [initialDepth, autoRunToken]);

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
    };
  }, []);

  const executeCompare = useCallback(
    async (targetMoves: readonly number[], targetDepth: SearchDepth) => {
      if (snapshotState.is_terminal) {
        setErrorMessage(
          "Oyun sona erdiği için bu konumda karşılaştırma çalıştırılamaz."
        );
        return;
      }

      abortRef.current?.abort();
      const controller = new AbortController();
      abortRef.current = controller;

      setIsLoading(true);
      setErrorMessage(null);

      try {
        const res = await requestComparison(
          targetMoves,
          targetDepth,
          controller.signal
        );
        onCacheResult(res);
      } catch (err) {
        if (err instanceof DOMException && err.name === "AbortError") return;
        setErrorMessage(
          err instanceof ApiError
            ? err.message
            : "Karşılaştırma çalıştırılırken bir hata oluştu."
        );
      } finally {
        if (abortRef.current === controller) {
          abortRef.current = null;
          setIsLoading(false);
        }
      }
    },
    [snapshotState.is_terminal, onCacheResult]
  );

  // Auto-run ONLY when user explicitly clicked "Algoritmaları Karşılaştır" CTA
  useEffect(() => {
    if (
      autoRunToken > 0 &&
      autoRunToken !== lastHandledAutoTokenRef.current &&
      !snapshotState.is_terminal
    ) {
      lastHandledAutoTokenRef.current = autoRunToken;
      onConsumeAutoRun();
      void executeCompare(snapshotState.moves, initialDepth);
    }
  }, [
    autoRunToken,
    onConsumeAutoRun,
    snapshotState.moves,
    snapshotState.is_terminal,
    initialDepth,
    executeCompare,
  ]);

  const resultMatchesCurrent =
    cachedResult !== null &&
    cachedResult.state.position_id === snapshotState.position_id &&
    cachedResult.state.move_count === snapshotState.move_count &&
    cachedResult.depth === depth;

  const activeResult = resultMatchesCurrent ? cachedResult : null;
  const isStale = cachedResult !== null && !resultMatchesCurrent;

  const maxMetricValue = activeResult
    ? Math.max(
        ...activeResult.results.map((r) =>
          metricView === "expanded_nodes" ? r.expanded_nodes : r.elapsed_ms
        ),
        0.0001
      )
    : 1;

  const gaEntry = activeResult?.results.find((r) => r.algorithm === "ga_frozen") ?? null;

  return (
    <main className="mx-auto w-full max-w-[1120px] px-4 py-5 sm:px-6 sm:py-6 xl:max-w-[1160px] 2xl:max-w-[1240px]">
      {/* Page Header */}
      <div className="mb-5 flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="flex flex-wrap items-center gap-2.5">
            <h1 className="m-0 text-[24px] leading-tight font-extrabold tracking-[-0.03em] text-[var(--ink-primary)] sm:text-[26px]">
              Algoritma Karşılaştırması
            </h1>
            <span className="inline-flex items-center gap-1.5 rounded-full border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-1 text-[12px] font-bold text-[var(--action-blue)]">
              <Sparkles className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Canlı ölçüm · Tek konum</span>
            </span>
          </div>
          <p className="mt-1 mb-0 text-[14px] text-[var(--ink-secondary)]">
            Aynı tahta durumu ve aynı arama derinliğinde 6 yöntemin canlı performans karşılaştırması.
          </p>
        </div>

        <button
          type="button"
          onClick={onBackToGame}
          className="focus-ring inline-flex h-11 cursor-pointer items-center gap-2 rounded-[var(--radius-control)] border border-[var(--border-strong)] bg-[var(--bg-surface)] px-4 text-[14px] font-semibold text-[var(--ink-primary)] transition-all duration-150 hover:bg-[var(--bg-subtle)] active:scale-[0.98]"
        >
          <ArrowLeft className="h-4 w-4 stroke-[2.2]" aria-hidden="true" />
          <span>Oyuna Dön</span>
        </button>
      </div>

      {/* Main Split: Left Snapshot Card + Right 6-Method Live Chart */}
      <div className="grid grid-cols-1 items-start gap-6 lg:grid-cols-[290px_minmax(0,1fr)] xl:grid-cols-[310px_minmax(0,1fr)]">
        {/* Left: Snapshot MiniBoard & Controls */}
        <aside className="rounded-[var(--radius-card)] border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5 shadow-[var(--shadow-card)]">
          <div className="flex items-center justify-between gap-2">
            <h2 className="m-0 text-[15.5px] font-extrabold text-[var(--ink-primary)]">
              Konum Özeti
            </h2>
            <span className="text-[12.5px] font-semibold tabular-nums text-[var(--ink-secondary)]">
              {snapshotState.move_count} hamle
            </span>
          </div>

          <div className="mt-3.5 flex justify-center">
            <MiniBoard
              board={snapshotState.board}
              lastMove={snapshotState.last_move}
              highlightedColumn={gaEntry?.best_move ?? null}
            />
          </div>

          <div className="mt-4 flex items-center justify-between text-[13.5px]">
            <span className="font-medium text-[var(--ink-secondary)]">Sıradaki oyuncu</span>
            <span className="inline-flex items-center gap-1.5 font-bold text-[var(--ink-primary)]">
              {snapshotState.next_player ? (
                <>
                  <Disc player={snapshotState.next_player} size="xs" />
                  <span>{snapshotState.next_player === 1 ? "Kırmızı" : "Sarı"}</span>
                </>
              ) : (
                <span>Oyun bitti</span>
              )}
            </span>
          </div>

          {/* Depth Selector */}
          <div className="mt-4">
            <span
              id="compare-depth-label"
              className="mb-2 block text-[13px] font-bold text-[var(--ink-primary)]"
            >
              Arama Derinliği
            </span>
            <div
              role="radiogroup"
              aria-labelledby="compare-depth-label"
              className="grid grid-cols-4 gap-1.5"
            >
              {DEPTH_OPTIONS.map((d) => {
                const selected = depth === d;
                return (
                  <button
                    key={d}
                    type="button"
                    role="radio"
                    disabled={isLoading}
                    aria-checked={selected}
                    onClick={() => setDepth(d)}
                    className={[
                      "focus-ring h-10 cursor-pointer rounded-[10px] border text-[14px] font-bold tabular-nums transition-all duration-150",
                      selected
                        ? "border-[var(--action-blue)] bg-[var(--action-blue-soft)] text-[var(--action-blue)] shadow-[inset_0_0_0_1px_var(--action-blue)]"
                        : "border-[var(--border-subtle)] bg-[var(--bg-surface)] text-[var(--ink-secondary)] hover:bg-[var(--bg-subtle)]",
                    ].join(" ")}
                  >
                    {d}
                  </button>
                );
              })}
            </div>
          </div>

          {/* Manual Run / Re-measure CTA */}
          <div className="mt-4">
            <button
              type="button"
              disabled={isLoading || snapshotState.is_terminal}
              onClick={() => {
                void executeCompare(snapshotState.moves, depth);
              }}
              className="focus-ring flex h-11 w-full cursor-pointer items-center justify-center gap-2 rounded-[var(--radius-control)] bg-[var(--action-blue)] px-4 text-[14px] font-bold text-white shadow-[var(--shadow-btn-primary)] transition-all duration-150 hover:bg-[var(--action-blue-hover)] active:scale-[0.985] disabled:cursor-not-allowed disabled:opacity-55"
            >
              {activeResult ? (
                <>
                  <RefreshCw
                    className={`h-4 w-4 ${isLoading ? "animate-spin" : ""}`}
                    aria-hidden="true"
                  />
                  <span>{isLoading ? "Ölçülüyor…" : "Tekrar Ölç"}</span>
                </>
              ) : (
                <>
                  <Play className="h-4 w-4" aria-hidden="true" />
                  <span>{isLoading ? "Ölçülüyor…" : "Karşılaştırmayı Başlat"}</span>
                </>
              )}
            </button>
          </div>
        </aside>

        {/* Right: 6-Method Horizontal Bar Chart & Verification */}
        <section
          aria-label="6 yöntem karşılaştırma sonuçları"
          className="rounded-[var(--radius-card)] border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5 shadow-[var(--shadow-card)] sm:p-6"
        >
          {/* Metric Switcher */}
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="m-0 text-[18px] font-extrabold tracking-[-0.02em] text-[var(--ink-primary)]">
                6 Yöntem Performans Karşılaştırması
              </h2>
              <p className="mt-0.5 mb-0 text-[13px] text-[var(--ink-secondary)]">
                Ölçek sıfırdan başlar · Derinlik {depth}
              </p>
            </div>

            <div
              role="tablist"
              aria-label="Karşılaştırma metriği"
              className="inline-flex rounded-[10px] bg-[var(--bg-subtle)] p-1 ring-1 ring-[var(--border-subtle)]"
            >
              <button
                type="button"
                role="tab"
                aria-selected={metricView === "expanded_nodes"}
                onClick={() => setMetricView("expanded_nodes")}
                className={[
                  "focus-ring inline-flex min-h-9 cursor-pointer items-center gap-1.5 rounded-lg px-3 py-1.5 text-[13px] font-bold transition-all duration-150",
                  metricView === "expanded_nodes"
                    ? "bg-[var(--bg-surface)] text-[var(--action-blue)] shadow-xs"
                    : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]",
                ].join(" ")}
              >
                <GitFork className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                <span>Genişletilen düğümler</span>
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={metricView === "elapsed_ms"}
                onClick={() => setMetricView("elapsed_ms")}
                className={[
                  "focus-ring inline-flex min-h-9 cursor-pointer items-center gap-1.5 rounded-lg px-3 py-1.5 text-[13px] font-bold transition-all duration-150",
                  metricView === "elapsed_ms"
                    ? "bg-[var(--bg-surface)] text-[var(--action-blue)] shadow-xs"
                    : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]",
                ].join(" ")}
              >
                <Clock className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                <span>Arama süresi</span>
              </button>
            </div>
          </div>

          {errorMessage && (
            <div
              role="alert"
              className="mt-4 flex items-center gap-2 rounded-[var(--radius-control)] border border-[#F5C2C7] bg-[#FFF5F5] px-4 py-3 text-[13.5px] font-medium text-[#9F1239]"
            >
              <AlertCircle className="h-4 w-4 shrink-0" aria-hidden="true" />
              <span>{errorMessage}</span>
            </div>
          )}

          {snapshotState.is_terminal ? (
            <div className="mt-6 rounded-[var(--radius-control)] border border-[var(--border-subtle)] bg-[var(--bg-subtle)] px-5 py-8 text-center">
              <p className="m-0 text-[15px] font-bold text-[var(--ink-primary)]">
                Bu oyun sona ermiş durumda.
              </p>
              <p className="mt-1 mb-0 text-[13.5px] text-[var(--ink-secondary)]">
                Karşılaştırma yapmak için Oyuna Dönüp «Geri Al» veya «Yeni Oyun» / «Örnek Konum» seçin.
              </p>
            </div>
          ) : isLoading ? (
            <div className="mt-6 space-y-3" aria-busy="true">
              {Array.from({ length: 6 }, (_, i) => (
                <div
                  key={i}
                  className="h-14 animate-pulse rounded-[var(--radius-control)] bg-[var(--bg-subtle)]"
                />
              ))}
              <p className="m-0 pt-1 text-center text-[13px] font-medium text-[var(--ink-secondary)]">
                6 yöntem sırayla çalıştırılıyor ve Minimax doğruluğu denetleniyor…
              </p>
            </div>
          ) : !activeResult ? (
            <div className="mt-6 rounded-[var(--radius-control)] border border-dashed border-[var(--border-strong)] bg-[var(--bg-page)] px-5 py-10 text-center">
              <p className="m-0 text-[15px] font-bold text-[var(--ink-primary)]">
                {isStale
                  ? "Konum veya arama derinliği değişti."
                  : "Henüz bu konum için canlı ölçüm yapılmadı."}
              </p>
              <p className="mt-1.5 mb-0 text-[13.5px] text-[var(--ink-secondary)]">
                Sol paneldeki «Karşılaştırmayı Başlat» düğmesine tıklayarak 6 yöntemi canlı ölçün.
              </p>
            </div>
          ) : (
            <>
              {/* Equivalence Verification Banner */}
              <div
                className={[
                  "mt-4 flex items-start gap-2.5 rounded-[var(--radius-control)] border px-4 py-3 text-[13.5px]",
                  activeResult.all_scores_match_minimax && activeResult.all_moves_optimal
                    ? "border-[#BBF7D0] bg-[#F0FDF4] text-[#14532D]"
                    : "border-[#FECDD3] bg-[#FFF1F2] text-[#9F1239]",
                ].join(" ")}
              >
                {activeResult.all_scores_match_minimax && activeResult.all_moves_optimal ? (
                  <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-[#15803D]" aria-hidden="true" />
                ) : (
                  <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-[#BE123C]" aria-hidden="true" />
                )}
                <div>
                  <p className="m-0 font-bold">
                    {activeResult.all_scores_match_minimax && activeResult.all_moves_optimal
                      ? `Tüm yöntemler aynı Minimax değerini buldu (Puan: ${trInt.format(activeResult.minimax_score)}).`
                      : "Doğruluk uyarısı: En az bir yöntem Minimax değeri veya optimal hamle ile eşleşmedi."}
                  </p>
                  {activeResult.all_scores_match_minimax &&
                    activeResult.all_moves_optimal &&
                    activeResult.any_move_differs_with_equal_score && (
                      <p className="mt-1 mb-0 text-[12.5px] text-[#166534]">
                        Not: Bazı yöntemler farklı sütun seçmiştir; birden fazla yasal hamle aynı optimal Minimax değerini verdiğinde bu durum beklenen eşitlik kırımıdır.
                      </p>
                    )}
                </div>
              </div>

              {/* 6-Row Integrated Horizontal Bar Chart */}
              <div className="mt-5 space-y-2.5">
                {activeResult.results.map((entry: CompareEntry) => {
                  const isGa = entry.algorithm === "ga_frozen";
                  const rawVal =
                    metricView === "expanded_nodes"
                      ? entry.expanded_nodes
                      : entry.elapsed_ms;
                  const barPct =
                    maxMetricValue > 0 ? Math.max(2, (rawVal / maxMetricValue) * 100) : 0;

                  const winnersList =
                    metricView === "expanded_nodes"
                      ? activeResult.best_expanded_algorithms
                      : activeResult.best_time_algorithms;
                  const isWinner = winnersList.includes(entry.algorithm);
                  const isTie = isWinner && winnersList.length > 1;
                  const isExpanded = expandedRowAlgo === entry.algorithm;

                  return (
                    <div
                      key={entry.algorithm}
                      className={[
                        "rounded-[var(--radius-control)] border transition-colors",
                        isGa
                          ? "border-[#B8C9FA] bg-[#F7F9FF]"
                          : "border-[var(--border-subtle)] bg-[var(--bg-surface)]",
                      ].join(" ")}
                    >
                      <div className="grid grid-cols-1 gap-2.5 p-3.5 sm:grid-cols-[175px_minmax(0,1fr)_auto] sm:items-center sm:gap-4">
                        {/* Algorithm Name + Honest Data Badges */}
                        <div className="min-w-0">
                          <div className="flex flex-wrap items-center gap-1.5">
                            <span
                              className={[
                                "text-[14px] font-bold",
                                isGa ? "text-[var(--action-blue)]" : "text-[var(--ink-primary)]",
                              ].join(" ")}
                            >
                              {ALGORITHM_LABELS[entry.algorithm]}
                            </span>
                            {isWinner && (
                              <span className="inline-flex items-center gap-1 rounded-full bg-[#E8F0FE] px-2 py-0.5 text-[11px] font-bold text-[#1B42C7]">
                                <Award className="h-3 w-3" aria-hidden="true" />
                                <span>
                                  {isTie
                                    ? "Ortak en iyi"
                                    : metricView === "expanded_nodes"
                                      ? "En az düğüm"
                                      : "En hızlı"}
                                </span>
                              </span>
                            )}
                          </div>
                          <div className="mt-1 flex flex-wrap items-center gap-x-2.5 gap-y-0.5 text-[12px] text-[var(--ink-secondary)] tabular-nums">
                            <span>
                              Sütun:{" "}
                              <strong className="text-[var(--ink-primary)]">
                                {entry.best_move !== null ? entry.best_move + 1 : "—"}
                              </strong>
                            </span>
                            <span>
                              Puan:{" "}
                              <strong className="text-[var(--ink-primary)]">
                                {trInt.format(entry.best_score)}
                              </strong>
                            </span>
                          </div>
                        </div>

                        {/* Horizontal Bar starting from 0 */}
                        <div className="min-w-0">
                          <div className="h-3.5 w-full overflow-hidden rounded-full bg-[var(--bg-subtle)]">
                            <div
                              className={[
                                "h-full rounded-full transition-all duration-300 ease-out",
                                isGa
                                  ? "bg-[var(--action-blue)]"
                                  : entry.algorithm === "minimax"
                                    ? "bg-[#94A3B8]"
                                    : "bg-[#6082F0]",
                              ].join(" ")}
                              style={{ width: `${Math.min(100, barPct)}%` }}
                            />
                          </div>
                          <div className="mt-1.5 flex flex-wrap items-center justify-between gap-2 text-[12px] text-[var(--ink-secondary)] tabular-nums">
                            <span>
                              {metricView === "expanded_nodes" ? (
                                <>
                                  <strong className="text-[13.5px] font-extrabold text-[var(--ink-primary)]">
                                    {trInt.format(entry.expanded_nodes)}
                                  </strong>{" "}
                                  genişletilen düğüm
                                </>
                              ) : (
                                <>
                                  <strong className="text-[13.5px] font-extrabold text-[var(--ink-primary)]">
                                    {trMs.format(entry.elapsed_ms)} ms
                                  </strong>
                                </>
                              )}
                            </span>
                            <span>
                              {entry.algorithm === "minimax"
                                ? "Referans"
                                : metricView === "expanded_nodes"
                                  ? `Minimax'e göre: ${formatOptionalReduction(entry.node_reduction_vs_minimax_pct)}`
                                  : `Hızlanma: ${formatOptionalSpeedup(entry.speedup_vs_minimax)}`}
                            </span>
                          </div>
                        </div>

                        {/* Expand Row Details */}
                        <div className="flex justify-end">
                          <button
                            type="button"
                            aria-expanded={isExpanded}
                            onClick={() =>
                              setExpandedRowAlgo(isExpanded ? null : entry.algorithm)
                            }
                            className="focus-ring inline-flex h-8 cursor-pointer items-center gap-1 rounded-lg px-2 text-[12px] font-semibold text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink-primary)]"
                          >
                            <span>Detay</span>
                            {isExpanded ? (
                              <ChevronUp className="h-3.5 w-3.5" aria-hidden="true" />
                            ) : (
                              <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
                            )}
                          </button>
                        </div>
                      </div>

                      {isExpanded && (
                        <div className="grid grid-cols-2 gap-x-4 gap-y-2 border-t border-[var(--border-subtle)] bg-[var(--bg-page)]/60 px-4 py-3 text-[12.5px] tabular-nums sm:grid-cols-4">
                          <div>
                            <span className="block text-[var(--ink-muted)]">Ziyaret edilen</span>
                            <strong className="text-[var(--ink-primary)]">
                              {trInt.format(entry.visited_nodes)}
                            </strong>
                          </div>
                          <div>
                            <span className="block text-[var(--ink-muted)]">Değerlendirilen</span>
                            <strong className="text-[var(--ink-primary)]">
                              {trInt.format(entry.evaluated_nodes)}
                            </strong>
                          </div>
                          <div>
                            <span className="block text-[var(--ink-muted)]">Budama (Cutoff)</span>
                            <strong className="text-[var(--ink-primary)]">
                              {trInt.format(entry.cutoffs)}
                            </strong>
                          </div>
                          <div>
                            <span className="block text-[var(--ink-muted)]">Arama süresi</span>
                            <strong className="text-[var(--ink-primary)]">
                              {trMs.format(entry.elapsed_ms)} ms
                            </strong>
                          </div>
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>

              <p className="mt-4 mb-0 flex items-start gap-1.5 text-[12px] leading-relaxed text-[var(--ink-muted)]">
                <Info className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                <span>
                  Bu sayfa yalnızca seçili tek konumun canlı ölçümünü gösterir. 60 görünmemiş konumluk istatistiksel ortalamalar için «Sonuçlar» sekmesine geçebilirsiniz.
                </span>
              </p>
            </>
          )}
        </section>
      </div>
    </main>
  );
}
