import { useCallback, useEffect, useMemo, useState } from "react";
import {
  AlertCircle,
  ArrowLeft,
  ChevronDown,
  ChevronUp,
  Database,
  GitFork,
  Info,
  RefreshCw,
  Table2,
  Timer,
  TrendingUp,
  Trophy,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { ApiError, fetchStage9Results } from "../api/client";
import {
  ALGORITHM_LABELS,
  COMPARISON_ALGORITHM_ORDER,
  type AlgorithmId,
  type Stage9ResultsResponse,
} from "../types/game";

interface ResultsPageProps {
  onBackToGame: () => void;
}

type Stage9Depth = 3 | 4;
type AccordionKey = "budget" | "tournament" | "training" | "phase";

const tr2 = new Intl.NumberFormat("tr-TR", {
  minimumFractionDigits: 2,
  maximumFractionDigits: 2,
});
const tr1 = new Intl.NumberFormat("tr-TR", {
  minimumFractionDigits: 1,
  maximumFractionDigits: 1,
});
const trInt = new Intl.NumberFormat("tr-TR");

const PHASE_LABELS: Record<string, string> = {
  early: "Açılış (Early)",
  midgame: "Orta Oyun (Midgame)",
  late: "Oyun Sonu (Late)",
};

function formatSignedPct(val: number): string {
  const prefix = val > 0 ? "+" : val < 0 ? "−" : "";
  return `${prefix}%${tr2.format(Math.abs(val))}`;
}

function getBarColor(algo: AlgorithmId): string {
  if (algo === "ga_frozen") return "#214BE6";
  if (algo === "handcrafted") return "#3B66F0";
  if (algo === "minimax") return "#94A3B8";
  return "#6B8AF2";
}

export function ResultsPage({ onBackToGame }: ResultsPageProps) {
  const [data, setData] = useState<Stage9ResultsResponse | null>(null);
  const [isLoading, setIsLoading] = useState(true);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [depth, setDepth] = useState<Stage9Depth>(4);
  const [showSummaryTable, setShowSummaryTable] = useState(false);
  const [openSections, setOpenSections] = useState<Record<AccordionKey, boolean>>({
    budget: false,
    tournament: false,
    training: false,
    phase: false,
  });

  const loadData = useCallback(async (signal?: AbortSignal) => {
    setIsLoading(true);
    setErrorMessage(null);
    try {
      const res = await fetchStage9Results(signal);
      setData(res);
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") return;
      setErrorMessage(
        err instanceof ApiError
          ? err.message
          : "Stage 9 deney sonuçları yüklenemedi."
      );
    } finally {
      setIsLoading(false);
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    void loadData(controller.signal);
    return () => controller.abort();
  }, [loadData]);

  const toggleSection = (key: AccordionKey) => {
    setOpenSections((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  const summaryRows = useMemo(() => {
    if (!data) return [];
    const byAlgo = new Map(
      data.summary_by_algorithm_depth
        .filter((r) => r.depth === depth)
        .map((r) => [r.algorithm, r])
    );
    return COMPARISON_ALGORITHM_ORDER.map((algo) => byAlgo.get(algo)).filter(
      (r): r is NonNullable<typeof r> => Boolean(r)
    );
  }, [data, depth]);

  const pairedByBaseline = useMemo(() => {
    if (!data) return new Map();
    return new Map(
      data.ga_paired_comparisons_by_depth
        .filter((r) => r.depth === depth)
        .map((r) => [r.baseline, r])
    );
  }, [data, depth]);

  const phaseRows = useMemo(() => {
    if (!data) return [];
    return data.ga_vs_handcrafted_by_phase.filter((r) => r.depth === depth);
  }, [data, depth]);

  const chartData = useMemo(
    () =>
      summaryRows.map((row) => ({
        algorithm: row.algorithm,
        name: ALGORITHM_LABELS[row.algorithm],
        expanded_mean: row.expanded_mean,
        elapsed_ms_mean: row.elapsed_ms_mean,
      })),
    [summaryRows]
  );

  const budgetRows = useMemo(() => {
    if (!data) return [];
    const map = new Map(data.depth_budget_analysis.map((r) => [r.algorithm, r]));
    return COMPARISON_ALGORITHM_ORDER.map((algo) => map.get(algo)).filter(
      (r): r is NonNullable<typeof r> => Boolean(r)
    );
  }, [data]);

  const vsMinimax = pairedByBaseline.get("minimax");
  const vsHandcrafted = pairedByBaseline.get("handcrafted");

  return (
    <main className="mx-auto w-full max-w-[1120px] px-4 py-5 sm:px-6 sm:py-6 xl:max-w-[1160px] 2xl:max-w-[1240px]">
      {/* Header */}
      <div className="mb-5 flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="flex flex-wrap items-center gap-2.5">
            <h1 className="m-0 text-[24px] leading-tight font-extrabold tracking-[-0.03em] text-[var(--ink-primary)] sm:text-[26px]">
              Deney Sonuçları
            </h1>
            <span className="inline-flex items-center gap-1.5 rounded-full border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-1 text-[12px] font-bold text-[var(--ink-secondary)]">
              <Database className="h-3.5 w-3.5 text-[var(--action-blue)]" aria-hidden="true" />
              <span>Stage 9 · Önceden kaydedilmiş veriler</span>
            </span>
          </div>
          <p className="mt-1 mb-0 text-[14px] text-[var(--ink-secondary)]">
            60 görünmemiş Connect Four konumunda (%95 Bootstrap güven aralıklı) bağımsız değerlendirme sonuçları.
          </p>
        </div>

        <button
          type="button"
          onClick={onBackToGame}
          className="focus-ring inline-flex h-11 cursor-pointer items-center gap-2 rounded-[var(--radius-control)] border border-[var(--border-strong)] bg-[var(--bg-surface)] px-4 text-[14px] font-semibold text-[var(--ink-primary)] transition-all duration-150 hover:bg-[var(--bg-subtle)]"
        >
          <ArrowLeft className="h-4 w-4 stroke-[2.2]" aria-hidden="true" />
          <span>Oyuna Dön</span>
        </button>
      </div>

      {isLoading ? (
        <div className="space-y-4">
          <div className="h-72 animate-pulse rounded-[var(--radius-card)] bg-[var(--bg-surface)] border border-[var(--border-subtle)]" />
          <div className="h-40 animate-pulse rounded-[var(--radius-card)] bg-[var(--bg-surface)] border border-[var(--border-subtle)]" />
        </div>
      ) : errorMessage || !data ? (
        <div
          role="alert"
          className="rounded-[var(--radius-card)] border border-[#F5C2C7] bg-[#FFF5F5] p-6 text-[#9F1239]"
        >
          <div className="flex items-start gap-3">
            <AlertCircle className="mt-0.5 h-5 w-5 shrink-0" aria-hidden="true" />
            <div>
              <h2 className="m-0 text-[16px] font-bold">
                Deney sonuç dosyaları okunamadı
              </h2>
              <p className="mt-1 mb-3 text-[14px]">
                {errorMessage ?? "Beklenmeyen bir hata oluştu."} Oyun sekmesi bu durumdan etkilenmeden çalışmaya devam eder.
              </p>
              <button
                type="button"
                onClick={() => {
                  void loadData();
                }}
                className="focus-ring inline-flex h-10 cursor-pointer items-center gap-2 rounded-lg bg-[#BE123C] px-4 text-[13.5px] font-semibold text-white hover:bg-[#9F1239]"
              >
                <RefreshCw className="h-4 w-4" aria-hidden="true" />
                <span>Tekrar Dene</span>
              </button>
            </div>
          </div>
        </div>
      ) : (
        <div className="space-y-5">
          {/* Primary Default Section: 60-Position Nodes & Runtime by Depth 3 / 4 */}
          <section className="rounded-[var(--radius-card)] border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5 shadow-[var(--shadow-card)] sm:p-6">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="m-0 text-[18px] font-extrabold tracking-[-0.02em] text-[var(--ink-primary)]">
                  60 Konumda Ortalama Düğüm ve Arama Süresi
                </h2>
                <p className="mt-0.5 mb-0 text-[13px] text-[var(--ink-secondary)]">
                  Tüm yöntemlerde Minimax değer uyumu %100 · Seçili derinlik: {depth}
                </p>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <div
                  role="radiogroup"
                  aria-label="Deney derinliği seçimi"
                  className="inline-flex rounded-[10px] bg-[var(--bg-subtle)] p-1 ring-1 ring-[var(--border-subtle)]"
                >
                  {([3, 4] as const).map((d) => (
                    <button
                      key={d}
                      type="button"
                      role="radio"
                      aria-checked={depth === d}
                      onClick={() => setDepth(d)}
                      className={[
                        "focus-ring h-9 cursor-pointer rounded-lg px-3.5 text-[13.5px] font-bold tabular-nums transition-all duration-150",
                        depth === d
                          ? "bg-[var(--bg-surface)] text-[var(--action-blue)] shadow-xs"
                          : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]",
                      ].join(" ")}
                    >
                      Derinlik {d}
                    </button>
                  ))}
                </div>

                <button
                  type="button"
                  onClick={() => setShowSummaryTable((prev) => !prev)}
                  className="focus-ring inline-flex h-11 cursor-pointer items-center gap-1.5 rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 text-[13px] font-semibold text-[var(--ink-secondary)] hover:bg-[var(--bg-subtle)] hover:text-[var(--ink-primary)]"
                >
                  <Table2 className="h-4 w-4" aria-hidden="true" />
                  <span>{showSummaryTable ? "Tabloyu Gizle" : "Veri Tablosu"}</span>
                </button>
              </div>
            </div>

            {/* Dual Clean Charts: Expanded Nodes + Elapsed ms */}
            <div className="mt-5 grid grid-cols-1 gap-6 lg:grid-cols-2">
              <div>
                <h3 className="mb-2 flex items-center gap-1.5 text-[14px] font-bold text-[var(--ink-primary)]">
                  <GitFork className="h-4 w-4 text-[var(--action-blue)]" aria-hidden="true" />
                  <span>Ortalama Genişletilen Düğümler (Düşük daha iyi)</span>
                </h3>
                <div className="h-[260px] w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={chartData}
                      layout="vertical"
                      margin={{ top: 4, right: 20, left: 10, bottom: 4 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#E5EAF3" horizontal={false} />
                      <XAxis
                        type="number"
                        domain={[0, "auto"]}
                        tick={{ fontSize: 12, fill: "#475569" }}
                        tickFormatter={(v: number) => trInt.format(v)}
                      />
                      <YAxis
                        type="category"
                        dataKey="name"
                        width={126}
                        tick={{ fontSize: 12, fill: "#101B35", fontWeight: 600 }}
                      />
                      <Tooltip
                        formatter={(val) => [
                          typeof val === "number" ? `${tr2.format(val)} düğüm` : String(val ?? "—"),
                          "Genişletilen (Ort.)",
                        ]}
                      />
                      <Bar
                        dataKey="expanded_mean"
                        radius={[0, 6, 6, 0]}
                        barSize={20}
                        isAnimationActive={false}
                      >
                        {chartData.map((entry) => (
                          <Cell key={entry.algorithm} fill={getBarColor(entry.algorithm)} />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div>
                <h3 className="mb-2 flex items-center gap-1.5 text-[14px] font-bold text-[var(--ink-primary)]">
                  <Timer className="h-4 w-4 text-[var(--action-blue)]" aria-hidden="true" />
                  <span>Ortalama Arama Süresi (ms · Düşük daha iyi)</span>
                </h3>
                <div className="h-[260px] w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={chartData}
                      layout="vertical"
                      margin={{ top: 4, right: 20, left: 10, bottom: 4 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#E5EAF3" horizontal={false} />
                      <XAxis
                        type="number"
                        domain={[0, "auto"]}
                        tick={{ fontSize: 12, fill: "#475569" }}
                        tickFormatter={(v: number) => `${tr1.format(v)} ms`}
                      />
                      <YAxis
                        type="category"
                        dataKey="name"
                        width={126}
                        tick={{ fontSize: 12, fill: "#101B35", fontWeight: 600 }}
                      />
                      <Tooltip
                        formatter={(val) => [
                          typeof val === "number" ? `${tr2.format(val)} ms` : String(val ?? "—"),
                          "Arama Süresi (Ort.)",
                        ]}
                      />
                      <Bar
                        dataKey="elapsed_ms_mean"
                        radius={[0, 6, 6, 0]}
                        barSize={20}
                        isAnimationActive={false}
                      >
                        {chartData.map((entry) => (
                          <Cell key={entry.algorithm} fill={getBarColor(entry.algorithm)} />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>

            {/* Accessible Fallback Data Table */}
            {showSummaryTable && (
              <div className="mt-5 overflow-x-auto rounded-[var(--radius-control)] border border-[var(--border-subtle)]">
                <table className="w-full border-collapse text-left text-[13px] tabular-nums">
                  <thead className="bg-[var(--bg-subtle)] text-[var(--ink-primary)]">
                    <tr>
                      <th className="px-3.5 py-2.5 font-bold">Yöntem</th>
                      <th className="px-3.5 py-2.5 font-bold">Genişletilen (Ort. ± SS)</th>
                      <th className="px-3.5 py-2.5 font-bold">%95 GA</th>
                      <th className="px-3.5 py-2.5 font-bold">Süre (ms)</th>
                      <th className="px-3.5 py-2.5 font-bold">Budama</th>
                      <th className="px-3.5 py-2.5 font-bold">Sıralama Yükü</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--border-subtle)]">
                    {summaryRows.map((row) => (
                      <tr
                        key={row.algorithm}
                        className={row.algorithm === "ga_frozen" ? "bg-[#F7F9FF]" : ""}
                      >
                        <td className="px-3.5 py-2.5 font-bold text-[var(--ink-primary)]">
                          {ALGORITHM_LABELS[row.algorithm]}
                        </td>
                        <td className="px-3.5 py-2.5">
                          {tr2.format(row.expanded_mean)} ± {tr2.format(row.expanded_std)}
                        </td>
                        <td className="px-3.5 py-2.5 text-[var(--ink-secondary)]">
                          [{tr1.format(row.expanded_ci95_low)}; {tr1.format(row.expanded_ci95_high)}]
                        </td>
                        <td className="px-3.5 py-2.5 font-semibold">
                          {tr2.format(row.elapsed_ms_mean)} ms
                        </td>
                        <td className="px-3.5 py-2.5">{tr1.format(row.cutoffs_mean)}</td>
                        <td className="px-3.5 py-2.5">
                          %{tr1.format(row.ordering_overhead_est_pct)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}

            {/* Key Paired Comparisons: vs Minimax & vs Handcrafted (with 95% CIs) */}
            <div className="mt-6 grid grid-cols-1 gap-4 border-t border-[var(--border-subtle)] pt-5 md:grid-cols-2">
              {vsMinimax && (
                <div className="rounded-[var(--radius-control)] border border-[#C7D7FE] bg-[#F7F9FF] p-4">
                  <div className="text-[12.5px] font-bold tracking-wide text-[var(--action-blue)] uppercase">
                    GA + Alpha-Beta vs Minimax (Derinlik {depth})
                  </div>
                  <div className="mt-2 flex flex-wrap items-baseline gap-x-5 gap-y-1 tabular-nums">
                    <div>
                      <span className="text-[24px] font-extrabold text-[var(--ink-primary)]">
                        {formatSignedPct(vsMinimax.node_reduction_pct)}
                      </span>
                      <span className="ml-1.5 text-[13px] font-semibold text-[var(--ink-secondary)]">
                        düğüm azalması
                      </span>
                    </div>
                    <div>
                      <span className="text-[20px] font-extrabold text-[var(--action-blue)]">
                        {tr2.format(vsMinimax.speedup)}×
                      </span>
                      <span className="ml-1 text-[13px] font-semibold text-[var(--ink-secondary)]">
                        hızlanma
                      </span>
                    </div>
                  </div>
                  <p className="mt-1.5 mb-0 text-[12.5px] text-[var(--ink-secondary)] tabular-nums">
                    %95 GA (düğüm azalması): [{formatSignedPct(vsMinimax.node_reduction_ci95_low)},{" "}
                    {formatSignedPct(vsMinimax.node_reduction_ci95_high)}] ·{" "}
                    {vsMinimax.improved_positions}/{vsMinimax.n_paired_positions} konumda iyileşme
                  </p>
                </div>
              )}

              {vsHandcrafted && (
                <div className="rounded-[var(--radius-control)] border border-[var(--border-subtle)] bg-[var(--bg-page)] p-4">
                  <div className="text-[12.5px] font-bold tracking-wide text-[var(--ink-secondary)] uppercase">
                    Birincil Ablasyon: GA vs Elle Ayarlanmış (Aynı 7 Özellik · Derinlik {depth})
                  </div>
                  <div className="mt-2 flex flex-wrap items-baseline gap-x-5 gap-y-1 tabular-nums">
                    <div>
                      <span className="text-[24px] font-extrabold text-[var(--ink-primary)]">
                        {formatSignedPct(vsHandcrafted.node_reduction_pct)}
                      </span>
                      <span className="ml-1.5 text-[13px] font-semibold text-[var(--ink-secondary)]">
                        net düğüm farkı
                      </span>
                    </div>
                    <span className="text-[13px] font-semibold text-[var(--ink-secondary)]">
                      %95 GA: [{formatSignedPct(vsHandcrafted.node_reduction_ci95_low)},{" "}
                      {formatSignedPct(vsHandcrafted.node_reduction_ci95_high)}]
                    </span>
                  </div>
                  <p className="mt-1.5 mb-0 text-[12.5px] leading-relaxed text-[var(--ink-secondary)]">
                    Güven aralığı sıfırı kapsadığından bu karşılaştırma evrimsel ağırlıkların elle ayarlanmış ağırlıklara üstünlüğünü istatistiksel olarak kesinleştirmez; kazanımın ana kaynağı Alpha-Beta budaması ve 7 taktik özelliktir.
                  </p>
                </div>
              )}
            </div>

            <p className="mt-3.5 mb-0 flex items-start gap-1.5 text-[12.5px] leading-relaxed text-[var(--ink-muted)]">
              <Info className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
              <span>
                Minimax ile aynı değerin bulunması arama doğruluğunu (optimalliğini) gösterir; ancak tek başına her maçın kazanılacağı anlamına gelmez.
              </span>
            </p>
          </section>

          {/* Expandable Accordion 1: 10 ms Depth Budget */}
          <section className="overflow-hidden rounded-[var(--radius-card)] border border-[var(--border-subtle)] bg-[var(--bg-surface)] shadow-[var(--shadow-card)]">
            <button
              type="button"
              aria-expanded={openSections.budget}
              onClick={() => toggleSection("budget")}
              className="focus-ring flex w-full cursor-pointer items-center justify-between gap-3 px-5 py-4 text-left hover:bg-[var(--bg-page)]/60 sm:px-6"
            >
              <div className="flex items-center gap-2.5">
                <Timer className="h-4.5 w-4.5 text-[var(--action-blue)]" aria-hidden="true" />
                <div>
                  <h2 className="m-0 text-[16px] font-extrabold text-[var(--ink-primary)]">
                    10 ms Zaman Bütçesi ve Ulaşılabilir Derinlik
                  </h2>
                  <p className="mt-0.5 mb-0 text-[12.5px] text-[var(--ink-secondary)]">
                    60 konumda yinelemeli derinleştirme ile tamamlanan ortalama derinlik ve aşım (overshoot) analizi
                  </p>
                </div>
              </div>
              {openSections.budget ? (
                <ChevronUp className="h-5 w-5 shrink-0 text-[var(--ink-secondary)]" />
              ) : (
                <ChevronDown className="h-5 w-5 shrink-0 text-[var(--ink-secondary)]" />
              )}
            </button>

            {openSections.budget && (
              <div className="border-t border-[var(--border-subtle)] px-5 py-5 sm:px-6">
                <p className="mt-0 mb-4 rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-page)] px-3.5 py-2.5 text-[13px] text-[var(--ink-secondary)]">
                  <strong>Metodoloji notu:</strong> Bu deney, kümülatif süre 10 ms sınırını aşmadan önce tamamlanan son derinliği ölçer; mevcut arama motorunda arama ortası kesme (timeout hook) bulunmadığı için bütçeyi aşan son çağrı tamamlanır ve aşım süresi (<em>overshoot</em>) şeffaf biçimde raporlanır.
                </p>

                <div className="overflow-x-auto rounded-[var(--radius-control)] border border-[var(--border-subtle)]">
                  <table className="w-full border-collapse text-left text-[13px] tabular-nums">
                    <thead className="bg-[var(--bg-subtle)] text-[var(--ink-primary)]">
                      <tr>
                        <th className="px-3.5 py-2.5 font-bold">Yöntem</th>
                        <th className="px-3.5 py-2.5 font-bold">Ort. Derinlik</th>
                        <th className="px-3.5 py-2.5 font-bold">%95 GA</th>
                        <th className="px-3.5 py-2.5 font-bold">Derinlik ≥ 4 (%)</th>
                        <th className="px-3.5 py-2.5 font-bold">Ort. Aşım (ms)</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[var(--border-subtle)]">
                      {budgetRows.map((row) => (
                        <tr
                          key={row.algorithm}
                          className={row.algorithm === "ga_frozen" ? "bg-[#F7F9FF]" : ""}
                        >
                          <td className="px-3.5 py-2.5 font-bold text-[var(--ink-primary)]">
                            {ALGORITHM_LABELS[row.algorithm]}
                          </td>
                          <td className="px-3.5 py-2.5 font-bold">
                            {tr2.format(row.achieved_depth_mean)}
                          </td>
                          <td className="px-3.5 py-2.5 text-[var(--ink-secondary)]">
                            [{tr2.format(row.achieved_depth_ci95_low)};{" "}
                            {tr2.format(row.achieved_depth_ci95_high)}]
                          </td>
                          <td className="px-3.5 py-2.5">%{tr1.format(row.pct_reaching_d4_plus)}</td>
                          <td className="px-3.5 py-2.5">{tr2.format(row.mean_overshoot_ms)} ms</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </section>

          {/* Expandable Accordion 2: 400-Game Tournament */}
          <section className="overflow-hidden rounded-[var(--radius-card)] border border-[var(--border-subtle)] bg-[var(--bg-surface)] shadow-[var(--shadow-card)]">
            <button
              type="button"
              aria-expanded={openSections.tournament}
              onClick={() => toggleSection("tournament")}
              className="focus-ring flex w-full cursor-pointer items-center justify-between gap-3 px-5 py-4 text-left hover:bg-[var(--bg-page)]/60 sm:px-6"
            >
              <div className="flex items-center gap-2.5">
                <Trophy className="h-4.5 w-4.5 text-[var(--action-blue)]" aria-hidden="true" />
                <div>
                  <h2 className="m-0 text-[16px] font-extrabold text-[var(--ink-primary)]">
                    400 Maçlık Turnuva Sonuçları (Derinlik 4)
                  </h2>
                  <p className="mt-0.5 mb-0 text-[12.5px] text-[var(--ink-secondary)]">
                    GA + Alpha-Beta’nın diğer 5 rakibe karşı (40 açılış × 2 renk = 80 maç/rakip) kazanma ve puan oranları
                  </p>
                </div>
              </div>
              {openSections.tournament ? (
                <ChevronUp className="h-5 w-5 shrink-0 text-[var(--ink-secondary)]" />
              ) : (
                <ChevronDown className="h-5 w-5 shrink-0 text-[var(--ink-secondary)]" />
              )}
            </button>

            {openSections.tournament && (
              <div className="border-t border-[var(--border-subtle)] px-5 py-5 sm:px-6">
                <p className="mt-0 mb-4 rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-page)] px-3.5 py-2.5 text-[13px] text-[var(--ink-secondary)]">
                  <strong>İstatistiksel yorum:</strong> <em>Puan oranı</em> beraberlikleri 0,5 puan olarak sayar. Tüm rakiplerde %95 güven aralıkları %50’yi kapsar; ancak %50 civarındaki sonuçlar mutlak oyun gücü denkliğini kanıtlamaz, yalnızca bu örneklemde anlamlı fark gözlenmediğini gösterir.
                </p>

                <div className="overflow-x-auto rounded-[var(--radius-control)] border border-[var(--border-subtle)]">
                  <table className="w-full border-collapse text-left text-[13px] tabular-nums">
                    <thead className="bg-[var(--bg-subtle)] text-[var(--ink-primary)]">
                      <tr>
                        <th className="px-3.5 py-2.5 font-bold">Rakip</th>
                        <th className="px-3.5 py-2.5 font-bold">G / B / M</th>
                        <th className="px-3.5 py-2.5 font-bold">Kazanma Oranı</th>
                        <th className="px-3.5 py-2.5 font-bold">Puan Oranı (B = 0,5)</th>
                        <th className="px-3.5 py-2.5 font-bold">Puan %95 GA</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[var(--border-subtle)]">
                      {data.tournament_analysis.map((row) => (
                        <tr key={row.opponent}>
                          <td className="px-3.5 py-2.5 font-bold text-[var(--ink-primary)]">
                            {ALGORITHM_LABELS[row.opponent] ?? row.opponent}
                          </td>
                          <td className="px-3.5 py-2.5">
                            {row.ga_wins} / {row.draws} / {row.ga_losses}
                          </td>
                          <td className="px-3.5 py-2.5">%{tr2.format(row.win_rate_pct)}</td>
                          <td className="px-3.5 py-2.5 font-bold text-[var(--action-blue)]">
                            %{tr2.format(row.score_rate_pct)}
                          </td>
                          <td className="px-3.5 py-2.5 text-[var(--ink-secondary)]">
                            [%{tr2.format(row.score_rate_ci95_low_pct)}; %
                            {tr2.format(row.score_rate_ci95_high_pct)}]
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </section>

          {/* Expandable Accordion 3: 10-Seed Training Convergence (Gen 0..20) */}
          <section className="overflow-hidden rounded-[var(--radius-card)] border border-[var(--border-subtle)] bg-[var(--bg-surface)] shadow-[var(--shadow-card)]">
            <button
              type="button"
              aria-expanded={openSections.training}
              onClick={() => toggleSection("training")}
              className="focus-ring flex w-full cursor-pointer items-center justify-between gap-3 px-5 py-4 text-left hover:bg-[var(--bg-page)]/60 sm:px-6"
            >
              <div className="flex items-center gap-2.5">
                <TrendingUp className="h-4.5 w-4.5 text-[var(--action-blue)]" aria-hidden="true" />
                <div>
                  <h2 className="m-0 text-[16px] font-extrabold text-[var(--ink-primary)]">
                    GA Eğitim Yakınsaması (10 Tohum · Nesil 0–20)
                  </h2>
                  <p className="mt-0.5 mb-0 text-[12.5px] text-[var(--ink-secondary)]">
                    10 bağımsız eğitim tohumu boyunca en iyi ve ortalama uygunluk (fitness = −genişletilen düğüm) eğrileri
                  </p>
                </div>
              </div>
              {openSections.training ? (
                <ChevronUp className="h-5 w-5 shrink-0 text-[var(--ink-secondary)]" />
              ) : (
                <ChevronDown className="h-5 w-5 shrink-0 text-[var(--ink-secondary)]" />
              )}
            </button>

            {openSections.training && (
              <div className="border-t border-[var(--border-subtle)] px-5 py-5 sm:px-6">
                <div className="h-[270px] w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart
                      data={data.training_convergence_by_generation}
                      margin={{ top: 8, right: 24, left: 10, bottom: 8 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#E5EAF3" />
                      <XAxis
                        dataKey="generation"
                        tick={{ fontSize: 12, fill: "#475569" }}
                        label={{
                          value: "Nesil",
                          position: "insideBottomRight",
                          offset: -4,
                          fontSize: 12,
                          fill: "#475569",
                        }}
                      />
                      <YAxis
                        domain={["auto", "auto"]}
                        tick={{ fontSize: 12, fill: "#475569" }}
                        tickFormatter={(v: number) => tr2.format(v)}
                      />
                      <Tooltip
                        labelFormatter={(gen) => `Nesil ${gen}`}
                        formatter={(val, name) => [
                          typeof val === "number" ? tr2.format(val) : String(val ?? "—"),
                          name === "best_fitness_mean"
                            ? "En iyi uygunluk (Ort.)"
                            : "Popülasyon ortalaması",
                        ]}
                      />
                      <Legend
                        formatter={(value) =>
                          value === "best_fitness_mean"
                            ? "En iyi uygunluk (10 tohum ort.)"
                            : "Popülasyon ortalaması"
                        }
                      />
                      <Line
                        type="monotone"
                        dataKey="best_fitness_mean"
                        stroke="#214BE6"
                        strokeWidth={2.5}
                        dot={{ r: 3 }}
                        isAnimationActive={false}
                      />
                      <Line
                        type="monotone"
                        dataKey="mean_fitness_mean"
                        stroke="#64748B"
                        strokeWidth={2}
                        strokeDasharray="5 4"
                        dot={{ r: 2.5 }}
                        isAnimationActive={false}
                      />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>
            )}
          </section>

          {/* Expandable Accordion 4: Phase Breakdown */}
          <section className="overflow-hidden rounded-[var(--radius-card)] border border-[var(--border-subtle)] bg-[var(--bg-surface)] shadow-[var(--shadow-card)]">
            <button
              type="button"
              aria-expanded={openSections.phase}
              onClick={() => toggleSection("phase")}
              className="focus-ring flex w-full cursor-pointer items-center justify-between gap-3 px-5 py-4 text-left hover:bg-[var(--bg-page)]/60 sm:px-6"
            >
              <div className="flex items-center gap-2.5">
                <Table2 className="h-4.5 w-4.5 text-[var(--action-blue)]" aria-hidden="true" />
                <div>
                  <h2 className="m-0 text-[16px] font-extrabold text-[var(--ink-primary)]">
                    Oyun Fazlarına Göre GA vs Elle Ayarlanmış (Derinlik {depth})
                  </h2>
                  <p className="mt-0.5 mb-0 text-[12.5px] text-[var(--ink-secondary)]">
                    Açılış, orta oyun ve oyun sonu konumlarında (20’şer konum) ayrıntılı eşleştirilmiş farklar
                  </p>
                </div>
              </div>
              {openSections.phase ? (
                <ChevronUp className="h-5 w-5 shrink-0 text-[var(--ink-secondary)]" />
              ) : (
                <ChevronDown className="h-5 w-5 shrink-0 text-[var(--ink-secondary)]" />
              )}
            </button>

            {openSections.phase && (
              <div className="border-t border-[var(--border-subtle)] px-5 py-5 sm:px-6">
                <div className="overflow-x-auto rounded-[var(--radius-control)] border border-[var(--border-subtle)]">
                  <table className="w-full border-collapse text-left text-[13px] tabular-nums">
                    <thead className="bg-[var(--bg-subtle)] text-[var(--ink-primary)]">
                      <tr>
                        <th className="px-3.5 py-2.5 font-bold">Oyun Fazı</th>
                        <th className="px-3.5 py-2.5 font-bold">GA Ort. Düğüm</th>
                        <th className="px-3.5 py-2.5 font-bold">Elle Ayarlı Ort.</th>
                        <th className="px-3.5 py-2.5 font-bold">Düğüm Farkı</th>
                        <th className="px-3.5 py-2.5 font-bold">%95 GA</th>
                        <th className="px-3.5 py-2.5 font-bold">İyi / Eşit / Kötü</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[var(--border-subtle)]">
                      {phaseRows.map((row) => (
                        <tr key={row.phase}>
                          <td className="px-3.5 py-2.5 font-bold text-[var(--ink-primary)]">
                            {PHASE_LABELS[row.phase] ?? row.phase}
                          </td>
                          <td className="px-3.5 py-2.5">{tr2.format(row.ga_expanded_mean)}</td>
                          <td className="px-3.5 py-2.5">
                            {tr2.format(row.handcrafted_expanded_mean)}
                          </td>
                          <td className="px-3.5 py-2.5 font-bold">
                            {formatSignedPct(row.node_reduction_pct)}
                          </td>
                          <td className="px-3.5 py-2.5 text-[var(--ink-secondary)]">
                            [{formatSignedPct(row.node_reduction_ci95_low)};{" "}
                            {formatSignedPct(row.node_reduction_ci95_high)}]
                          </td>
                          <td className="px-3.5 py-2.5">
                            {row.improved_positions} / {row.tied_positions} /{" "}
                            {row.regressed_positions}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </section>
        </div>
      )}
    </main>
  );
}
