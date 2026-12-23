import {
  Activity,
  BarChart2,
  ChevronDown,
  Clock,
  Cpu,
  GitFork,
  Layers,
  Pause,
  Play,
  RotateCcw,
  SlidersHorizontal,
  StepForward,
} from "lucide-react";
import {
  ALGORITHM_OPTIONS,
  DEPTH_OPTIONS,
  type AlgorithmId,
  type GameMode,
  type LastAiMetrics,
  type SearchDepth,
} from "../types/game";

interface ControlPanelProps {
  mode: GameMode;
  algorithm: AlgorithmId;
  depth: SearchDepth;
  p1Algorithm: AlgorithmId;
  p1Depth: SearchDepth;
  p2Algorithm: AlgorithmId;
  p2Depth: SearchDepth;
  lastMetrics: LastAiMetrics | null;
  isBusy: boolean;
  isTerminal: boolean;
  aiLoopRunning: boolean;
  onModeChange: (mode: GameMode) => void;
  onAlgorithmChange: (algorithm: AlgorithmId) => void;
  onDepthChange: (depth: SearchDepth) => void;
  onP1AlgorithmChange: (algorithm: AlgorithmId) => void;
  onP1DepthChange: (depth: SearchDepth) => void;
  onP2AlgorithmChange: (algorithm: AlgorithmId) => void;
  onP2DepthChange: (depth: SearchDepth) => void;
  onToggleAiLoop: () => void;
  onStepAiMove: () => void;
  onCompare: () => void;
  onNewGame: () => void;
}

const trNumber = new Intl.NumberFormat("tr-TR");
const trMs = new Intl.NumberFormat("tr-TR", {
  minimumFractionDigits: 2,
  maximumFractionDigits: 2,
});

function DepthButtons({
  labelId,
  value,
  disabled,
  onChange,
  compact = false,
}: {
  labelId: string;
  value: SearchDepth;
  disabled?: boolean;
  onChange: (depth: SearchDepth) => void;
  compact?: boolean;
}) {
  return (
    <div
      role="radiogroup"
      aria-labelledby={labelId}
      className="grid grid-cols-4 gap-2"
    >
      {DEPTH_OPTIONS.map((d) => {
        const isSelected = value === d;
        return (
          <button
            key={d}
            type="button"
            role="radio"
            disabled={disabled}
            aria-checked={isSelected}
            onClick={() => onChange(d)}
            className={[
              "focus-ring rounded-[var(--radius-control)] border font-bold tabular-nums transition-all duration-200 ease-out active:scale-[0.97]",
              compact ? "h-9 text-[13.5px]" : "h-11 text-[15px]",
              disabled ? "cursor-not-allowed opacity-60" : "cursor-pointer",
              isSelected
                ? "border-[var(--action-blue)] bg-[var(--action-blue-soft)] text-[var(--action-blue)] shadow-[inset_0_0_0_1px_var(--action-blue),0_1px_3px_rgba(33,75,230,0.14)]"
                : "border-[var(--border-subtle)] bg-[var(--bg-surface)] text-[var(--ink-secondary)] hover:border-[var(--border-strong)] hover:bg-[var(--bg-subtle)] hover:text-[var(--ink-primary)]",
            ].join(" ")}
          >
            {d}
          </button>
        );
      })}
    </div>
  );
}

export function ControlPanel({
  mode,
  algorithm,
  depth,
  p1Algorithm,
  p1Depth,
  p2Algorithm,
  p2Depth,
  lastMetrics,
  isBusy,
  isTerminal,
  aiLoopRunning,
  onModeChange,
  onAlgorithmChange,
  onDepthChange,
  onP1AlgorithmChange,
  onP1DepthChange,
  onP2AlgorithmChange,
  onP2DepthChange,
  onToggleAiLoop,
  onStepAiMove,
  onCompare,
  onNewGame,
}: ControlPanelProps) {
  return (
    <aside
      aria-label="Oyun ayarları ve kontrol paneli"
      className="rounded-[var(--radius-card)] border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5 shadow-[var(--shadow-card)] sm:p-6"
    >
      {/* Card Header + Compact Mode Toggle */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2.5">
          <SlidersHorizontal
            className="h-[18px] w-[18px] shrink-0 text-[var(--action-blue)] stroke-[2.2]"
            aria-hidden="true"
          />
          <h2 className="m-0 text-[19px] leading-snug font-extrabold tracking-[-0.02em] text-[var(--ink-primary)]">
            Oyun Ayarları
          </h2>
        </div>

        <div
          role="tablist"
          aria-label="Oyun modu"
          className="inline-flex rounded-lg bg-[var(--bg-subtle)] p-0.5 ring-1 ring-[var(--border-subtle)]"
        >
          <button
            type="button"
            role="tab"
            aria-selected={mode === "human_vs_ai"}
            onClick={() => onModeChange("human_vs_ai")}
            className={[
              "focus-ring cursor-pointer rounded-md px-2.5 py-1 text-[12px] font-bold transition-all duration-150",
              mode === "human_vs_ai"
                ? "bg-[var(--bg-surface)] text-[var(--action-blue)] shadow-xs"
                : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]",
            ].join(" ")}
          >
            Sen vs AI
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={mode === "ai_vs_ai"}
            onClick={() => onModeChange("ai_vs_ai")}
            className={[
              "focus-ring cursor-pointer rounded-md px-2.5 py-1 text-[12px] font-bold transition-all duration-150",
              mode === "ai_vs_ai"
                ? "bg-[var(--bg-surface)] text-[var(--action-blue)] shadow-xs"
                : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]",
            ].join(" ")}
          >
            AI vs AI
          </button>
        </div>
      </div>

      {mode === "human_vs_ai" ? (
        <>
          {/* Algorithm Selector */}
          <div className="mt-5">
            <label
              htmlFor="algorithm-select"
              className="mb-2 flex items-center gap-1.5 text-[13.5px] font-bold text-[var(--ink-primary)]"
            >
              <Cpu
                className="h-3.5 w-3.5 text-[var(--ink-secondary)] stroke-[2.1]"
                aria-hidden="true"
              />
              <span>Algoritma</span>
            </label>
            <div className="relative">
              <select
                id="algorithm-select"
                value={algorithm}
                disabled={isBusy}
                onChange={(e) => onAlgorithmChange(e.target.value as AlgorithmId)}
                className="focus-ring h-11 w-full cursor-pointer appearance-none rounded-[var(--radius-control)] border border-[var(--border-strong)] bg-[var(--bg-surface)] pr-10 pl-3.5 text-[14.5px] font-semibold text-[var(--ink-primary)] transition-all duration-150 hover:border-[#9EB0CE] hover:bg-[#FCFDFE] disabled:cursor-not-allowed disabled:opacity-60"
              >
                {ALGORITHM_OPTIONS.map((opt) => (
                  <option key={opt.id} value={opt.id}>
                    {opt.label}
                  </option>
                ))}
              </select>
              <ChevronDown
                aria-hidden="true"
                className="pointer-events-none absolute top-1/2 right-3.5 h-4 w-4 -translate-y-1/2 text-[var(--ink-secondary)]"
              />
            </div>
          </div>

          {/* Search Depth Segmented Control (1..4, default 4) */}
          <div className="mt-4">
            <span
              id="depth-group-label"
              className="mb-2 flex items-center gap-1.5 text-[13.5px] font-bold text-[var(--ink-primary)]"
            >
              <Layers
                className="h-3.5 w-3.5 text-[var(--ink-secondary)] stroke-[2.1]"
                aria-hidden="true"
              />
              <span>Arama Derinliği</span>
            </span>
            <DepthButtons
              labelId="depth-group-label"
              value={depth}
              disabled={isBusy}
              onChange={onDepthChange}
            />
          </div>
        </>
      ) : (
        <div className="mt-4 space-y-3.5">
          {/* Player 1 (Red AI) */}
          <div>
            <label
              htmlFor="p1-algo-select"
              className="mb-1.5 flex items-center gap-2 text-[13px] font-bold text-[var(--ink-primary)]"
            >
              <span className="h-2.5 w-2.5 rounded-full bg-[var(--p1-base)]" />
              <span>Kırmızı AI · Algoritma &amp; Derinlik</span>
            </label>
            <div className="relative mb-2">
              <select
                id="p1-algo-select"
                value={p1Algorithm}
                disabled={aiLoopRunning}
                onChange={(e) => onP1AlgorithmChange(e.target.value as AlgorithmId)}
                className="focus-ring h-10 w-full cursor-pointer appearance-none rounded-[var(--radius-control)] border border-[var(--border-strong)] bg-[var(--bg-surface)] pr-9 pl-3 text-[13.5px] font-semibold text-[var(--ink-primary)] disabled:cursor-not-allowed disabled:opacity-60"
              >
                {ALGORITHM_OPTIONS.map((opt) => (
                  <option key={opt.id} value={opt.id}>
                    {opt.label}
                  </option>
                ))}
              </select>
              <ChevronDown
                aria-hidden="true"
                className="pointer-events-none absolute top-1/2 right-3 h-4 w-4 -translate-y-1/2 text-[var(--ink-secondary)]"
              />
            </div>
            <span id="p1-depth-label" className="sr-only">
              Kırmızı AI derinliği
            </span>
            <DepthButtons
              labelId="p1-depth-label"
              value={p1Depth}
              disabled={aiLoopRunning}
              onChange={onP1DepthChange}
              compact
            />
          </div>

          {/* Player 2 (Yellow AI) */}
          <div>
            <label
              htmlFor="p2-algo-select"
              className="mb-1.5 flex items-center gap-2 text-[13px] font-bold text-[var(--ink-primary)]"
            >
              <span className="h-2.5 w-2.5 rounded-full bg-[var(--p2-base)]" />
              <span>Sarı AI · Algoritma &amp; Derinlik</span>
            </label>
            <div className="relative mb-2">
              <select
                id="p2-algo-select"
                value={p2Algorithm}
                disabled={aiLoopRunning}
                onChange={(e) => onP2AlgorithmChange(e.target.value as AlgorithmId)}
                className="focus-ring h-10 w-full cursor-pointer appearance-none rounded-[var(--radius-control)] border border-[var(--border-strong)] bg-[var(--bg-surface)] pr-9 pl-3 text-[13.5px] font-semibold text-[var(--ink-primary)] disabled:cursor-not-allowed disabled:opacity-60"
              >
                {ALGORITHM_OPTIONS.map((opt) => (
                  <option key={opt.id} value={opt.id}>
                    {opt.label}
                  </option>
                ))}
              </select>
              <ChevronDown
                aria-hidden="true"
                className="pointer-events-none absolute top-1/2 right-3 h-4 w-4 -translate-y-1/2 text-[var(--ink-secondary)]"
              />
            </div>
            <span id="p2-depth-label" className="sr-only">
              Sarı AI derinliği
            </span>
            <DepthButtons
              labelId="p2-depth-label"
              value={p2Depth}
              disabled={aiLoopRunning}
              onChange={onP2DepthChange}
              compact
            />
          </div>

          {/* AI vs AI Playback Controls */}
          <div className="grid grid-cols-2 gap-2 pt-1">
            <button
              type="button"
              disabled={isTerminal && !aiLoopRunning}
              onClick={onToggleAiLoop}
              className="focus-ring flex h-10 cursor-pointer items-center justify-center gap-1.5 rounded-[var(--radius-control)] border border-[var(--action-blue)] bg-[var(--action-blue-soft)] px-3 text-[13.5px] font-bold text-[var(--action-blue)] transition-all duration-150 hover:bg-[#E1EAFF] active:scale-[0.98] disabled:cursor-not-allowed disabled:opacity-50"
            >
              {aiLoopRunning ? (
                <>
                  <Pause className="h-4 w-4 stroke-[2.2]" aria-hidden="true" />
                  <span>Duraklat</span>
                </>
              ) : (
                <>
                  <Play className="h-4 w-4 stroke-[2.2]" aria-hidden="true" />
                  <span>Başlat</span>
                </>
              )}
            </button>

            <button
              type="button"
              disabled={isTerminal || isBusy || aiLoopRunning}
              onClick={onStepAiMove}
              className="focus-ring flex h-10 cursor-pointer items-center justify-center gap-1.5 rounded-[var(--radius-control)] border border-[var(--border-strong)] bg-[var(--bg-surface)] px-3 text-[13.5px] font-semibold text-[var(--ink-primary)] transition-all duration-150 hover:bg-[var(--bg-subtle)] active:scale-[0.98] disabled:cursor-not-allowed disabled:opacity-50"
            >
              <StepForward className="h-4 w-4 stroke-[2.1]" aria-hidden="true" />
              <span>Tek Hamle</span>
            </button>
          </div>
        </div>
      )}

      <hr className="my-5 border-0 border-t border-[var(--border-subtle)]" />

      {/* Last AI Move Telemetry (Clean flat rows, zero nested cards) */}
      <div>
        <div className="flex items-center gap-2">
          <Activity
            className="h-4 w-4 shrink-0 text-[var(--action-blue)] stroke-[2.2]"
            aria-hidden="true"
          />
          <h3 className="m-0 text-[15px] font-bold tracking-[-0.01em] text-[var(--ink-primary)]">
            Son Yapay Zekâ Hamlesi
          </h3>
        </div>

        <dl className="mt-3.5 space-y-3">
          <div className="flex items-center justify-between gap-3">
            <dt className="flex items-center gap-2 text-[14px] font-medium text-[var(--ink-secondary)]">
              <Clock
                className="h-4 w-4 shrink-0 text-[var(--ink-muted)] stroke-[2]"
                aria-hidden="true"
              />
              <span>Arama süresi</span>
            </dt>
            <dd className="m-0 text-[16px] font-extrabold tabular-nums text-[var(--ink-primary)]">
              {lastMetrics ? `${trMs.format(lastMetrics.elapsedMs)} ms` : "—"}
            </dd>
          </div>

          <div className="flex items-center justify-between gap-3">
            <dt className="flex items-center gap-2 text-[14px] font-medium text-[var(--ink-secondary)]">
              <GitFork
                className="h-4 w-4 shrink-0 text-[var(--ink-muted)] stroke-[2]"
                aria-hidden="true"
              />
              <span>Ziyaret edilen düğüm sayısı</span>
            </dt>
            <dd className="m-0 text-[16px] font-extrabold tabular-nums text-[var(--ink-primary)]">
              {lastMetrics ? trNumber.format(lastMetrics.visitedNodes) : "—"}
            </dd>
          </div>
        </dl>
      </div>

      {/* Primary & Secondary Actions */}
      <div className="mt-5 flex flex-col gap-2.5">
        <button
          type="button"
          disabled={isTerminal || isBusy}
          title={
            isTerminal
              ? "Bitmiş oyun tahtasında karşılaştırma çalıştırılamaz"
              : undefined
          }
          onClick={onCompare}
          className="focus-ring flex h-12 w-full cursor-pointer items-center justify-center gap-2 rounded-[var(--radius-control)] bg-[var(--action-blue)] px-4 text-[14.5px] font-bold text-white shadow-[var(--shadow-btn-primary)] transition-all duration-150 ease-out hover:bg-[var(--action-blue-hover)] active:scale-[0.985] active:bg-[var(--action-blue-active)] disabled:cursor-not-allowed disabled:opacity-55 disabled:shadow-none"
        >
          <BarChart2
            className="h-[18px] w-[18px] shrink-0 stroke-[2.2]"
            aria-hidden="true"
          />
          <span>Algoritmaları Karşılaştır</span>
        </button>

        <button
          type="button"
          onClick={onNewGame}
          className="focus-ring flex h-11 w-full cursor-pointer items-center justify-center gap-2 rounded-[var(--radius-control)] border border-[var(--border-strong)] bg-[var(--bg-surface)] px-4 text-[14.5px] font-semibold text-[var(--ink-primary)] transition-all duration-150 ease-out hover:border-[#9EB0CE] hover:bg-[var(--bg-subtle)] active:scale-[0.985] active:bg-[var(--bg-hover)]"
        >
          <RotateCcw className="h-4 w-4 shrink-0 stroke-[2.1]" aria-hidden="true" />
          <span>Yeni Oyun</span>
        </button>
      </div>
    </aside>
  );
}
