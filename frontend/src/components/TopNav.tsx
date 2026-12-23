import { BrandMark } from "./BrandMark";
import type { NavTab } from "../types/game";

interface TopNavProps {
  activeTab: NavTab;
  previewMode?: boolean;
  onSelectTab?: (tab: NavTab) => void;
}

const NAV_ITEMS: readonly { id: NavTab; label: string; previewHint: string }[] = [
  { id: "oyun", label: "Oyun", previewHint: "" },
  {
    id: "karsilastirma",
    label: "Karşılaştırma",
    previewHint: "Tasarım önizlemesi — canlı karşılaştırma 4. adımda bağlanacak",
  },
  {
    id: "sonuclar",
    label: "Sonuçlar",
    previewHint: "Tasarım önizlemesi — Stage 9 deney sonuçları 5. adımda bağlanacak",
  },
];

export function TopNav({
  activeTab,
  previewMode = false,
  onSelectTab,
}: TopNavProps) {
  return (
    <header className="sticky top-0 z-30 border-b border-[var(--border-subtle)] bg-[var(--bg-surface)]">
      <div className="mx-auto flex min-h-[68px] max-w-[1120px] flex-wrap items-center justify-between gap-x-4 gap-y-1.5 px-4 py-1.5 sm:px-6 sm:py-0 xl:max-w-[1160px] 2xl:max-w-[1240px]">
        <div className="flex items-center gap-2.5">
          <BrandMark />
          <span className="text-[19px] font-extrabold tracking-[-0.025em] text-[var(--ink-primary)] sm:text-[20px]">
            EvoSearch AI
          </span>
        </div>

        <nav
          aria-label="Ana gezinme"
          className="flex items-center gap-1 sm:gap-2"
        >
          {NAV_ITEMS.map((item) => {
            const isActive = item.id === activeTab;
            const isDisabled = previewMode && item.id !== "oyun";

            return (
              <button
                key={item.id}
                type="button"
                disabled={isDisabled}
                title={isDisabled ? item.previewHint : undefined}
                aria-current={isActive ? "page" : undefined}
                onClick={() => {
                  if (!isDisabled) {
                    onSelectTab?.(item.id);
                  }
                }}
                className={[
                  "focus-ring relative flex h-11 items-center rounded-lg px-2.5 text-[14px] transition-colors sm:px-3.5 sm:text-[15px]",
                  isActive
                    ? "font-bold text-[var(--action-blue)]"
                    : isDisabled
                      ? "cursor-not-allowed font-medium text-[var(--ink-muted)] opacity-60"
                      : "cursor-pointer font-semibold text-[var(--ink-primary)] hover:bg-[var(--bg-hover)] hover:text-[var(--action-blue)]",
                ].join(" ")}
              >
                <span>{item.label}</span>
                {isActive && (
                  <span
                    aria-hidden="true"
                    className="absolute right-2.5 bottom-1 left-2.5 h-[2.5px] rounded-full bg-[var(--action-blue)] sm:right-3.5 sm:left-3.5"
                  />
                )}
              </button>
            );
          })}
        </nav>
      </div>
    </header>
  );
}
