import { useEffect, useRef, useState } from "react";
import { ChevronDown } from "lucide-react";
import {
  COLS,
  ROWS,
  type CellValue,
  type Coord,
  type Player,
} from "../types/game";
import { getLandingRow } from "../utils/boardHelpers";
import { Disc } from "./Disc";

interface ConnectFourBoardProps {
  board: CellValue[][];
  moveNumberGrid: (number | null)[][];
  nextPlayer: Player | null;
  lastMove: Coord | null;
  winningCells: Coord[];
  disabled?: boolean;
  animatedMoveNumber: number | null;
  onDropColumn: (col: number) => void;
}

export function ConnectFourBoard({
  board,
  moveNumberGrid,
  nextPlayer,
  lastMove,
  winningCells,
  disabled = false,
  animatedMoveNumber,
  onDropColumn,
}: ConnectFourBoardProps) {
  const [hoveredCol, setHoveredCol] = useState<number | null>(null);
  const [focusedCol, setFocusedCol] = useState<number | null>(null);
  const colButtonRefs = useRef<(HTMLButtonElement | null)[]>([]);

  const activeCol = hoveredCol ?? focusedCol;
  const winningSet = new Set(winningCells.map((c) => `${c.row},${c.col}`));

  const activeLandingRow =
    activeCol !== null && !disabled && nextPlayer !== null
      ? getLandingRow(board, activeCol)
      : null;

  // Support number keys 1-7 when not typing inside a form control
  useEffect(() => {
    const handleKeyDown = (event: KeyboardEvent) => {
      if (disabled || nextPlayer === null) return;
      const target = event.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === "INPUT" ||
          target.tagName === "SELECT" ||
          target.tagName === "TEXTAREA" ||
          target.isContentEditable)
      ) {
        return;
      }

      if (
        event.key >= "1" &&
        event.key <= "7" &&
        !event.ctrlKey &&
        !event.metaKey &&
        !event.altKey
      ) {
        const col = Number(event.key) - 1;
        if (getLandingRow(board, col) !== null) {
          event.preventDefault();
          colButtonRefs.current[col]?.focus();
          onDropColumn(col);
        }
      }
    };

    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [board, disabled, nextPlayer, onDropColumn]);

  const handleColumnKeyDown = (
    col: number,
    event: React.KeyboardEvent<HTMLButtonElement>
  ) => {
    if (event.key === "ArrowLeft") {
      event.preventDefault();
      const prev = (col + COLS - 1) % COLS;
      setFocusedCol(prev);
      colButtonRefs.current[prev]?.focus();
    } else if (event.key === "ArrowRight") {
      event.preventDefault();
      const next = (col + 1) % COLS;
      setFocusedCol(next);
      colButtonRefs.current[next]?.focus();
    }
  };

  return (
    <div
      className="c4-board-shell mx-auto select-none"
      onMouseLeave={() => setHoveredCol(null)}
    >
      {/* Clear projector-legible column numbers (1..7) above the board */}
      <div
        aria-hidden="true"
        className="mb-2 grid grid-cols-7 gap-[clamp(6px,1.2vw,12px)] px-[clamp(10px,2vw,18px)]"
      >
        {Array.from({ length: COLS }, (_, col) => {
          const landing = getLandingRow(board, col);
          const isHighlighted =
            activeCol === col && landing !== null && !disabled && nextPlayer !== null;

          return (
            <div key={col} className="flex h-6 items-center justify-center">
              <span
                className={[
                  "inline-flex items-center gap-0.5 rounded-full px-2 py-0.5 text-[13.5px] leading-none font-bold tabular-nums transition-all duration-150 ease-out",
                  isHighlighted
                    ? nextPlayer === 1
                      ? "translate-y-0 bg-[#FEECEE] text-[#C8282E] shadow-[0_1px_2px_rgba(200,40,46,0.12)]"
                      : "translate-y-0 bg-[#FFF5D6] text-[#7D5300] shadow-[0_1px_2px_rgba(125,83,0,0.12)]"
                    : "text-[var(--ink-secondary)] opacity-85",
                ].join(" ")}
              >
                <span>{col + 1}</span>
                {isHighlighted && <ChevronDown className="h-3.5 w-3.5 stroke-[2.6]" />}
              </span>
            </div>
          );
        })}
      </div>

      {/* Main cobalt Connect Four frame */}
      <div
        role="grid"
        aria-label="Connect Four oyun tahtası, 7 sütun ve 6 satır"
        className="c4-board-frame relative p-[clamp(10px,2vw,18px)]"
      >
        {/* Dedicated inner clipping wrapper keeps falling discs strictly inside board bounds */}
        <div className="c4-drop-clip p-[3px] -m-[3px]">
          <div className="grid grid-cols-7 gap-[clamp(6px,1.25vw,12px)]">
            {Array.from({ length: ROWS }, (_, row) =>
              Array.from({ length: COLS }, (_, col) => {
                const cell = board[row][col];
                const moveNum = moveNumberGrid[row][col];
                const isGhost =
                  cell === 0 &&
                  activeCol === col &&
                  activeLandingRow === row &&
                  nextPlayer !== null &&
                  !disabled;
                const isWinning = winningSet.has(`${row},${col}`);
                const isLast =
                  lastMove !== null && lastMove.row === row && lastMove.col === col;
                const shouldAnimate =
                  moveNum !== null && animatedMoveNumber === moveNum;

                return (
                  <div
                    key={`${row}-${col}`}
                    role="gridcell"
                    aria-label={
                      cell === 1
                        ? `Sütun ${col + 1}, Satır ${row + 1}: Sen (Kırmızı)`
                        : cell === 2
                          ? `Sütun ${col + 1}, Satır ${row + 1}: Yapay zekâ (Sarı)`
                          : `Sütun ${col + 1}, Satır ${row + 1}: Boş`
                    }
                    className="c4-hole relative aspect-square w-full rounded-full p-[1%]"
                  >
                    {cell !== 0 && (
                      <Disc
                        key={`piece-${row}-${col}-${moveNum ?? "init"}`}
                        player={cell}
                        variant="solid"
                        animateDrop={shouldAnimate}
                        dropRow={row}
                        isWinning={isWinning}
                        isLastMove={isLast}
                      />
                    )}
                    {isGhost && nextPlayer !== null && (
                      <Disc player={nextPlayer} variant="ghost" />
                    )}
                  </div>
                );
              })
            )}
          </div>
        </div>

        {/* Full-height column interaction overlay (outside clip layer for crisp focus ring) */}
        <div className="absolute inset-0 grid grid-cols-7 gap-[clamp(6px,1.25vw,12px)] p-[clamp(10px,2vw,18px)]">
          {Array.from({ length: COLS }, (_, col) => {
            const landingRow = getLandingRow(board, col);
            const isPlayable = !disabled && nextPlayer !== null && landingRow !== null;
            const isActive = activeCol === col && isPlayable;

            return (
              <button
                key={col}
                ref={(el) => {
                  colButtonRefs.current[col] = el;
                }}
                type="button"
                disabled={!isPlayable}
                aria-label={
                  landingRow !== null
                    ? `Sütun ${col + 1} için hamle yap (${landingRow + 1}. satıra düşer)`
                    : `Sütun ${col + 1} dolu`
                }
                onMouseEnter={() => setHoveredCol(col)}
                onFocus={() => setFocusedCol(col)}
                onBlur={() => setFocusedCol((prev) => (prev === col ? null : prev))}
                onKeyDown={(e) => handleColumnKeyDown(col, e)}
                onClick={() => {
                  if (isPlayable) {
                    onDropColumn(col);
                  }
                }}
                className={[
                  "c4-col-trigger h-full w-full rounded-xl transition-colors duration-150",
                  isPlayable ? "cursor-pointer" : "cursor-default",
                  isActive ? "bg-white/[0.08]" : "bg-transparent",
                ].join(" ")}
              />
            );
          })}
        </div>
      </div>
    </div>
  );
}
