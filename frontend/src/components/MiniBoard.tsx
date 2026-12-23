import { COLS, ROWS, type CellValue, type Coord } from "../types/game";

interface MiniBoardProps {
  board: CellValue[][];
  lastMove?: Coord | null;
  highlightedColumn?: number | null;
}

export function MiniBoard({
  board,
  lastMove = null,
  highlightedColumn = null,
}: MiniBoardProps) {
  return (
    <div
      aria-label="Karşılaştırılan konumun küçük tahta görünümü"
      className="c4-board-frame w-full max-w-[232px] p-2.5"
    >
      <div className="grid grid-cols-7 gap-1.5">
        {Array.from({ length: ROWS }, (_, row) =>
          Array.from({ length: COLS }, (_, col) => {
            const cell = board[row][col];
            const isLast =
              lastMove !== null && lastMove.row === row && lastMove.col === col;
            const isSuggestedCol = highlightedColumn === col && cell === 0;

            return (
              <div
                key={`${row}-${col}`}
                className={[
                  "c4-hole relative aspect-square w-full rounded-full p-[2%]",
                  isSuggestedCol ? "ring-1 ring-white/40" : "",
                ].join(" ")}
              >
                {cell !== 0 && (
                  <span
                    className={[
                      "block h-full w-full rounded-full",
                      cell === 1 ? "c4-disc-p1" : "c4-disc-p2",
                      isLast ? "ring-[1.5px] ring-white" : "",
                    ].join(" ")}
                  />
                )}
              </div>
            );
          })
        )}
      </div>
    </div>
  );
}
