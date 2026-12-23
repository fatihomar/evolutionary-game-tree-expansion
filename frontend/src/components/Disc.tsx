import type { CSSProperties } from "react";
import type { Player } from "../types/game";

interface DiscProps {
  player: Player;
  variant?: "solid" | "ghost";
  size?: "board" | "sm" | "xs";
  animateDrop?: boolean;
  dropRow?: number;
  isWinning?: boolean;
  isLastMove?: boolean;
}

export function Disc({
  player,
  variant = "solid",
  size = "board",
  animateDrop = false,
  dropRow = 0,
  isWinning = false,
  isLastMove = false,
}: DiscProps) {
  const isPlayerOne = player === 1;

  if (size !== "board") {
    const dim = size === "xs" ? "h-3.5 w-3.5" : "h-4 w-4";
    return (
      <span
        aria-hidden="true"
        className={[
          "relative inline-flex shrink-0 items-center justify-center rounded-full",
          dim,
          isPlayerOne ? "c4-disc-p1" : "c4-disc-p2",
        ].join(" ")}
      >
        {isPlayerOne ? (
          <span className="h-[60%] w-[60%] rounded-full border border-white/40" />
        ) : (
          <span className="h-[58%] w-[58%] rounded-full border border-dashed border-[#8A5A00]/45" />
        )}
      </span>
    );
  }

  const dropRows = dropRow + 1;
  const durationMs = Math.min(365, Math.max(165, 145 + dropRows * 36));
  const distancePct = -(dropRows * 116 + 18);

  const animStyle: CSSProperties | undefined = animateDrop
    ? ({
        "--drop-distance": `${distancePct}%`,
        "--drop-duration": `${durationMs}ms`,
      } as CSSProperties)
    : undefined;

  const surfaceClass =
    variant === "ghost"
      ? isPlayerOne
        ? "c4-disc-ghost-p1"
        : "c4-disc-ghost-p2"
      : isPlayerOne
        ? "c4-disc-p1"
        : "c4-disc-p2";

  return (
    <span
      aria-hidden="true"
      style={animStyle}
      className={[
        "relative flex h-full w-full items-center justify-center rounded-full transition-opacity duration-150",
        surfaceClass,
        animateDrop ? "c4-disc-animate" : "",
        variant === "solid" && isLastMove && !isWinning ? "c4-disc-last-move" : "",
        isWinning ? "c4-disc-winning" : "",
      ].join(" ")}
    >
      {/* Subtle sculpted specular highlight */}
      {variant === "solid" && <span className="c4-disc-sheen" />}

      {/* Tactile non-color player differentiation:
          Player 1 (Red): clean solid sculpted inner ring
          Player 2 (Yellow): clean dashed inner bevel ring (zero center dot) */}
      {variant === "solid" &&
        (isPlayerOne ? (
          <span className="pointer-events-none h-[64%] w-[64%] rounded-full border border-white/28 shadow-[inset_0_1px_2px_rgba(122,14,19,0.18)]" />
        ) : (
          <span className="pointer-events-none h-[62%] w-[62%] rounded-full border-[1.5px] border-dashed border-[#8A5A00]/32" />
        ))}
    </span>
  );
}
