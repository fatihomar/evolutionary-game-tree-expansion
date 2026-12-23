import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AlertCircle, LayoutGrid, RefreshCw, Undo2 } from "lucide-react";
import { ApiError, fetchGameState, requestAiMove } from "../api/client";
import { ConnectFourBoard } from "../components/ConnectFourBoard";
import { ControlPanel } from "../components/ControlPanel";
import { Disc } from "../components/Disc";
import {
  EXAMPLE_POSITION_MOVES,
  type AlgorithmId,
  type GameMode,
  type GameStateData,
  type LastAiMetrics,
  type SearchDepth,
} from "../types/game";
import {
  buildMoveNumberGrid,
  createInitialGameState,
  isSameMoveSequence,
} from "../utils/boardHelpers";

interface GamePageProps {
  gameState: GameStateData;
  setGameState: React.Dispatch<React.SetStateAction<GameStateData>>;
  lastMetrics: LastAiMetrics | null;
  setLastMetrics: React.Dispatch<React.SetStateAction<LastAiMetrics | null>>;
  mode: GameMode;
  setMode: React.Dispatch<React.SetStateAction<GameMode>>;
  algorithm: AlgorithmId;
  setAlgorithm: React.Dispatch<React.SetStateAction<AlgorithmId>>;
  depth: SearchDepth;
  setDepth: React.Dispatch<React.SetStateAction<SearchDepth>>;
  p1Algorithm: AlgorithmId;
  setP1Algorithm: React.Dispatch<React.SetStateAction<AlgorithmId>>;
  p1Depth: SearchDepth;
  setP1Depth: React.Dispatch<React.SetStateAction<SearchDepth>>;
  p2Algorithm: AlgorithmId;
  setP2Algorithm: React.Dispatch<React.SetStateAction<AlgorithmId>>;
  p2Depth: SearchDepth;
  setP2Depth: React.Dispatch<React.SetStateAction<SearchDepth>>;
  onCompareNow: () => void;
}

export function GamePage({
  gameState,
  setGameState,
  lastMetrics,
  setLastMetrics,
  mode,
  setMode,
  algorithm,
  setAlgorithm,
  depth,
  setDepth,
  p1Algorithm,
  setP1Algorithm,
  p1Depth,
  setP1Depth,
  p2Algorithm,
  setP2Algorithm,
  p2Depth,
  setP2Depth,
  onCompareNow,
}: GamePageProps) {
  const [animatedMoveNumber, setAnimatedMoveNumber] = useState<number | null>(null);
  const [isThinking, setIsThinking] = useState(false);
  const [isSyncing, setIsSyncing] = useState(false);
  const [aiLoopRunning, setAiLoopRunning] = useState(false);
  const [confirmExampleLoad, setConfirmExampleLoad] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [pendingRetryAi, setPendingRetryAi] = useState(false);

  const gameVersionRef = useRef(0);
  const abortRef = useRef<AbortController | null>(null);
  const loopTimerRef = useRef<number | null>(null);

  const cancelInFlight = useCallback(() => {
    gameVersionRef.current += 1;
    if (abortRef.current) {
      abortRef.current.abort();
      abortRef.current = null;
    }
    if (loopTimerRef.current !== null) {
      window.clearTimeout(loopTimerRef.current);
      loopTimerRef.current = null;
    }
    setIsThinking(false);
    setIsSyncing(false);
    setPendingRetryAi(false);
  }, []);

  // Always stop requests and AI vs AI loop when unmounting / leaving Oyun tab
  useEffect(() => {
    return () => {
      cancelInFlight();
    };
  }, [cancelInFlight]);

  const moveNumberGrid = useMemo(
    () => buildMoveNumberGrid(gameState.moves),
    [gameState.moves]
  );

  const isExampleState = isSameMoveSequence(gameState.moves, EXAMPLE_POSITION_MOVES);
  const hasInProgressGame =
    gameState.moves.length > 0 && !gameState.is_terminal && !isExampleState;

  const isBusy = isThinking || isSyncing;

  const triggerAiTurn = useCallback(
    async (
      currentMoves: readonly number[],
      chosenAlgo: AlgorithmId,
      chosenDepth: SearchDepth,
      version: number
    ): Promise<GameStateData | null> => {
      const controller = new AbortController();
      abortRef.current = controller;
      setIsThinking(true);
      setErrorMessage(null);
      setPendingRetryAi(false);

      try {
        const res = await requestAiMove(
          currentMoves,
          chosenAlgo,
          chosenDepth,
          controller.signal
        );
        if (gameVersionRef.current !== version) {
          return null;
        }
        setGameState(res.state);
        setAnimatedMoveNumber(res.state.move_count);
        setLastMetrics({
          elapsedMs: res.ai_move.elapsed_ms,
          visitedNodes: res.ai_move.visited_nodes,
          expandedNodes: res.ai_move.expanded_nodes,
          algorithm: res.ai_move.algorithm,
          depth: res.ai_move.depth,
          player: res.state.move_count % 2 === 1 ? 1 : 2,
        });
        return res.state;
      } catch (err) {
        if (err instanceof DOMException && err.name === "AbortError") {
          return null;
        }
        if (gameVersionRef.current !== version) {
          return null;
        }
        const message =
          err instanceof ApiError
            ? err.message
            : "Yapay zekâ hamlesi alınırken beklenmeyen bir hata oluştu.";
        setErrorMessage(message);
        setPendingRetryAi(true);
        setAiLoopRunning(false);
        return null;
      } finally {
        if (gameVersionRef.current === version) {
          setIsThinking(false);
          if (abortRef.current === controller) {
            abortRef.current = null;
          }
        }
      }
    },
    [setGameState, setLastMetrics]
  );

  const handleDropColumn = useCallback(
    async (col: number) => {
      if (mode !== "human_vs_ai") return;
      if (isBusy || gameState.is_terminal || gameState.next_player !== 1) return;
      if (!gameState.legal_moves.includes(col)) return;

      setConfirmExampleLoad(false);
      setErrorMessage(null);
      setPendingRetryAi(false);

      const version = gameVersionRef.current;
      const candidateMoves = [...gameState.moves, col];
      const controller = new AbortController();
      abortRef.current = controller;
      setIsSyncing(true);

      let confirmedHumanState: GameStateData;
      try {
        confirmedHumanState = await fetchGameState(candidateMoves, controller.signal);
        if (gameVersionRef.current !== version) return;
        setGameState(confirmedHumanState);
        setAnimatedMoveNumber(confirmedHumanState.move_count);
      } catch (err) {
        if (err instanceof DOMException && err.name === "AbortError") return;
        if (gameVersionRef.current !== version) return;
        setErrorMessage(
          err instanceof ApiError
            ? err.message
            : "Hamle doğrulanırken sunucu hatası oluştu."
        );
        return;
      } finally {
        if (gameVersionRef.current === version) {
          setIsSyncing(false);
          if (abortRef.current === controller) {
            abortRef.current = null;
          }
        }
      }

      if (!confirmedHumanState.is_terminal) {
        await triggerAiTurn(confirmedHumanState.moves, algorithm, depth, version);
      }
    },
    [mode, isBusy, gameState, setGameState, triggerAiTurn, algorithm, depth]
  );

  const handleRetryAi = useCallback(() => {
    if (gameState.is_terminal || isBusy) return;
    const version = gameVersionRef.current;
    if (mode === "human_vs_ai") {
      void triggerAiTurn(gameState.moves, algorithm, depth, version);
    } else {
      const activePlayer = gameState.next_player ?? 1;
      const chosenAlgo = activePlayer === 1 ? p1Algorithm : p2Algorithm;
      const chosenDepth = activePlayer === 1 ? p1Depth : p2Depth;
      void triggerAiTurn(gameState.moves, chosenAlgo, chosenDepth, version);
    }
  }, [
    gameState,
    isBusy,
    mode,
    triggerAiTurn,
    algorithm,
    depth,
    p1Algorithm,
    p1Depth,
    p2Algorithm,
    p2Depth,
  ]);

  const handleStepAiMove = useCallback(async () => {
    if (mode !== "ai_vs_ai" || gameState.is_terminal || isBusy) return;
    const activePlayer = gameState.next_player ?? 1;
    const chosenAlgo = activePlayer === 1 ? p1Algorithm : p2Algorithm;
    const chosenDepth = activePlayer === 1 ? p1Depth : p2Depth;
    const version = gameVersionRef.current;
    await triggerAiTurn(gameState.moves, chosenAlgo, chosenDepth, version);
  }, [
    mode,
    gameState,
    isBusy,
    p1Algorithm,
    p1Depth,
    p2Algorithm,
    p2Depth,
    triggerAiTurn,
  ]);

  // Controlled single-step AI vs AI loop
  useEffect(() => {
    if (mode !== "ai_vs_ai" || !aiLoopRunning) return;
    if (gameState.is_terminal) {
      setAiLoopRunning(false);
      return;
    }
    if (isBusy) return;

    const version = gameVersionRef.current;
    loopTimerRef.current = window.setTimeout(() => {
      loopTimerRef.current = null;
      if (gameVersionRef.current !== version) return;
      const activePlayer = gameState.next_player ?? 1;
      const chosenAlgo = activePlayer === 1 ? p1Algorithm : p2Algorithm;
      const chosenDepth = activePlayer === 1 ? p1Depth : p2Depth;
      void triggerAiTurn(gameState.moves, chosenAlgo, chosenDepth, version);
    }, 320);

    return () => {
      if (loopTimerRef.current !== null) {
        window.clearTimeout(loopTimerRef.current);
        loopTimerRef.current = null;
      }
    };
  }, [
    mode,
    aiLoopRunning,
    gameState,
    isBusy,
    p1Algorithm,
    p1Depth,
    p2Algorithm,
    p2Depth,
    triggerAiTurn,
  ]);

  const handleNewGame = useCallback(() => {
    setAiLoopRunning(false);
    cancelInFlight();
    setConfirmExampleLoad(false);
    setErrorMessage(null);
    setAnimatedMoveNumber(null);
    setLastMetrics(null);
    setGameState(createInitialGameState());
  }, [cancelInFlight, setGameState, setLastMetrics]);

  const handleUndo = useCallback(async () => {
    if (gameState.moves.length === 0) return;
    setAiLoopRunning(false);
    cancelInFlight();
    setConfirmExampleLoad(false);
    setErrorMessage(null);

    let targetMoves: number[];
    if (mode === "human_vs_ai") {
      // Return to last human (Player 1) decision point:
      // Even move count -> Player 1 is next, undo 2 plies (AI + human) if >= 2
      // Odd move count -> Player 1 just moved (won or AI failed/cancelled), undo 1 ply
      const removeCount =
        gameState.moves.length % 2 === 1
          ? 1
          : Math.min(2, gameState.moves.length);
      targetMoves = gameState.moves.slice(0, gameState.moves.length - removeCount);
    } else {
      targetMoves = gameState.moves.slice(0, -1);
    }

    if (targetMoves.length === 0) {
      setAnimatedMoveNumber(null);
      setLastMetrics(null);
      setGameState(createInitialGameState());
      return;
    }

    const version = gameVersionRef.current;
    const controller = new AbortController();
    abortRef.current = controller;
    setIsSyncing(true);

    try {
      const nextState = await fetchGameState(targetMoves, controller.signal);
      if (gameVersionRef.current !== version) return;
      setAnimatedMoveNumber(null);
      setLastMetrics(null);
      setGameState(nextState);
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") return;
      if (gameVersionRef.current !== version) return;
      setErrorMessage(
        err instanceof ApiError
          ? err.message
          : "Geri alma sırasında sunucuya ulaşılamadı."
      );
    } finally {
      if (gameVersionRef.current === version) {
        setIsSyncing(false);
        if (abortRef.current === controller) {
          abortRef.current = null;
        }
      }
    }
  }, [gameState.moves, mode, cancelInFlight, setGameState, setLastMetrics]);

  const loadExamplePosition = useCallback(async () => {
    setAiLoopRunning(false);
    cancelInFlight();
    setConfirmExampleLoad(false);
    setErrorMessage(null);

    const version = gameVersionRef.current;
    const controller = new AbortController();
    abortRef.current = controller;
    setIsSyncing(true);

    try {
      const verified = await fetchGameState(EXAMPLE_POSITION_MOVES, controller.signal);
      if (gameVersionRef.current !== version) return;
      setAnimatedMoveNumber(null);
      setLastMetrics(null);
      setGameState(verified);
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") return;
      if (gameVersionRef.current !== version) return;
      setErrorMessage(
        err instanceof ApiError
          ? err.message
          : "Örnek konum doğrulanamadı."
      );
    } finally {
      if (gameVersionRef.current === version) {
        setIsSyncing(false);
        if (abortRef.current === controller) {
          abortRef.current = null;
        }
      }
    }
  }, [cancelInFlight, setGameState, setLastMetrics]);

  const handleRequestExample = () => {
    if (isExampleState) return;
    if (hasInProgressGame) {
      setConfirmExampleLoad(true);
      return;
    }
    void loadExamplePosition();
  };

  const handleModeChange = (nextMode: GameMode) => {
    if (nextMode === mode) return;
    setAiLoopRunning(false);
    cancelInFlight();
    setErrorMessage(null);
    setMode(nextMode);
  };

  const handleCompareClick = () => {
    setAiLoopRunning(false);
    cancelInFlight();
    onCompareNow();
  };

  const statusText = useMemo(() => {
    if (gameState.winner === 1) {
      return mode === "human_vs_ai" ? "Tebrikler, kazandın!" : "Kırmızı AI kazandı";
    }
    if (gameState.winner === 2) {
      return mode === "human_vs_ai" ? "Yapay zekâ kazandı" : "Sarı AI kazandı";
    }
    if (gameState.is_draw) {
      return "Berabere bitti";
    }
    if (isThinking) {
      return mode === "human_vs_ai"
        ? "Yapay zekâ düşünüyor…"
        : gameState.next_player === 1
          ? "Kırmızı AI düşünüyor…"
          : "Sarı AI düşünüyor…";
    }
    if (mode === "ai_vs_ai") {
      return gameState.next_player === 1 ? "Sıra: Kırmızı AI" : "Sıra: Sarı AI";
    }
    return gameState.next_player === 1 ? "Sıra sende" : "Yapay zekâ sırası";
  }, [gameState, isThinking, mode]);

  const statusDotPlayer = gameState.winner ?? gameState.next_player;
  const boardInteractiveDisabled =
    mode !== "human_vs_ai" ||
    isBusy ||
    gameState.is_terminal ||
    gameState.next_player !== 1;

  return (
    <main className="mx-auto flex w-full max-w-[1120px] flex-col justify-start px-4 py-4 sm:px-6 sm:py-5 lg:min-h-[calc(100dvh-69px)] lg:justify-center lg:py-5 xl:max-w-[1160px] 2xl:max-w-[1240px]">
      <div className="grid grid-cols-1 items-start gap-6 lg:grid-cols-[minmax(0,63%)_minmax(320px,1fr)] lg:gap-8 xl:gap-9">
        {/* Left Column: Board Header + Tactile Board + Compact Legend & Tools */}
        <section aria-label="Connect Four oyun alanı" className="min-w-0">
          <div className="c4-board-shell mx-auto">
            {/* Title + Active Turn Indicator */}
            <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
              <h1 className="m-0 text-[24px] leading-tight font-extrabold tracking-[-0.03em] text-[var(--ink-primary)] sm:text-[26px]">
                Connect Four
              </h1>

              <div
                role="status"
                aria-live="polite"
                className="inline-flex items-center gap-2 rounded-full bg-[var(--bg-surface)] px-3.5 py-1.5 text-[14px] font-bold text-[var(--ink-primary)] ring-1 ring-[var(--border-subtle)]"
              >
                {statusDotPlayer !== null && (
                  <Disc player={statusDotPlayer} size="xs" />
                )}
                <span>{statusText}</span>
              </div>
            </div>
          </div>

          <ConnectFourBoard
            board={gameState.board}
            moveNumberGrid={moveNumberGrid}
            nextPlayer={gameState.next_player}
            lastMove={gameState.last_move}
            winningCells={gameState.winning_cells}
            disabled={boardInteractiveDisabled}
            animatedMoveNumber={animatedMoveNumber}
            onDropColumn={(col) => {
              void handleDropColumn(col);
            }}
          />

          {/* Legend & Quiet Board Utility Controls */}
          <div className="c4-board-shell mx-auto mt-3.5">
            <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2.5 px-1">
              <div className="flex items-center gap-5 text-[14px] font-semibold text-[var(--ink-primary)]">
                <span className="inline-flex items-center gap-2">
                  <Disc player={1} size="sm" />
                  <span>{mode === "human_vs_ai" ? "Sen" : "Kırmızı AI"}</span>
                </span>
                <span className="inline-flex items-center gap-2">
                  <Disc player={2} size="sm" />
                  <span>{mode === "human_vs_ai" ? "Yapay zekâ" : "Sarı AI"}</span>
                </span>
              </div>

              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  disabled={gameState.moves.length === 0 || isSyncing}
                  onClick={() => {
                    void handleUndo();
                  }}
                  className={[
                    "focus-ring inline-flex h-10 items-center gap-1.5 rounded-lg px-2.5 text-[13.5px] font-semibold transition-all duration-150 active:scale-[0.97]",
                    gameState.moves.length === 0 || isSyncing
                      ? "cursor-not-allowed text-[var(--ink-muted)] opacity-50"
                      : "cursor-pointer text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink-primary)]",
                  ].join(" ")}
                >
                  <Undo2 className="h-4 w-4 stroke-[2.1]" aria-hidden="true" />
                  <span>Geri Al</span>
                </button>

                <span
                  aria-hidden="true"
                  className="h-4 w-px bg-[var(--border-subtle)]"
                />

                <button
                  type="button"
                  disabled={isExampleState || isSyncing}
                  onClick={handleRequestExample}
                  className={[
                    "focus-ring inline-flex h-10 items-center gap-1.5 rounded-lg px-2.5 text-[13.5px] font-semibold transition-all duration-150 active:scale-[0.97]",
                    isExampleState
                      ? "cursor-default text-[var(--action-blue)] opacity-80"
                      : "cursor-pointer text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--action-blue)]",
                  ].join(" ")}
                >
                  <LayoutGrid className="h-4 w-4 stroke-[2.1]" aria-hidden="true" />
                  <span>Örnek Konum</span>
                </button>
              </div>
            </div>

            {/* Protective inline confirmation before replacing an active match */}
            {confirmExampleLoad && (
              <div
                role="alert"
                className="mt-3 flex flex-wrap items-center justify-between gap-2 rounded-[var(--radius-control)] border border-[var(--border-strong)] bg-[var(--bg-surface)] px-3.5 py-2.5 text-[13.5px] text-[var(--ink-primary)] shadow-[var(--shadow-card)]"
              >
                <span className="font-medium">
                  Devam eden oyun silinip örnek konum yüklensin mi?
                </span>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => setConfirmExampleLoad(false)}
                    className="focus-ring h-9 cursor-pointer rounded-lg px-3 text-[13px] font-semibold text-[var(--ink-secondary)] transition-colors hover:bg-[var(--bg-hover)]"
                  >
                    Vazgeç
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      void loadExamplePosition();
                    }}
                    className="focus-ring h-9 cursor-pointer rounded-lg bg-[var(--action-blue)] px-3.5 text-[13px] font-semibold text-white transition-colors hover:bg-[var(--action-blue-hover)] active:scale-[0.97]"
                  >
                    Yükle
                  </button>
                </div>
              </div>
            )}

            {/* API Error Recovery Bar (keeps confirmed state & retries cleanly) */}
            {errorMessage && (
              <div
                role="alert"
                className="mt-3 flex flex-wrap items-center justify-between gap-2 rounded-[var(--radius-control)] border border-[#F5C2C7] bg-[#FFF5F5] px-3.5 py-2.5 text-[13px] text-[#9F1239]"
              >
                <span className="flex items-center gap-2 font-medium">
                  <AlertCircle className="h-4 w-4 shrink-0" aria-hidden="true" />
                  <span>{errorMessage}</span>
                </span>
                {pendingRetryAi && !gameState.is_terminal && (
                  <button
                    type="button"
                    onClick={handleRetryAi}
                    className="focus-ring inline-flex h-8 cursor-pointer items-center gap-1.5 rounded-lg bg-[#BE123C] px-3 text-[12.5px] font-semibold text-white hover:bg-[#9F1239]"
                  >
                    <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>Tekrar Dene</span>
                  </button>
                )}
              </div>
            )}
          </div>
        </section>

        {/* Right Column: Settings & Telemetry Card (flush with cobalt board top) */}
        <div className="lg:pt-[76px]">
          <ControlPanel
            mode={mode}
            algorithm={algorithm}
            depth={depth}
            p1Algorithm={p1Algorithm}
            p1Depth={p1Depth}
            p2Algorithm={p2Algorithm}
            p2Depth={p2Depth}
            lastMetrics={lastMetrics}
            isBusy={isBusy}
            isTerminal={gameState.is_terminal}
            aiLoopRunning={aiLoopRunning}
            onModeChange={handleModeChange}
            onAlgorithmChange={setAlgorithm}
            onDepthChange={setDepth}
            onP1AlgorithmChange={setP1Algorithm}
            onP1DepthChange={setP1Depth}
            onP2AlgorithmChange={setP2Algorithm}
            onP2DepthChange={setP2Depth}
            onToggleAiLoop={() => setAiLoopRunning((prev) => !prev)}
            onStepAiMove={() => {
              void handleStepAiMove();
            }}
            onCompare={handleCompareClick}
            onNewGame={handleNewGame}
          />
        </div>
      </div>
    </main>
  );
}
