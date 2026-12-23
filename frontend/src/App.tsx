import { useCallback, useEffect, useState } from "react";
import { TopNav } from "./components/TopNav";
import { ComparePage } from "./pages/ComparePage";
import { GamePage } from "./pages/GamePage";
import { ResultsPage } from "./pages/ResultsPage";
import type {
  AlgorithmId,
  CompareApiResponse,
  GameMode,
  GameStateData,
  LastAiMetrics,
  NavTab,
  SearchDepth,
} from "./types/game";
import { createInitialGameState } from "./utils/boardHelpers";

function tabFromPath(pathname: string): NavTab {
  if (pathname.startsWith("/karsilastirma")) return "karsilastirma";
  if (pathname.startsWith("/sonuclar")) return "sonuclar";
  return "oyun";
}

function pathForTab(tab: NavTab): string {
  if (tab === "karsilastirma") return "/karsilastirma";
  if (tab === "sonuclar") return "/sonuclar";
  return "/";
}

export function App() {
  const [activeTab, setActiveTab] = useState<NavTab>(() =>
    tabFromPath(window.location.pathname)
  );
  const [gameState, setGameState] = useState<GameStateData>(() =>
    createInitialGameState()
  );
  const [lastMetrics, setLastMetrics] = useState<LastAiMetrics | null>(null);
  const [mode, setMode] = useState<GameMode>("human_vs_ai");
  const [algorithm, setAlgorithm] = useState<AlgorithmId>("ga_frozen");
  const [depth, setDepth] = useState<SearchDepth>(4);
  const [p1Algorithm, setP1Algorithm] = useState<AlgorithmId>("ga_frozen");
  const [p1Depth, setP1Depth] = useState<SearchDepth>(4);
  const [p2Algorithm, setP2Algorithm] = useState<AlgorithmId>("center_first");
  const [p2Depth, setP2Depth] = useState<SearchDepth>(4);

  const [compareAutoToken, setCompareAutoToken] = useState(0);
  const [cachedComparison, setCachedComparison] =
    useState<CompareApiResponse | null>(null);

  const navigateTo = useCallback((tab: NavTab) => {
    setActiveTab(tab);
    const nextPath = pathForTab(tab);
    if (window.location.pathname !== nextPath) {
      window.history.pushState({ tab }, "", nextPath);
    }
  }, []);

  useEffect(() => {
    const onPopState = () => {
      setActiveTab(tabFromPath(window.location.pathname));
    };
    window.addEventListener("popstate", onPopState);
    return () => window.removeEventListener("popstate", onPopState);
  }, []);

  const compareDepth: SearchDepth =
    mode === "human_vs_ai"
      ? depth
      : gameState.next_player === 2
        ? p2Depth
        : p1Depth;

  const handleCompareNow = () => {
    setCompareAutoToken((prev) => prev + 1);
    navigateTo("karsilastirma");
  };

  return (
    <div className="min-h-dvh bg-[var(--bg-page)] text-[var(--ink-primary)]">
      <TopNav activeTab={activeTab} onSelectTab={navigateTo} />

      {activeTab === "oyun" && (
        <GamePage
          gameState={gameState}
          setGameState={setGameState}
          lastMetrics={lastMetrics}
          setLastMetrics={setLastMetrics}
          mode={mode}
          setMode={setMode}
          algorithm={algorithm}
          setAlgorithm={setAlgorithm}
          depth={depth}
          setDepth={setDepth}
          p1Algorithm={p1Algorithm}
          setP1Algorithm={setP1Algorithm}
          p1Depth={p1Depth}
          setP1Depth={setP1Depth}
          p2Algorithm={p2Algorithm}
          setP2Algorithm={setP2Algorithm}
          p2Depth={p2Depth}
          setP2Depth={setP2Depth}
          onCompareNow={handleCompareNow}
        />
      )}

      {activeTab === "karsilastirma" && (
        <ComparePage
          snapshotState={gameState}
          initialDepth={compareDepth}
          autoRunToken={compareAutoToken}
          onConsumeAutoRun={() => setCompareAutoToken(0)}
          cachedResult={cachedComparison}
          onCacheResult={setCachedComparison}
          onBackToGame={() => navigateTo("oyun")}
        />
      )}

      {activeTab === "sonuclar" && (
        <ResultsPage onBackToGame={() => navigateTo("oyun")} />
      )}
    </div>
  );
}

export default App;
