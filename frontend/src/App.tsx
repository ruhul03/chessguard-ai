import { useCallback, useState } from 'react';
import { Award, BarChart3, Cpu, ShieldCheck } from 'lucide-react';
import { CheatingDetectorTab } from './components/CheatingDetectorTab';
import { GameReviewTab } from './components/GameReviewTab';
import { LiveBoardTab } from './components/LiveBoardTab';
import { ModelComparisonTab } from './components/ModelComparisonTab';

type TabKey = 'live' | 'review' | 'detector' | 'benchmarks';

export function App() {
  const [activeTab, setActiveTab] = useState<TabKey>('live');
  const [visitedTabs, setVisitedTabs] = useState<Record<TabKey, boolean>>({
    live: true,
    review: false,
    detector: false,
    benchmarks: false,
  });
  const [sharedPgn, setSharedPgn] = useState<string | null>(null);
  const [sharedReviewPgn, setSharedReviewPgn] = useState<{
    pgn: string;
    autoRun?: boolean;
    nonce: number;
  } | null>(null);
  const [sharedFen, setSharedFen] = useState<{ fen: string; nonce: number } | null>(null);

  const switchTab = useCallback((tab: TabKey) => {
    setActiveTab(tab);
    setVisitedTabs((prev) => (prev[tab] ? prev : { ...prev, [tab]: true }));
    window.setTimeout(() => {
      window.dispatchEvent(new Event('resize'));
    }, 30);
  }, []);

  const handleSendToDetector = useCallback(
    (pgn: string) => {
      setSharedPgn(pgn);
      switchTab('detector');
    },
    [switchTab]
  );

  const handleSendToReview = useCallback(
    (pgn: string, autoRun = true) => {
      setSharedReviewPgn({ pgn, autoRun, nonce: Date.now() });
      switchTab('review');
    },
    [switchTab]
  );

  const handleOpenInLiveBoard = useCallback(
    (fen: string) => {
      setSharedFen({ fen, nonce: Date.now() });
      switchTab('live');
    },
    [switchTab]
  );

  return (
    <div className="min-h-screen bg-[#161512] text-stone-100 flex flex-col">
      {/* Top Navigation */}
      <header className="border-b border-stone-800 bg-[#1b1a17]/95 backdrop-blur sticky top-0 z-20">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 py-3 flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-lg bg-emerald-600/20 border border-emerald-500/40 flex items-center justify-center text-emerald-400 font-bold text-lg">
              ♞
            </div>
            <div>
              <h1 className="text-base sm:text-lg font-bold tracking-tight text-stone-100">
                ChessGuard AI
              </h1>
              <p className="text-[11px] text-stone-400">
                Engine Cheating Detection, Game Review & Real-Time Win/Loss Analysis
              </p>
            </div>
          </div>

          <nav className="flex flex-wrap items-center gap-1.5 bg-[#141310] p-1 rounded-xl border border-stone-800">
            <button
              onClick={() => switchTab('live')}
              className={`flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg text-xs font-semibold transition cursor-pointer ${
                activeTab === 'live'
                  ? 'bg-emerald-600 text-white shadow'
                  : 'text-stone-400 hover:text-stone-200'
              }`}
            >
              <Cpu className="w-3.5 h-3.5" /> Live Board & Suggestions
            </button>
            <button
              onClick={() => switchTab('review')}
              className={`flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg text-xs font-semibold transition cursor-pointer ${
                activeTab === 'review'
                  ? 'bg-emerald-600 text-white shadow'
                  : 'text-stone-400 hover:text-stone-200'
              }`}
            >
              <Award className="w-3.5 h-3.5" /> Game Review
            </button>
            <button
              onClick={() => switchTab('detector')}
              className={`flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg text-xs font-semibold transition cursor-pointer ${
                activeTab === 'detector'
                  ? 'bg-emerald-600 text-white shadow'
                  : 'text-stone-400 hover:text-stone-200'
              }`}
            >
              <ShieldCheck className="w-3.5 h-3.5" /> PGN Cheating Detector
            </button>
            <button
              onClick={() => switchTab('benchmarks')}
              className={`flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg text-xs font-semibold transition cursor-pointer ${
                activeTab === 'benchmarks'
                  ? 'bg-emerald-600 text-white shadow'
                  : 'text-stone-400 hover:text-stone-200'
              }`}
            >
              <BarChart3 className="w-3.5 h-3.5" /> ML & Clustering Benchmarks
            </button>
          </nav>
        </div>
      </header>

      {/* Main Content (preserves live WS, analysis, and review state across tab switches) */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 py-6">
        <div className={activeTab === 'live' ? '' : 'hidden'}>
          <LiveBoardTab
            onSendToDetector={handleSendToDetector}
            onSendToReview={(pgn) => handleSendToReview(pgn, true)}
            externalFen={sharedFen}
          />
        </div>
        {visitedTabs.review && (
          <div className={activeTab === 'review' ? '' : 'hidden'}>
            <GameReviewTab
              externalPgn={sharedReviewPgn}
              onSendToDetector={handleSendToDetector}
              onOpenInLiveBoard={handleOpenInLiveBoard}
            />
          </div>
        )}
        {visitedTabs.detector && (
          <div className={activeTab === 'detector' ? '' : 'hidden'}>
            <CheatingDetectorTab
              externalPgn={sharedPgn}
              onOpenInLiveBoard={handleOpenInLiveBoard}
              onOpenInReview={(pgn) => handleSendToReview(pgn, true)}
            />
          </div>
        )}
        {visitedTabs.benchmarks && (
          <div className={activeTab === 'benchmarks' ? '' : 'hidden'}>
            <ModelComparisonTab />
          </div>
        )}
      </main>
    </div>
  );
}

export default App;
