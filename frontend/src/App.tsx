import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Activity,
  BarChart3,
  Bird,
  Boxes,
  Compass,
  Cpu,
  History,
  KeyRound,
  Leaf,
  Loader2,
  Menu,
  Microscope,
  PanelLeftClose,
  PanelLeftOpen,
  Radar,
  RefreshCw,
  Sparkles,
  X,
} from 'lucide-react';
import {
  API_BASE_URL,
  EchoesApiError,
  fetchModelInfo,
  fetchSpecies,
  waitForBackendReady,
} from './lib/api';
import { getOrCreateSessionId, rotateSessionId } from './lib/session';
import {
  BackendConnectionPhase,
  HealthData,
  ModelInfoData,
  ReadyData,
  SpeciesResponseData,
} from './types/api';
import { LandingPage } from './pages/LandingPage';
import { InvestigatePage } from './pages/InvestigatePage';
import { DashboardPage } from './pages/DashboardPage';
import { HistoryPage } from './pages/HistoryPage';
import { ClustersAlertsPage } from './pages/ClustersAlertsPage';
import { ModelsSpeciesPage } from './pages/ModelsSpeciesPage';
import { GhostPopulationPage } from './pages/GhostPopulationPage';
import { AdaptionPage } from './pages/AdaptionPage';
import { SpeciesExplorerPage } from './pages/SpeciesExplorerPage';

export type TabKey =
  | 'landing'
  | 'investigate'
  | 'dashboard'
  | 'history'
  | 'clusters'
  | 'ghost'
  | 'adaption'
  | 'models'
  | 'species';

interface NavGroup {
  section: string;
  items: Array<{ key: TabKey; label: string; icon: React.ReactNode }>;
}

const NAV_GROUPS: NavGroup[] = [
  {
    section: 'OVERVIEW',
    items: [
      { key: 'landing', label: 'Overview', icon: <Compass className="h-4 w-4 shrink-0" /> },
      { key: 'dashboard', label: 'Analytics Dashboard', icon: <BarChart3 className="h-4 w-4 shrink-0" /> },
    ],
  },
  {
    section: 'INVESTIGATION',
    items: [
      { key: 'investigate', label: 'Investigate', icon: <Microscope className="h-4 w-4 shrink-0" /> },
      { key: 'history', label: 'Observations', icon: <History className="h-4 w-4 shrink-0" /> },
      { key: 'clusters', label: 'Clusters & Alerts', icon: <Boxes className="h-4 w-4 shrink-0" /> },
    ],
  },
  {
    section: 'RESEARCH',
    items: [
      { key: 'ghost', label: 'Ghost Population', icon: <Radar className="h-4 w-4 shrink-0" /> },
      { key: 'adaption', label: 'Adaption AI', icon: <Sparkles className="h-4 w-4 shrink-0" /> },
      { key: 'models', label: 'Model Intelligence', icon: <Cpu className="h-4 w-4 shrink-0" /> },
      { key: 'species', label: 'Species Explorer', icon: <Bird className="h-4 w-4 shrink-0" /> },
    ],
  },
];

export function App() {
  const [activeTab, setActiveTab] = useState<TabKey>('landing');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [sessionId, setSessionIdState] = useState<string>(() => getOrCreateSessionId());
  const [refreshToken, setRefreshToken] = useState(0);

  const [health, setHealth] = useState<HealthData | null>(null);
  const [ready, setReady] = useState<ReadyData | null>(null);
  const [modelInfo, setModelInfo] = useState<ModelInfoData | null>(null);
  const [speciesData, setSpeciesData] = useState<SpeciesResponseData | null>(null);
  const [connectionPhase, setConnectionPhase] = useState<BackendConnectionPhase>('connecting');
  const [connectionDetail, setConnectionDetail] = useState<string>(
    'Connecting to the wildlife analysis service...'
  );
  const connectAbortRef = useRef<AbortController | null>(null);

  const checkBackendStatus = useCallback(async () => {
    connectAbortRef.current?.abort();
    const controller = new AbortController();
    connectAbortRef.current = controller;

    try {
      const { health: h, ready: r } = await waitForBackendReady({
        signal: controller.signal,
        maxWindowMs: 110_000,
        onStateChange: (phase, detail) => {
          setConnectionPhase(phase);
          setConnectionDetail(detail);
        },
      });
      setHealth(h);
      setReady(r);
      const [m, s] = await Promise.all([fetchModelInfo(), fetchSpecies()]);
      setModelInfo(m);
      setSpeciesData(s);
    } catch (err) {
      if (err instanceof EchoesApiError && err.code === 'ABORTED') return;
      setConnectionPhase('failed');
      setConnectionDetail(
        err instanceof Error
          ? err.message
          : 'Unable to reach ECHOES backend. Your selected files and session remain preserved.'
      );
    }
  }, []);

  useEffect(() => {
    void checkBackendStatus();
    return () => {
      connectAbortRef.current?.abort();
    };
  }, [checkBackendStatus]);

  const handleRotateSession = () => {
    const next = rotateSessionId();
    setSessionIdState(next);
    setRefreshToken((t) => t + 1);
  };

  const bumpRefresh = () => {
    setRefreshToken((t) => t + 1);
  };

  const selectTab = (key: TabKey) => {
    setActiveTab(key);
    setMobileMenuOpen(false);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const statusLabel =
    connectionPhase === 'ready' && ready?.ready
      ? `Live API (${ready.device.toUpperCase()} · v${health?.version || '1.0.0'})`
      : connectionPhase === 'connecting'
      ? 'Connecting...'
      : connectionPhase === 'starting'
      ? 'Starting Services...'
      : connectionPhase === 'verifying'
      ? 'Verifying Models...'
      : connectionPhase === 'temporarily_unavailable'
      ? 'Temporarily Unavailable'
      : 'Connection Failed';

  const statusPill = (
    <div
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] font-medium transition ${
        connectionPhase === 'failed'
          ? 'border-[#FCA5A5] bg-[#FEF2F2] text-[#991B1B]'
          : connectionPhase === 'ready' && ready?.ready
          ? 'border-[#B7DBC8] bg-[#E8F5EE] text-[#124734]'
          : 'border-[#FCD34D] bg-[#FEF3C7] text-[#92400E]'
      }`}
      title={`API Base URL: ${API_BASE_URL} — ${connectionDetail}`}
    >
      {connectionPhase === 'ready' || connectionPhase === 'failed' ? (
        <Activity className="h-3 w-3 shrink-0" />
      ) : (
        <Loader2 className="h-3 w-3 shrink-0 animate-spin" />
      )}
      <span className="truncate">{statusLabel}</span>
    </div>
  );

  const renderSidebar = (isMobileDrawer = false) => {
    const collapsed = !isMobileDrawer && sidebarCollapsed;
    return (
      <div className="flex h-full flex-col justify-between bg-white px-3.5 py-4 overflow-y-auto">
        <div className="space-y-5">
          {/* Brand */}
          <div className="flex items-center justify-between gap-2 px-1">
            <button
              type="button"
              onClick={() => selectTab('landing')}
              className="flex items-center gap-2.5 text-left min-w-0"
              title="ECHOES Home"
            >
              <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-[#124734] text-white shadow-xs">
                <Leaf className="h-5 w-5" />
              </div>
              {!collapsed && (
                <div className="min-w-0">
                  <div className="flex items-center gap-1.5">
                    <span className="font-serif-display text-base font-bold tracking-tight text-[#162D24]">ECHOES</span>
                    <span className="rounded bg-[#E8F5EE] px-1.5 py-0.5 text-[9px] font-bold uppercase tracking-wider text-[#124734]">
                      M02
                    </span>
                  </div>
                  <p className="truncate text-[10px] font-medium text-[#64756C]">COGNEXA · OTY114</p>
                </div>
              )}
            </button>

            {isMobileDrawer ? (
              <button
                type="button"
                onClick={() => setMobileMenuOpen(false)}
                aria-label="Close navigation menu"
                className="rounded-lg p-1.5 text-[#64756C] hover:bg-[#F8FAF7]"
              >
                <X className="h-5 w-5" />
              </button>
            ) : (
              <button
                type="button"
                onClick={() => setSidebarCollapsed((c) => !c)}
                aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
                className="hidden lg:inline-flex rounded-lg p-1.5 text-[#64756C] hover:bg-[#F8FAF7] hover:text-[#124734]"
              >
                {collapsed ? <PanelLeftOpen className="h-4 w-4" /> : <PanelLeftClose className="h-4 w-4" />}
              </button>
            )}
          </div>

          {/* Grouped Navigation Links */}
          <nav className="space-y-4" aria-label="Primary sidebar navigation">
            {NAV_GROUPS.map((grp) => (
              <div key={grp.section} className="space-y-1">
                {!collapsed && (
                  <div className="px-2.5 text-[10px] font-bold uppercase tracking-widest text-[#64756C]/80">
                    {grp.section}
                  </div>
                )}
                {grp.items.map((item) => {
                  const active = activeTab === item.key;
                  const isBonus = item.key === 'ghost';
                  return (
                    <button
                      key={item.key}
                      type="button"
                      onClick={() => selectTab(item.key)}
                      title={item.label}
                      className={`flex w-full items-center ${collapsed ? 'justify-center px-2' : 'justify-between px-3'} gap-2.5 rounded-xl py-2 text-left text-xs font-semibold transition duration-150 ${
                        active
                          ? 'bg-[#E8F5EE] text-[#124734] ring-1 ring-[#B7DBC8]'
                          : 'text-[#64756C] hover:bg-[#F8FAF7] hover:text-[#162D24]'
                      }`}
                    >
                      <span className="flex items-center gap-2.5 truncate">
                        {item.icon}
                        {!collapsed && <span className="truncate">{item.label}</span>}
                      </span>
                      {!collapsed && isBonus && (
                        <span className="rounded-full bg-[#C99B45]/15 px-1.5 py-0.5 text-[9px] font-bold text-[#92400E]">
                          BONUS
                        </span>
                      )}
                    </button>
                  );
                })}
              </div>
            ))}
          </nav>
        </div>

        {/* Session & Backend Diagnostics */}
        {!collapsed && (
          <div className="mt-4 space-y-2.5 border-t border-[#EAEEE8] pt-3.5">
            <div>{statusPill}</div>
            <div className="rounded-xl border border-[#DCE2D8] bg-[#F8FAF7] p-2.5 text-[11px]">
              <div className="flex items-center justify-between text-[#64756C]">
                <span className="inline-flex items-center gap-1 font-medium">
                  <KeyRound className="h-3 w-3 text-[#124734]" />
                  Isolated Session
                </span>
                <button
                  type="button"
                  onClick={handleRotateSession}
                  className="inline-flex items-center gap-1 rounded bg-white px-2 py-0.5 text-[10px] font-semibold text-[#124734] ring-1 ring-[#DCE2D8] hover:bg-[#E8F5EE]"
                >
                  <RefreshCw className="h-2.5 w-2.5" />
                  New
                </button>
              </div>
              <code className="mt-1 block truncate font-mono-code text-[10px] font-semibold text-[#162D24]">
                {sessionId}
              </code>
            </div>
            <div className="truncate font-mono-code text-[10px] text-[#64756C]" title={API_BASE_URL}>
              API: {API_BASE_URL}
            </div>
          </div>
        )}
      </div>
    );
  };

  return (
    <div className="min-h-screen overflow-x-hidden bg-[#F8FAF7] text-[#162D24] lg:flex">
      {/* Desktop Collapsible Sidebar */}
      <aside
        className={`hidden lg:fixed lg:inset-y-0 lg:left-0 lg:z-30 lg:block lg:border-r lg:border-[#DCE2D8] transition-all duration-200 ${
          sidebarCollapsed ? 'lg:w-20' : 'lg:w-64'
        }`}
      >
        {renderSidebar(false)}
      </aside>

      {/* Mobile Drawer Overlay */}
      {mobileMenuOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div
            className="fixed inset-0 bg-[#073B2C]/45 backdrop-blur-xs"
            onClick={() => setMobileMenuOpen(false)}
          />
          <aside className="relative z-10 w-72 max-w-[85vw] border-r border-[#DCE2D8] bg-white shadow-xl">
            {renderSidebar(true)}
          </aside>
        </div>
      )}

      {/* Main Content Shell */}
      <div className={`flex min-h-screen flex-1 flex-col transition-all duration-200 ${sidebarCollapsed ? 'lg:pl-20' : 'lg:pl-64'}`}>
        {/* Sticky Mobile Header */}
        <header className="sticky top-0 z-20 flex items-center justify-between gap-2 border-b border-[#DCE2D8] bg-white/95 px-4 py-3 backdrop-blur-xs lg:hidden">
          <div className="flex items-center gap-2.5">
            <button
              type="button"
              onClick={() => setMobileMenuOpen(true)}
              aria-label="Open navigation menu"
              className="rounded-lg border border-[#DCE2D8] bg-[#F8FAF7] p-2 text-[#162D24]"
            >
              <Menu className="h-4 w-4" />
            </button>
            <div className="flex items-center gap-2">
              <Leaf className="h-4 w-4 text-[#124734]" />
              <span className="font-serif-display text-sm font-bold text-[#162D24]">ECHOES</span>
            </div>
          </div>
          {statusPill}
        </header>

        <main className="mx-auto w-full max-w-6xl flex-1 px-4 py-6 sm:px-6 lg:px-8">
          {connectionPhase !== 'ready' && (
            <div
              role="status"
              className={`mb-5 flex flex-wrap items-center justify-between gap-3 rounded-2xl border px-4 py-3 text-xs ${
                connectionPhase === 'failed'
                  ? 'border-[#FCA5A5] bg-[#FEF2F2] text-[#991B1B]'
                  : 'border-[#FDE68A] bg-[#FFFBEB] text-[#92400E]'
              }`}
            >
              <div className="flex items-start gap-2.5">
                {connectionPhase === 'failed' ? (
                  <Activity className="mt-0.5 h-4 w-4 shrink-0" />
                ) : (
                  <Loader2 className="mt-0.5 h-4 w-4 shrink-0 animate-spin" />
                )}
                <div>
                  <p className="font-semibold">
                    {connectionPhase === 'failed'
                      ? 'Backend connection unavailable'
                      : 'Preparing the wildlife analysis engine'}
                  </p>
                  <p className="mt-0.5 text-[11px] opacity-90">
                    {connectionPhase === 'failed'
                      ? connectionDetail
                      : `${connectionDetail} The analysis service may take a moment to start after a period of inactivity.`}
                  </p>
                </div>
              </div>
              <button
                type="button"
                onClick={() => void checkBackendStatus()}
                className="inline-flex items-center gap-1.5 rounded-lg border border-current/25 bg-white px-3 py-1.5 text-xs font-semibold shadow-2xs hover:bg-[#FAFBF9]"
              >
                <RefreshCw className="h-3.5 w-3.5" />
                Retry Connection
              </button>
            </div>
          )}

          {activeTab === 'landing' && (
            <LandingPage
              ready={ready}
              connectionPhase={connectionPhase}
              modelInfo={modelInfo}
              speciesData={speciesData}
              onStartInvestigation={() => selectTab('investigate')}
              onOpenDashboard={() => selectTab('dashboard')}
              onOpenModels={() => selectTab('models')}
              onOpenGhost={() => selectTab('ghost')}
              onOpenAdaption={() => selectTab('adaption')}
              onOpenSpecies={() => selectTab('species')}
            />
          )}
          {activeTab === 'investigate' && <InvestigatePage onObservationSaved={bumpRefresh} />}
          {activeTab === 'dashboard' && (
            <DashboardPage
              onGoToInvestigate={() => selectTab('investigate')}
              refreshToken={refreshToken}
            />
          )}
          {activeTab === 'history' && (
            <HistoryPage
              onGoToInvestigate={() => selectTab('investigate')}
              onDataChanged={bumpRefresh}
              refreshToken={refreshToken}
            />
          )}
          {activeTab === 'clusters' && (
            <ClustersAlertsPage
              onGoToInvestigate={() => selectTab('investigate')}
              refreshToken={refreshToken}
            />
          )}
          {activeTab === 'ghost' && <GhostPopulationPage />}
          {activeTab === 'adaption' && <AdaptionPage />}
          {activeTab === 'models' && <ModelsSpeciesPage />}
          {activeTab === 'species' && <SpeciesExplorerPage />}
        </main>

        <footer className="border-t border-[#DCE2D8] bg-white px-4 py-4 sm:px-6 lg:px-8">
          <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-2 text-[11px] text-[#64756C]">
            <span>
              ECHOES Multimodal Biodiversity Discovery Platform &bull; Team COGNEXA (OTY114) &bull; Ooty Hacks 2026
            </span>
            <span className="font-mono-code">{API_BASE_URL}</span>
          </div>
        </footer>
      </div>
    </div>
  );
}

export default App;
