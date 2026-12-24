import React, { useCallback, useEffect, useState } from 'react';
import {
  Activity,
  BarChart3,
  Boxes,
  Compass,
  Cpu,
  History,
  KeyRound,
  Leaf,
  Menu,
  Microscope,
  RefreshCw,
  X,
} from 'lucide-react';
import { API_BASE_URL, fetchHealth, fetchModelInfo, fetchReady, fetchSpecies } from './lib/api';
import { getOrCreateSessionId, rotateSessionId } from './lib/session';
import { HealthData, ModelInfoData, ReadyData, SpeciesResponseData } from './types/api';
import { LandingPage } from './pages/LandingPage';
import { InvestigatePage } from './pages/InvestigatePage';
import { DashboardPage } from './pages/DashboardPage';
import { HistoryPage } from './pages/HistoryPage';
import { ClustersAlertsPage } from './pages/ClustersAlertsPage';
import { ModelsSpeciesPage } from './pages/ModelsSpeciesPage';

export type TabKey = 'landing' | 'investigate' | 'dashboard' | 'history' | 'clusters' | 'models';

const NAV_ITEMS: Array<{ key: TabKey; label: string; icon: React.ReactNode }> = [
  { key: 'landing', label: 'Overview', icon: <Compass className="h-4 w-4" /> },
  { key: 'investigate', label: 'Investigate', icon: <Microscope className="h-4 w-4" /> },
  { key: 'dashboard', label: 'Analytics Dashboard', icon: <BarChart3 className="h-4 w-4" /> },
  { key: 'history', label: 'Observations', icon: <History className="h-4 w-4" /> },
  { key: 'clusters', label: 'Clusters & Alerts', icon: <Boxes className="h-4 w-4" /> },
  { key: 'models', label: 'Model Intelligence', icon: <Cpu className="h-4 w-4" /> },
];

export function App() {
  const [activeTab, setActiveTab] = useState<TabKey>('landing');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [sessionId, setSessionIdState] = useState<string>(() => getOrCreateSessionId());
  const [refreshToken, setRefreshToken] = useState(0);

  const [health, setHealth] = useState<HealthData | null>(null);
  const [ready, setReady] = useState<ReadyData | null>(null);
  const [modelInfo, setModelInfo] = useState<ModelInfoData | null>(null);
  const [speciesData, setSpeciesData] = useState<SpeciesResponseData | null>(null);
  const [backendOffline, setBackendOffline] = useState(false);

  const checkBackendStatus = useCallback(async () => {
    try {
      const [h, r, m, s] = await Promise.all([
        fetchHealth(),
        fetchReady(),
        fetchModelInfo(),
        fetchSpecies(),
      ]);
      setHealth(h);
      setReady(r);
      setModelInfo(m);
      setSpeciesData(s);
      setBackendOffline(false);
    } catch {
      setBackendOffline(true);
    }
  }, []);

  useEffect(() => {
    void checkBackendStatus();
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
  };

  const statusPill = (
    <div
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] font-medium ${
        backendOffline
          ? 'border-[#FCA5A5] bg-[#FEF2F2] text-[#991B1B]'
          : ready?.ready
          ? 'border-[#B7DBC8] bg-[#E6F2EC] text-[#166534]'
          : 'border-[#FCD34D] bg-[#FEF3C7] text-[#92400E]'
      }`}
      title={`API Base URL: ${API_BASE_URL}`}
    >
      <Activity className="h-3 w-3 shrink-0" />
      <span className="truncate">
        {backendOffline
          ? 'Backend Unreachable'
          : ready?.ready
          ? `Live API (${ready.device.toUpperCase()} · v${health?.version || '1.0.0'})`
          : 'Backend Starting...'}
      </span>
    </div>
  );

  const sidebarContent = (
    <div className="flex h-full flex-col justify-between bg-white px-4 py-5">
      <div className="space-y-6">
        {/* Brand */}
        <div className="flex items-center justify-between gap-2 px-1">
          <button
            type="button"
            onClick={() => selectTab('landing')}
            className="flex items-center gap-2.5 text-left"
          >
            <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-[#1B5E3F] text-white shadow-xs">
              <Leaf className="h-5 w-5" />
            </div>
            <div>
              <div className="flex items-center gap-1.5">
                <span className="text-base font-bold tracking-tight text-[#16241B]">ECHOES</span>
                <span className="rounded bg-[#E6F2EC] px-1.5 py-0.5 text-[9px] font-bold uppercase tracking-wider text-[#1B5E3F]">
                  M02
                </span>
              </div>
              <p className="text-[11px] text-[#516256]">Beyond the Canopy</p>
            </div>
          </button>
          <button
            type="button"
            onClick={() => setMobileMenuOpen(false)}
            aria-label="Close navigation menu"
            className="rounded-lg p-1.5 text-[#516256] hover:bg-[#F3F6F1] lg:hidden"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        {/* Navigation Links */}
        <nav className="space-y-1" aria-label="Primary sidebar navigation">
          {NAV_ITEMS.map((item) => {
            const active = activeTab === item.key;
            return (
              <button
                key={item.key}
                type="button"
                onClick={() => selectTab(item.key)}
                className={`flex w-full items-center gap-2.5 rounded-xl px-3 py-2.5 text-left text-xs font-semibold transition ${
                  active
                    ? 'bg-[#E6F2EC] text-[#1B5E3F] ring-1 ring-[#B7DBC8]'
                    : 'text-[#516256] hover:bg-[#F6F7F4] hover:text-[#16241B]'
                }`}
              >
                {item.icon}
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>
      </div>

      {/* Session & Backend Diagnostics */}
      <div className="space-y-3 border-t border-[#EAEEE8] pt-4">
        <div>{statusPill}</div>
        <div className="rounded-xl border border-[#DCE2D8] bg-[#F8FAF6] p-3 text-[11px]">
          <div className="flex items-center justify-between text-[#516256]">
            <span className="inline-flex items-center gap-1 font-medium">
              <KeyRound className="h-3 w-3 text-[#1B5E3F]" />
              Isolated Session
            </span>
            <button
              type="button"
              onClick={handleRotateSession}
              className="inline-flex items-center gap-1 rounded bg-white px-2 py-0.5 text-[10px] font-semibold text-[#1B5E3F] ring-1 ring-[#DCE2D8] hover:bg-[#E6F2EC]"
            >
              <RefreshCw className="h-2.5 w-2.5" />
              New
            </button>
          </div>
          <code className="mt-1.5 block truncate font-mono text-[11px] font-semibold text-[#16241B]">
            {sessionId}
          </code>
        </div>
        <div className="truncate font-mono text-[10px] text-[#6B7B70]" title={API_BASE_URL}>
          API: {API_BASE_URL}
        </div>
      </div>
    </div>
  );

  return (
    <div className="min-h-screen overflow-x-hidden bg-[#F6F7F4] text-[#16241B] lg:flex">
      {/* Desktop Responsive Sidebar */}
      <aside className="hidden lg:fixed lg:inset-y-0 lg:left-0 lg:z-30 lg:block lg:w-64 lg:border-r lg:border-[#DCE2D8]">
        {sidebarContent}
      </aside>

      {/* Mobile Drawer Overlay */}
      {mobileMenuOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div
            className="fixed inset-0 bg-[#0F1A13]/40 backdrop-blur-xs"
            onClick={() => setMobileMenuOpen(false)}
          />
          <aside className="relative z-10 w-72 max-w-[85vw] border-r border-[#DCE2D8] bg-white shadow-xl">
            {sidebarContent}
          </aside>
        </div>
      )}

      {/* Main Content Shell */}
      <div className="flex min-h-screen flex-1 flex-col lg:pl-64">
        {/* Sticky Mobile Header */}
        <header className="sticky top-0 z-20 flex items-center justify-between gap-2 border-b border-[#DCE2D8] bg-white/95 px-4 py-3 backdrop-blur-xs lg:hidden">
          <div className="flex items-center gap-2.5">
            <button
              type="button"
              onClick={() => setMobileMenuOpen(true)}
              aria-label="Open navigation menu"
              className="rounded-lg border border-[#DCE2D8] bg-[#F8FAF6] p-2 text-[#16241B]"
            >
              <Menu className="h-4 w-4" />
            </button>
            <div className="flex items-center gap-2">
              <Leaf className="h-4 w-4 text-[#1B5E3F]" />
              <span className="text-sm font-bold text-[#16241B]">ECHOES</span>
            </div>
          </div>
          {statusPill}
        </header>

        <main className="mx-auto w-full max-w-6xl flex-1 px-4 py-6 sm:px-6 lg:px-8">
          {activeTab === 'landing' && (
            <LandingPage
              ready={ready}
              modelInfo={modelInfo}
              speciesData={speciesData}
              onStartInvestigation={() => selectTab('investigate')}
              onOpenDashboard={() => selectTab('dashboard')}
              onOpenModels={() => selectTab('models')}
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
          {activeTab === 'models' && <ModelsSpeciesPage />}
        </main>

        <footer className="border-t border-[#DCE2D8] bg-white px-4 py-4 sm:px-6 lg:px-8">
          <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-2 text-[11px] text-[#516256]">
            <span>
              ECHOES Multimodal Biodiversity Discovery Platform &bull; Ooty Hacks 2026 &bull; Scientific Verification Only
            </span>
            <span className="font-mono">{API_BASE_URL}</span>
          </div>
        </footer>
      </div>
    </div>
  );
}

export default App;
