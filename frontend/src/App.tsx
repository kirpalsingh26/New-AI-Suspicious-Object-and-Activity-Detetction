import { useCallback, useEffect, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  BarChart3,
  Camera,
  Cpu,
  GraduationCap,
  LayoutDashboard,
  LogOut,
  Map,
  Menu,
  PanelLeftClose,
  PanelLeftOpen,
  Radio,
  Settings,
  Shield,
  Sparkles,
  Wifi,
  WifiOff,
  X,
} from 'lucide-react';
import { apiFetch, clearAuth, getStoredUser, getToken, User } from './api/client';
import { CriticalAlertBanner, LiveCriticalAlert } from './components/CriticalAlertBanner';
import { ErrorBoundary } from './components/ErrorBoundary';
import { useLiveSocket, WSMessage } from './hooks/useLiveSocket';
import { ActivityMonitoringPage } from './pages/ActivityMonitoringPage';
import { AnalyticsPage } from './pages/AnalyticsPage';
import { AnomaliesPage } from './pages/AnomaliesPage';
import { HardwarePage } from './pages/HardwarePage';
import { IncidentsPage } from './pages/IncidentsPage';
import { LiveSurveillancePage } from './pages/LiveSurveillancePage';
import { LoginPage } from './pages/LoginPage';
import { MainPage } from './pages/MainPage';
import { ModelPerformancePage } from './pages/ModelPerformancePage';
import { ModelTrainerPage } from './pages/ModelTrainerPage';
import { RestrictedZonesPage } from './pages/RestrictedZonesPage';
import { SettingsPage } from './pages/SettingsPage';

interface NavItem {
  id: string;
  label: string;
  icon: typeof LayoutDashboard;
}

const NAV_GROUPS: Array<{ title: string; items: NavItem[] }> = [
  {
    title: 'Monitor',
    items: [
      { id: 'main', label: 'Overview', icon: LayoutDashboard },
      { id: 'live', label: 'Live Surveillance', icon: Camera },
      { id: 'activities', label: 'Activity Monitoring', icon: Activity },
    ],
  },
  {
    title: 'Incidents',
    items: [
      { id: 'incidents', label: 'Incidents', icon: AlertTriangle },
      { id: 'anomalies', label: 'Anomalies', icon: Sparkles },
    ],
  },
  {
    title: 'Insights',
    items: [
      { id: 'analytics', label: 'Analytics', icon: BarChart3 },
      { id: 'models', label: 'Model Performance', icon: Cpu },
      { id: 'trainer', label: 'Model Trainer', icon: GraduationCap },
    ],
  },
  {
    title: 'Setup',
    items: [
      { id: 'zones', label: 'Restricted Zones', icon: Map },
      { id: 'hardware', label: 'Hardware', icon: Radio },
      { id: 'settings', label: 'Settings', icon: Settings },
    ],
  },
];

function DashboardShell({ user, onLogout }: { user: User; onLogout: () => void }) {
  const [tab, setTab] = useState('main');
  const [collapsed, setCollapsed] = useState(false);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [criticalAlert, setCriticalAlert] = useState<LiveCriticalAlert | null>(null);

  const handleWS = useCallback((msg: WSMessage) => {
    if (msg.channel === 'alert') {
      const d = msg.data;
      if (String(d.severity) === 'critical') {
        setCriticalAlert({
          id: Number(d.id),
          title: String(d.title || 'Critical alert'),
          message: String(d.message || ''),
          severity: 'critical',
          camera_id: Number(d.camera_id || 0),
        });
      }
    } else if (msg.channel === 'alert_updated') {
      setCriticalAlert((prev) => (prev && prev.id === Number(msg.data.id) ? null : prev));
    }
  }, []);

  const wsConnected = useLiveSocket(handleWS);

  const acknowledgeCritical = async (id: number) => {
    try {
      await apiFetch(`/api/incidents/${id}/acknowledge`, { method: 'POST' });
    } catch {
      // viewer may not acknowledge server-side
    } finally {
      setCriticalAlert(null);
    }
  };

  const selectTab = (id: string) => {
    setTab(id);
    setMobileMenuOpen(false);
  };

  const renderSidebarContent = (isCompact: boolean) => (
    <>
      <div className={`px-4 py-4 border-b border-line flex items-center ${isCompact ? 'justify-center' : 'justify-between'}`}>
        <div className="flex items-center gap-2.5 min-w-0">
          <div className="w-8 h-8 rounded-lg bg-accent-soft border border-accent/25 flex items-center justify-center shrink-0">
            <Shield className="w-4 h-4 text-accent" />
          </div>
          {!isCompact && (
            <div className="min-w-0">
              <div className="font-display text-[17px] font-semibold text-ink leading-tight truncate">SentinelAI</div>
              <div className="text-[11px] text-muted leading-tight">Surveillance</div>
            </div>
          )}
        </div>
        {!isCompact && (
          <button
            type="button"
            onClick={() => setCollapsed(true)}
            aria-label="Collapse sidebar"
            className="hidden md:inline-flex p-1.5 rounded-lg text-muted hover:text-ink hover:bg-card/70 ui-transition cursor-pointer"
          >
            <PanelLeftClose className="w-4 h-4" />
          </button>
        )}
      </div>

      {isCompact && (
        <div className="px-2 pt-3 flex justify-center">
          <button
            type="button"
            onClick={() => setCollapsed(false)}
            aria-label="Expand sidebar"
            className="p-2 rounded-lg text-muted hover:text-ink hover:bg-card/70 ui-transition cursor-pointer"
          >
            <PanelLeftOpen className="w-4 h-4" />
          </button>
        </div>
      )}

      <nav className="flex-1 px-2.5 py-4 space-y-5 overflow-y-auto" aria-label="Main navigation">
        {NAV_GROUPS.map((group) => (
          <div key={group.title}>
            {!isCompact && (
              <div className="px-2.5 mb-1.5 text-[11px] font-medium uppercase tracking-wider text-muted">
                {group.title}
              </div>
            )}
            <div className="space-y-0.5">
              {group.items.map((item) => {
                const active = tab === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => selectTab(item.id)}
                    title={isCompact ? item.label : undefined}
                    aria-current={active ? 'page' : undefined}
                    className={`w-full flex items-center ${isCompact ? 'justify-center px-2' : 'gap-2.5 px-2.5'} py-2 rounded-lg text-[14px] ui-transition cursor-pointer border ${
                      active
                        ? 'bg-card text-accent font-medium border-line card-shadow'
                        : 'text-ink/80 hover:text-ink hover:bg-card/60 border-transparent'
                    }`}
                  >
                    <item.icon className={`w-4 h-4 shrink-0 ${active ? 'text-accent' : 'text-muted'}`} />
                    {!isCompact && <span className="truncate">{item.label}</span>}
                  </button>
                );
              })}
            </div>
          </div>
        ))}
      </nav>

      <div className="p-3 border-t border-line space-y-2.5">
        {!isCompact ? (
          <div className="flex items-center justify-between text-[12px] px-1.5">
            <span className="text-ink font-medium truncate">
              {user.username} <span className="text-muted font-normal">· {user.role}</span>
            </span>
            {wsConnected ? (
              <span className="inline-flex items-center gap-1 text-low font-medium shrink-0">
                <Wifi className="w-3.5 h-3.5" /> Live
              </span>
            ) : (
              <span className="inline-flex items-center gap-1 text-high font-medium shrink-0">
                <WifiOff className="w-3.5 h-3.5" /> Offline
              </span>
            )}
          </div>
        ) : (
          <div className="flex justify-center" title={wsConnected ? 'Live stream connected' : 'Reconnecting'}>
            {wsConnected ? (
              <Wifi className="w-4 h-4 text-low" />
            ) : (
              <WifiOff className="w-4 h-4 text-high" />
            )}
          </div>
        )}
        <button
          type="button"
          onClick={onLogout}
          title={isCompact ? 'Sign out' : undefined}
          className={`w-full flex items-center justify-center ${isCompact ? 'px-2' : 'gap-2 px-3'} py-1.5 rounded-lg text-[13px] font-medium text-ink bg-card border border-line hover:bg-subtle ui-transition cursor-pointer`}
        >
          <LogOut className="w-3.5 h-3.5 text-muted" />
          {!isCompact && <span>Sign out</span>}
        </button>
      </div>
    </>
  );

  return (
    <div className="min-h-screen flex bg-page text-ink">
      {/* Desktop collapsible sidebar */}
      <aside
        className={`hidden md:flex flex-col shrink-0 bg-sidebar border-r border-line ui-transition ${
          collapsed ? 'w-[68px]' : 'w-[244px]'
        }`}
      >
        {renderSidebarContent(collapsed)}
      </aside>

      {/* Mobile drawer overlay */}
      {mobileMenuOpen && (
        <div className="fixed inset-0 z-50 md:hidden flex bg-ink/25" onClick={() => setMobileMenuOpen(false)}>
          <aside className="w-[260px] max-w-[85vw] h-full bg-sidebar border-r border-line flex flex-col panel-shadow" onClick={(e) => e.stopPropagation()}>
            <div className="flex justify-end px-3 pt-2">
              <button
                type="button"
                onClick={() => setMobileMenuOpen(false)}
                aria-label="Close navigation"
                className="p-1.5 rounded-lg text-muted hover:text-ink"
              >
                <X className="w-5 h-5" />
              </button>
            </div>
            {renderSidebarContent(false)}
          </aside>
        </div>
      )}

      <div className="flex-1 flex flex-col min-w-0">
        {/* Mobile header */}
        <header className="md:hidden bg-sidebar border-b border-line px-4 py-3 flex items-center justify-between gap-3">
          <button
            type="button"
            onClick={() => setMobileMenuOpen(true)}
            aria-label="Open navigation"
            className="p-1.5 rounded-lg text-ink hover:bg-card/70"
          >
            <Menu className="w-5 h-5" />
          </button>
          <div className="flex items-center gap-2">
            <Shield className="w-4 h-4 text-accent" />
            <span className="font-display text-[17px] font-semibold text-ink">SentinelAI</span>
          </div>
          <div className="w-8" />
        </header>

        <CriticalAlertBanner alert={criticalAlert} onAcknowledge={acknowledgeCritical} />

        <main className="flex-1 px-5 py-6 md:px-8 md:py-8 lg:px-10 max-w-[1440px] w-full mx-auto">
          <ErrorBoundary resetKey={tab} title="This page hit an unexpected error">
            {tab === 'main' && <MainPage onNavigate={setTab} />}
            {tab === 'live' && <LiveSurveillancePage user={user} />}
            {tab === 'activities' && <ActivityMonitoringPage />}
            {tab === 'anomalies' && <AnomaliesPage />}
            {tab === 'zones' && <RestrictedZonesPage user={user} />}
            {tab === 'hardware' && <HardwarePage user={user} />}
            {tab === 'incidents' && <IncidentsPage user={user} />}
            {tab === 'analytics' && <AnalyticsPage />}
            {tab === 'models' && <ModelPerformancePage />}
            {tab === 'trainer' && <ModelTrainerPage user={user} />}
            {tab === 'settings' && <SettingsPage user={user} />}
          </ErrorBoundary>
        </main>
      </div>
    </div>
  );
}

export function App() {
  const [user, setUser] = useState<User | null>(() => (getToken() ? getStoredUser() : null));

  useEffect(() => {
    const onExpire = () => setUser(null);
    window.addEventListener('auth-expired', onExpire);
    return () => window.removeEventListener('auth-expired', onExpire);
  }, []);

  if (!user) {
    return <LoginPage onLogin={setUser} />;
  }

  return (
    <ErrorBoundary title="Application error">
      <DashboardShell
        user={user}
        onLogout={() => {
          clearAuth();
          setUser(null);
        }}
      />
    </ErrorBoundary>
  );
}

export default App;
