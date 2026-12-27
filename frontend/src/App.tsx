import { useCallback, useEffect, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  BarChart3,
  Camera,
  Cpu,
  LayoutDashboard,
  LogOut,
  Map,
  Radio,
  Settings,
  ShieldAlert,
  Sparkles,
  Wifi,
  WifiOff,
} from 'lucide-react';
import { apiFetch, clearAuth, getStoredUser, getToken, User } from './api/client';
import { CriticalAlertBanner, LiveCriticalAlert } from './components/CriticalAlertBanner';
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
import { RestrictedZonesPage } from './pages/RestrictedZonesPage';
import { SettingsPage } from './pages/SettingsPage';

const NAV = [
  { id: 'main', label: 'Main', icon: LayoutDashboard },
  { id: 'live', label: 'Live Surveillance', icon: Camera },
  { id: 'activities', label: 'Activity Monitoring', icon: Activity },
  { id: 'anomalies', label: 'Anomalies', icon: Sparkles },
  { id: 'zones', label: 'Restricted Zones', icon: Map },
  { id: 'hardware', label: 'Hardware', icon: Radio },
  { id: 'incidents', label: 'Incidents', icon: AlertTriangle },
  { id: 'analytics', label: 'Analytics', icon: BarChart3 },
  { id: 'models', label: 'Model Performance', icon: Cpu },
  { id: 'settings', label: 'Settings', icon: Settings },
];

function DashboardShell({ user, onLogout }: { user: User; onLogout: () => void }) {
  const [tab, setTab] = useState('main');
  const [criticalAlert, setCriticalAlert] = useState<LiveCriticalAlert | null>(null);

  const handleWS = useCallback((msg: WSMessage) => {
    if (msg.channel === 'alert') {
      const d = msg.data;
      if (String(d.severity) === 'critical') {
        setCriticalAlert({
          id: Number(d.id),
          title: String(d.title || 'Critical Alert'),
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
      // dismiss banner if viewer
    } finally {
      setCriticalAlert(null);
    }
  };

  return (
    <div className="min-h-screen flex bg-slate-950 text-slate-100">
      <aside className="w-60 shrink-0 bg-slate-900 border-r border-slate-800 hidden md:flex flex-col">
        <div className="px-4 py-4 border-b border-slate-800 flex items-center gap-2.5">
          <ShieldAlert className="w-6 h-6 text-cyan-400" />
          <div>
            <div className="text-sm font-bold text-white leading-tight">SentinelAI</div>
            <div className="text-[10px] text-slate-400 uppercase tracking-wider">Control Room</div>
          </div>
        </div>
        <nav className="flex-1 p-2 space-y-0.5 overflow-y-auto">
          {NAV.map((item) => (
            <button
              key={item.id}
              onClick={() => setTab(item.id)}
              className={`w-full flex items-center gap-2.5 px-3 py-2 rounded-lg text-xs font-medium cursor-pointer transition ${
                tab === item.id
                  ? 'bg-cyan-500/15 text-cyan-300 border border-cyan-500/40'
                  : 'text-slate-400 hover:text-slate-100 hover:bg-slate-800/70 border border-transparent'
              }`}
            >
              <item.icon className="w-4 h-4 shrink-0" />
              <span>{item.label}</span>
            </button>
          ))}
        </nav>
        <div className="p-3 border-t border-slate-800 space-y-2">
          <div className="flex items-center justify-between text-[11px] px-1">
            <span className="text-slate-400 truncate">{user.username} ({user.role})</span>
            {wsConnected ? (
              <span className="inline-flex items-center gap-1 text-emerald-400"><Wifi className="w-3 h-3" /> Live</span>
            ) : (
              <span className="inline-flex items-center gap-1 text-amber-400"><WifiOff className="w-3 h-3" /> Reconn.</span>
            )}
          </div>
          <button
            onClick={onLogout}
            className="w-full flex items-center justify-center gap-1.5 text-xs bg-slate-800 hover:bg-slate-700 text-slate-200 py-1.5 rounded-lg cursor-pointer"
          >
            <LogOut className="w-3.5 h-3.5" /> Sign Out
          </button>
        </div>
      </aside>

      <div className="flex-1 flex flex-col min-w-0">
        {/* Mobile nav */}
        <header className="md:hidden bg-slate-900 border-b border-slate-800 p-2 flex items-center gap-2 overflow-x-auto">
          {NAV.map((item) => (
            <button
              key={item.id}
              onClick={() => setTab(item.id)}
              className={`shrink-0 px-2.5 py-1.5 rounded text-xs ${tab === item.id ? 'bg-cyan-500/20 text-cyan-300' : 'text-slate-400'}`}
            >
              {item.label}
            </button>
          ))}
        </header>

        <CriticalAlertBanner alert={criticalAlert} onAcknowledge={acknowledgeCritical} />

        <main className="flex-1 p-5 lg:p-6 overflow-y-auto">
          {tab === 'main' && <MainPage onNavigate={setTab} />}
          {tab === 'live' && <LiveSurveillancePage user={user} />}
          {tab === 'activities' && <ActivityMonitoringPage />}
          {tab === 'anomalies' && <AnomaliesPage />}
          {tab === 'zones' && <RestrictedZonesPage user={user} />}
          {tab === 'hardware' && <HardwarePage user={user} />}
          {tab === 'incidents' && <IncidentsPage user={user} />}
          {tab === 'analytics' && <AnalyticsPage />}
          {tab === 'models' && <ModelPerformancePage />}
          {tab === 'settings' && <SettingsPage user={user} />}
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
    <DashboardShell
      user={user}
      onLogout={() => {
        clearAuth();
        setUser(null);
      }}
    />
  );
}

export default App;
