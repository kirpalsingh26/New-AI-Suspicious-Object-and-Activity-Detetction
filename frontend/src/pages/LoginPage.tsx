import { FormEvent, useState } from 'react';
import { Lock, Shield } from 'lucide-react';
import { apiFetch, setAuth, User } from '../api/client';
import { Button, Card } from '../components/ui';

export function LoginPage({ onLogin }: { onLogin: (user: User) => void }) {
  const [username, setUsername] = useState('admin');
  const [password, setPassword] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setError('');
    setLoading(true);
    try {
      const res = await apiFetch<{ access_token: string; user: User }>('/api/auth/login', {
        method: 'POST',
        body: JSON.stringify({ username, password }),
      });
      setAuth(res.access_token, res.user);
      onLogin(res.user);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Login failed');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen flex items-center justify-center bg-page px-4 py-12">
      <Card padding="lg" className="w-full max-w-md">
        <div className="flex items-center gap-3 mb-7">
          <div className="w-10 h-10 rounded-xl bg-accent-soft border border-accent/25 flex items-center justify-center shrink-0">
            <Shield className="w-5 h-5 text-accent" />
          </div>
          <div>
            <h1 className="font-display text-[22px] font-semibold text-ink leading-tight">SentinelAI</h1>
            <p className="text-[13px] text-muted">Smart Surveillance & Activity Review</p>
          </div>
        </div>

        <form onSubmit={handleSubmit} className="space-y-4">
          <div>
            <label htmlFor="login-username" className="block text-[13px] font-medium text-ink mb-1.5">
              Username
            </label>
            <input
              id="login-username"
              type="text"
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              className="w-full bg-page border border-line rounded-lg px-3.5 py-2 text-[14px] text-ink focus:outline-none focus:border-accent ui-transition"
              autoComplete="username"
              required
            />
          </div>
          <div>
            <label htmlFor="login-password" className="block text-[13px] font-medium text-ink mb-1.5">
              Password
            </label>
            <input
              id="login-password"
              type="password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder="Enter password from .env"
              className="w-full bg-page border border-line rounded-lg px-3.5 py-2 text-[14px] text-ink placeholder:text-muted/70 focus:outline-none focus:border-accent ui-transition"
              autoComplete="current-password"
              required
            />
          </div>
          {error && (
            <p role="alert" className="text-[13px] text-critical bg-critical-soft border border-critical/30 rounded-lg px-3 py-2">
              {error}
            </p>
          )}
          <Button type="submit" variant="primary" disabled={loading} className="w-full mt-2">
            <Lock className="w-4 h-4" />
            {loading ? 'Signing in…' : 'Sign in'}
          </Button>
        </form>

        <div className="mt-6 pt-4 border-t border-line text-[12.5px] text-muted space-y-1">
          <p>Roles available: <span className="text-ink font-medium">admin</span>, <span className="text-ink font-medium">operator</span>, <span className="text-ink font-medium">viewer</span>.</p>
          <p>Development defaults are configured in <code className="text-ink bg-subtle px-1 py-0.5 rounded">.env.example</code>.</p>
        </div>
      </Card>
    </div>
  );
}
