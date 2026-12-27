import { useEffect, useRef, useState } from 'react';
import { getToken } from '../api/client';

export interface WSMessage {
  channel: 'alert' | 'alert_updated' | 'alert_ai_review' | 'detection' | 'sensor';
  data: Record<string, unknown>;
}

export function useLiveSocket(onMessage: (msg: WSMessage) => void) {
  const [connected, setConnected] = useState(false);
  const cbRef = useRef(onMessage);
  cbRef.current = onMessage;

  useEffect(() => {
    let ws: WebSocket | null = null;
    let closed = false;
    let retryTimer: number | null = null;

    const connect = () => {
      const token = getToken();
      if (!token || closed) return;
      const proto = window.location.protocol === 'https:' ? 'wss' : 'ws';
      const url = `${proto}://${window.location.host}/api/ws/live?token=${encodeURIComponent(token)}`;
      ws = new WebSocket(url);

      ws.onopen = () => setConnected(true);
      ws.onmessage = (ev) => {
        try {
          const parsed = JSON.parse(ev.data) as WSMessage;
          cbRef.current(parsed);
        } catch {
          // ignore malformed messages
        }
      };
      ws.onclose = () => {
        setConnected(false);
        if (!closed) retryTimer = window.setTimeout(connect, 3000);
      };
      ws.onerror = () => ws?.close();
    };

    connect();
    return () => {
      closed = true;
      if (retryTimer) window.clearTimeout(retryTimer);
      ws?.close();
    };
  }, []);

  return connected;
}
