import { useEffect, useState } from 'react';
import './styles/app.css';

export default function App() {
  const [status, setStatus] = useState('loading');
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    setStatus('loading');
    fetch('/api/status', { signal: controller.signal })
      .then((response) => {
        if (!response.ok || !response.headers.get('content-type')?.includes('application/json')) throw new Error('Backend unavailable');
        return response.json();
      })
      .then((data) => setStatus(data.status === 'ok' ? 'ready' : 'error'))
      .catch((error) => { if (error.name !== 'AbortError') setStatus('error'); });
    return () => controller.abort();
  }, [attempt]);

  if (status === 'loading') return <main className="connection-message">Connecting to the dashboard...</main>;
  if (status === 'error') return <main className="connection-message"><h1>Dashboard backend unavailable</h1><p>Start the Python dashboard on port 8501, then retry.</p><button type="button" onClick={() => setAttempt((value) => value + 1)}>Retry connection</button></main>;
  return <iframe className="dashboard-frame" src="/dashboard-page" title="Investment Portfolio Rebalancer dashboard" />;
}
