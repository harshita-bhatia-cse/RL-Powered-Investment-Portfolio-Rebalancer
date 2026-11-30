import { useCallback, useEffect, useState } from 'react';

export default function ApiResult({ url, label }) {
  const [result, setResult] = useState({ loading: true });
  const load = useCallback(async () => {
    setResult({ loading: true });
    try {
      const response = await fetch(url);
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || `Request failed (${response.status})`);
      setResult({ data });
    } catch (error) { setResult({ error: error.message }); }
  }, [url]);
  useEffect(() => { load(); }, [load]);
  return <div><h2>{label}</h2><button type="button" onClick={load} disabled={result.loading}>Refresh</button>{result.loading && <p>Loading...</p>}{result.error && <p role="alert">{result.error}</p>}{result.data && <pre>{JSON.stringify(result.data, null, 2)}</pre>}</div>;
}
