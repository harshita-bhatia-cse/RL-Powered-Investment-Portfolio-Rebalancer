import React from 'react';
import { createRoot } from 'react-dom/client';
import { flushSync } from 'react-dom';

const views = [
  ['overview', 'Overview'], ['analysis', 'Portfolio'], ['india', 'India market'],
  ['backtesting', 'Strategy evaluation'], ['synthetic', 'RL lab'],
  ['data', 'Data'], ['settings', 'Settings'],
];

const paths = {
  overview: <><rect x="3" y="3" width="7" height="7" rx="1" /><rect x="14" y="3" width="7" height="7" rx="1" /><rect x="3" y="14" width="7" height="7" rx="1" /><rect x="14" y="14" width="7" height="7" rx="1" /></>,
  analysis: <><rect x="3" y="6" width="18" height="14" rx="2" /><path d="M3 10h18M7 15h4" /></>,
  india: <><path d="M3 20h18M6 20V9m6 11V9m6 11V9M3 7l9-4 9 4" /></>,
  backtesting: <><path d="M3 3v18h18M7 16l4-5 4 2 5-7" /></>,
  synthetic: <><path d="M9 3h6M10 3v7l-5 8a2 2 0 0 0 2 3h10a2 2 0 0 0 2-3l-5-8V3M8 16h8" /></>,
  data: <><ellipse cx="12" cy="5" rx="8" ry="3" /><path d="M4 5v7c0 2 4 3 8 3s8-1 8-3V5M4 12v7c0 2 4 3 8 3s8-1 8-3v-7" /></>,
  settings: <><circle cx="12" cy="12" r="3" /><path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M19 5l-1.5 1.5m-11 11L5 19" /></>,
};

function Navigation() {
  return views.map(([id, label]) => (
    <button key={id} data-view={id} className={id === 'overview' ? 'active' : undefined}>
      <svg className="nav-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">{paths[id]}</svg><span>{label}</span>
    </button>
  ));
}

const navigation = document.getElementById('navigation');
if (navigation) flushSync(() => createRoot(navigation).render(<Navigation />));
