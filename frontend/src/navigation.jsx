import React from 'react';
import { createRoot } from 'react-dom/client';
import { flushSync } from 'react-dom';

const views = [
  ['overview', 'Overview'], ['analysis', 'Portfolio'], ['india', 'India market'],
  ['backtesting', 'Strategy evaluation'], ['synthetic', 'RL lab'],
  ['data', 'Data'], ['settings', 'Settings'],
];

function Navigation() {
  return views.map(([id, label]) => (
    <button key={id} data-view={id} className={id === 'overview' ? 'active' : undefined}>
      {label}
    </button>
  ));
}

const navigation = document.getElementById('navigation');
if (navigation) flushSync(() => createRoot(navigation).render(<Navigation />));
