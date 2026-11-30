export default function Navigation({ pages, activePage, onNavigate }) {
  return <nav aria-label="Primary navigation">{pages.map(({ id, label }) => <button key={id} type="button" className={id === activePage ? 'active' : ''} onClick={() => onNavigate(id)}>{label}</button>)}</nav>;
}
