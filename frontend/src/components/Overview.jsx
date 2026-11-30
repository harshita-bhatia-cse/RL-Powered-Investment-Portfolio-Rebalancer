import ApiResult from './ApiResult';
export default function Overview() { return <section><h1>Portfolio overview</h1><ApiResult url="/api/status" label="Backend status" /></section>; }
