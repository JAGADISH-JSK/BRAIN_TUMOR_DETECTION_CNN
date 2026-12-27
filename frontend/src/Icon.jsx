import React from "react";

const paths = {
  scan: "M8 3H4a1 1 0 0 0-1 1v4m13-5h4a1 1 0 0 1 1 1v4M3 16v4a1 1 0 0 0 1 1h4m8 0h4a1 1 0 0 0 1-1v-4M2 12h20M8 9V8m4 1V7m4 2V8m-8 7v1m4-1v2m4-2v1",
  history: "M3 11a9 9 0 1 1 2.7 7M3 4v7h7m2-4v5l3 2",
  chart: "M4 3v17h17M9 15v-5m5 5V5m5 10V8",
  help: "M21.5 12a9.5 9.5 0 1 1-19 0 9.5 9.5 0 0 1 19 0M9 9a3 3 0 1 1 4.5 2.6c-1 .6-1.5 1-1.5 2.4m0 3h.01",
  upload: "M12 16V3m-5 5 5-5 5 5M4 15v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4",
  download: "M12 3v13m-5-5 5 5 5-5M4 16v3a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-3",
  image: "M5 3h14a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2M3 17l5-5 4 4 5-6 4 5M10 8a1.5 1.5 0 1 1-3 0 1.5 1.5 0 0 1 3 0",
  layers: "m12 3 10 5-10 5L2 8zM2 12l10 5 10-5M2 16l10 5 10-5",
  compare: "M12 2v20M9 5H4a1 1 0 0 0-1 1v12a1 1 0 0 0 1 1h5m6-14h5a1 1 0 0 1 1 1v12a1 1 0 0 1-1 1h-5",
  expand: "M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6",
  pulse: "M2 12h5l3-9 4 18 3-9h5",
  clock: "M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0M12 7v5l3 2",
  info: "M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0M12 16v-5m0-3h.01",
  plus: "M5 12h14m-7-7v14", minus: "M5 12h14", close:"M6 6l12 12M6 18 18 6",
  reset:"M3 11a9 9 0 1 1 2.7 7M3 4v7h7",
  shield:"m12 2 8 3v6c0 5-3 8-8 11-5-3-8-6-8-11V5zM8.5 12l2.5 2.5 5-5",
  copy:"M9 8h10a1 1 0 0 1 1 1v11H9zM5 15H4V4h11v1",
  check:"m4 12 5 5L20 6",
};

export default function Icon({ name, size = 18 }) {
  return <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor"
    strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
    <path d={paths[name]}/>
  </svg>;
}

export function Brand() {
  return <div className="brand">
    <svg width="38" height="38" viewBox="0 0 40 40" fill="none" aria-hidden="true">
      {[false, true].map(flip => <g key={String(flip)} transform={flip ? "translate(40 0) scale(-1 1)" : ""}
        stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round">
        <path d="M18 7a4 4 0 0 0-8 0 6 6 0 0 0-5 8 7 7 0 0 0 0 11 6 6 0 0 0 5 7 4.2 4.2 0 0 0 8-1.8zM5 15q5 0 6 4m-1 14q-1-7 4-8m4-11-5-3"/>
        <circle cx="11" cy="19" r="1" /><circle cx="14" cy="25" r="1"/>
      </g>)}
    </svg>
    Neuro<span>Lens</span>
  </div>;
}
