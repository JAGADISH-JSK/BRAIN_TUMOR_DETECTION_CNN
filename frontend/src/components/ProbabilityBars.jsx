import React from "react";

export const labels = { glioma: "Glioma", meningioma: "Meningioma", notumor: "No tumor", pituitary: "Pituitary tumor" };
export const pct = n => (n * 100).toFixed(1) + "%";

export default function ProbabilityBars({ result }) {
  return <div className="bars">
    {Object.entries(result.probabilities).sort((a,b) => b[1]-a[1]).map(([key, value]) =>
      <div key={key} className={key === result.label ? "winner" : ""}>
        <div className="row"><span>{labels[key]}</span><strong>{pct(value)}</strong></div>
        <div className="track"><div style={{width: pct(value)}}/></div>
      </div>)}
  </div>;
}
