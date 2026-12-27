import React from "react";
import Icon from "../Icon";

export default function UncertaintyGauge({ result }) {
  return <div className={"uncertainty" + (result.needs_review ? " flagged" : "")}>
    <Icon name="info" size={18}/>
    <div><strong>{result.needs_review ? "High uncertainty" : "Below review threshold"}</strong>
      <small>Entropy {result.uncertainty.toFixed(3)} · Threshold {result.threshold.toFixed(3)}</small>
    </div>
  </div>;
}
