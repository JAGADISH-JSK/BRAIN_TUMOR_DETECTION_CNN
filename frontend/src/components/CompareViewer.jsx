import React, { useEffect, useState } from "react";
import Icon from "../Icon";

export default function CompareViewer({ scan, busy, upload }) {
  const [mode, setMode] = useState("Original");
  const [zoom, setZoom] = useState(100);
  const [split, setSplit] = useState(50);
  const [expanded, setExpanded] = useState(false);
  const [size, setSize] = useState(null);
  const heat = scan?.result?.heatmap;
  const compare = mode === "Compare";
  useEffect(() => {
    function escape(e) { if (e.key === "Escape") setExpanded(false); }
    window.addEventListener("keydown", escape);
    return () => window.removeEventListener("keydown", escape);
  }, []);

  return <section className={"viewer" + (expanded ? " expanded" : "")} aria-label="MRI viewer">
    <div className="viewer-head">
      <div className="tabs">
        {["Original", "Grad-CAM", "Compare"].map((item, i) =>
          <button key={item} aria-pressed={item === mode} disabled={!heat && i !== 0}
            onClick={() => setMode(item)}><Icon name={["image","layers","compare"][i]} size={16}/>{item}</button>)}
      </div>
      <button className="square" aria-label={expanded ? "Exit expanded view" : "Expand viewer"}
        onClick={() => setExpanded(!expanded)}><Icon name={expanded ? "close" : "expand"}/></button>
    </div>
    <div className="stage">
      {scan ? <>
        <div className="scan-frame" style={{transform: "scale(" + zoom / 100 + ")",
          "--ratio": size ? size.width / size.height : 1}}>
          <img src={scan.url} draggable="false" alt="Selected brain MRI slice"
            onLoad={e => setSize({width:e.target.naturalWidth,height:e.target.naturalHeight})}/>
          {heat && mode !== "Original" && <img className="overlay" src={"data:image/png;base64," + heat}
            style={{clipPath: compare ? "inset(0 0 0 " + split + "%)" : undefined}}
            alt="Grad-CAM highlighting model activations"/>}
          {compare && <><div className="divider" style={{left: split + "%"}}><b>‹ ›</b></div>
            <input type="range" min="0" max="100" value={split} aria-label="Compare original and Grad-CAM"
              onChange={e => setSplit(e.target.value)}/></>}
        </div>
        <div className="file-note"><span>{scan.name}</span>{size && size.width + " × " + size.height + " px"}</div>
        {mode !== "Original" && <div className="legend">Low <i/> High</div>}
        {busy && <div className="sweep"/>}
      </> : <button className="empty" onClick={upload}><Icon name="upload" size={26}/>Choose or drop a slice</button>}
    </div>
    <div className="viewer-bottom">
      <span>{scan?.sample ? "Sample scan" : scan ? "Uploaded scan" : "No scan"}</span>
      <div className="zoom">
        <button aria-label="Zoom out" disabled={zoom <= 75} onClick={() => setZoom(zoom-25)}><Icon name="minus" size={16}/></button>
        <button title="Reset zoom" onClick={() => setZoom(100)}>{zoom}%</button>
        <button aria-label="Zoom in" disabled={zoom >= 225} onClick={() => setZoom(zoom+25)}><Icon name="plus" size={16}/></button>
      </div>
      <button onClick={() => {setZoom(100);setSplit(50);setMode("Original");}}><Icon name="reset" size={15}/>Reset</button>
    </div>
  </section>;
}
