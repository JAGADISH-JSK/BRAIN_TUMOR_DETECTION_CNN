import React, { useEffect, useRef, useState } from "react";
import Icon, { Brand } from "./Icon";
import CompareViewer from "./components/CompareViewer";
import ProbabilityBars, { labels, pct } from "./components/ProbabilityBars";
import UncertaintyGauge from "./components/UncertaintyGauge";

const api = import.meta.env.VITE_API_URL || "";
const sampleUrl = i => api + "/samples/" + i;
const sampleName = i => "Sample 0" + (i + 1);
const intro = "Research use only. This model cannot diagnose or rule out a tumor.";

function Results({ scan, busy, error, retry, guide }) {
  const [copied, setCopied] = useState(false);
  const [copyError, setCopyError] = useState(false);
  const r = scan?.result;
  function summary() {
    return ["NeuroLens — MRI slice analysis", intro, "", scan.name, r.model,
      "Top class — " + labels[r.label], ...(scan.reference ? ["Dataset label — " + labels[scan.reference]] : []),
      ...Object.entries(r.probabilities).map(([k,v]) => labels[k] + "  " + pct(v)),
      "Normalized entropy  " + r.uncertainty.toFixed(4), "Threshold  " + r.threshold.toFixed(4),
      r.needs_review ? "High uncertainty" : "Below review threshold"].join("\n");
  }
  function save() {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([summary()], { type: "text/plain;charset=utf-8" }));
    a.download = "NeuroLens-report.txt";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }
  async function copy() {
    try {
      await navigator.clipboard.writeText(summary());
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch { setCopyError(true); }
  }

  return <section className="card results" aria-live="polite">
    <div className="row">
      <h2><Icon name="pulse" size={22}/>Analysis results</h2>
      {r && <small className="time"><Icon name="clock" size={14}/>{r.seconds.toFixed(2)} s</small>}
    </div>
    {r ? <>
      <div className="prediction">
        <div><small>Predicted class</small><h3>{labels[r.label]}</h3>
          {scan.reference && <small className={"reference" + (scan.reference !== r.label ? " mismatch" : "")}>
            Dataset label · {labels[scan.reference]}</small>}</div>
        <div className="gauge">
          <svg viewBox="0 0 100 100" aria-hidden="true"><circle cx="50" cy="50" r="46"/>
            <circle cx="50" cy="50" r="46" pathLength="100" strokeDasharray={r.confidence*100 + " 100"}/></svg>
          <strong>{pct(r.confidence)}</strong><small>Confidence</small>
        </div>
      </div>
      <h4>Class probabilities<button onClick={guide} aria-label="About model probabilities"><Icon name="info" size={16}/></button></h4>
      <ProbabilityBars result={r}/>
      <UncertaintyGauge result={r}/>
      {!r.heatmap && <small>No positive activation map for this slice.</small>}
      <div className="actions">
        <button className="outline" onClick={save}><Icon name="download"/>Download report</button>
        <button className="square outline" aria-label="Copy report" title="Copy report" onClick={copy}>
          <Icon name={copied ? "check" : "copy"}/></button>
      </div>
      {copyError && <small>Clipboard unavailable. Download the report instead.</small>}
    </> : <div className="pending">
      {busy ? <><div className="spinner"/>Analyzing slice…<small>Local CPU inference may take a few minutes.</small></> : error ?
        <><p role="alert">{error}</p>{scan && <button className="outline" onClick={retry}>Retry analysis</button>}</> :
        scan?.sample ? <div className="preview">
          <Icon name="scan" size={38}/><h3>Explore this sample</h3>
          <p>Run the model on {scan.name} to see its prediction, class scores and Grad-CAM overlay.</p>
          <button className="primary" onClick={retry}><Icon name="pulse"/>Analyze sample</button>
        </div> : <><Icon name="scan" size={38}/>Select a sample or upload an MRI slice.</>}
    </div>}
  </section>;
}

function Performance({ report }) {
  const [unique, setUnique] = useState(false);
  if (!report) return <div className="card">No evaluation is available for the active model.</div>;
  const data = unique ? report.distinct_test : report.test;
  return <section className="card performance">
    <div className="row"><h2>{report.model}</h2>
      <label><input type="checkbox" checked={unique} onChange={e => setUnique(e.target.checked)}/> One slice per similarity group</label></div>
    <div className="metrics">
      {[[data.count,"Test slices"],[pct(data.accuracy),"Accuracy"],[pct(data.macro_f1),"Macro F1"],[report.refit,"Final training slices"]]
        .map(([value,name]) => <div key={name}><small>{name}</small><h3>{value}</h3></div>)}
    </div>
    <div className="tables">
      <div><h4>Per-class results</h4>
      <table><thead><tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1</th></tr></thead>
      <tbody>{report.classes.map(k => <tr key={k}><th>{labels[k]}</th>
        {["precision","recall","f1-score"].map(m => <td key={m}>{pct(data.per_class[k][m])}</td>)}</tr>)}</tbody></table></div>
      <div><h4>Confusion matrix</h4><table><thead><tr><th>Actual ↓</th>
        {report.classes.map(k => <th key={k}>{labels[k]}</th>)}</tr></thead>
        <tbody>{data.matrix.map((row,i) => <tr key={i}><th>{labels[report.classes[i]]}</th>
          {row.map((n,j) => <td className={i === j ? "diagonal" : ""} key={j}>{n}</td>)}</tr>)}</tbody></table>
        <small>Columns show the predicted class.</small></div>
    </div>
    <p>We selected the classifier using macro F1 on {report.validation} validation slices, then refit it on all eligible training slices.
      We excluded {report.excluded_overlap} training slices similar to test images. Similarity checks include horizontal flips.</p>
    <p>These are image-level results. Patient identities are unavailable, so the same patient may appear in multiple splits.</p>
  </section>;
}

export default function App() {
  const [page, setPage] = useState("Analysis");
  const [server, setServer] = useState(null);
  const [scan, setScan] = useState(null);
  const [history, setHistory] = useState([]);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [drag, setDrag] = useState(false);
  const file = useRef(), guide = useRef(), initialized = useRef(false);
  const upload = () => file.current.click();
  const ready = server?.model_loaded;
  const samples = server?.samples || [];

  useEffect(() => {
    let alive = true, timer;
    async function check() {
      let data;
      try {
        const response = await fetch(api + "/health", {signal: AbortSignal.timeout(15000)});
        if (!response.ok) throw new Error();
        data = await response.json();
      } catch { data = { offline: true }; }
      if (!alive) return;
      setServer(data);
      if (!initialized.current && data.model_loaded && data.samples?.length) {
        initialized.current = true;
        setScan(sampleItem(data.samples[0], data));
      }
      timer = setTimeout(check, data.model_loaded ? 30000 : 4000);
    }
    check();
    return () => {alive = false; clearTimeout(timer);};
  }, []);

  function sampleItem(i, source) {
    return { name: sampleName(i), url: sampleUrl(i), sample: true, reference: source.sample_labels?.[i] };
  }
  function selectSample(i) {
    setError("");
    setScan(sampleItem(i, server));
  }
  function choose(input) {
    if (!input || busy) return;
    if (input.size > 8 * 1024 * 1024 || !["image/png","image/jpeg"].includes(input.type)) {
      setError("Choose a JPEG or PNG file up to 8 MB.");
      return;
    }
    initialized.current = true;
    const reader = new FileReader();
    reader.onload = () => analyze({ name: input.name, url: reader.result, file: input });
    reader.onerror = () => setError("Cannot read the selected file.");
    reader.readAsDataURL(input);
  }
  async function analyze(item) {
    initialized.current = true;
    setPage("Analysis");
    setError("");
    setBusy(true);
    setScan(item);
    try {
      const body = new FormData();
      const signal = AbortSignal.timeout(360000);
      const image = item.file || await (await fetch(item.url, {signal})).blob();
      body.append("image", image, "slice");
      const response = await fetch(api + "/predict", {method:"POST", body, signal});
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || "Analysis failed.");
      const entry = {...item, result, id: Date.now(), time: new Date().toLocaleTimeString()};
      setScan(entry);
      setHistory(h => [entry, ...h].slice(0,8));
    } catch (e) {
      setError(e instanceof TypeError || e instanceof SyntaxError ? "Cannot reach the local model. Check the server." : e.message);
    } finally { setBusy(false); }
  }

  const status = !server ? "Connecting" : ready ? "Model online" : server.offline ? "Server offline" : "Model unavailable";
  return <>
    <header><div className="wrap">
      <Brand/>
      <nav>{["Analysis","History","Model performance"].map((name,i) =>
        <button key={name} aria-current={page === name ? "page" : undefined}
          onClick={() => setPage(name)}><Icon name={["scan","history","chart"][i]}/>{name}</button>)}</nav>
      <div className="tools">
        <span className={"status" + (ready ? " online" : "")} title={server?.model}><i/>{status}</span>
        <button aria-label="How to use NeuroLens" onClick={() => guide.current.showModal()}><Icon name="help" size={21}/></button>
      </div>
    </div></header>
    <main className="wrap" onDragOver={e => {e.preventDefault(); if(!busy) setDrag(true);}}
      onDragLeave={e => {if (!e.currentTarget.contains(e.relatedTarget)) setDrag(false);}}
      onDrop={e => {e.preventDefault(); setDrag(false); choose(e.dataTransfer.files[0]);}}>
      {drag && <div className="drop">Drop a brain MRI slice here</div>}
      <div className="page-title">
        <div><h1>{page === "Analysis" ? "Brain MRI analysis" : page === "History" ? "Session history" : page}</h1>
          <p>{page === "Analysis" ? "Upload a single MRI slice or explore a sample scan." : page === "History" ?
            "Your last eight results are kept in this tab until you refresh." : "Evaluation on the held-out testing folder."}</p></div>
        <button className="primary" disabled={busy} onClick={upload}><Icon name="upload"/>Upload scan</button>
        <input ref={file} type="file" hidden accept="image/png,image/jpeg" onChange={e => {choose(e.target.files[0]);e.target.value="";}}/>
      </div>
      {error && (scan?.result || !scan || page !== "Analysis") && <p className="error" role="alert">{error}</p>}
      {page === "Analysis" && <div className="grid">
        <div className="left">
          <CompareViewer key={scan?.url} scan={scan} busy={busy} upload={upload}/>
          {samples.length > 0 && <div className="samples">
            <h4>Sample scans</h4>
            <div>{samples.map(i => <button key={i} aria-pressed={scan?.url === sampleUrl(i)} disabled={busy} onClick={() => selectSample(i)}>
              <img alt="" src={sampleUrl(i)}/>{sampleName(i)}</button>)}</div>
          </div>}
        </div>
        <Results key={scan?.id || scan?.url} scan={scan} busy={busy} error={error}
          retry={() => analyze(scan)} guide={() => guide.current.showModal()}/>
      </div>}
      {page === "History" && <div className="card history">
        {!history.length && <p>No results in this session yet.</p>}
        {history.map(item => <button key={item.id} disabled={busy}
          onClick={() => {setPage("Analysis");setScan(item);setError("");}}>
          <img alt="" src={item.url}/><span>{item.name}</span><strong>{labels[item.result.label]}</strong>
          <span>{pct(item.result.confidence)}</span><small>{item.time}</small></button>)}
        {!!history.length && <button className="outline" onClick={() => setHistory([])}>Clear history</button>}
      </div>}
      {page === "Model performance" && <Performance report={server?.report}/>}
      <footer><Icon name="shield" size={17}/>{intro}</footer>
    </main>
    <dialog ref={guide}>
      <div className="row"><h2>Using NeuroLens</h2><button onClick={() => guide.current.close()} aria-label="Close guide"><Icon name="close"/></button></div>
      <h4>Choose a slice</h4><p>Drop or upload one de-identified brain MRI image in JPEG or PNG format, up to 8 MB. Uploads start analysis automatically. For test images, choose a scan and press Analyze sample.</p>
      <h4>Read the output</h4><p>The highest model score determines the predicted class. Confidence is a model estimate. Even unrelated images can receive high scores. Higher entropy means the scores are more spread out.</p>
      <h4>Explore Grad-CAM</h4><p>Warmer colors highlight features contributing to the selected class. The map cannot establish a tumor’s location or boundary. Drag the divider in Compare to inspect both views.</p>
      <p>{intro}</p>
    </dialog>
  </>;
}
