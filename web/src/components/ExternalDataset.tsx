import { useState } from "react";
import { api } from "../api/client";
import { Card } from "./ui";
import type { Dataset } from "../api/types";

const fields = "target node node_type load_frac neighbours p99_ms solo_p99_ms signals target_fp nb_fps".split(" ");
export default function ExternalDataset({ onImported }: { onImported: () => void }) {
  const [file, setFile] = useState<File | null>(null);
  const [version, setVersion] = useState("");
  const [source, setSource] = useState("");
  const [mapping, setMapping] = useState<Record<string,string>>({});
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  return <Card title="Upload scheduling dataset" subtitle="Supported: PRISM measurement CSV or SDCBench dataset ZIP. ZIP uses an explicit scenario proxy.">
    <form className="space-y-3" onSubmit={async e => {
      e.preventDefault(); if (!file || busy) return;
      setBusy(true); setMessage("");
      try {
        if (file.name.toLowerCase().endsWith(".zip")) {
          if (file.size > 2000000) throw new Error("Maximum ZIP size: 2 MB");
          const bytes = new Uint8Array(await file.arrayBuffer()); let binary = ""; for (const b of bytes) binary += String.fromCharCode(b);
          const d = await api.post<{id:string}>("/research/import", {version, archive:btoa(binary)});
          localStorage.setItem("prism.activeDataset", d.id);
        } else {
        if (file.size > 5000000) throw new Error("Maximum file size: 5 MB");
        const d = await api.post<Dataset>("/datasets/import", {version, source, mapping, csv_text: await file.text()});
        localStorage.setItem("prism.activeDataset", d.id); }
        setMessage("Imported and selected for Live Scheduler."); onImported();
      } catch (err) { setMessage(err instanceof Error ? err.message : String(err)); }
      finally { setBusy(false); }
    }}>
      <input type="file" accept=".csv,.zip" required onChange={e=>setFile(e.target.files?.[0] ?? null)} />
      <label className="label">Version<input className="input" required maxLength={40} pattern="[a-zA-Z0-9._\-]+" value={version} onChange={e=>setVersion(e.target.value)}/></label>
      <label className="label">Source / provenance<input className="input" required={!file?.name.toLowerCase().endsWith(".zip")} maxLength={500} value={source} onChange={e=>setSource(e.target.value)}/></label>
      <details><summary>Map CSV column names (optional)</summary>{fields.map(f=><label key={f} className="label">{f}<input className="input" value={mapping[f] ?? f} onChange={e=>setMapping(m=>({...m,[f]:e.target.value}))}/></label>)}</details>
      <button className="btn btn-primary" disabled={busy || !file}>{busy ? "Importing…" : "Validate and import"}</button>
      <p role="status">{message}</p>
    </form>
  </Card>;
}
