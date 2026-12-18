import AliothCharts from "./AliothCharts";
import { useState } from "react";
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { api, can } from "../api/client";
import { useAuth } from "../hooks/useAuth";
import { Card, PageHeader } from "../components/ui";
type Metric = { Model: string; Algorithm: string; MAE: number; RMSE: number; R2: number; Baseline_Improvement_Percent: number; High_Interference_MAE: number };
type Scenario = { id: number; application: string; workload: string; candidates: { node: string; features: { stress_type: string; stress_intensity: number } }[] };
type Result = { family: string; recommended_node: string | null; ranked: { node: string; slowdown: number }[]; excluded: string[]; observed: Record<string, number> };
export default function Alioth() {
  const user = useAuth(), qc = useQueryClient();
  const writable = can.write(user);
  const catalog = useQuery({ queryKey: ["alioth-catalog"], queryFn: () => api.get<{results: Metric[]}>("/alioth/models") });
  const selection = useQuery({ queryKey: ["alioth-selection"], queryFn: () => api.get<{family: string}>("/alioth/selection") });
  const scenarios = useQuery({ queryKey: ["alioth-scenarios"], queryFn: () => api.get<Scenario[]>("/alioth/demo/scenarios") });
  const nodes = useQuery({ queryKey: ["nodes"], queryFn: () => api.get<{simulated: boolean; nodes: {name: string}[]}>("/cluster/nodes") });
  const [id, setId] = useState(0), [cpu, setCpu] = useState(0.5), [mem, setMem] = useState(256);
  const [assignments, setAssignments] = useState<Record<string,string>>({});
  const [result, setResult] = useState<Result | null>(null);
  const [error, setError] = useState("");
  const scenario = scenarios.data?.find(s => s.id === id);
  const select = useMutation({ mutationFn: (family: string) => api.put<{family:string}>("/alioth/selection", {family}), onSuccess: data => {qc.setQueryData(["alioth-selection"], data); setResult(null);}, onError: e => setError(e.message) });
  const run = useMutation({ mutationFn: (sim: boolean) => sim ? api.post<Result>("/alioth/simulator/preview", {scenario_id:id, assignments, cpu, mem_mb:mem}) : api.post<Result>(`/alioth/demo/${id}`), onSuccess: setResult, onError: e => setError(e.message) });
  const busy = select.isPending || run.isPending;
  const clear = () => {setResult(null); setError("");};
  return <div className="space-y-5">
    <PageHeader title="Alioth ML lab" subtitle="Real-world trained models · experimental median slowdown prediction" />
    <p className="text-sm text-muted">Single-interferer measured-condition replay. This lab does not activate the live P99 scheduler or create pods.</p>
    {[catalog, selection, scenarios, nodes].map((q,i) => q.error ? <p key={i} role="alert">{q.error.message}</p> : null)}
    {error && <p role="alert" className="text-red-500">{error}</p>}
    <Card title="Model performance" subtitle="234 held-out conditions; lower MAE and RMSE are better">
      {catalog.isPending && <p>Loading results...</p>}
      <div className="grid gap-3 md:grid-cols-2">{catalog.data?.results.map(m => <div className="card-flat p-3" key={m.Model}>
        <strong>{m.Model} — {m.Algorithm}</strong><p>MAE {m.MAE.toFixed(4)} · RMSE {m.RMSE.toFixed(4)} · R² {m.R2.toFixed(3)}</p>
        <p>MAE reduction vs no-slowdown baseline: {m.Baseline_Improvement_Percent.toFixed(1)}%</p>
        <button className="btn btn-primary mt-2" disabled={!writable || busy || !selection.data || selection.data.family === m.Model.slice(-1)} onClick={() => {clear(); select.mutate(m.Model.slice(-1));}}>{selection.data?.family === m.Model.slice(-1) ? "Selected" : "Select model"}</button>
      </div>)}</div>
    </Card>
    {catalog.data && <AliothCharts metrics={catalog.data.results} />}
    <Card title="Measured interference replay" subtitle={`Selected model: ${selection.data?.family ?? "Loading"}`}>
      <label>Scenario <select className="input w-full" value={id} disabled={busy} onChange={e => {setId(Number(e.target.value));setAssignments({});clear();}}>{scenarios.data?.map(s => <option key={s.id} value={s.id}>{s.id}: {s.application} / {s.workload}</option>)}</select></label>
      {scenario?.candidates.map(c => <p key={c.node}>{c.node}: {c.features.stress_type} · intensity {c.features.stress_intensity}</p>)}
      <button className="btn btn-primary mt-3" disabled={!writable || busy || !scenario || !selection.data} onClick={() => {clear();run.mutate(false);}}>Run measured replay</button>
    </Card>
    <Card title="Simulator capacity preview" subtitle="Assign measured conditions explicitly to simulator nodes; no live telemetry or placement">
      {nodes.data?.simulated !== true ? <p>Local simulator required.</p> : <div className="space-y-3">
        <label>CPU cores <input className="input" type="number" min="0.01" max="16" step="0.1" value={cpu} disabled={busy} onChange={e=>{setCpu(Number(e.target.value));clear();}} /></label>
        <label> Memory MB <input className="input" type="number" min="1" max="65536" value={mem} disabled={busy} onChange={e=>{setMem(Number(e.target.value));clear();}} /></label>
        {nodes.data.nodes.map(n => <label className="block" key={n.name}>{n.name} <select className="input" disabled={busy} value={assignments[n.name] ?? ""} onChange={e=>{const next={...assignments}; if(e.target.value) next[n.name]=e.target.value; else delete next[n.name];setAssignments(next);clear();}}><option value="">Not included</option>{scenario?.candidates.map(c=><option key={c.node} value={c.node}>{c.node}: {c.features.stress_type} / {c.features.stress_intensity}</option>)}</select></label>)}
        <button className="btn btn-primary" disabled={!writable || busy || !scenario || !selection.data || !Object.keys(assignments).length || !(cpu>0 && cpu<=16 && mem>0 && mem<=65536)} onClick={()=>{clear();run.mutate(true);}}>Preview node ranking</button>
      </div>}
    </Card>
    {busy && <p role="status">Processing...</p>}
    {!writable && <p>Viewer access: model selection and prediction require researcher or admin access.</p>}
    {result && <Card title={`Model ${result.family} recommendation`} subtitle={result.recommended_node ?? "No eligible node"}>
      {result.ranked.map(r=><div className="card-flat p-3 mb-2" key={r.node}><strong>{r.node}{r.node===result.recommended_node ? " — recommended" : ""}</strong><p>Predicted slowdown: {r.slowdown.toFixed(3)}× · measured: {result.observed[r.node]?.toFixed(3) ?? "Unavailable"}×</p></div>)}
      {!!result.excluded.length && <p>Excluded for capacity: {result.excluded.join(", ")}</p>}
      <p className="text-muted">Recommendation only. Uncertainty is not calibrated for live scheduling.</p>
    </Card>}
  </div>;
}
