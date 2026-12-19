import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Activity, ArrowUpRight } from "lucide-react";

const local = ["localhost", "127.0.0.1"].includes(location.hostname);
const base = "http://127.0.0.1:8081";
const key = ["live-lab"];
type Snapshot = {
  paused: boolean; interval: number; targets: string[];
  events: {id:number; node:string; target:string; slowdown:number; p99:number}[];
};
async function request(body?: object): Promise<Snapshot> {
  const result = await fetch(base + (body ? "/control" : "/state"), {
    signal: AbortSignal.timeout(5000), cache: "no-store",
    ...(body ? { method: "POST", headers: {"Content-Type":"application/json"}, body: JSON.stringify(body) } : {}),
  });
  if (!result.ok) throw new Error("Simulator unavailable");
  return result.json();
}

export function SimulatorLink() {
  return local ? <a href={base} target="_blank" rel="noopener" className="btn btn-sm btn-ghost"><Activity size={15}/>Simulator <ArrowUpRight size={14}/></a> : null;
}

export default function LiveLab() {
  const client = useQueryClient();
  const [workload, setWorkload] = useState("redis");
  const [load, setLoad] = useState(85);
  const state = useQuery({queryKey:key, queryFn:()=>request(), enabled:local, retry:false, refetchInterval:1000});
  const control = useMutation({mutationFn:request, onSuccess:data=>client.setQueryData(key,data)});
  if (!local || !state.data) return null;
  const data = state.data, e = data.events[0];
  return <section className="rounded-xl border border-line bg-panel p-4">
    <div className="flex items-center justify-between flex-wrap gap-2"><strong>Shared simulator · {state.isError ? "Offline" : data.paused ? "Paused" : "Running"}</strong><SimulatorLink/></div>
    <p className="my-2 text-muted">#{e.id} · {e.target} → {e.node} · P99 {e.p99.toFixed(2)} ms · {e.slowdown.toFixed(2)}×</p>
    <fieldset disabled={control.isPending || state.isError} className="flex flex-wrap items-center gap-2">
      <button className="btn btn-sm" onClick={()=>control.mutate({action:data.paused?"play":"pause"})}>{data.paused?"Resume":"Pause"}</button>
      <select aria-label="Arrival interval" className="rounded border border-line bg-panel p-2" value={data.interval} onChange={ev=>control.mutate({action:"speed",interval:Number(ev.target.value)})}>{[1,3,6].map(n=><option key={n} value={n}>Every {n}s</option>)}</select>
      <select aria-label="Simulator workload" className="rounded border border-line bg-panel p-2" value={workload} onChange={ev=>setWorkload(ev.target.value)}>{data.targets.map(t=><option key={t}>{t}</option>)}</select>
      <label className="flex items-center gap-2"><input type="range" min="10" max="100" value={load} onChange={ev=>setLoad(Number(ev.target.value))}/>{load}%</label>
      <button className="btn btn-primary btn-sm" onClick={()=>control.mutate({action:"submit",workload,load:load/100})}>Inject workload</button>
    </fieldset>
    <small className="text-muted">Shared with the live simulator. Changes affect only this local simulation.</small>
    {control.isError && <p role="alert">Unable to update simulator.</p>}
  </section>;
}
