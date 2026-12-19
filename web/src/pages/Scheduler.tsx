import LiveLab from "../components/LiveLab";
import { useEffect, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { CheckCircle2, Filter, Lightbulb, Play, RotateCcw, Server, Sigma, Trash2, Workflow, Zap } from "lucide-react";
import { api, can } from "../api/client";
import type { Candidate, Dataset, NodeView, Pod, Workload } from "../api/types";
import { Card, Chart, Empty, PageHeader, Query, Ring, axis, fmt, slowColor, tooltip, useConfirm, useToast } from "../components/ui";
import { useAuth } from "../hooks/useAuth";

const EXT_MULT = 50; // extender score 0-10 × (100 / 10) × weight 5

const STAGES = [
  { key: "queue", label: "Pod created", icon: Play, note: "schedulerName picks the scheduler" },
  { key: "filter", label: "Filter", icon: Filter, note: "drop nodes without enough CPU / memory" },
  { key: "score", label: "Score", icon: Sigma, note: "default plugins + PRISM extender" },
  { key: "bind", label: "Bind", icon: CheckCircle2, note: "highest total wins" },
];

function Pipeline({ step, pod }: { step: number; pod: Pod | null }) {
  return (
    <div className="flex items-stretch gap-0 max-md:flex-col">
      {STAGES.map((s, i) => {
        const on = step >= i, now = step === i;
        return (
          <div key={s.key} className="flex flex-1 items-center max-md:flex-col">
            <div className={`flex-1 rounded-xl border p-3 transition-all duration-300 ${on ? "border-accent/50 bg-accent-soft" : "border-line bg-panel-2"} ${now ? "scale-[1.02] shadow-lg" : ""}`}>
              <div className={`flex items-center gap-2 font-medium ${on ? "text-accent" : "text-muted"}`}><s.icon size={15} />{s.label}</div>
              <div className="mt-1 text-[11.5px] text-muted">{i === 3 && pod && step >= 3 ? (pod.node ? <>→ <b className="text-ink">{pod.node}</b></> : pod.reason) : s.note}</div>
            </div>
            {i < STAGES.length - 1 && (
              <svg width="34" height="14" className="shrink-0 max-md:rotate-90" aria-hidden>
                <line x1="2" y1="7" x2="28" y2="7" stroke={step > i ? "var(--accent)" : "var(--line)"} strokeWidth="2" className={step === i + 1 ? "flow-line" : ""} />
                <path d="M26 3 L32 7 L26 11" fill="none" stroke={step > i ? "var(--accent)" : "var(--line)"} strokeWidth="2" />
              </svg>
            )}
          </div>
        );
      })}
    </div>
  );
}

function ScoreBars({ pod }: { pod: Pod }) {
  const nodes = Object.keys(pod.scores ?? {});
  const s = pod.scores!;
  return (
    <Chart height={Math.max(150, nodes.length * 44 + 50)} option={(p) => ({
      tooltip: { ...tooltip(p), trigger: "axis", axisPointer: { type: "shadow" } },
      legend: { top: 0, left: 0, icon: "roundRect", itemWidth: 10, itemHeight: 10, textStyle: { color: p.muted, fontSize: 11 } },
      grid: { left: 70, right: 70, top: 30, bottom: 20 },
      xAxis: { type: "value", ...axis(p) },
      yAxis: { type: "category", data: nodes, inverse: true, ...axis(p), axisLabel: { color: p.ink, fontWeight: 500, formatter: (n: string) => (n === pod.node ? `✓ ${n}` : n) }, splitLine: { show: false } },
      series: [
        { name: "NodeResourcesFit", type: "bar", stack: "t", barWidth: 18, data: nodes.map((n) => s[n].NodeResourcesFit ?? 0), itemStyle: { color: "#94a3b8" } },
        { name: "BalancedAllocation", type: "bar", stack: "t", data: nodes.map((n) => s[n].NodeResourcesBalancedAllocation ?? 0), itemStyle: { color: "#cbd5e1" } },
        { name: "PRISM extender × weight 5", type: "bar", stack: "t", data: nodes.map((n) => (s[n].extender ?? 0) * EXT_MULT),
          itemStyle: { color: p.accent, borderRadius: [0, 5, 5, 0] },
          label: { show: true, position: "right", color: p.ink, fontWeight: 600, formatter: (q: any) => `${pod.totals?.[nodes[q.dataIndex]] ?? ""}` } },
      ],
    })} />
  );
}

function CostBars({ cands }: { cands: Candidate[] }) {
  return (
    <Chart height={Math.max(150, cands.length * 44 + 50)} option={(p) => ({
      tooltip: { ...tooltip(p), trigger: "axis", axisPointer: { type: "shadow" }, valueFormatter: (v: number) => `+${v.toFixed(3)}` },
      legend: { top: 0, left: 0, icon: "roundRect", itemWidth: 10, itemHeight: 10, textStyle: { color: p.muted, fontSize: 11 } },
      grid: { left: 70, right: 80, top: 30, bottom: 20 },
      xAxis: { type: "value", ...axis(p), axisLabel: { color: p.muted, formatter: (v: number) => `+${v}` } },
      yAxis: { type: "category", data: cands.map((c) => c.node), inverse: true, ...axis(p), axisLabel: { color: p.ink, fontWeight: 500 }, splitLine: { show: false } },
      series: [
        { name: "own slowdown (upper − 1)", type: "bar", stack: "c", barWidth: 18, data: cands.map((c) => Math.max(0, (c.upper ?? 1) - 1)), itemStyle: { color: p.info } },
        { name: "harm to pods already there", type: "bar", stack: "c", data: cands.map((c) => c.harm ?? 0), itemStyle: { color: p.warn, borderRadius: [0, 5, 5, 0] },
          label: { show: true, position: "right", color: p.ink, fontWeight: 600, formatter: (q: any) => `score ${cands[q.dataIndex].score}/10` } },
      ],
    })} />
  );
}

export default function Scheduler() {
  const user = useAuth();
  const qc = useQueryClient();
  const toast = useToast();
  const confirm = useConfirm();
  const nodes = useQuery({ queryKey: ["nodes"], queryFn: () => api.get<{ simulated: boolean; backend: string; nodes: NodeView[] }>("/cluster/nodes"), refetchInterval: 5000 });
  const wls = useQuery({ queryKey: ["workloads"], queryFn: () => api.get<Workload[]>("/workloads") });
  const [form, setForm] = useState({ workload: "redis", load_frac: 0.6, scheduler: "prism-scheduler" });
  const datasets = useQuery({queryKey:["datasets"], queryFn:()=>api.get<Dataset[]>("/datasets")});
  const [datasetId,setDatasetId] = useState(()=>localStorage.getItem("prism.activeDataset") || "");
  const [category,setCategory] = useState("");
  const selected = datasets.data?.find(d=>d.id===datasetId);
  const proxy = selected?.stats?.origin === "sdcbench_proxy";
  const datasetMode = !!datasetId && form.scheduler === "prism-scheduler";
  const [last, setLast] = useState<Pod | null>(null);
  const [step, setStep] = useState(-1);
  const [explain, setExplain] = useState<{ candidates: Candidate[]; reason: string | null } | null>(null);
  const refresh = () => { qc.invalidateQueries({ queryKey: ["nodes"] }); qc.invalidateQueries({ queryKey: ["decisions"] }); qc.invalidateQueries({ queryKey: ["overview"] }); };
  useEffect(() => {
    if (step < 0 || step >= 3) return;
    const t = setTimeout(() => setStep((s) => (s < 2 || last ? s + 1 : s)), 380);
    return () => clearTimeout(t);
  }, [step, last]);
  const submit = useMutation({
    mutationFn: () => { setLast(null); setStep(0); return api.post<Pod>("/cluster/pods", {...form, dataset_id: datasetId || null, category: category || null}); },
    onSuccess: (p) => { setLast(p); refresh(); toast.ok(p.status === "Running" ? `${p.name} placed on ${p.node}` : `${p.name} pending: ${p.reason}`); },
    onError: (e) => { setStep(-1); toast.err(e); },
  });
  const ex = useMutation({ mutationFn: () => api.post<any>("/cluster/explain", form), onSuccess: setExplain, onError: toast.err });
  const del = useMutation({ mutationFn: (n: string) => api.del(`/cluster/pods/${n}`), onSuccess: refresh, onError: toast.err });
  const reset = useMutation({ mutationFn: () => api.post("/cluster/reset"), onSuccess: () => { setLast(null); setStep(-1); refresh(); toast.ok("Cluster cleared"); }, onError: toast.err });
  const isNb = form.workload.includes("@");
  const targets = (wls.data ?? []).filter((w) => w.kind === "target");
  const neighbours = (wls.data ?? []).filter((w) => w.kind === "neighbour");

  return (
    <div className="space-y-5">
      <LiveLab />
      {toast.node}{confirm.node}
      <PageHeader title="Live scheduler" icon={<Workflow size={20} />}
        subtitle="Create a pod and watch how kube-scheduler and the PRISM extender pick its node. Compare with schedulerName default-scheduler to see the difference."
        actions={nodes.data?.simulated && <span className="tag tag-warn">simulated cluster · on AWS this page drives the real k3s nodes</span>} />

      {can.write(user) && (
        <Card title="Submit a pod" icon={<Zap size={17} />}>
          <div className="space-y-2 mb-4">
            <label className="label">Scheduling dataset<select className="input" value={datasetId} onChange={e=>{setDatasetId(e.target.value);setCategory("");setExplain(null);localStorage.setItem("prism.activeDataset",e.target.value);}}><option value="">Original PRISM ML scheduler</option>{(datasets.data ?? []).filter(d=>d.status==="ready").map(d=><option key={d.id} value={d.id}>{d.version}</option>)}</select></label>
            {datasetMode && <p>Local simulation: resource filter, then lowest measured ratio. Missing coverage blocks placement. Default scheduler ignores this selection.</p>}
            {datasetMode && proxy && <label className="label">Assumed SDCBench category (lower mean assumed better; not verified workload mapping)<select className="input" value={category} onChange={e=>setCategory(e.target.value)}><option value="">Select category</option>{selected?.stats.categories.map((c:string)=><option key={c}>{c}</option>)}</select>Use load 0.10, 0.50 or 1.00. Empty node = solo; occupied node = co.</label>}
          </div>
          <form className="grid grid-cols-[1.4fr_1fr_1fr_auto] gap-3 max-lg:grid-cols-2 max-sm:grid-cols-1" onSubmit={(e) => { e.preventDefault(); submit.mutate(); }}>
            <div><label className="label">Workload</label><select className="input" value={form.workload} onChange={(e) => setForm({ ...form, workload: e.target.value })}>
              <optgroup label="Latency-sensitive targets">{targets.map((w) => <option key={w.id} value={w.name}>{w.name}</option>)}</optgroup>
              <optgroup label="Neighbours / batch">{neighbours.map((w) => <option key={w.id} value={w.name}>{w.name}</option>)}</optgroup></select></div>
            <div><label className="label">Load fraction {isNb ? "(targets only)" : <b className="text-ink">{form.load_frac.toFixed(2)}</b>}</label>
              <input className="mt-2.5 w-full accent-[var(--accent)]" type="range" min={0.05} max={1} step={0.05} value={form.load_frac} disabled={isNb} onChange={(e) => setForm({ ...form, load_frac: Number(e.target.value) })} /></div>
            <div><label className="label">schedulerName</label><select className="input" value={form.scheduler} onChange={(e) => setForm({ ...form, scheduler: e.target.value })}><option>prism-scheduler</option><option>default-scheduler</option></select></div>
            <div className="flex items-end gap-2 max-lg:col-span-2 max-sm:col-span-1">
              <button className="btn btn-primary" disabled={submit.isPending || (datasetMode && (!selected || (proxy && !category) || nodes.data?.simulated !== true))}><Play size={14} />Create pod</button>
              <button type="button" className="btn" onClick={() => ex.mutate()} disabled={ex.isPending || datasetMode}><Lightbulb size={14} />Explain scores</button>
              <button type="button" className="btn btn-danger" title="Reset cluster" onClick={async () => { if (await confirm.ask("Delete every pod on the simulated cluster?")) reset.mutate(); }}><RotateCcw size={14} /><span className="max-xl:hidden">Reset cluster</span></button>
            </div>
          </form>
          <div className="mt-5"><Pipeline step={step} pod={last} /></div>
        </Card>
      )}

      {last?.dataset_costs && <Card title={`Dataset placement: ${last.dataset_version}`} subtitle="Lower ratio wins among resource-feasible nodes. Not an ML prediction.">{Object.entries(last.dataset_costs).map(([n,c])=><p key={n}>{n}: {c.toFixed(3)}× {n===last.node ? "— pod placed here" : ""}</p>)}</Card>}
      {(last?.scores || explain) && (
        <div className="grid grid-cols-2 gap-4 max-xl:grid-cols-1">
          {last?.scores && (
            <Card title={`Scores for ${last.name}`} subtitle={`NodeResourcesFit and BalancedAllocation (0-100 each) plus the extender's 0-10 × 10 × weight 5${last.note ? ` · ${last.note}` : ""}`} icon={<Sigma size={17} />}
              right={<span className="tag tag-ok">→ {last.node}</span>}>
              <ScoreBars pod={last} />
              <table className="tbl mt-2"><thead><tr><th>Node</th><th>NodeResourcesFit</th><th>BalancedAllocation</th><th>Extender (0-10)</th><th>Total</th></tr></thead>
                <tbody>{Object.entries(last.scores).map(([n, s]) => (
                  <tr key={n} className={n === last.node ? "font-semibold" : ""}><td>{n}</td><td>{s.NodeResourcesFit}</td><td>{s.NodeResourcesBalancedAllocation}</td><td>{s.extender ?? "—"}</td><td>{last.totals?.[n]}</td></tr>))}</tbody></table>
            </Card>
          )}
          {explain && (
            <Card title={`Cost per node for ${form.workload}`} subtitle="Its own predicted slowdown (90% upper bound) plus the extra slowdown it would cause the latency-sensitive pods already on that node. Lower cost = higher score." icon={<Lightbulb size={17} />}
              right={explain.reason && <span className="tag tag-warn">{explain.reason}</span>}>
              <CostBars cands={explain.candidates} />
              <table className="tbl mt-2"><thead><tr><th>Node</th><th>Own mean</th><th>Own upper</th><th>Harm to pods already there</th><th>Score</th></tr></thead>
                <tbody>{explain.candidates.map((c) => (
                  <tr key={c.node}><td className="font-medium">{c.node}</td><td style={{ color: slowColor(c.mean) }}>{fmt.x(c.mean)}</td><td style={{ color: slowColor(c.upper) }}>{fmt.x(c.upper)}</td>
                    <td title={c.victims?.map((v) => `${v.pod} +${v.extra_slowdown.toFixed(3)}`).join(", ")}>{c.harm ? `+${c.harm.toFixed(3)}` : "0"}{c.victims?.length ? <span className="text-faint"> ({c.victims.length} pods)</span> : null}</td>
                    <td><span className="tag tag-accent">{c.score}/10</span></td></tr>))}</tbody></table>
              {explain.candidates.some((c) => c.contributions?.length) && (
                <div className="mt-3 space-y-1.5">
                  <div className="label">Biggest feature contributions (model B, SHAP-style)</div>
                  {explain.candidates.map((c) => c.contributions?.length ? (
                    <div key={c.node} className="flex flex-wrap items-center gap-1.5 text-[11.5px]"><span className="w-14 font-medium">{c.node}</span>
                      {c.contributions.map((x) => <span key={x.feature} className={`tag ${x.value > 0 ? "tag-bad" : "tag-ok"}`}>{x.feature} {x.value > 0 ? "+" : ""}{x.value.toFixed(3)}</span>)}</div>) : null)}
                </div>
              )}
            </Card>
          )}
        </div>
      )}

      <Card title="Nodes" subtitle="Requested resources, pressure stall and the pods on each node" icon={<Server size={17} />}>
        <Query q={nodes} empty={(d) => d.nodes.length === 0}>{(d) => (
          <div className="grid grid-cols-2 gap-4 max-lg:grid-cols-1">
            {d.nodes.map((n) => {
              const placed = last?.node === n.name;
              return (
                <div key={n.name} className={`card-flat transition-all duration-500 ${placed ? "!border-accent ring-4 ring-accent/15" : ""}`}>
                  <div className="mb-3 flex items-start justify-between">
                    <div><div className="flex items-center gap-2 text-[15px] font-semibold"><Server size={15} className="text-muted" />{n.name}</div>
                      <div className="text-[12px] text-muted">{n.instance_type} · {n.cores} vCPU {n.requested && `· requested ${n.requested.cpu.toFixed(2)} / ${n.allocatable?.cpu.toFixed(1)} CPU`}</div></div>
                    {placed && <span className="tag tag-accent animate-in">just placed</span>}
                  </div>
                  <div className="mb-3 flex justify-around">
                    {["psi_cpu", "psi_mem", "psi_io", "sched_wait"].map((k) => <Ring key={k} value={n.signals[k]} label={k.replace("_", " ")} size={58} />)}
                  </div>
                  {n.pods.length === 0 ? <Empty title="No pods" /> : (
                    <table className="tbl"><thead><tr><th>Pod</th><th>Workload</th><th>Load</th><th>Scheduler</th><th /></tr></thead>
                      <tbody>{n.pods.map((p: any) => (
                        <tr key={p.name} className={p.name === last?.name ? "bg-accent-soft" : ""}><td className="max-w-[170px] truncate font-mono text-[11.5px]">{p.name}</td>
                          <td><span className={`tag ${p.workload.includes("@") ? "tag-warn" : "tag-info"}`}>{p.workload}</span></td><td>{p.load_frac ?? "—"}</td>
                          <td>{p.scheduler_name === "prism-scheduler" ? <span className="tag tag-accent">PRISM</span> : <span className="tag">default</span>}</td>
                          <td>{can.write(user) && <button className="btn btn-ghost btn-sm" aria-label={`delete ${p.name}`} onClick={() => del.mutate(p.name)}><Trash2 size={13} /></button>}</td></tr>))}</tbody></table>
                  )}
                </div>
              );
            })}
          </div>
        )}</Query>
      </Card>
    </div>
  );
}
