import LiveLab from "../components/LiveLab";
import { useEffect, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { Activity, ArrowRight, BrainCircuit, Gauge, LayoutDashboard, ShieldCheck, Target, TrendingDown, Waves } from "lucide-react";
import { api } from "../api/client";
import type { Decision, LeaderRow, NodeView, Page } from "../api/types";
import { Card, Chart, Empty, Kpi, PageHeader, Query, Ring, StatusTag, axis, fmt, slowColor, tooltip } from "../components/ui";
import { FAMILY_COLOR } from "../hooks/useTheme";
import { useLive } from "../hooks/useLive";

interface OverviewData {
  active_model: { family: string; name: string; version: number } | null;
  decisions_last_hour: number; mean_predicted_slowdown: number | null; fallback_rate: number | null;
  extender_p95_ms: number | null; interval_coverage: number | null; outcomes_measured: number;
  activity: number[];
  drift: { n: number; alarm: boolean; statistic: number; threshold: number; mean_residual: number | null };
  last_ab: any; counts: Record<string, number>;
}

function usePressureHistory(nodes?: NodeView[]) {
  const [hist, setHist] = useState<Record<string, [number, number][]>>({});
  const last = useRef(0);
  useEffect(() => {
    if (!nodes || Date.now() - last.current < 4000) return;
    last.current = Date.now();
    setHist((h) => {
      const out = { ...h };
      for (const n of nodes) out[n.name] = [...(out[n.name] ?? []), [Date.now(), +(n.signals.psi_cpu * 100).toFixed(2)] as [number, number]].slice(-120);
      return out;
    });
  }, [nodes]);
  return hist;
}

export function NodeCard({ n, compact = false }: { n: NodeView; compact?: boolean }) {
  const cpu = n.requested && n.allocatable ? n.requested.cpu / Math.max(n.allocatable.cpu, 0.01) : null;
  return (
    <div className="card-flat flex flex-col gap-3">
      <div className="flex items-start justify-between">
        <div>
          <div className="font-semibold">{n.name}</div>
          <div className="text-[11.5px] text-muted">{n.instance_type} · {n.cores} vCPU{n.mem_gb ? ` · ${n.mem_gb} GB` : ""}</div>
        </div>
        <span className="tag">{n.pods.length} pods</span>
      </div>
      <div className="flex justify-between">
        <Ring value={n.signals.psi_cpu} label="cpu psi" size={compact ? 52 : 60} />
        <Ring value={n.signals.psi_mem} label="mem psi" size={compact ? 52 : 60} />
        <Ring value={n.signals.psi_io} label="io psi" size={compact ? 52 : 60} />
        <Ring value={cpu} label="cpu req" size={compact ? 52 : 60} color="var(--accent)" />
      </div>
      <div className="flex min-h-[26px] flex-wrap gap-1">
        {n.pods.length === 0 ? <span className="text-[12px] text-faint">idle</span> : n.pods.slice(0, 14).map((p) => {
          const nb = p.workload.includes("@");
          return <span key={p.name} title={`${p.name} · ${p.workload}${p.load_frac != null ? ` · load ${p.load_frac}` : ""}`}
            className={`rounded-md px-1.5 py-0.5 text-[11px] font-medium ${nb ? "bg-warn-soft text-warn" : "bg-info-soft text-info"}`}>{p.workload.replace("@", " @")}</span>;
        })}
        {n.pods.length > 14 && <span className="text-[11px] text-muted">+{n.pods.length - 14}</span>}
      </div>
    </div>
  );
}

function DriftCard({ d }: { d: OverviewData["drift"] }) {
  const frac = Math.min(1, d.statistic / Math.max(d.threshold, 1e-6));
  return (
    <Card title="Prediction drift" subtitle="Page-Hinkley test on observed − predicted slowdown" icon={<Waves size={17} />}
      right={d.n === 0 ? <span className="tag">waiting</span> : d.alarm ? <span className="tag tag-bad">alarm</span> : <span className="tag tag-ok">stable</span>}>
      <div className="mb-2 flex items-end justify-between">
        <div><div className="text-[24px] font-semibold">{d.statistic.toFixed(3)}</div><div className="text-[12px] text-muted">statistic (alarm at {d.threshold})</div></div>
        <div className="text-right"><div className="text-[15px] font-medium">{d.mean_residual == null ? "—" : `${d.mean_residual > 0 ? "+" : ""}${d.mean_residual.toFixed(3)}`}</div><div className="text-[12px] text-muted">mean residual · n={d.n}</div></div>
      </div>
      <div className="relative h-2.5 overflow-hidden rounded-full bg-line-2">
        <div className="h-full rounded-full transition-all duration-700" style={{ width: `${frac * 100}%`, background: "linear-gradient(90deg, var(--good), #ca8a04, var(--bad))" }} />
      </div>
      <p className="mt-3 text-[12px] text-muted">{d.n < 10 ? "Needs at least 10 measured placements before it can raise an alarm." : d.alarm ? "Measured slowdowns have moved away from what the model predicts. Collect new runs and retrain." : "Predictions still match what is measured after placement."}</p>
    </Card>
  );
}

export default function Overview() {
  const ov = useQuery({ queryKey: ["overview"], queryFn: () => api.get<OverviewData>("/overview"), refetchInterval: 15000 });
  const nodes = useQuery({ queryKey: ["nodes"], queryFn: () => api.get<{ simulated: boolean; nodes: NodeView[] }>("/cluster/nodes"), refetchInterval: 8000 });
  const decs = useQuery({ queryKey: ["decisions", "recent"], queryFn: () => api.get<Page<Decision>>("/decisions?limit=8") });
  const lb = useQuery({ queryKey: ["leaderboard", "loao"], queryFn: () => api.get<{ items: LeaderRow[] }>("/evaluations/leaderboard?protocol=loao") });
  const hist = usePressureHistory(nodes.data?.nodes);
  const { events } = useLive();
  const d = ov.data;
  const spark = d?.activity ?? [];
  const ab = d?.last_ab;

  return (
    <div className="space-y-5">
      <LiveLab />
      <PageHeader title="Overview" icon={<LayoutDashboard size={20} />}
        subtitle="How the cluster, the active model and the scheduler are doing right now."
        actions={<Link to="/scheduler" className="btn btn-primary">Open live scheduler <ArrowRight size={15} /></Link>} />

      <div className="grid grid-cols-4 gap-4 max-xl:grid-cols-2 max-sm:grid-cols-1">
        <Kpi label="Predicted slowdown at PRISM's pick" value={<span style={{ color: slowColor(d?.mean_predicted_slowdown) }}>{fmt.x(d?.mean_predicted_slowdown)}</span>} icon={<TrendingDown size={16} />}
          sub={d?.active_model ? `last hour · model ${d.active_model.family} #${d.active_model.version}` : "no active model yet"} />
        <Kpi label="Scheduling decisions (1 h)" value={d?.decisions_last_hour ?? "—"} icon={<Activity size={16} />} tone="info" spark={spark}
          sub={`extender p95 ${fmt.ms(d?.extender_p95_ms)}`} />
        <Kpi label="Fallback rate" value={fmt.pct(d?.fallback_rate)} icon={<ShieldCheck size={16} />} tone="good"
          sub="neutral scores when the predictor is slow: never blocks" />
        <Kpi label="90% interval coverage" value={fmt.pct(d?.interval_coverage)} icon={<Target size={16} />} tone={d?.interval_coverage != null && d.interval_coverage < 0.85 ? "warn" : "accent"}
          sub={`on ${d?.outcomes_measured ?? 0} measured placements`} />
      </div>

      <Card title="Cluster map" subtitle="Pressure stall (PSI) per node and the pods running there · blue = latency-sensitive target, amber = batch/noisy neighbour" icon={<Gauge size={17} />}
        right={nodes.data?.simulated ? <span className="tag tag-warn">local simulation</span> : <span className="tag tag-ok">kubernetes</span>}>
        <Query q={nodes} empty={(x) => x.nodes.length === 0}>{(x) => (
          <div className="grid grid-cols-2 gap-3 max-lg:grid-cols-1 2xl:grid-cols-4">{x.nodes.map((n) => <NodeCard key={n.name} n={n} />)}</div>
        )}</Query>
      </Card>

      <div className="grid grid-cols-[1.4fr_1fr] gap-4 max-xl:grid-cols-1">
        <Card title="CPU pressure over time" subtitle="PSI some-avg10 per node, sampled since this page opened" icon={<Activity size={17} />}>
          {Object.keys(hist).length === 0 ? <Empty title="Waiting for node signals" /> : (
            <Chart height={250} option={(p) => ({
              color: p.series, grid: { left: 40, right: 12, top: 34, bottom: 28 }, tooltip: { trigger: "axis", ...tooltip(p) },
              legend: { top: 0, right: 0, icon: "roundRect", itemWidth: 10, itemHeight: 10, textStyle: { color: p.muted, fontSize: 11 } },
              xAxis: { type: "time", min: (v: any) => v.max - Math.max(v.max - v.min, 120000), max: "dataMax", ...axis(p), splitLine: { show: false } },
              yAxis: { type: "value", min: 0, name: "%", ...axis(p) },
              series: Object.entries(hist).map(([n, pts]) => ({ name: n, type: "line", showSymbol: pts.length < 4, data: pts, smooth: true, lineStyle: { width: 2 }, areaStyle: { opacity: 0.06 } })),
            })} />
          )}
        </Card>
        <Card title="Live decision stream" subtitle="Each pod the extender scored" icon={<BrainCircuit size={17} />} right={<Link className="text-accent hover:underline" to="/decisions">all</Link>}>
          <Query q={decs} empty={(p) => p.items.length === 0} emptyView={<Empty title="No decisions yet">Create a pod on the Live scheduler page.</Empty>}>{(p) => (
            <ul className="space-y-1.5">{p.items.map((x) => {
              const fresh = events.some((e) => e.type === "decision.created" && e.pod === x.pod_name);
              const best = x.candidates.find((c) => c.node === x.chosen_node);
              return (
                <li key={x.id} className={`flex items-center gap-3 rounded-lg px-2.5 py-2 ${fresh ? "bg-accent-soft animate-in" : "hover:bg-panel-2"}`}>
                  <span className="h-2 w-2 shrink-0 rounded-full" style={{ background: x.fallback ? "var(--warn)" : slowColor(best?.upper) }} />
                  <div className="min-w-0 flex-1">
                    <div className="truncate font-medium">{x.pod_name}</div>
                    <div className="text-[11.5px] text-muted">{x.workload} → <span className="text-ink" title="node the extender scored highest">{x.chosen_node ?? "no pick"}</span></div>
                  </div>
                  <div className="flex gap-0.5" title="candidate scores (0-10)">
                    {x.candidates.map((c) => <span key={c.node} className="w-1.5 rounded-sm" style={{ height: 4 + c.score * 2, background: c.node === x.chosen_node ? "var(--accent)" : "var(--line)" }} />)}
                  </div>
                  <span className="w-16 text-right text-[11.5px] text-faint">{fmt.ago(x.at)}</span>
                </li>);
            })}</ul>
          )}</Query>
        </Card>
      </div>

      <div className="grid grid-cols-3 gap-4 max-xl:grid-cols-1">
        <Card title="Model leaderboard" subtitle="Pairwise placement accuracy on unseen applications" icon={<BrainCircuit size={17} />} className="col-span-2 max-xl:col-span-1"
          right={<Link className="text-accent hover:underline" to="/models">models</Link>}>
          <Query q={lb} empty={(p) => p.items.length === 0} emptyView={<Empty title="No trained models">Build a dataset and train a model.</Empty>}>{(p) => {
            const rows = [...p.items].slice(0, 8).reverse();
            return (
              <Chart height={Math.max(180, rows.length * 34 + 40)} option={(pl) => ({
                grid: { left: 8, right: 60, top: 6, bottom: 24, containLabel: true }, tooltip: { ...tooltip(pl), formatter: (q: any) => { const r = rows[q.dataIndex]; return `${r.family} · ${r.name} #${r.version}<br/>pairwise ${fmt.pct(r.pairwise_acc)} · MAE ${fmt.n(r.mae)} · coverage ${fmt.pct(r.coverage_90)}`; } },
                xAxis: { type: "value", min: 0.5, max: 1, ...axis(pl), axisLabel: { color: pl.muted, formatter: (v: number) => `${Math.round(v * 100)}%` } },
                yAxis: { type: "category", data: rows.map((r) => `${r.family} · ${r.name} #${r.version}${r.is_active ? " ★" : ""}`), ...axis(pl), splitLine: { show: false } },
                series: [{ type: "bar", barWidth: 16, data: rows.map((r) => ({ value: r.pairwise_acc, itemStyle: { color: FAMILY_COLOR[r.family] ?? pl.accent, borderRadius: [0, 6, 6, 0], opacity: r.is_active ? 1 : 0.75 } })),
                  label: { show: true, position: "right", color: pl.muted, fontSize: 11, formatter: (q: any) => fmt.pct(q.value) } }],
              })} />
            );
          }}</Query>
        </Card>
        {d?.drift && <DriftCard d={d.drift} />}
      </div>

      {ab && (
        <Card title={`Last online A/B test · ${ab.name}`} subtitle="Same pod arrivals placed by both schedulers; P99 slowdown of latency-sensitive pods" icon={<TrendingDown size={17} />}
          right={<Link className="text-accent hover:underline" to="/evaluation">details</Link>}>
          <div className="grid grid-cols-[1.3fr_1fr] items-center gap-6 max-lg:grid-cols-1">
            <Chart height={200} option={(p) => ({
              grid: { left: 60, right: 30, top: 30, bottom: 24 }, tooltip: { ...tooltip(p) },
              legend: { top: 0, right: 0, textStyle: { color: p.muted, fontSize: 11 }, itemWidth: 10, itemHeight: 10 },
              xAxis: { type: "value", min: 1, ...axis(p), axisLabel: { color: p.muted, formatter: (v: number) => `${v.toFixed(1)}×` } },
              yAxis: { type: "category", data: ["mean", "p95", "worst"], ...axis(p), splitLine: { show: false } },
              series: [
                { name: "default scheduler", type: "bar", barGap: "20%", data: [ab.default?.mean, ab.default?.p95, ab.default?.max], itemStyle: { color: p.faint, borderRadius: [0, 5, 5, 0] } },
                { name: "PRISM", type: "bar", data: [ab.nn?.mean, ab.nn?.p95, ab.nn?.max], itemStyle: { color: p.accent, borderRadius: [0, 5, 5, 0] } },
              ],
            })} />
            <div className="grid grid-cols-2 gap-3">
              <div className="card-flat"><div className="text-[12px] text-muted">Mean improvement</div><div className="text-[22px] font-semibold text-good">{ab.mean_improvement_pct?.toFixed(1)}%</div></div>
              <div className="card-flat"><div className="text-[12px] text-muted">p95 improvement</div><div className="text-[22px] font-semibold text-good">{ab.p95_improvement_pct?.toFixed(1)}%</div></div>
              <div className="card-flat"><div className="text-[12px] text-muted">Better / same / worse</div><div className="text-[16px] font-semibold">{ab.better} / {ab.same} / {ab.worse}</div></div>
              <div className="card-flat"><div className="text-[12px] text-muted">Wilcoxon p</div><div className="text-[16px] font-semibold">{ab.wilcoxon_p == null ? "—" : ab.wilcoxon_p.toExponential(2)}</div></div>
            </div>
          </div>
        </Card>
      )}

      {d && (
        <div className="grid grid-cols-4 gap-3 max-md:grid-cols-2">
          {Object.entries(d.counts).map(([k, v]) => (
            <div key={k} className="card-flat flex items-center justify-between"><span className="capitalize text-muted">{k}</span><span className="text-[17px] font-semibold">{v}</span></div>
          ))}
        </div>
      )}
      {ov.error ? <StatusTag s="failed" /> : null}
    </div>
  );
}
