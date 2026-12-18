import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { BrainCircuit, CheckCircle2, Loader2, Play, Sparkles, Trophy } from "lucide-react";
import { api, can } from "../api/client";
import type { Dataset, LeaderRow, Model } from "../api/types";
import { Card, Chart, Drawer, Empty, Meter, PageHeader, Query, Segmented, StatusTag, axis, fmt, tooltip, useConfirm, useToast } from "../components/ui";
import { FAMILY_COLOR } from "../hooks/useTheme";
import { useAuth } from "../hooks/useAuth";

const FAMILIES: [string, string, string][] = [
  ["A", "Sensitivity-pressure", "8 interpretable parameters fitted with NNLS. Fast and explainable baseline."],
  ["B", "LightGBM + conformal", "Gradient-boosted trees for the mean and the 0.9 quantile, calibrated with split-conformal."],
  ["C", "Deep Sets + GNN", "Treats neighbours as a set and the app's call graph with GraphSAGE."],
  ["D", "Gaussian process", "Matérn 5/2 kernel with per-feature length scales. Native uncertainty."],
];
type Proto = "loao" | "lono" | "random";
const PROTOCOLS: [Proto, string][] = [["loao", "Unseen apps"], ["lono", "Unseen nodes"], ["random", "Random split"]];
const PROTO_LONG: Record<Proto, string> = { loao: "leave one application out", lono: "leave one node out", random: "random 80/20 split" };

function Detail({ id }: { id: string }) {
  const [proto, setProto] = useState<Proto>("loao");
  const m = useQuery({ queryKey: ["models", id], queryFn: () => api.get<Model>(`/models/${id}`) });
  const ev = useQuery({ queryKey: ["models", id, proto], queryFn: () => api.get<any>(`/models/${id}/evaluation/${proto}`) });
  const targets = Array.from(new Set<string>((ev.data?.scatter ?? []).map((p: any[]) => p[2])));
  const color = FAMILY_COLOR[m.data?.family ?? "A"];
  return (
    <div className="space-y-5">
      {m.data && <div className="flex flex-wrap gap-2"><StatusTag s={m.data.is_active ? "active" : m.data.status} /><span className="tag">features: {m.data.feature_level}</span>
        {m.data.train_seconds != null && <span className="tag">trained in {m.data.train_seconds.toFixed(1)} s</span>}<span className="tag font-mono">{m.data.s3_uri ?? "—"}</span></div>}
      <Segmented value={proto} onChange={setProto} options={PROTOCOLS} />
      <Query q={ev}>{(e) => (<>
        <div className="grid grid-cols-4 gap-2">
          {[["MAE", fmt.n(e.mae)], ["Spearman", fmt.n(e.spearman, 2)], ["Pairwise", fmt.pct(e.pairwise_acc)], ["90% coverage", fmt.pct(e.coverage_90)]].map(([l, v]) => (
            <div key={l} className="card-flat !p-3"><div className="text-[11.5px] text-muted">{l}</div><div className="text-[17px] font-semibold">{v}</div></div>))}
        </div>
        <div>
          <div className="label">Predicted vs measured slowdown ({PROTO_LONG[proto]}) · points on the dashed line are perfect</div>
          <Chart height={320} option={(p) => ({
            color: p.series, grid: { left: 45, right: 12, top: 34, bottom: 40 },
            tooltip: { ...tooltip(p), formatter: (q: any) => `${q.seriesName}<br/>measured ${q.value[0]}×, predicted ${q.value[1]}×` },
            legend: { top: 0, type: "scroll", icon: "circle", itemWidth: 8, textStyle: { color: p.muted, fontSize: 11 } },
            xAxis: { type: "value", name: "measured", nameLocation: "middle", nameGap: 26, min: 0.8, ...axis(p) },
            yAxis: { type: "value", name: "predicted", min: 0.8, ...axis(p) },
            series: [...targets.map((t) => ({ name: t, type: "scatter" as const, symbolSize: 6, itemStyle: { opacity: 0.75 }, data: e.scatter.filter((q: any[]) => q[2] === t).map((q: any[]) => [q[0], q[1]]) })),
              { name: "ideal", type: "line" as const, data: [[0.8, 0.8], [3.5, 3.5]], showSymbol: false, lineStyle: { type: "dashed", color: p.faint }, tooltip: { show: false } }],
          })} />
        </div>
        {e.folds?.length > 0 && (
          <div>
            <div className="label">Per held-out fold</div>
            <Chart height={Math.max(160, e.folds.length * 28 + 50)} option={(p) => ({
              grid: { left: 110, right: 50, top: 24, bottom: 20 }, tooltip: { ...tooltip(p), trigger: "axis", axisPointer: { type: "shadow" } },
              legend: { top: 0, right: 0, itemWidth: 10, itemHeight: 10, textStyle: { color: p.muted, fontSize: 11 } },
              xAxis: { type: "value", min: 0, max: 1, ...axis(p), axisLabel: { color: p.muted, formatter: (v: number) => `${v * 100}%` } },
              yAxis: { type: "category", data: e.folds.map((f: any) => `${f.fold} (${f.n})`), ...axis(p), splitLine: { show: false } },
              series: [
                { name: "pairwise", type: "bar", barGap: "15%", barMaxWidth: 9, data: e.folds.map((f: any) => f.pairwise_acc), itemStyle: { color, borderRadius: [0, 4, 4, 0] } },
                { name: "coverage", type: "bar", barMaxWidth: 9, data: e.folds.map((f: any) => f.coverage_90), itemStyle: { color: p.faint, borderRadius: [0, 4, 4, 0] } },
              ],
            })} />
          </div>
        )}
      </>)}</Query>
      <details className="rounded-xl border border-line p-3"><summary className="cursor-pointer text-[12.5px] font-medium text-muted">Parameters and training details</summary>
        <pre className="mt-2 max-h-72 overflow-auto rounded-lg bg-panel-2 p-3 font-mono text-[11px]">{JSON.stringify(m.data?.params, null, 1)}</pre></details>
    </div>
  );
}

export default function Models() {
  const user = useAuth();
  const qc = useQueryClient();
  const toast = useToast();
  const confirm = useConfirm();
  const [proto, setProto] = useState<Proto>("loao");
  const [open, setOpen] = useState<string | null>(null);
  const models = useQuery({ queryKey: ["models"], queryFn: () => api.get<Model[]>("/models") });
  const lb = useQuery({ queryKey: ["leaderboard", proto], queryFn: () => api.get<{ items: LeaderRow[] }>(`/evaluations/leaderboard?protocol=${proto}`) });
  const ds = useQuery({ queryKey: ["datasets"], queryFn: () => api.get<Dataset[]>("/datasets") });
  const ready = (ds.data ?? []).filter((d) => d.status === "ready" && d.stats?.origin !== "sdcbench_proxy");
  const [form, setForm] = useState({ dataset_id: "", feature_level: "full" });
  const train = useMutation({
    mutationFn: (fam: string) => api.post<Model>("/models/train", { ...form, family: fam, dataset_id: form.dataset_id || ready[0]?.id }),
    onSuccess: (m) => { toast.ok(`Training ${m.family} · ${m.name} #${m.version}`); qc.invalidateQueries({ queryKey: ["models"] }); }, onError: toast.err,
  });
  const activate = useMutation({
    mutationFn: (id: string) => api.post<Model>(`/models/${id}/activate`),
    onSuccess: (m) => { toast.ok(`Model ${m.family} #${m.version} is now active`); qc.invalidateQueries({ queryKey: ["models"] }); qc.invalidateQueries({ queryKey: ["leaderboard"] }); }, onError: toast.err,
  });
  const all = models.data ?? [];
  const rows = lb.data?.items ?? [];
  const best: Record<string, LeaderRow | undefined> = {};
  for (const r of rows) if (!best[r.family] || r.pairwise_acc > best[r.family]!.pairwise_acc) best[r.family] = r;
  const fams = FAMILIES.map(([f]) => f).filter((f) => best[f]);

  return (
    <div className="space-y-5">
      {toast.node}{confirm.node}
      <PageHeader title="Models" icon={<BrainCircuit size={20} />}
        subtitle="Four model families predict a pod's P99 slowdown on a node from fingerprints and live pressure. They are compared on apps and nodes they never saw in training."
        actions={<Segmented value={proto} onChange={setProto} options={PROTOCOLS} />} />

      <div className="grid grid-cols-4 gap-4 max-xl:grid-cols-2 max-sm:grid-cols-1">
        {FAMILIES.map(([f, name, desc]) => {
          const b = best[f];
          const training = all.filter((m) => m.family === f && m.status === "training").length;
          const active = all.find((m) => m.family === f && m.is_active);
          return (
            <div key={f} className="card animate-in relative overflow-hidden">
              <div className="absolute inset-x-0 top-0 h-1" style={{ background: FAMILY_COLOR[f] }} />
              <div className="flex items-start justify-between">
                <div className="grid h-9 w-9 place-items-center rounded-lg text-[15px] font-bold text-white" style={{ background: FAMILY_COLOR[f] }}>{f}</div>
                {active ? <span className="tag tag-accent"><CheckCircle2 size={12} />active</span> : training ? <span className="tag tag-info"><Loader2 size={12} className="animate-spin" />training</span> : null}
              </div>
              <div className="mt-3 font-semibold">{name}</div>
              <p className="mt-1 min-h-[54px] text-[12px] leading-relaxed text-muted">{desc}</p>
              <div className="mt-3 space-y-1.5 text-[12px]">
                <div className="flex items-center justify-between"><span className="text-muted">best pairwise</span><span className="font-semibold">{fmt.pct(b?.pairwise_acc)}</span></div>
                <Meter value={b ? (b.pairwise_acc - 0.5) * 2 : null} width="100%" color={FAMILY_COLOR[f]} />
                <div className="flex items-center justify-between pt-1"><span className="text-muted">MAE · coverage</span><span>{fmt.n(b?.mae)} · {fmt.pct(b?.coverage_90)}</span></div>
              </div>
              {can.write(user) && <button className="btn btn-sm mt-4 w-full" disabled={!ready.length || train.isPending} onClick={() => train.mutate(f)}><Play size={13} />Train {f}</button>}
            </div>
          );
        })}
      </div>

      <div className="grid grid-cols-[1fr_2fr] gap-4 max-2xl:grid-cols-1">
        <Card title="Family comparison" subtitle={`Best model of each family · ${PROTO_LONG[proto]}`} icon={<Sparkles size={17} />}>
          {fams.length === 0 ? <Empty title="No evaluations yet">Train models to compare them.</Empty> : (
            <Chart height={300} option={(p) => ({
              tooltip: { ...tooltip(p) },
              legend: { bottom: 0, icon: "roundRect", itemWidth: 10, itemHeight: 10, textStyle: { color: p.muted, fontSize: 11 } },
              radar: { radius: "60%", center: ["50%", "44%"], indicator: [{ name: "Pairwise", max: 1 }, { name: "Spearman", max: 1 }, { name: "Coverage", max: 1 }, { name: "Low error (1 − MAE/0.5)", max: 1 }],
                axisName: { color: p.muted, fontSize: 11 }, splitLine: { lineStyle: { color: p.line } }, splitArea: { areaStyle: { color: [p.panel, p.panel2] } }, axisLine: { lineStyle: { color: p.line } } },
              series: [{ type: "radar", symbolSize: 4, data: fams.map((f) => { const b = best[f]!; return { name: `${f} · ${b.name}`, value: [b.pairwise_acc, Math.max(0, b.spearman), b.coverage_90, 1 - Math.min(b.mae, 0.5) / 0.5],
                lineStyle: { color: FAMILY_COLOR[f], width: 2 }, itemStyle: { color: FAMILY_COLOR[f] }, areaStyle: { color: FAMILY_COLOR[f], opacity: 0.08 } }; }) }],
            })} />
          )}
        </Card>

        <Card title="Leaderboard" subtitle="Click a model for its scatter plot and folds" icon={<Trophy size={17} />}>
          <Query q={lb} empty={(p) => p.items.length === 0} emptyView={<Empty title="No trained models">{ready.length ? "Train a model family above." : "Build a dataset first."}</Empty>}>{(p) => (
            <div className="overflow-x-auto"><table className="tbl">
              <thead><tr><th>#</th><th>Model</th><th>Data</th><th>MAE</th><th>Spearman</th><th>Pairwise</th><th>Coverage</th><th>Train</th><th /></tr></thead>
              <tbody>{p.items.map((r, i) => (
                <tr key={r.model_id} className="cursor-pointer" onClick={() => setOpen(r.model_id)}>
                  <td className="text-faint">{i + 1}</td>
                  <td><div className="flex items-center gap-2"><span className="h-2.5 w-2.5 rounded-full" style={{ background: FAMILY_COLOR[r.family] }} /><span className="font-medium">{r.family} · {r.name}</span><span className="text-faint">#{r.version}</span></div></td>
                  <td className="max-w-[160px] truncate text-muted" title={r.dataset}>{r.dataset}{r.feature_level !== "full" && <span className="tag tag-warn ml-1">{r.feature_level}</span>}</td>
                  <td>{fmt.n(r.mae)}</td><td>{fmt.n(r.spearman, 2)}</td>
                  <td><div className="flex items-center gap-2"><Meter value={(r.pairwise_acc - 0.5) * 2} width={60} color={FAMILY_COLOR[r.family]} />{fmt.pct(r.pairwise_acc)}</div></td>
                  <td className={r.coverage_90 < 0.85 ? "text-warn" : ""}>{fmt.pct(r.coverage_90)}</td>
                  <td className="text-muted">{r.train_seconds ? `${r.train_seconds.toFixed(1)} s` : "—"}</td>
                  <td onClick={(e) => e.stopPropagation()}>{r.is_active ? <StatusTag s="active" /> : can.write(user) &&
                    <button className="btn btn-sm" onClick={async () => { if (await confirm.ask(`Activate ${r.family} · ${r.name} #${r.version}? New pods will be scored with it.`)) activate.mutate(r.model_id); }}>Activate</button>}</td>
                </tr>))}</tbody>
            </table></div>)}
          </Query>
          {all.filter((m) => m.status === "failed").slice(0, 3).map((m) => <div key={m.id} className="mt-2 text-[12px] text-bad">{m.family} #{m.version} failed: {m.error}</div>)}
        </Card>
      </div>

      {can.write(user) && (
        <Card title="Training settings" subtitle="Used by the Train buttons above" icon={<Play size={17} />}>
          <div className="grid grid-cols-3 gap-3 max-md:grid-cols-1">
            <div><label className="label">Dataset</label><select className="input" value={form.dataset_id} onChange={(e) => setForm({ ...form, dataset_id: e.target.value })}>{ready.map((d) => <option key={d.id} value={d.id}>{d.version} ({d.row_count} rows)</option>)}</select></div>
            <div><label className="label">Feature level (ablation)</label><select className="input" value={form.feature_level} onChange={(e) => setForm({ ...form, feature_level: e.target.value })}><option value="full">full</option><option value="no_psi">no_psi (drop PSI signals)</option><option value="fingerprint_only">fingerprint_only</option></select></div>
            <div className="flex items-end"><button className="btn btn-primary w-full" disabled={!ready.length || train.isPending} onClick={() => FAMILIES.forEach(([f]) => train.mutate(f))}><Sparkles size={15} />Train all four</button></div>
          </div>
          {!ready.length && <p className="mt-2 text-muted">Build a dataset first.</p>}
        </Card>
      )}

      <Drawer open={!!open} onClose={() => setOpen(null)} width={720}
        title={(() => { const m = all.find((x) => x.id === open); return m ? <span className="flex items-center gap-2"><span className="h-3 w-3 rounded-full" style={{ background: FAMILY_COLOR[m.family] }} />{m.family} · {m.name} #{m.version}</span> : "Model"; })()}>
        {open && <Detail id={open} />}
      </Drawer>
    </div>
  );
}
