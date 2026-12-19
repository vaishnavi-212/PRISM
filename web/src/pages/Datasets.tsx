import ExternalDataset from "../components/ExternalDataset";
import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Database, Download, HardDrive, Layers, Plus } from "lucide-react";
import { api, can } from "../api/client";
import type { Dataset, Experiment, Page } from "../api/types";
import { Card, Empty, PageHeader, Query, StatusTag, fmt, useToast } from "../components/ui";
import { useAuth } from "../hooks/useAuth";

const BINS = ["<1.05", "1.05–1.1", "1.1–1.2", "1.2–1.3", "1.3–1.5", "1.5–1.75", "1.75–2", "2–2.5", "≥2.5"];
const BIN_COLORS = ["#1fa971", "#5cbf6e", "#a3d977", "#f6d55c", "#f39c4a", "#e4572e", "#c73a3a", "#b31b4b", "#8a1538"];

function MiniHist({ counts }: { counts: number[] }) {
  const max = Math.max(...counts, 1);
  return (
    <div className="flex h-16 items-end gap-1">
      {counts.map((c, i) => (
        <div key={i} className="group relative flex-1">
          <div className="rounded-t-[3px] transition-all" style={{ height: `${Math.max(2, (c / max) * 60)}px`, background: BIN_COLORS[i] }} />
          <div className="pointer-events-none absolute -top-7 left-1/2 hidden -translate-x-1/2 whitespace-nowrap rounded bg-ink px-1.5 py-0.5 text-[10.5px] text-panel group-hover:block">{BINS[i]}: {c}</div>
        </div>
      ))}
    </div>
  );
}

export default function Datasets() {
  const user = useAuth();
  const qc = useQueryClient();
  const toast = useToast();
  const ds = useQuery({ queryKey: ["datasets"], queryFn: () => api.get<Dataset[]>("/datasets") });
  const exps = useQuery({ queryKey: ["experiments"], queryFn: () => api.get<Page<Experiment>>("/experiments?limit=100") });
  const [sel, setSel] = useState<string[]>([]);
  const [version, setVersion] = useState("");
  const create = useMutation({
    mutationFn: () => api.post<Dataset>("/datasets", { experiment_ids: sel, version: version || null }),
    onSuccess: () => { toast.ok("Building dataset"); setSel([]); setVersion(""); qc.invalidateQueries({ queryKey: ["datasets"] }); },
    onError: toast.err,
  });
  const download = async (id: string) => {
    try { const r = await api.get<{ url: string }>(`/datasets/${id}/download`); window.location.href = r.url; } catch (e) { toast.err(e); }
  };
  const usable = (exps.data?.items ?? []).filter((e) => e.done_runs > 0);

  return (
    <div className="space-y-5">
      {toast.node}
      <PageHeader title="Datasets" icon={<Database size={20} />}
        subtitle="A dataset version freezes a set of runs, with the fingerprints in use at that moment, into Parquet in object storage. Versions never change, so every model traces back to exactly the data it saw." />

      {can.write(user) && <ExternalDataset onImported={() => { qc.invalidateQueries({ queryKey: ["datasets"] }); }} />}

      {can.write(user) && (
        <Card title="Freeze a new version" subtitle="Pick the experiments whose runs go in" icon={<Plus size={17} />}>
          {usable.length === 0 ? <p className="text-muted">No experiment has finished runs yet.</p> : (
            <form onSubmit={(e) => { e.preventDefault(); create.mutate(); }} className="space-y-4">
              <div className="flex flex-wrap gap-2">{usable.map((e) => (
                <button type="button" key={e.id} className={`chip ${sel.includes(e.id) ? "chip-on" : ""}`} onClick={() => setSel(sel.includes(e.id) ? sel.filter((x) => x !== e.id) : [...sel, e.id])}>
                  <Layers size={12} />{e.name} <span className="opacity-70">({e.done_runs} runs)</span></button>))}</div>
              <div className="flex flex-wrap items-end gap-3">
                <div><label className="label">Version name (optional)</label><input className="input w-56" value={version} placeholder="auto: ds1-20261211-…" onChange={(e) => setVersion(e.target.value)} pattern="^[a-zA-Z0-9._\-]{1,40}$" /></div>
                <button className="btn btn-primary" disabled={!sel.length || create.isPending}>Build dataset</button>
              </div>
            </form>
          )}
        </Card>
      )}

      <Query q={ds} empty={(d) => d.length === 0} emptyView={<Card><Empty title="No datasets yet" icon={<Database size={20} />}>Freeze finished experiment runs into a dataset version.</Empty></Card>}>{(rows) => (
        <div className="grid grid-cols-3 gap-4 max-xl:grid-cols-2 max-md:grid-cols-1">
          {rows.map((d) => {
            const s = d.stats ?? {};
            return (
              <div key={d.id} className="card animate-in flex flex-col gap-4">
                <div className="flex items-start justify-between gap-2">
                  <div className="flex items-center gap-2.5">
                    <div className="grid h-9 w-9 place-items-center rounded-lg bg-accent-soft text-accent"><HardDrive size={17} /></div>
                    <div><div className="font-mono text-[15px] font-semibold">{d.version}</div><div className="text-[12px] text-muted">{fmt.ago(d.created_at)}</div></div>
                  </div>
                  <StatusTag s={d.status} />
                </div>
                {s.source && <div className="text-[12px] text-muted">External source: {s.source}</div>}
                {s.error && <div className="text-[12px] text-bad">{s.error}</div>}
                {s.histogram && <div><div className="mb-1 text-[11.5px] text-muted">Slowdown distribution</div><MiniHist counts={s.histogram} /></div>}
                <div className="grid grid-cols-3 gap-2 text-center">
                  <div className="card-flat !p-2"><div className="text-[16px] font-semibold">{d.row_count}</div><div className="text-[11px] text-muted">rows</div></div>
                  <div className="card-flat !p-2"><div className="text-[16px] font-semibold">{s.slowdown ? fmt.x(s.slowdown.mean) : "—"}</div><div className="text-[11px] text-muted">mean</div></div>
                  <div className="card-flat !p-2"><div className="text-[16px] font-semibold">{s.slowdown ? fmt.x(s.slowdown.max) : "—"}</div><div className="text-[11px] text-muted">worst</div></div>
                </div>
                {s.targets && <div className="flex flex-wrap gap-1">{Object.entries(s.targets as Record<string, number>).map(([t, n]) => <span key={t} className="tag">{t} <span className="text-faint">{n}</span></span>)}</div>}
                <div className="mt-auto flex items-center justify-between gap-2 border-t border-line-2 pt-3">
                  <span className="truncate font-mono text-[11px] text-faint" title={d.s3_uri ?? ""}>{d.s3_uri ?? "—"}</span>
                  {d.status === "ready" && <button className="btn btn-sm" onClick={() => download(d.id)}><Download size={13} />Parquet</button>}
                  {d.status === "ready" && can.write(user) && <button className="btn btn-sm" onClick={() => { localStorage.setItem("prism.activeDataset", d.id); toast.ok(`Selected ${d.version} for Live Scheduler`); }}>Activate for scheduler</button>}
                </div>
              </div>
            );
          })}
        </div>
      )}</Query>
    </div>
  );
}
