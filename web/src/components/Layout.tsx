import { SimulatorLink } from "./LiveLab";
import { useEffect, useState } from "react";
import { NavLink, Outlet, useLocation, useNavigate } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import {
  Activity, BarChart3, Boxes, BrainCircuit, Cpu, Database, FlaskConical, GitCompareArrows, LayoutDashboard,
  ListChecks, LogOut, Menu, Moon, Radar, ShieldCheck, Sun, Workflow, X,
} from "lucide-react";
import { api, auth } from "../api/client";
import { useLive } from "../hooks/useLive";
import { useAuth } from "../hooks/useAuth";
import { setTheme, useTheme } from "../hooks/useTheme";
import { Logo } from "./ui";

type Item = { to: string; label: string; icon: typeof Activity; admin?: boolean };
const GROUPS: { title: string; items: Item[] }[] = [
  { title: "", items: [{ to: "/", label: "Overview", icon: LayoutDashboard }] },
  { title: "Lab", items: [
    { to: "/workloads", label: "Workloads", icon: Boxes },
    { to: "/experiments", label: "Experiments", icon: FlaskConical },
    { to: "/runs", label: "Runs", icon: BarChart3 },
    { to: "/datasets", label: "Datasets", icon: Database },
  ] },
  { title: "Intelligence", items: [{ to: "/models", label: "Models", icon: BrainCircuit }, { to: "/alioth", label: "Alioth ML lab", icon: BrainCircuit }] },
  { title: "Scheduling", items: [
    { to: "/scheduler", label: "Live scheduler", icon: Workflow },
    { to: "/decisions", label: "Decisions", icon: Radar },
    { to: "/evaluation", label: "Online A/B", icon: GitCompareArrows },
  ] },
  { title: "System", items: [
    { to: "/jobs", label: "Jobs", icon: ListChecks },
    { to: "/admin", label: "Admin", icon: ShieldCheck, admin: true },
  ] },
];
const ALL = GROUPS.flatMap((g) => g.items);

function Sidebar({ onNavigate }: { onNavigate?: () => void }) {
  const user = useAuth();
  const nav = useNavigate();
  return (
    <div className="flex h-full flex-col bg-side text-side-ink">
      <div className="flex items-center gap-2.5 px-5 pb-5 pt-5">
        <Logo size={30} />
        <div>
          <div className="text-[16px] font-bold tracking-[0.12em] text-white">PRISM</div>
          <div className="text-[10.5px] leading-tight text-side-ink/70">interference-aware scheduling</div>
        </div>
      </div>
      <div className="spectrum-bar mx-5 mb-3 h-[2px] rounded-full opacity-70" />
      <nav className="flex-1 overflow-y-auto px-3 pb-4">
        {GROUPS.map((g) => {
          const items = g.items.filter((i) => !i.admin || user?.role === "admin");
          if (!items.length) return null;
          return (
            <div key={g.title || "top"} className="mt-3">
              {g.title && <div className="px-3 pb-1.5 text-[10.5px] font-semibold uppercase tracking-[0.14em] text-side-ink/45">{g.title}</div>}
              {items.map(({ to, label, icon: Icon }) => (
                <NavLink key={to} to={to} end={to === "/"} onClick={onNavigate}
                  className={({ isActive }) => `group relative mb-0.5 flex items-center gap-3 rounded-lg px-3 py-2 text-[13.5px] transition ${isActive ? "bg-white/10 font-medium text-white" : "hover:bg-white/5 hover:text-white"}`}>
                  {({ isActive }) => (<>
                    {isActive && <span className="absolute left-0 top-1.5 bottom-1.5 w-[3px] rounded-r-full bg-gradient-to-b from-[#8b5cf6] to-[#42a5f5]" />}
                    <Icon size={17} strokeWidth={isActive ? 2.2 : 1.8} className={isActive ? "text-[#a5b4fc]" : "opacity-75 group-hover:opacity-100"} />
                    {label}
                  </>)}
                </NavLink>
              ))}
            </div>
          );
        })}
      </nav>
      <div className="border-t border-white/10 p-3">
        <div className="flex items-center gap-2.5 rounded-lg px-2 py-2">
          <div className="grid h-8 w-8 shrink-0 place-items-center rounded-full bg-gradient-to-br from-[#8b5cf6] to-[#42a5f5] text-[12px] font-bold uppercase text-white">{user?.email?.[0] ?? "?"}</div>
          <div className="min-w-0 flex-1">
            <div className="truncate text-[12.5px] text-white">{user?.email}</div>
            <div className="text-[11px] capitalize text-side-ink/60">{user?.role}</div>
          </div>
          <button className="rounded-md p-1.5 text-side-ink/70 hover:bg-white/10 hover:text-white" title="Log out" aria-label="Log out"
            onClick={async () => { await auth.logout(); nav("/login"); }}>
            <LogOut size={16} /><span className="sr-only">Log out</span>
          </button>
        </div>
      </div>
    </div>
  );
}

export default function Layout() {
  const { connected } = useLive();
  const theme = useTheme();
  const loc = useLocation();
  const [mobile, setMobile] = useState(false);
  const info = useQuery({ queryKey: ["predictor"], queryFn: () => api.get<any>("/predictor/info"), refetchInterval: 30000 });
  const meta = useQuery({ queryKey: ["meta"], queryFn: () => api.get<any>("/meta"), staleTime: Infinity });
  const model = info.data?.active_model;
  const current = ALL.find((i) => (i.to === "/" ? loc.pathname === "/" : loc.pathname.startsWith(i.to)));
  useEffect(() => { document.title = `${current?.label ?? "PRISM"} · PRISM`; }, [current]);
  const simulated = meta.data?.cluster_backend === "sim";

  return (
    <div className="flex min-h-screen bg-bg">
      <div className="w-[236px] shrink-0 bg-side max-lg:hidden"><aside className="sticky top-0 h-screen"><Sidebar /></aside></div>
      {mobile && (
        <div className="fixed inset-0 z-40 lg:hidden">
          <div className="absolute inset-0 bg-black/40" onClick={() => setMobile(false)} />
          <div className="relative h-full w-[260px] animate-in"><Sidebar onNavigate={() => setMobile(false)} /></div>
        </div>
      )}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-30 flex h-[58px] items-center justify-between gap-3 border-b border-line bg-panel/80 px-6 backdrop-blur-md max-sm:px-3">
          <div className="flex items-center gap-3">
            <button className="btn btn-ghost btn-sm lg:hidden" onClick={() => setMobile(true)} aria-label="menu">{mobile ? <X size={18} /> : <Menu size={18} />}</button>
            <div className="flex items-center gap-2 text-[13px] text-muted">
              <span className="max-sm:hidden">PRISM</span><span className="text-faint max-sm:hidden">/</span>
              <span className="font-medium text-ink">{current?.label ?? ""}</span>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <SimulatorLink />
            {simulated && <span className="tag tag-warn max-md:hidden" title="The cluster is the built-in simulator. On AWS the same pages show the real k3s nodes."><Cpu size={12} />simulated cluster</span>}
            <span className={`tag ${model ? "tag-accent" : ""} max-sm:hidden`} title="Model currently used by the scheduler extender">
              <BrainCircuit size={12} />{model ? `model ${model.family} · ${model.name} #${model.version}` : info.data?.error ? "predictor offline" : "no active model"}
            </span>
            <span className={`tag ${connected ? "tag-ok" : "tag-warn"}`} title="WebSocket event stream">
              <span className="relative flex h-2 w-2">
                {connected && <span className="absolute inline-flex h-full w-full rounded-full bg-current opacity-60 pulse-ring" />}
                <span className="relative inline-flex h-2 w-2 rounded-full bg-current" />
              </span>
              {connected ? "Live" : "Reconnecting"}
            </span>
            <button className="btn btn-ghost btn-sm" onClick={() => setTheme(theme === "dark" ? "light" : "dark")} aria-label="toggle theme" title="Toggle dark mode">
              {theme === "dark" ? <Sun size={17} /> : <Moon size={17} />}
            </button>
          </div>
        </header>
        <main className="mx-auto w-full max-w-[1480px] flex-1 p-6 max-sm:p-3" key={loc.pathname}><Outlet /></main>
        <footer className="px-6 pb-5 text-[11.5px] text-faint">PRISM · Predictive Interference-aware Scheduling for Multi-tenant clusters</footer>
      </div>
    </div>
  );
}
