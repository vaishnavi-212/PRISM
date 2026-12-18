import LiveLab from "../components/LiveLab";
import { useState } from "react";
import { Navigate, useNavigate } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { ArrowRight, Eye, FlaskConical, ShieldCheck } from "lucide-react";
import { api, auth } from "../api/client";
import { useAuth } from "../hooks/useAuth";
import { Logo } from "../components/ui";

const DEMO = [
  { email: "researcher@prism.local", password: "researcher-pass", role: "Researcher", note: "run experiments, train, schedule", icon: FlaskConical },
  { email: "viewer@prism.local", password: "viewer-pass", role: "Viewer", note: "read-only", icon: Eye },
  { email: "admin@prism.local", password: "admin-change-me", role: "Admin", note: "users and audit log", icon: ShieldCheck },
];

function Beams() {
  // decorative: a white beam enters the prism and leaves as a spectrum
  const colors = ["#ff5f6d", "#ffc371", "#47e891", "#42a5f5", "#8b5cf6"];
  return (
    <svg viewBox="0 0 520 300" className="w-full max-w-[520px]" aria-hidden>
      <defs>
        <linearGradient id="lg-prism" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stopColor="#8b5cf6" stopOpacity=".9" /><stop offset="1" stopColor="#42a5f5" stopOpacity=".7" /></linearGradient>
      </defs>
      <line x1="0" y1="170" x2="215" y2="150" stroke="#fff" strokeWidth="3" opacity=".9" className="flow-line" />
      {colors.map((c, i) => (
        <path key={c} d={`M285 ${140 + i * 6} L520 ${70 + i * 42}`} stroke={c} strokeWidth="4" opacity=".9" className="flow-line" style={{ animationDelay: `${i * 0.1}s` }} />
      ))}
      <path d="M250 40 L320 210 H180 Z" fill="url(#lg-prism)" stroke="#fff" strokeOpacity=".5" />
      <path d="M250 40 L262 210 H180 Z" fill="#fff" opacity=".12" />
    </svg>
  );
}

export default function Login() {
  const user = useAuth();
  const nav = useNavigate();
  const meta = useQuery({ queryKey: ["meta"], queryFn: () => api.get<any>("/meta"), staleTime: Infinity, retry: 0 });
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  if (user) return <Navigate to="/" replace />;
  const submit = async (e?: React.FormEvent, creds?: { email: string; password: string }) => {
    e?.preventDefault();
    setBusy(true);
    setError(null);
    try {
      await auth.login((creds?.email ?? email).trim(), creds?.password ?? password);
      nav("/");
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  };
  return (
    <div className="grid min-h-screen grid-cols-[1.1fr_1fr] bg-bg max-lg:grid-cols-1">
      <div className="relative flex flex-col justify-between overflow-hidden bg-[#0d0f1c] p-10 text-white max-lg:hidden">
        <div className="pointer-events-none absolute -left-40 -top-40 h-[480px] w-[480px] rounded-full bg-[#5b5bd6] opacity-25 blur-[120px]" />
        <div className="pointer-events-none absolute -bottom-40 right-0 h-[420px] w-[420px] rounded-full bg-[#42a5f5] opacity-20 blur-[120px]" />
        <div className="relative flex items-center gap-3">
          <Logo size={34} />
          <span className="text-[18px] font-bold tracking-[0.16em]">PRISM</span>
        </div>
        <div className="relative">
          <Beams />
          <h1 className="mt-8 max-w-lg text-[32px] font-semibold leading-tight tracking-tight">
            Place pods where they <span className="gradient-text">won’t slow each other down.</span>
          </h1>
          <p className="mt-3 max-w-lg text-[14.5px] leading-relaxed text-white/65">
            Predictive Interference-aware Scheduling for Multi-tenant clusters. PRISM measures how workloads interfere,
            learns a model of it and helps the Kubernetes scheduler pick the node where the predicted tail-latency slowdown is lowest.
          </p>
        </div>
        <div className="relative grid grid-cols-3 gap-4 text-[12.5px] text-white/60">
          <div><div className="text-[20px] font-semibold text-white">4</div>model families</div>
          <div><div className="text-[20px] font-semibold text-white">P99</div>slowdown as the target</div>
          <div><div className="text-[20px] font-semibold text-white">2 s</div>fail-open extender timeout</div>
        </div>
      </div>
      <div className="flex items-center justify-center p-6">
        <div className="w-full max-w-sm animate-in">
          <div className="mb-8 flex items-center gap-3 lg:hidden"><Logo size={32} /><span className="text-[18px] font-bold tracking-[0.16em]">PRISM</span></div>
          <div className="mb-4"><LiveLab /></div>
          <h2 className="text-[24px] font-semibold tracking-tight">Sign in</h2>
          <p className="mt-1 text-muted">Use your PRISM account to open the control plane.</p>
          <form onSubmit={submit} className="mt-6 space-y-4">
            <div><label className="label" htmlFor="email">Email</label><input id="email" className="input" type="email" autoComplete="username" value={email} onChange={(e) => setEmail(e.target.value)} required /></div>
            <div><label className="label" htmlFor="password">Password</label><input id="password" className="input" type="password" autoComplete="current-password" value={password} onChange={(e) => setPassword(e.target.value)} required /></div>
            {error && <div className="rounded-lg border border-bad/30 bg-bad-soft p-2.5 text-bad" role="alert">{error}</div>}
            <button className="btn btn-primary w-full py-2.5" disabled={busy}>{busy ? "Signing in…" : <>Sign in <ArrowRight size={16} /></>}</button>
          </form>
          {meta.data?.demo_accounts && (
            <div className="mt-8">
              <div className="mb-2 flex items-center gap-2 text-[12px] text-faint"><span className="h-px flex-1 bg-line" />local demo accounts<span className="h-px flex-1 bg-line" /></div>
              <div className="space-y-2">
                {DEMO.map((d) => (
                  <button key={d.email} type="button" disabled={busy} onClick={() => { setEmail(d.email); setPassword(d.password); submit(undefined, d); }}
                    className="flex w-full items-center gap-3 rounded-xl border border-line bg-panel px-3 py-2.5 text-left transition hover:border-accent/50 hover:bg-panel-2">
                    <span className="grid h-8 w-8 place-items-center rounded-lg bg-accent-soft text-accent"><d.icon size={16} /></span>
                    <span className="flex-1"><span className="block text-[13px] font-medium">Continue as {d.role}</span><span className="block text-[11.5px] text-muted">{d.email} · {d.note}</span></span>
                    <ArrowRight size={15} className="text-faint" />
                  </button>
                ))}
              </div>
              <p className="mt-3 text-[11.5px] text-faint">Shown only when the API runs in a local environment. Sessions last 15 minutes and refresh automatically.</p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
