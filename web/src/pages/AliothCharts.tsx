import { useState } from "react";
import { Card } from "../components/ui";
import predictions from "./aliothPredictions.json";
type Family = "A" | "B" | "C" | "D";
type Metric = {Model:string; MAE:number; RMSE:number; R2:number; High_Interference_MAE:number};
const colors = ["#64748b", "#2563eb", "#059669", "#9333ea"];
export default function AliothCharts({metrics}:{metrics:Metric[]}) {
  const [family,setFamily] = useState<Family>("C");
  const key = `model_${family}` as const;
  const max = Math.max(1,...predictions.flatMap(p=>[p.actual_slowdown,p[key]]));
  const x = (v:number)=>48+v/max*310;
  const y = (v:number)=>330-v/max*290;
  const fields = [{key:"MAE",title:"Mean absolute error"},{key:"RMSE",title:"Root mean squared error"},{key:"R2",title:"R² (higher is better)"},{key:"High_Interference_MAE",title:"High-interference MAE"}] as const;
  return <Card title="Held-out model evaluation" subtitle="234 measured conditions; high interference means observed slowdown ≥ 1.2×">
    <div className="grid gap-4 md:grid-cols-2">{fields.map(f=>{
      const scale=Math.max(0.01,...metrics.map(m=>Math.abs(m[f.key])));
      return <div key={f.key} className="card-flat p-3"><strong>{f.title}</strong>{metrics.map((m,i)=><div key={m.Model} className="mt-2"><div className="flex justify-between text-sm"><span>{m.Model}</span><span>{m[f.key].toFixed(4)}</span></div><div style={{height:12,background:"#94a3b833",borderRadius:4}}><div style={{height:12,width:`${Math.abs(m[f.key])/scale*100}%`,background:colors[i%4],borderRadius:4}} /></div></div>)}</div>;
    })}</div>
    <div className="mt-4"><label>Actual vs predicted slowdown <select className="input" value={family} onChange={e=>setFamily(e.target.value as Family)}>{(["A","B","C","D"] as const).map(f=><option key={f} value={f}>Model {f}</option>)}</select></label>
    <svg viewBox="0 0 390 380" role="img" aria-label={`Actual versus predicted slowdown for Model ${family}`} style={{width:"100%",maxWidth:540}}>
      {[0,.25,.5,.75,1].map(t=><g key={t} stroke="currentColor" strokeOpacity={.15}><line x1={x(t*max)} x2={x(t*max)} y1={40} y2={330}/><line x1={48} x2={358} y1={y(t*max)} y2={y(t*max)}/><text stroke="none" fill="currentColor" fontSize={10} x={x(t*max)} y={345} textAnchor="middle">{(t*max).toFixed(1)}</text><text stroke="none" fill="currentColor" fontSize={10} x={42} y={y(t*max)+3} textAnchor="end">{(t*max).toFixed(1)}</text></g>)}
      <line x1={x(0)} y1={y(0)} x2={x(max)} y2={y(max)} stroke="currentColor" strokeDasharray="5 4"/>
      {predictions.map((p,i)=><circle key={i} cx={x(p.actual_slowdown)} cy={y(p[key])} r={2.5} fill={colors[family.charCodeAt(0)-65]} opacity={.65}><title>{`Actual ${p.actual_slowdown.toFixed(3)}; predicted ${p[key].toFixed(3)}`}</title></circle>)}
      <text x={203} y={365} textAnchor="middle" fill="currentColor" fontSize={12}>Measured slowdown (×)</text><text transform="translate(12 185) rotate(-90)" textAnchor="middle" fill="currentColor" fontSize={12}>Predicted slowdown (×)</text>
    </svg><p className="text-sm text-muted">Dashed line = perfect prediction. These are exported test predictions, not live measurements or independent scheduling validation.</p></div>
  </Card>;
}
