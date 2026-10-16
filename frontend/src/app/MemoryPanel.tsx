"use client";

import { useCallback, useEffect, useState } from "react";
import { Activity, BrainCircuit, CheckCircle2, CircleAlert, Database, GitCompare, RefreshCcw, RotateCcw, ShieldCheck } from "lucide-react";

type Experience = {
  experience_id: string;
  symbol: string;
  model_version: string;
  information_date: string;
  target_date: string | null;
  original_prediction: string;
  final_decision: string | null;
  status: string;
  actual_label: string | null;
  correct: boolean | null;
  financial_result: { return_pct?: number; fees?: number };
};

type Version = {
  model_id: string;
  role: "CHAMPION" | "CHALLENGER";
  lifecycle: string;
  symbol: string;
  model_version: string;
  validation_metrics: { rows?: number; accuracy?: number | null; f1_macro?: number | null };
  training_period: Record<string, unknown>;
  parent_model_id: string | null;
};

type MemoryBody = {
  experiences: Experience[];
  stats: { total: number; pending: number; evaluated: number; by_symbol: Record<string, number> };
  diagnostics: { accuracy: number | null; recurrent_errors: Array<{ pattern: string; count: number }>; outcome_types: Record<string, number>; bias_warning: string | null; financial: { fees_total: number; sum_return_pct: number } };
};
type VersionsBody = { versions: Version[]; comparisons: Array<{ comparison_id: string; champion_model_id: string; challenger_model_id: string; selection_safe: boolean; evaluation_period: string; champion_result: { metrics?: { equity?: number; return_pct?: number } }; challenger_result: { metrics?: { equity?: number; return_pct?: number } } }> };

const dateLabel = (value: string | null) => value ? new Date(value).toLocaleDateString("es-CL", { day: "2-digit", month: "short", year: "numeric" }) : "n/d";
const percent = (value: number | null | undefined) => value == null ? "n/d" : `${(value * 100).toFixed(1)} %`;
const money = (value: number | undefined) => value == null ? "n/d" : `US$${value.toFixed(2)}`;

export default function MemoryPanel({ api }: { api: string }) {
  const [memory, setMemory] = useState<MemoryBody | null>(null);
  const [versions, setVersions] = useState<VersionsBody | null>(null);
  const [symbol, setSymbol] = useState<"AAPL" | "MSFT" | "NVDA">("AAPL");
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const [error, setError] = useState("");

  const load = useCallback(async () => {
    const [memoryResponse, versionsResponse] = await Promise.all([
      fetch(`${api}/api/agents/memory?limit=80`, { cache: "no-store" }),
      fetch(`${api}/api/agents/versions`, { cache: "no-store" }),
    ]);
    const memoryBody = await memoryResponse.json();
    const versionsBody = await versionsResponse.json();
    if (!memoryResponse.ok || !versionsResponse.ok) throw new Error(memoryBody.detail || versionsBody.detail || "No se pudo cargar la memoria del agente.");
    setMemory(memoryBody);
    setVersions(versionsBody);
  }, [api]);

  useEffect(() => { void load().catch((cause: unknown) => setError(cause instanceof Error ? cause.message : "Error cargando memoria.")); }, [load]);

  const sync = async () => {
    setBusy(true); setError(""); setMessage("");
    try { const response = await fetch(`${api}/api/agents/memory/sync`, { method: "POST" }); const body = await response.json(); if (!response.ok) throw new Error(body.detail || "No se pudo sincronizar la memoria."); setMessage(`Memoria sincronizada: ${body.synchronization.inserted} nuevas, ${body.synchronization.updated} evaluadas.`); await load(); }
    catch (cause) { setError(cause instanceof Error ? cause.message : "Error sincronizando memoria."); }
    finally { setBusy(false); }
  };

  const train = async () => {
    setBusy(true); setError(""); setMessage("");
    try { const response = await fetch(`${api}/api/agents/versions/challengers/train`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ symbol, min_samples: 30, random_state: 42 }) }); const body = await response.json(); if (!response.ok) throw new Error(body.detail || "No se pudo entrenar el Challenger."); setMessage(`Challenger ${body.model_id} creado en modo sombra; no se activó automáticamente.`); await load(); }
    catch (cause) { setError(cause instanceof Error ? cause.message : "El entrenamiento candidato no está disponible."); }
    finally { setBusy(false); }
  };

  const compare = async (challengerId: string) => {
    setBusy(true); setError("");
    try { const response = await fetch(`${api}/api/agents/versions/compare`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ challenger_id: challengerId, evaluation_period: "validation" }) }); const body = await response.json(); if (!response.ok) throw new Error(body.detail || "No se pudo comparar el Challenger."); setMessage("Comparación realizada en validación; no modifica el Champion."); await load(); }
    catch (cause) { setError(cause instanceof Error ? cause.message : "Error comparando versiones."); }
    finally { setBusy(false); }
  };

  const lifecycle = async (id: string, action: "promote" | "rollback") => {
    setBusy(true); setError("");
    try { const response = await fetch(`${api}/api/agents/versions/${id}/${action}`, { method: "POST" }); const body = await response.json(); if (!response.ok) throw new Error(body.detail || "No se pudo actualizar el ciclo de vida."); setMessage(action === "promote" ? "Promoción registrada como pendiente de despliegue; el ciclo sigue usando el Champion." : "Rollback registrado; no se borró el artefacto."); await load(); }
    catch (cause) { setError(cause instanceof Error ? cause.message : "Error actualizando la versión."); }
    finally { setBusy(false); }
  };

  const challengers = versions?.versions.filter((version) => version.role === "CHALLENGER") || [];
  return <section className="panel memory-panel">
    <div className="panel-heading"><div><h2><BrainCircuit size={19}/> Memoria y aprendizaje</h2><p>Experiencias confirmadas, diagnóstico de errores y candidatos en modo sombra. No modifica predicciones originales.</p></div><span className="dark-tag"><span className="legend-dot"/> CONTROLADO</span></div>
    {error && <div className="alert memory-alert"><CircleAlert size={16}/>{error}</div>}
    {message && <div className="news-warning"><CheckCircle2 size={16}/>{message}</div>}
    <div className="memory-actions"><button className="btn btn-muted" disabled={busy} onClick={() => void sync()}><RefreshCcw size={16}/> Sincronizar memoria</button><select value={symbol} onChange={(event) => setSymbol(event.target.value as typeof symbol)}><option>AAPL</option><option>MSFT</option><option>NVDA</option></select><button className="btn btn-accent" disabled={busy} onClick={() => void train()}><BrainCircuit size={16}/> Entrenar Challenger</button></div>
    {memory && <><div className="metrics agent-metrics memory-metrics"><div className="metric"><div className="metric-label"><Database size={15}/> Experiencias</div><div className="metric-value">{memory.stats.total}</div></div><div className="metric"><div className="metric-label">Pendientes</div><div className="metric-value">{memory.stats.pending}</div></div><div className="metric"><div className="metric-label">Evaluadas</div><div className="metric-value">{memory.stats.evaluated}</div></div><div className="metric"><div className="metric-label">Accuracy descriptiva</div><div className="metric-value">{percent(memory.diagnostics.accuracy)}</div></div><div className="metric"><div className="metric-label">Costes virtuales</div><div className="metric-value">{money(memory.diagnostics.financial.fees_total)}</div></div><div className="metric"><div className="metric-label">Retorno acumulado</div><div className="metric-value">{memory.diagnostics.financial.sum_return_pct.toFixed(2)} %</div></div></div>{memory.diagnostics.bias_warning && <div className="alert memory-alert"><Activity size={16}/>{memory.diagnostics.bias_warning}</div>}<div className="memory-columns"><div><h3>Errores recurrentes</h3>{memory.diagnostics.recurrent_errors.length ? <ul className="memory-list">{memory.diagnostics.recurrent_errors.map((item) => <li key={item.pattern}>{item.pattern} <strong>{item.count}</strong></li>)}</ul> : <p className="agent-note">Aún no hay suficientes resultados evaluados para identificar recurrencias.</p>}</div><div><h3>Distribución por activo</h3><ul className="memory-list">{Object.entries(memory.stats.by_symbol).map(([key, value]) => <li key={key}>{key} <strong>{value}</strong></li>)}</ul><p className="agent-note">Un error predictivo y una operación negativa no son necesariamente el mismo fenómeno.</p></div></div></>}
    <div className="memory-versions"><div className="panel-heading"><div><h3><ShieldCheck size={17}/> Champion / Challenger</h3><p>Las versiones existentes se registran como Champion histórico. Los candidatos se almacenan fuera del directorio que consume el ciclo prospectivo.</p></div><span className="dark-tag">{versions?.versions.length || 0} versiones</span></div>{versions?.versions.length ? <div className="table-scroll"><table><thead><tr><th>Rol</th><th>Activo</th><th>Versión</th><th>Estado</th><th>Validación</th><th>Acciones</th></tr></thead><tbody>{versions.versions.map((version) => <tr key={version.model_id}><td><span className={`signal-tag ${version.role === "CHALLENGER" ? "buy" : "hold"}`}>{version.role}</span></td><td><strong>{version.symbol}</strong></td><td>{version.model_version}<br/><span className="agent-note">{version.model_id.slice(0, 8)}</span></td><td>{version.lifecycle}</td><td>{percent(version.validation_metrics.accuracy)}</td><td>{version.role === "CHALLENGER" && <><button className="btn btn-muted btn-small" disabled={busy} onClick={() => void compare(version.model_id)}><GitCompare size={13}/> Comparar</button> <button className="btn btn-muted btn-small" disabled={busy} onClick={() => void lifecycle(version.model_id, "rollback")}><RotateCcw size={13}/> Rollback</button></>}</td></tr>)}</tbody></table></div> : <p className="agent-note">El registro de versiones se inicializará al consultar este panel.</p>}</div>
    {versions?.comparisons.length ? <div className="table-scroll"><table><thead><tr><th>Comparación</th><th>Periodo</th><th>Champion equity</th><th>Challenger equity</th><th>Selección</th></tr></thead><tbody>{versions.comparisons.map((item) => <tr key={item.comparison_id}><td>{item.champion_model_id.slice(0, 8)} vs {item.challenger_model_id.slice(0, 8)}</td><td>{item.evaluation_period}</td><td>{money(item.champion_result.metrics?.equity)}</td><td>{money(item.challenger_result.metrics?.equity)}</td><td>{item.selection_safe ? "Validación" : "No segura"}</td></tr>)}</tbody></table></div> : null}
    <p className="agent-note memory-note">El entrenamiento solo acepta experiencias evaluadas, excluye la prueba final y exige separación información-fecha objetivo. No se programan reentrenamientos automáticos.</p>
  </section>;
}
