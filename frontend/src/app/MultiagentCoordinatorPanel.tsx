"use client";

import { useCallback, useEffect, useState } from "react";
import { AlertTriangle, GitMerge, RefreshCcw, ShieldCheck } from "lucide-react";

type Decision = {
  decision_id: string;
  symbol: "AAPL" | "MSFT" | "NVDA";
  observation_session: string;
  cutoff_utc: string;
  target_session: string;
  final_decision: string;
  decision_type: string;
  status: string;
  coordination?: {
    policy_version?: string;
    proposed_action: string;
    risk_decision: { action: string; reason: string };
    state: string;
    abstention_reason?: string | null;
    explanation: string[];
    baseline_agent_1: { action: string; risk_reason: string };
    evidence_agents?: string[];
    missing_agents?: string[];
  };
  temporal_alignment?: { valid: boolean; reasons: string[]; warnings: string[] };
  reports?: Record<string, { agent_id?: string; abstained?: boolean; model_version?: string; sentiment?: { label?: string }; regime?: { label?: string }; prediction?: { action?: string }; uncertainty?: string; availability?: { valid_count?: number; discarded_count?: number; discard_reasons?: Record<string, number>; ingestion_errors?: string[] } }>;
  limitations?: string[];
};

type Status = {
  mode: string;
  coordinator_version: string;
  policy_version: string;
  supported_policies?: string[];
  activated_in_prospective_cycle: boolean;
  orders_submitted: boolean;
  broker_connected: boolean;
  stats: { decisions: number; outcomes: number; pending: number };
  latest_cycle?: Cycle | null;
  cycle_stats?: { cycles: number; completed: number; failures: number };
};

type Cycle = {
  cycle_id: string;
  started_at_utc: string;
  completed_at_utc?: string;
  status: string;
  latest_session?: string;
  target_session?: string;
  news?: { inserted?: number; duplicates?: number; errors?: { source_key?: string; error?: string }[] };
  policies?: Record<string, { frequencies?: Record<string, number>; agent_availability?: Record<string, { available?: number; missing?: number }>; pending?: number; evaluated?: number; blockers?: { symbol?: string; reason?: string; missing_agents?: string[] }[] }>;
};

const decisionLabel = (value: string) => ({ BUY: "COMPRA", SELL: "VENTA", HOLD: "ESPERA", ABSTAIN: "ABSTENCIÓN", NO_DECISION: "SIN DECISIÓN" }[value] || value);
const shortId = (value: string) => `${value.slice(0, 8)}…`;

export default function MultiagentCoordinatorPanel({ api }: { api: string }) {
  const [status, setStatus] = useState<Status | null>(null);
  const [decisions, setDecisions] = useState<Decision[]>([]);
  const [symbol, setSymbol] = useState<"ALL" | Decision["symbol"]>("ALL");
  const [policy, setPolicy] = useState("conservative-context-v1");
  const [busy, setBusy] = useState(false);
  const [cycleBusy, setCycleBusy] = useState(false);
  const [error, setError] = useState("");

  const load = useCallback(async () => {
    try {
      const [statusResponse, decisionsResponse] = await Promise.all([
        fetch(`${api}/api/coordinator/status`, { cache: "no-store" }),
        fetch(`${api}/api/coordinator/decisions?limit=30`, { cache: "no-store" }),
      ]);
      if (!statusResponse.ok || !decisionsResponse.ok) throw new Error("No se pudo cargar el centro multiagente.");
      setStatus(await statusResponse.json() as Status);
      const body = await decisionsResponse.json() as { decisions: Decision[] };
      setDecisions(body.decisions);
      setError("");
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "No se pudo consultar el coordinador.");
    }
  }, [api]);

  useEffect(() => { void load(); }, [load]);

  const run = async () => {
    setBusy(true);
    try {
      const response = await fetch(`${api}/api/coordinator/run`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...(symbol === "ALL" ? {} : { symbol }), policy_version: policy }),
      });
      if (!response.ok) { const body = await response.json().catch(() => ({})); throw new Error(body.detail || "No se pudo ejecutar la coordinación."); }
      await load();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Error ejecutando la coordinación.");
    } finally { setBusy(false); }
  };

  const runProspective = async () => {
    setCycleBusy(true);
    try {
      const response = await fetch(`${api}/api/coordinator/prospective/run`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({}),
      });
      if (!response.ok) { const body = await response.json().catch(() => ({})); throw new Error(body.detail || "No se pudo ejecutar el ciclo prospectivo."); }
      await load();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Error ejecutando el ciclo prospectivo.");
    } finally { setCycleBusy(false); }
  };

  return <div className="coordinator-layout">
    <section className="panel coordinator-hero">
      <div className="panel-heading"><div><h2><GitMerge size={20}/> Centro Multiagente</h2><p>Consolida evidencias temporales de los tres agentes sin convertirlas en órdenes reales.</p></div><span className="dark-tag">PAPER COORDINATION</span></div>
      <div className="coordinator-status-grid">
        <span>Estado<strong>{status?.activated_in_prospective_cycle ? "Integrado" : "Manual / aislado"}</strong></span>
        <span>Decisiones<strong>{status?.stats.decisions ?? 0}</strong></span>
        <span>Pendientes<strong>{status?.stats.pending ?? 0}</strong></span>
        <span>Política<strong>{status?.policy_version || "n/d"}</strong></span>
      </div>
      <div className="coordinator-actions"><label>Activo<select value={symbol} onChange={(event) => setSymbol(event.target.value as typeof symbol)}><option value="ALL">Los tres activos</option><option value="AAPL">AAPL</option><option value="MSFT">MSFT</option><option value="NVDA">NVDA</option></select></label><label>Política<select value={policy} onChange={(event) => setPolicy(event.target.value)}><option value="conservative-context-v1">Conservadora</option><option value="partial-context-v1">Contexto parcial (experimental)</option></select></label><button className="btn btn-accent" disabled={busy} onClick={() => void run()}><RefreshCcw size={16} className={busy ? "news-spin" : ""}/> {busy ? "Coordinando…" : "Ejecutar análisis"}</button><button className="btn btn-muted" disabled={busy || cycleBusy} onClick={() => void runProspective()}>{cycleBusy ? "Ejecutando ciclo…" : "Ciclo prospectivo"}</button><button className="btn btn-muted" disabled={busy || cycleBusy} onClick={() => void load()}>Actualizar</button></div>
      {error && <div className="news-error"><AlertTriangle size={16}/>{error}</div>}
      <p className="coordinator-note"><ShieldCheck size={15}/> No se ha activado en <code>run_prospective_cycle.py</code>. No hay broker, órdenes ni capital real conectados.</p>
    </section>
    {status?.latest_cycle && <section className="panel coordinator-card coordinator-cycle"><div className="panel-heading"><div><h2>Estado del ciclo prospectivo</h2><p>{status.latest_cycle.status} · {status.latest_cycle.started_at_utc}</p></div><span className="dark-tag">INDEPENDIENTE</span></div><div className="coordinator-status-grid"><span>Última sesión<strong>{status.latest_cycle.latest_session || "n/d"}</strong></span><span>Objetivo<strong>{status.latest_cycle.target_session || "n/d"}</strong></span><span>Noticias válidas<strong>{status.latest_cycle.news?.inserted ?? 0} nuevas</strong></span><span>Errores de fuentes<strong>{status.latest_cycle.news?.errors?.length ?? 0}</strong></span></div>{Object.entries(status.latest_cycle.policies || {}).map(([name, summary]) => <div className="coordinator-explanation" key={name}><strong>{name}</strong><span>Frecuencias: {Object.entries(summary.frequencies || {}).map(([action, count]) => `${action} ${count}`).join(" · ") || "sin decisiones"} · disponibilidad {Object.entries(summary.agent_availability || {}).map(([agent, value]) => `${agent} ${value.available ?? 0}/${(value.available ?? 0) + (value.missing ?? 0)}`).join(" · ")} · pendientes {summary.pending ?? 0}. {summary.blockers?.map((item) => `${item.symbol || "?"}: ${item.reason || "bloqueo"}`).join(" ")}</span></div>)}</section>}
    {decisions.map((item) => {
      const coordination = item.coordination;
      const reports = item.reports || {};
      const availability = reports.news?.availability;
      return <section className="panel coordinator-card" key={item.decision_id}>
        <div className="panel-heading"><div><h2>{item.symbol} · {decisionLabel(item.final_decision)}</h2><p>Observación {item.observation_session} · objetivo {item.target_session} · ID {shortId(item.decision_id)}</p></div><span className={`dark-tag ${item.decision_type === "ABSTAIN" ? "warning" : ""}`}>{item.decision_type}</span></div>
        <div className="coordinator-report-grid">
          <span>Agente 1 · ML<strong>{reports.quantitative?.prediction?.action || "ABSTAIN"}</strong><small>{reports.quantitative?.model_version || "sin modelo"}</small></span>
          <span>Agente 2 · NLP<strong>{reports.news?.sentiment?.label || "ABSTAIN"}</strong><small>{reports.news?.abstained ? "sin evidencia válida" : "observatorio"}</small></span>
          <span>Agente 3 · GMM<strong>{reports.market?.regime?.label || "ABSTAIN"}</strong><small>incertidumbre {reports.market?.uncertainty || "n/d"}</small></span>
          <span>Riesgo<strong>{coordination?.risk_decision.action || "NO_DECISION"}</strong><small>{coordination?.state || "abstained"}</small></span>
        </div>
        <div className="coordinator-explanation"><strong>Explicación</strong><span>{coordination?.explanation?.join(" ") || coordination?.abstention_reason || "Sin explicación disponible."} {coordination?.missing_agents?.length ? `Agentes ausentes: ${coordination.missing_agents.join(", ")}.` : ""}</span></div>
        <div className="coordinator-explanation"><strong>Noticias en el corte</strong><span>{availability ? `Válidas ${availability.valid_count ?? 0} · descartadas ${availability.discarded_count ?? 0} · ${Object.entries(availability.discard_reasons || {}).map(([reason, count]) => `${reason}: ${count}`).join(" · ") || "sin descartes"}` : "Sin desglose de disponibilidad."}</span></div>
        <div className={`coordinator-integrity ${item.temporal_alignment?.valid ? "valid" : "invalid"}`}><strong>{item.temporal_alignment?.valid ? "Contexto temporal alineado" : "Contexto rechazado"}</strong><span>{item.temporal_alignment?.reasons?.join(" ") || item.temporal_alignment?.warnings?.join(" ") || "Los informes respetan el corte declarado."}</span></div>
        <div className="coordinator-baseline"><span>Comparación Agent 1: <strong>{coordination?.baseline_agent_1?.action || "n/d"}</strong></span><small>Comparación de decisión; todavía no es evidencia de superioridad financiera.</small></div>
      </section>;
    })}
    {!decisions.length && <div className="no-data padded">Todavía no hay decisiones coordinadas persistidas. Ejecuta un análisis manual para crear el primer registro.</div>}
  </div>;
}
