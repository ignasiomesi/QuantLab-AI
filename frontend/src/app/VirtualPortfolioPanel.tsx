"use client";

import { useCallback, useEffect, useState } from "react";
import { Activity, AlertTriangle, Clock3, PauseCircle, PlayCircle, RefreshCcw, ShieldCheck, WalletCards } from "lucide-react";

type Portfolio = {
  portfolio_id: string;
  display_name: string;
  policy_version: string;
  decision_source: string;
  status: "INACTIVE" | "ACTIVE" | "PAUSED";
  initial_cash: string;
  cash: string;
  configuration?: Record<string, unknown>;
};

type Details = {
  portfolio: Portfolio;
  metrics: Record<string, number>;
  positions: Array<{ symbol: string; quantity: number; average_cost: number; price: number; value: number }>;
  orders: Array<{ order_id: string; decision_id: string; symbol: string; action: string; target_session: string; status: string; rejection_reason?: string | null; quantity?: string | null }>;
  operations: Array<{ operation_id: string; session: string; symbol: string; side: string; quantity: string; execution_price: string; fee: string }>;
  history: Array<{ session: string; equity: string }>;
  latest_session: string;
  dataset?: { point_in_time_safe?: boolean; point_in_time_status?: string; dataset_id?: string };
  limitations?: string[];
};

type Status = {
  portfolios: Portfolio[];
  stats: { portfolios: number; orders: number; pending_orders: number; filled_operations: number };
  activation: string;
  canonical_models?: Record<string, { model_id?: string; selection_rule?: string }>;
};

type AutomationStatus = {
  configured: boolean;
  status: string;
  task_name: string;
  virtual_autonomy_active: boolean;
  active_portfolios: string[];
  last_cycle?: { status?: string; latest_session?: string; target_session?: string; duration_seconds?: number; errors?: string[] } | null;
  last_market_update?: string | null;
  next_target_session?: string | null;
  pending_orders: number;
  evaluated_orders: number;
  recent_errors: Array<{ status?: string; errors?: string[] }>;
  recent_blockers?: Array<{ portfolio_id?: string; reason?: string }>;
  mode?: "DRY_RUN" | "PAPER_ONLY" | string;
  task?: { verification?: string; state?: string | null; next_run_time?: string | null; enabled?: boolean | null };
  schedule?: { time?: string | null; timezone?: string | null; next_run_time?: string | null; verified?: boolean } | null;
  execution_observability?: { latest?: { status?: string; started_at_utc?: string; finished_at_utc?: string | null; duration_ms?: number | null; exit_code_hex?: string | null; completion_confirmed?: boolean; error?: string | null } | null; unfinished?: unknown[]; has_unconfirmed_execution?: boolean; recent_failures?: unknown[] };
};
type Audit = { status: "ok" | "blocked" | string; issues: Array<{ portfolio_id?: string; scope?: string; issue: string }>; portfolios: Array<{ portfolio_id: string; reconstructed_cash: string; reconstructed_fees: string; issues: string[] }>; };

const usd = (value: number) => new Intl.NumberFormat("es-CL", { style: "currency", currency: "USD", minimumFractionDigits: 2, maximumFractionDigits: 4 }).format(value);
const number = (value: number) => new Intl.NumberFormat("es-CL", { maximumFractionDigits: 8 }).format(value);
const short = (value: string) => `${value.slice(0, 8)}…`;

function PortfolioChart({ points }: { points: Array<{ session: string; equity: string }> }) {
  if (!points.length) return <div className="no-data">Aún no hay observaciones de patrimonio.</div>;
  const values = points.map((point) => Number(point.equity));
  const min = Math.min(...values);
  const max = Math.max(...values);
  const range = Math.max(max - min, 0.01);
  const positions = points.map((point, index) => {
    const x = points.length === 1 ? 10 : 10 + index / (points.length - 1) * 840;
    const y = 115 - (Number(point.equity) - min) / range * 95;
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(" ");
  return <div className="chart-wrap"><div className="chart-values"><span>{usd(max)}</span><span>{usd((min + max) / 2)}</span><span>{usd(min)}</span></div><svg className="equity-chart" viewBox="0 0 860 135" role="img" aria-label="Evolución del patrimonio virtual"><polyline points={positions} fill="none" stroke="#78edca" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round" vectorEffect="non-scaling-stroke"/></svg><div className="chart-dates"><span>{points[0].session}</span><span>{points[points.length - 1].session}</span></div></div>;
}

export default function VirtualPortfolioPanel({ api }: { api: string }) {
  const [status, setStatus] = useState<Status | null>(null);
  const [details, setDetails] = useState<Record<string, Details>>({});
  const [automation, setAutomation] = useState<AutomationStatus | null>(null);
  const [audit, setAudit] = useState<Audit | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");

  const load = useCallback(async () => {
    try {
      const response = await fetch(`${api}/api/virtual-portfolios/status`, { cache: "no-store" });
      if (!response.ok) throw new Error("No se pudo cargar el centro de carteras virtuales.");
      const next = await response.json() as Status;
      setStatus(next);
      const automationResponse = await fetch(`${api}/api/virtual-portfolios/automation/status`, { cache: "no-store" });
      if (automationResponse.ok) setAutomation(await automationResponse.json() as AutomationStatus);
      const auditResponse = await fetch(`${api}/api/virtual-portfolios/audit`, { cache: "no-store" });
      if (auditResponse.ok) setAudit(await auditResponse.json() as Audit);
      const active = await Promise.all(next.portfolios.map(async (item) => {
        const itemResponse = await fetch(`${api}/api/virtual-portfolios/${item.portfolio_id}`, { cache: "no-store" });
        if (!itemResponse.ok) return null;
        return [item.portfolio_id, await itemResponse.json() as Details] as const;
      }));
      setDetails(Object.fromEntries(active.filter((item): item is readonly [string, Details] => Boolean(item))));
      setError("");
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "No se pudo consultar el centro de carteras.");
    }
  }, [api]);

  useEffect(() => { void load(); }, [load]);

  const action = async (path: string, success: string) => {
    setBusy(true);
    setMessage("");
    try {
      const response = await fetch(`${api}${path}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: path.endsWith("/queue") ? JSON.stringify({ decision_ids: [] }) : undefined });
      const body = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(body.detail || "No se pudo actualizar la cartera.");
      setMessage(success);
      await load();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Error actualizando la cartera.");
    } finally { setBusy(false); }
  };

  const initialize = async () => {
    setBusy(true);
    setMessage("");
    try {
      const response = await fetch(`${api}/api/virtual-portfolios/initialize`, { method: "POST" });
      const body = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(body.detail || "No se pudieron crear las carteras.");
      setMessage("Tres carteras INACTIVE creadas con US$15 virtuales cada una. No se encolaron decisiones.");
      await load();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Error inicializando carteras.");
    } finally { setBusy(false); }
  };

  const runCycle = async () => {
    setBusy(true);
    setMessage("");
    try {
      const response = await fetch(`${api}/api/virtual-portfolios/automation/run`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ run_upstream_cycles: true, mode: "DRY_RUN" }) });
      const body = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(body.detail || "No se pudo ejecutar el ciclo autónomo.");
      setMessage(`Ciclo autónomo finalizado: ${body.status || "sin estado"}.`);
      await load();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Error ejecutando el ciclo autónomo.");
    } finally { setBusy(false); }
  };

  return <div className="coordinator-layout">
    <section className="panel coordinator-hero">
      <div className="panel-heading"><div><h2><WalletCards size={20}/> Centro de carteras virtuales</h2><p>Contabilidad persistente e independiente para ML_ONLY y las dos políticas multiagente.</p></div><span className="dark-tag">PAPER PORTFOLIOS</span></div>
      <div className="coordinator-status-grid">
        <span>Carteras<strong>{status?.stats.portfolios ?? 0} / 3</strong></span>
        <span>Órdenes pendientes<strong>{status?.stats.pending_orders ?? 0}</strong></span>
        <span>Operaciones confirmadas<strong>{status?.stats.filled_operations ?? 0}</strong></span>
        <span>Activación<strong>{status?.activation === "manual_only" ? "Manual" : "No disponible"}</strong></span>
      </div>
      <div className="coordinator-actions"><button className="btn btn-accent" disabled={busy} onClick={() => void initialize()}><RefreshCcw size={16}/> Crear carteras inactivas</button><button className="btn btn-muted" disabled={busy} onClick={() => void load()}>Actualizar</button></div>
      {automation && <section className="panel coordinator-card">
        <div className="panel-heading"><div><h2><Activity size={20}/> Estado de autonomía</h2><p>La automatización programada es independiente de la activación manual de cada cartera.</p></div><span className={`dark-tag ${automation.virtual_autonomy_active ? "valid" : "warning"}`}>{automation.virtual_autonomy_active ? "AUTONOMÍA VIRTUAL ACTIVADA" : automation.status === "registered" ? "TAREA REGISTRADA" : automation.status === "running" ? "TAREA EJECUTÁNDOSE" : automation.status === "disabled" ? "TAREA DESHABILITADA" : automation.status === "absent" ? "TAREA AUSENTE" : "ESTADO NO VERIFICABLE"}</span></div>
        <div className="coordinator-actions"><button className="btn btn-muted" disabled={busy} onClick={() => void runCycle()}><PlayCircle size={16}/> Ejecutar DRY_RUN</button></div>
        <div className="coordinator-report-grid"><span>Tarea Windows<strong>{automation.status || "no verificable"}</strong><small>{automation.task_name} · {automation.task?.state || "estado no verificable"}</small></span><span>Próxima ejecución<strong>{automation.schedule?.next_run_time || "No verificable"}</strong><small>{automation.schedule?.time || "n/d"} · {automation.schedule?.timezone || "zona no disponible"}</small></span><span>Último ciclo<strong>{automation.last_cycle?.status || "Sin ejecuciones"}</strong><small>{automation.last_cycle?.latest_session || "n/d"}</small></span><span>Próxima sesión<strong>{automation.next_target_session || "n/d"}</strong><small>Mercado confirmado: {automation.last_market_update || "n/d"}</small></span><span>Órdenes<strong>{automation.pending_orders} pendientes</strong><small>{automation.evaluated_orders} operaciones simuladas</small></span><span>Bloqueos<strong>{automation.recent_blockers?.length || 0}</strong><small>{automation.recent_blockers?.[0]?.reason || "sin bloqueos recientes"}</small></span></div>
        {automation.execution_observability && <p className="coordinator-note"><Clock3 size={15}/> Última ejecución observable: {automation.execution_observability.latest?.status || "sin registros"} · {automation.execution_observability.latest?.completion_confirmed ? "finalización confirmada" : automation.execution_observability.has_unconfirmed_execution ? "sin finalización confirmada" : "n/d"}{automation.execution_observability.latest?.exit_code_hex ? ` · ${automation.execution_observability.latest.exit_code_hex}` : ""}</p>}
        {!automation.configured && <p className="coordinator-note"><Clock3 size={15}/> {automation.status === "unverifiable" ? "No se pudo verificar Windows; no se interpreta como tarea ausente." : "El ciclo manual está disponible para pruebas, pero no se presenta como automatización activa hasta verificar la tarea de Windows."}</p>}
        {automation.recent_errors.length > 0 && <div className="news-error"><AlertTriangle size={16}/> Hay errores o bloqueos recientes en los ciclos autónomos.</div>}
      </section>}
      {error && <div className="news-error"><AlertTriangle size={16}/>{error}</div>}
      {message && <div className="coordinator-integrity valid"><ShieldCheck size={16}/>{message}</div>}
      <p className="coordinator-note"><ShieldCheck size={15}/> Cada cartera empieza con US$15 separados. Activar no ejecuta decisiones históricas; el ciclo Windows existente no se modifica.</p>
    </section>
    {audit && <section className="panel coordinator-card"><div className="panel-heading"><div><h2><ShieldCheck size={20}/> Auditoría de carteras</h2><p>Reconstrucción independiente del efectivo, posiciones, comisiones y ecuación de patrimonio.</p></div><span className={`dark-tag ${audit.status === "ok" ? "valid" : "warning"}`}>{audit.status === "ok" ? "ÍNTEGRA" : "BLOQUEADA"}</span></div><div className="coordinator-report-grid"><span>Invariantes<strong>{audit.status}</strong><small>{audit.issues.length} incidencias</small></span>{audit.portfolios.map((item) => <span key={item.portfolio_id}>{item.portfolio_id}<strong>{item.issues.length ? "Revisar" : "OK"}</strong><small>cash {item.reconstructed_cash} · fees {item.reconstructed_fees}</small></span>)}</div>{audit.issues.length > 0 && <div className="news-error"><AlertTriangle size={16}/> {audit.issues.map((item) => `${item.portfolio_id || item.scope || "global"}: ${item.issue}`).join(" | ")}</div>}</section>}
    {!status?.portfolios.length && <div className="no-data padded">Todavía no existen registros de carteras. Usa “Crear carteras inactivas” para preparar el laboratorio sin generar órdenes.</div>}
    {status?.portfolios.map((portfolio) => {
      const item = details[portfolio.portfolio_id];
      const metrics = item?.metrics || {};
      const statusLabel = portfolio.status === "ACTIVE" ? "ACTIVA" : portfolio.status === "PAUSED" ? "PAUSADA" : "INACTIVA";
      return <section className="panel coordinator-card" key={portfolio.portfolio_id}>
        <div className="panel-heading"><div><h2>{portfolio.display_name}</h2><p>{portfolio.policy_version} · {portfolio.decision_source}</p></div><span className={`dark-tag ${portfolio.status === "PAUSED" ? "warning" : ""}`}>{statusLabel}</span></div>
        <div className="coordinator-actions">
          {portfolio.status === "INACTIVE" && <button className="btn btn-accent" disabled={busy} onClick={() => void action(`/api/virtual-portfolios/${portfolio.portfolio_id}/activate`, "Cartera activada; no se encolaron decisiones anteriores.")}><PlayCircle size={16}/> Activar manualmente</button>}
          {portfolio.status === "ACTIVE" && <button className="btn btn-muted" disabled={busy} onClick={() => void action(`/api/virtual-portfolios/${portfolio.portfolio_id}/pause`, "Cartera pausada; no se ejecutarán órdenes virtuales.")}><PauseCircle size={16}/> Pausar</button>}
          {portfolio.status === "PAUSED" && <button className="btn btn-accent" disabled={busy} onClick={() => void action(`/api/virtual-portfolios/${portfolio.portfolio_id}/resume`, "Cartera reanudada.")}><PlayCircle size={16}/> Reanudar</button>}
          {portfolio.status === "ACTIVE" && <button className="btn btn-muted" disabled={busy} onClick={() => void action(`/api/virtual-portfolios/${portfolio.portfolio_id}/settle`, "Órdenes disponibles liquidadas con datos EOD confirmados.")}>Liquidar pendientes</button>}
        </div>
        {item ? <>
          <div className="metrics">
            <div className="metric primary"><div className="metric-label">Capital inicial</div><div className="metric-value">{usd(metrics.initial_cash || 15)}</div></div>
            <div className="metric"><div className="metric-label">Patrimonio actual</div><div className="metric-value">{usd(metrics.equity || 0)}</div></div>
            <div className="metric"><div className="metric-label">Efectivo</div><div className="metric-value">{usd(metrics.cash || 0)}</div></div>
            <div className="metric"><div className="metric-label">Resultado total</div><div className={`metric-value ${(metrics.pnl || 0) >= 0 ? "positive" : "negative"}`}>{usd(metrics.pnl || 0)}</div></div>
            <div className="metric"><div className="metric-label">Realizado / no realizado</div><div className="metric-value">{usd(metrics.realized_pnl || 0)} / {usd(metrics.unrealized_pnl || 0)}</div></div>
            <div className="metric"><div className="metric-label">Costes / drawdown</div><div className="metric-value">{usd(metrics.total_fees || 0)} / {number(metrics.max_drawdown_pct || 0)}%</div></div>
          </div>
          <div className="coordinator-report-grid"><span>Posiciones<strong>{item.positions.length || 0}</strong><small>{item.positions.map((position) => `${position.symbol} ${number(position.quantity)}`).join(" · ") || "sin exposición"}</small></span><span>Órdenes<strong>{item.orders.length}</strong><small>{item.orders.filter((order) => order.status === "pending").length} pendientes</small></span><span>Operaciones<strong>{item.operations.length}</strong><small>{item.latest_session}</small></span><span>Datos<strong>{item.dataset?.point_in_time_safe ? "PIT demostrable" : "PIT no demostrado"}</strong><small>{item.dataset?.point_in_time_status || "n/d"}</small></span></div>
          <section className="panel chart-panel"><div className="panel-heading"><div><h2>Evolución del patrimonio</h2><p>Snapshots EOD confirmados; no se rellenan sesiones futuras.</p></div><span className="dark-tag">Equity</span></div><PortfolioChart points={item.history}/></section>
          {item.orders.length > 0 && <div className="coordinator-explanation"><strong>Historial de decisiones y órdenes</strong><span>{item.orders.slice(0, 5).map((order) => `${order.symbol} · ${order.action} · ${order.status} · decisión ${short(order.decision_id)}${order.rejection_reason ? ` · ${order.rejection_reason}` : ""}`).join(" | ")}</span></div>}
          <div className="coordinator-baseline"><span>Historial de patrimonio: <strong>{item.history.length} observaciones</strong></span><small>Los fills EOD diferidos son simulaciones auditables, no ejecuciones reales ni precios garantizados.</small></div>
        </> : <div className="no-data padded">No hay detalle disponible para esta cartera.</div>}
      </section>;
    })}
    {status && Object.keys(details).length > 1 && <section className="panel coordinator-card"><div className="panel-heading"><div><h2>Comparación de políticas</h2><p>Comparación descriptiva con capital, fechas y supuestos iguales; no implica superioridad financiera.</p></div><span className="dark-tag">MISMO CAPITAL</span></div><div className="coordinator-report-grid">{status.portfolios.map((portfolio) => { const metrics = details[portfolio.portfolio_id]?.metrics || {}; return <span key={portfolio.portfolio_id}>{portfolio.display_name}<strong>{usd(metrics.equity || 15)}</strong><small>retorno {number(metrics.return_pct || 0)}% · costes {usd(metrics.total_fees || 0)}</small></span>; })}</div></section>}
  </div>;
}
