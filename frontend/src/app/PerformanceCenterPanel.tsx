"use client";

import { useEffect, useState } from "react";
import type { ReactNode } from "react";
import {
  Activity, ArrowDownLeft, ArrowUpRight, BarChart3, CircleDollarSign,
  Database, Info, ShieldAlert, TrendingUp, Wallet,
} from "lucide-react";

type NullableNumber = number | null;
type EquityPoint = { date: string; equity: NullableNumber; cash: NullableNumber; positions_value: NullableNumber };
type Operation = { operation_id: string; session: string; symbol: string; side: string; quantity: NullableNumber; execution_price: NullableNumber; fee: NullableNumber; slippage_cost: NullableNumber };
type Portfolio = {
  portfolio_id: string;
  display_name: string;
  status: string;
  initial_cash: number;
  available_cash: NullableNumber;
  current_equity: NullableNumber;
  realized_pnl: NullableNumber;
  unrealized_pnl: NullableNumber;
  total_fees: NullableNumber;
  return_pct: NullableNumber;
  max_drawdown_value: NullableNumber;
  max_drawdown_pct: NullableNumber;
  buy_count: number;
  sell_count: number;
  operation_count: number;
  open_position_count: number;
  snapshot_count: number;
  data_status: "available" | "insufficient_data" | string;
  data_message: string | null;
  warnings: string[];
  last_mark_session: string | null;
  equity_history: EquityPoint[];
  operations: Operation[];
};
type GroupMetric = { name: string; total?: number; evaluated?: number; pending?: number; correct?: number; accuracy?: NullableNumber; sample_count?: number; balanced_accuracy?: NullableNumber; f1_macro?: NullableNumber };
type AgentSummary = { total: number; evaluated: number; pending: number; correct: number; errors: number; accuracy: NullableNumber; actual_distribution?: Record<string, number>; predicted_distribution?: Record<string, number>; majority_baseline?: { available: boolean; evaluated_samples: number; always_class: string | null; accuracy: NullableNumber }; by_asset: GroupMetric[]; by_model_version?: GroupMetric[]; by_policy?: GroupMetric[]; financial_simulation?: { evaluated_with_financial_result: number; return_pct_sum: NullableNumber; note: string }; warnings?: string[] };
type EvaluationRecord = { evaluation_id: string; symbol: string; model_version: string; evaluation_period: string; sample_count: number; accuracy: NullableNumber; balanced_accuracy: NullableNumber; f1_macro: NullableNumber; return_pct: NullableNumber; point_in_time_safe: boolean; test_previously_examined: boolean };
type Center = {
  generated_at_utc: string;
  portfolios: Portfolio[];
  portfolio_comparison: Portfolio[];
  agents: { ml_prospective: AgentSummary; multiagent_prospective: AgentSummary; backtest: { record_count: number; sample_count: number; by_asset: GroupMetric[]; by_model_version: GroupMetric[]; records: EvaluationRecord[]; warnings: string[] } };
  warnings: string[];
};

const money = (value: NullableNumber) => value == null ? "Sin datos suficientes" : `US$${value.toFixed(2)}`;
const percent = (value: NullableNumber) => value == null ? "Sin datos suficientes" : `${value >= 0 ? "+" : "−"}${Math.abs(value).toFixed(2)} %`;
const countLabel = (value: number | undefined) => value == null ? "Sin datos suficientes" : String(value);

function EquityHistory({ points }: { points: EquityPoint[] }) {
  const valid = points.filter((point) => point.equity != null);
  if (valid.length < 2) return <div className="no-data">Sin datos suficientes para una evolución temporal; no se agregan puntos sintéticos.</div>;
  const width = 860;
  const height = 220;
  const padding = 18;
  const values = valid.map((point) => point.equity as number);
  const low = Math.min(...values);
  const high = Math.max(...values);
  const span = Math.max(high - low, 0.01);
  const min = Math.max(0, low - span * 0.15);
  const max = high + span * 0.15;
  const x = (index: number) => padding + index / (valid.length - 1) * (width - padding * 2);
  const y = (value: number) => padding + (max - value) / Math.max(max - min, 0.01) * (height - padding * 2);
  const polyline = valid.map((point, index) => `${x(index).toFixed(1)},${y(point.equity as number).toFixed(1)}`).join(" ");
  return <div className="performance-chart-wrap">
    <div className="performance-chart-values"><span>{money(max)}</span><span>{money((max + min) / 2)}</span><span>{money(min)}</span></div>
    <svg className="equity-chart performance-chart" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Evolución temporal del patrimonio virtual">
      {[0, 0.5, 1].map((fraction) => <line key={fraction} x1="0" y1={padding + fraction * (height - padding * 2)} x2={width} y2={padding + fraction * (height - padding * 2)} stroke="#2a3444" strokeDasharray="4 6" />)}
      <polyline points={polyline} fill="none" stroke="#78edca" strokeWidth="3.25" strokeLinecap="round" strokeLinejoin="round" vectorEffect="non-scaling-stroke" />
      <circle cx={x(valid.length - 1)} cy={y(valid[valid.length - 1].equity as number)} r="5" fill="#78edca" stroke="#17212e" strokeWidth="3" />
    </svg>
    <div className="chart-dates"><span>{valid[0].date}</span><span>{valid[valid.length - 1].date}</span></div>
  </div>;
}

function Metric({ label, value, icon, title, className = "", foot }: { label: string; value: string; icon: ReactNode; title: string; className?: string; foot?: string }) {
  return <div className={`metric ${className}`}>
    <div className="metric-label" title={title}>{icon}{label}<Info size={12} /></div>
    <div className="metric-value">{value}</div>
    {foot && <div className="metric-foot muted">{foot}</div>}
  </div>;
}

function GroupTable({ title, rows, kind }: { title: string; rows: GroupMetric[]; kind: "prediction" | "backtest" }) {
  return <section className="performance-subsection"><h3>{title}</h3>{rows.length ? <div className="table-scroll"><table><thead><tr><th>Grupo</th><th>Muestras</th>{kind === "prediction" && <><th>Evaluadas</th><th>Pendientes</th></>}<th>Accuracy</th>{kind === "backtest" && <><th>Balanced acc.</th><th>F1 macro</th></>}</tr></thead><tbody>{rows.map((row) => <tr key={row.name}><td><strong>{row.name}</strong></td><td>{countLabel(row.sample_count ?? row.total)}</td>{kind === "prediction" && <><td>{countLabel(row.evaluated)}</td><td>{countLabel(row.pending)}</td></>}<td>{row.accuracy == null ? "Sin datos suficientes" : `${(row.accuracy * 100).toFixed(1)} %`}</td>{kind === "backtest" && <><td>{row.balanced_accuracy == null ? "n/d" : `${(row.balanced_accuracy * 100).toFixed(1)} %`}</td><td>{row.f1_macro == null ? "n/d" : `${(row.f1_macro * 100).toFixed(1)} %`}</td></>}</tr>)}</tbody></table></div> : <div className="no-data">Sin datos suficientes.</div>}</section>;
}

export default function PerformanceCenterPanel({ api }: { api: string }) {
  const [data, setData] = useState<Center | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;
    fetch(`${api}/api/performance/center`, { cache: "no-store" })
      .then(async (response) => { const body = await response.json(); if (!response.ok) throw new Error(body.detail || "No se pudo cargar el centro de rendimiento."); return body as Center; })
      .then((body) => { if (active) { setData(body); setError(""); } })
      .catch((cause: unknown) => { if (active) setError(cause instanceof Error ? cause.message : "No se pudo cargar el centro de rendimiento."); });
    return () => { active = false; };
  }, [api]);

  if (error) return <div className="alert"><ShieldAlert size={17} />{error}</div>;
  if (!data) return <div className="empty-loading"><span className="spinner" /> Cargando rendimiento persistente…</div>;

  return <div className="performance-layout">
    <section className="panel performance-hero"><div><div className="eyebrow"><span className="eyebrow-line" /> CENTRO DE RENDIMIENTO · v0.8.1</div><h2><BarChart3 size={22} /> Evaluación de agentes y carteras</h2><p>Consulta de los ledgers virtuales y registros prospectivos existentes. Esta vista no ejecuta ciclos, no marca carteras y no crea operaciones.</p></div><span className="dark-tag"><span className="legend-dot" /> PAPER ONLY</span></section>

    <section className="panel"><div className="panel-heading"><div><h2><Wallet size={19} /> Comparación de carteras virtuales</h2><p>Los valores proceden de snapshots reales; la rentabilidad requiere operaciones y observaciones suficientes.</p></div><span className="dark-tag">{data.portfolios.length} carteras</span></div><div className="performance-portfolio-grid">{data.portfolios.map((portfolio) => {
      const ready = portfolio.data_status === "available";
      return <article className="performance-portfolio" key={portfolio.portfolio_id}><div className="panel-heading"><div><h3>{portfolio.display_name}</h3><p>{portfolio.portfolio_id} · {portfolio.operation_count} operaciones</p></div><span className="dark-tag">{portfolio.status}</span></div><div className="metrics performance-metrics">
        <Metric label="Capital inicial" value={money(portfolio.initial_cash)} icon={<Wallet size={15} />} title="Capital virtual configurado al crear la cartera." />
        <Metric label="Efectivo disponible" value={money(portfolio.available_cash)} icon={<CircleDollarSign size={15} />} title="Efectivo actual del ledger, no comprometido en posiciones." />
        <Metric label="Patrimonio total" value={money(portfolio.current_equity)} icon={<TrendingUp size={15} />} title="Último equity marcado con datos existentes." className="primary" foot={portfolio.last_mark_session ? `Último snapshot: ${portfolio.last_mark_session}` : undefined} />
        <Metric label="Resultado realizado" value={ready ? money(portfolio.realized_pnl) : "Sin datos suficientes"} icon={<ArrowUpRight size={15} />} title="Resultado de operaciones cerradas; no es accuracy del modelo." />
        <Metric label="Resultado no realizado" value={ready ? money(portfolio.unrealized_pnl) : "Sin datos suficientes"} icon={<ArrowDownLeft size={15} />} title="Valoración de posiciones abiertas contra su coste; requiere un snapshot válido." />
        <Metric label="Comisiones acumuladas" value={money(portfolio.total_fees)} icon={<CircleDollarSign size={15} />} title="Suma del ledger virtual; no se cuenta dos veces mediante órdenes." />
        <Metric label="Rentabilidad" value={ready ? percent(portfolio.return_pct) : "Sin datos suficientes"} icon={<TrendingUp size={15} />} title="Cambio porcentual respecto al capital inicial." />
        <Metric label="Drawdown máximo" value={portfolio.snapshot_count > 1 ? percent(-(portfolio.max_drawdown_pct ?? 0)) : "Sin datos suficientes"} icon={<ArrowDownLeft size={15} />} title="Máxima caída histórica observada desde un pico de equity." foot={`${portfolio.open_position_count} posiciones abiertas`} />
      </div><div className="performance-stat-strip"><span>Compras<strong>{portfolio.buy_count}</strong></span><span>Ventas<strong>{portfolio.sell_count}</strong></span><span>Snapshots<strong>{portfolio.snapshot_count}</strong></span></div>{portfolio.data_message && <p className="performance-note"><Info size={14} />{portfolio.data_message}</p>}{portfolio.warnings.map((warning) => <p className="performance-warning" key={warning}><ShieldAlert size={14} />{warning}</p>)}</article>;
    })}</div></section>

    <section className="panel"><div className="panel-heading"><div><h2><Activity size={19} /> Evolución temporal del equity</h2><p>Solo se dibujan fechas presentes en virtual_equity_snapshots. No se rellenan periodos sin observación.</p></div></div><div className="performance-history-grid">{data.portfolios.map((portfolio) => <article key={portfolio.portfolio_id}><h3>{portfolio.display_name}</h3><EquityHistory points={portfolio.equity_history} /></article>)}</div></section>

    <section className="panel"><div className="panel-heading"><div><h2><Database size={19} /> Historial de operaciones</h2><p>Registro de fills virtuales únicos; las órdenes no se suman de nuevo como operaciones.</p></div></div>{data.portfolios.map((portfolio) => <section className="performance-subsection" key={portfolio.portfolio_id}><h3>{portfolio.display_name}</h3>{portfolio.operations.length ? <div className="table-scroll"><table><thead><tr><th>Fecha</th><th>Activo</th><th>Lado</th><th>Cantidad</th><th>Precio</th><th>Comisión</th><th>Slippage</th></tr></thead><tbody>{portfolio.operations.map((operation) => <tr key={operation.operation_id}><td>{operation.session}</td><td><strong>{operation.symbol}</strong></td><td><span className={`signal-tag ${operation.side.toLowerCase()}`}>{operation.side}</span></td><td>{operation.quantity == null ? "n/d" : operation.quantity.toFixed(4)}</td><td>{money(operation.execution_price)}</td><td>{money(operation.fee)}</td><td>{money(operation.slippage_cost)}</td></tr>)}</tbody></table></div> : <div className="no-data">Aún no hay operaciones.</div>}</section>)}</section>

    <section className="panel"><div className="panel-heading"><div><h2><BarChart3 size={19} /> Evaluación separada de agentes</h2><p>La exactitud direccional se mantiene separada de los resultados financieros virtuales. Todas las métricas muestran su muestra.</p></div></div><div className="metrics performance-agent-metrics"><Metric label="Pronósticos ML" value={String(data.agents.ml_prospective.total)} icon={<Activity size={15} />} title="Pronósticos prospectivos persistidos." foot={`${data.agents.ml_prospective.evaluated} evaluados · ${data.agents.ml_prospective.pending} pendientes`} /><Metric label="Accuracy ML prospectiva" value={data.agents.ml_prospective.evaluated ? percent((data.agents.ml_prospective.accuracy ?? 0) * 100) : "Sin datos suficientes"} icon={<TrendingUp size={15} />} title="Acierto de BUY/SELL/HOLD sobre pronósticos cuyo objetivo ya fue confirmado." foot={`Muestra: ${data.agents.ml_prospective.evaluated}`} /><Metric label="Baseline mayoritaria" value={data.agents.ml_prospective.majority_baseline?.available ? percent((data.agents.ml_prospective.majority_baseline.accuracy ?? 0) * 100) : "Sin datos suficientes"} icon={<Activity size={15} />} title="Referencia de predecir siempre la clase más frecuente en la muestra evaluada." foot={data.agents.ml_prospective.majority_baseline?.always_class ? `Siempre ${data.agents.ml_prospective.majority_baseline.always_class}` : undefined} /><Metric label="Decisiones multiagente" value={String(data.agents.multiagent_prospective.total)} icon={<Database size={15} />} title="Decisiones coordinadas persistidas, sin convertirlas automáticamente en rendimiento." foot={`${data.agents.multiagent_prospective.evaluated} evaluadas · ${data.agents.multiagent_prospective.pending} pendientes`} /></div><div className="performance-agent-columns"><div><GroupTable title="ML por activo" rows={data.agents.ml_prospective.by_asset} kind="prediction" /><GroupTable title="ML por versión" rows={data.agents.ml_prospective.by_model_version || []} kind="prediction" /></div><div><GroupTable title="Backtests por activo" rows={data.agents.backtest.by_asset} kind="backtest" /><GroupTable title="Multiagente por política" rows={data.agents.multiagent_prospective.by_policy || []} kind="prediction" /></div></div>{data.agents.ml_prospective.financial_simulation && <p className="performance-note"><Info size={14} />{data.agents.ml_prospective.financial_simulation.note} Resultados financieros disponibles: {data.agents.ml_prospective.financial_simulation.evaluated_with_financial_result}; suma de retornos: {percent(data.agents.ml_prospective.financial_simulation.return_pct_sum)}.</p>}{data.agents.backtest.warnings.map((warning) => <p className="performance-warning" key={warning}><ShieldAlert size={14} />{warning}</p>)}{data.agents.ml_prospective.warnings?.map((warning) => <p className="performance-warning" key={warning}><ShieldAlert size={14} />{warning}</p>)}<div className="table-scroll"><table><thead><tr><th>Evaluación</th><th>Activo</th><th>Periodo</th><th>Muestra</th><th>Accuracy</th><th>F1 macro</th><th>Retorno virtual</th><th>PIT</th></tr></thead><tbody>{data.agents.backtest.records.map((record) => <tr key={record.evaluation_id}><td>{record.model_version}</td><td><strong>{record.symbol}</strong></td><td>{record.evaluation_period}</td><td>{record.sample_count}</td><td>{record.accuracy == null ? "n/d" : `${(record.accuracy * 100).toFixed(1)} %`}</td><td>{record.f1_macro == null ? "n/d" : `${(record.f1_macro * 100).toFixed(1)} %`}</td><td>{percent(record.return_pct)}</td><td>{record.point_in_time_safe ? "Sí" : "No demostrado"}</td></tr>)}</tbody></table></div></section>

    {data.warnings.map((warning) => <div className="performance-warning" key={warning}><ShieldAlert size={15} />{warning}</div>)}
    <p className="performance-footer-note">Actualizado {data.generated_at_utc}. Investigación exclusivamente virtual; el centro no promueve modelos, no reentrena y no ejecuta brokers.</p>
  </div>;
}
