"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  Activity, ArrowDownLeft, ArrowRight, ArrowUpRight, BarChart3, Bot,
  CheckCircle2, ChevronRight, CircleDollarSign, Clock3, Database,
  FlaskConical, GitMerge, History, Layers3, Newspaper, Pause, Play, RefreshCcw,
  ShieldCheck, TrendingUp, Wallet, Zap,
} from "lucide-react";
import AgentPanel from "./AgentPanel";
import MarketRegimePanel from "./MarketRegimePanel";
import MultiagentCoordinatorPanel from "./MultiagentCoordinatorPanel";
import NewsPanel from "./NewsPanel";
import PerformanceCenterPanel from "./PerformanceCenterPanel";
import VirtualPortfolioPanel from "./VirtualPortfolioPanel";

type Signal = { symbol: string; action: "BUY" | "SELL" | "HOLD"; reason: string; ma5: number; ma18: number; gap_pct: number };
type MarketAsset = { symbol: string; name: string; sector: string; color: string; price: number; change_pct: number; signal: Signal };
type Position = { symbol: string; name: string; quantity: number; price: number; value: number };
type Trade = { id: number; date: string; symbol: string; side: "BUY" | "SELL"; quantity: number; price: number; fee: number; reason: string };
type Decision = { id: number; date: string; symbol: string; action: "BUY" | "SELL" | "HOLD"; reason: string; gap_pct: number };
type Snapshot = { day_index: number; date: string; equity: number; cash: number };
type Metrics = {
  initial_cash: number; cash: number; available_cash: number; positions_value: number; equity: number;
  pnl: number; realized_pnl: number; unrealized_pnl: number; total_fees: number; dividend_income?: number; closed_trades: number; winning_trades: number; win_rate_pct: number; return_pct: number;
  max_drawdown_value: number; max_drawdown_pct: number; peak_equity: number;
  cost_basis: Record<string, number>; average_cost: Record<string, number>;
};
type State = {
  mode: "PAPER_ONLY"; data_source: "SYNTHETIC" | "HISTORICAL_CSV"; strategy: string; date: string;
  day: number; max_days: number; finished: boolean;
  initial_cash: number; cash: number; equity: number; pnl: number; pnl_pct: number;
  positions_value: number; realized_pnl: number; unrealized_pnl: number; total_fees: number;
  max_drawdown_pct: number; max_drawdown_value: number; metrics: Metrics;
  positions: Position[]; market: MarketAsset[]; trades: Trade[];
  decisions: Decision[]; history: Snapshot[];
};

type EvaluationPeriod = { key: "development" | "validation" | "test"; name: string; description: string; start_date: string; end_date: string };
type LabDataset = { key: "SYNTHETIC" | "HISTORICAL_CSV" | "HISTORICAL_RAW_PIT"; name: string; available: boolean; symbols: string[]; first_date?: string; last_date?: string; observations?: number; sha256?: string; raw_bars_sha256?: string; corporate_actions_sha256?: string; dataset_id?: string; dataset_version?: string; event_count?: number; as_of?: string; provider?: string; source?: string; downloaded_at_utc?: string | null; price_basis?: string; corporate_actions?: string; quantity_basis?: string; point_in_time_safe?: boolean; point_in_time_status?: string; adjustment_lookahead?: boolean; point_in_time_warning?: string | null; evaluation_periods?: EvaluationPeriod[]; stale?: boolean; stale_days?: number; notes?: string };
type LabStrategy = { key: "buy_hold" | "moving_average" | "momentum"; name: string; version: string; description: string; defaults: Record<string, number> };
type LabCatalog = { mode: "PAPER_ONLY"; datasets: LabDataset[]; strategies: LabStrategy[]; defaults: { dataset: string; strategy: string; initial_cash: number } };
type LabMetrics = Metrics & { trade_count: number; number_of_trades: number; volatility_pct: number; observations: number; history_points: number; annualization_factor: number; cash_benchmark_equity: number; cash_benchmark_return_pct: number; strategy_return_pct: number };
type LabTrade = { id: number; date: string; symbol: string; side: "BUY" | "SELL"; quantity: number; price: number; fee: number; reason: string };
type LabResult = { experiment_id: string; mode: "PAPER_ONLY"; dataset: string; data_source: string; provenance: LabDataset; symbol: string; strategy: string; strategy_name: string; strategy_version: string; strategy_description: string; parameters: Record<string, number>; start_date: string; end_date: string; evaluation_period?: string | null; initial_cash: number; fee: number; slippage_pct: number; metrics: LabMetrics; history: Snapshot[]; trades: LabTrade[]; decisions: Array<{ id: number; date: string; action: string; reason: string; observed_through: string }>; corporate_actions?: Array<{ id: string; action_type: string; ex_date: string; pay_date?: string | null }>; };
type LabConfig = { dataset: LabDataset["key"]; symbol: string; strategy: LabStrategy["key"]; period: "all" | EvaluationPeriod["key"]; start_date: string; end_date: string; initial_cash: number; params: Record<string, number> };
type VirtualOperationRecord = {
  operation_id: string;
  portfolio_id: string;
  portfolio_name: string;
  session: string;
  symbol: string;
  side: "BUY" | "SELL" | "HOLD";
  quantity: number | null;
  execution_price: number | null;
  fee: number | null;
  slippage_cost: number | null;
};
type PerformanceCenterPortfolio = {
  portfolio_id: string;
  display_name: string;
  operations?: Array<{
    operation_id: string;
    session: string;
    symbol: string;
    side: string;
    quantity: number | null;
    execution_price: number | null;
    fee: number | null;
    slippage_cost: number | null;
  }>;
};

const API = (process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000").replace(/\/$/, "");
const usd = (n: number, decimals = 2) => new Intl.NumberFormat("es-CL", { style: "currency", currency: "USD", minimumFractionDigits: decimals, maximumFractionDigits: decimals }).format(n);
const num = (n: number, precision = 2) => new Intl.NumberFormat("es-CL", { minimumFractionDigits: precision, maximumFractionDigits: precision }).format(n);
const humanDate = (d: string) => new Date(`${d}T12:00:00`).toLocaleDateString("es-CL", { day: "2-digit", month: "short", year: "numeric" });

function EquityChart({ points, benchmark = 15 }: { points: Snapshot[]; benchmark?: number }) {
  if (!points.length) return <div className="no-data">No hay observaciones para graficar.</div>;
  const width = 860, height = 245, padX = 10, padY = 20;
  const values = points.map((p) => p.equity);
  const lo = Math.min(...values, benchmark * 0.95), hi = Math.max(...values, benchmark * 1.05);
  const padding = Math.max((hi - lo) * 0.28, 0.3);
  const observedMin = Math.min(...values);
  const min = observedMin >= 0 ? Math.max(0, lo - padding) : lo - padding;
  const max = hi + padding;
  const x = (i: number) => padX + (points.length <= 1 ? 0 : i / (points.length - 1) * (width - padX * 2));
  const y = (v: number) => padY + (max - v) / (max - min) * (height - padY * 2);
  const positions = points.map((p, i) => `${x(i).toFixed(1)},${y(p.equity).toFixed(1)}`).join(" ");
  const area = `${x(0)},${height} ${positions} ${x(points.length - 1)},${height}`;
  const latest = points[points.length - 1];
  return (
    <div className="chart-wrap">
      <div className="chart-values"><span>{usd(max)}</span><span>{usd((min + max) / 2)}</span><span>{usd(min)}</span></div>
      <svg className="equity-chart" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Evolución del valor de la cartera virtual">
        <defs>
          <linearGradient id="chart-fill" x1="0" x2="0" y1="0" y2="1"><stop offset="0" stopColor="#76e8c7" stopOpacity="0.27"/><stop offset="1" stopColor="#76e8c7" stopOpacity="0"/></linearGradient>
        </defs>
        {[0, 0.5, 1].map((fraction) => <line key={fraction} x1="0" y1={padY + fraction * (height - padY * 2)} x2={width} y2={padY + fraction * (height - padY * 2)} stroke="#2a3444" strokeDasharray="4 6" />)}
        <line x1="0" x2={width} y1={y(benchmark)} y2={y(benchmark)} stroke="#65758a" strokeDasharray="6 7" strokeOpacity="0.85"/>
        <polygon points={area} fill="url(#chart-fill)" />
        <polyline points={positions} fill="none" stroke="#78edca" strokeWidth="3.25" strokeLinecap="round" strokeLinejoin="round" vectorEffect="non-scaling-stroke" />
        <circle cx={x(points.length - 1)} cy={y(latest.equity)} r="5" fill="#78edca" stroke="#17212e" strokeWidth="3"/>
      </svg>
      <div className="chart-dates"><span>{humanDate(points[0].date)}</span><span>{humanDate(latest.date)}</span></div>
    </div>
  );
}

function SignalTag({ signal }: { signal: "BUY" | "SELL" | "HOLD" }) {
  const labels = { BUY: "COMPRA", SELL: "VENTA", HOLD: "ESPERA" };
  return <span className={`signal-tag ${signal.toLowerCase()}`}>{labels[signal]}</span>;
}

function StrategyLab({
  catalog, config, result, comparison, busy, onConfigChange, onRun, onCompare,
}: {
  catalog: LabCatalog | null;
  config: LabConfig;
  result: LabResult | null;
  comparison: LabResult[];
  busy: boolean;
  onConfigChange: (next: Partial<LabConfig>) => void;
  onRun: () => void;
  onCompare: () => void;
}) {
  if (!catalog) return <div className="empty-loading"><span className="spinner"/> Cargando configuración del laboratorio…</div>;
  const dataset = catalog.datasets.find((item) => item.key === config.dataset) || catalog.datasets[0];
  const strategy = catalog.strategies.find((item) => item.key === config.strategy) || catalog.strategies[0];
  if (!dataset || !strategy) return <div className="no-data padded">El catálogo del laboratorio no contiene datasets o estrategias.</div>;
  const parameterLabels: Record<string, string> = {
    short_window: "Media corta (días)", long_window: "Media larga (días)", window: "Ventana (días)",
    buy_threshold_pct: "Umbral de compra (%)", sell_threshold_pct: "Umbral de venta (%)",
  };
  const signedUsd = (value: number) => `${value >= 0 ? "+" : "−"}${usd(Math.abs(value))}`;
  const updatedLabel = dataset.key === "HISTORICAL_CSV"
    ? `${dataset.provider || "Proveedor no declarado"} · hasta ${dataset.last_date || "fecha desconocida"}${dataset.downloaded_at_utc ? ` · importado ${dataset.downloaded_at_utc.slice(0, 10)}` : ""}`
    : dataset.key === "HISTORICAL_RAW_PIT"
      ? `${dataset.provider || "Proveedor no declarado"} · raw hasta ${dataset.last_date || "fecha desconocida"} · as_of ${dataset.as_of || "n/d"}`
      : "Generador local determinista · semilla 42";
  return <div className="lab-layout">
    <section className="panel lab-config">
      <div className="panel-heading"><div><h2><FlaskConical size={20}/> Configuración del experimento</h2><p>Cada ejecución recibe un ID y queda aislada del simulador principal.</p></div><span className="dark-tag">PAPER ONLY</span></div>
      <div className="lab-form">
        <label>Dataset<select value={config.dataset} onChange={(event) => { const next = event.target.value as LabConfig["dataset"]; const available = catalog.datasets.find((item) => item.key === next); onConfigChange({ dataset: next, symbol: available?.symbols[0] || "" }); }}>{catalog.datasets.map((item) => <option key={item.key} value={item.key} disabled={!item.available}>{item.name}{item.available ? "" : " (no disponible)"}</option>)}</select></label>
        <label>Símbolo<select value={config.symbol} onChange={(event) => onConfigChange({ symbol: event.target.value })}>{dataset.symbols.map((symbol) => <option key={symbol} value={symbol}>{symbol}</option>)}</select></label>
        <label>Próxima ejecución · estrategia<select value={config.strategy} onChange={(event) => { const next = event.target.value as LabConfig["strategy"]; const selected = catalog.strategies.find((item) => item.key === next); onConfigChange({ strategy: next, params: selected?.defaults || {} }); }}>{catalog.strategies.map((item) => <option key={item.key} value={item.key}>{item.name}</option>)}</select></label>
        <label>Periodo de evaluación<select value={config.period} onChange={(event) => { const next = event.target.value as LabConfig["period"]; onConfigChange({ period: next, start_date: "", end_date: "" }); }}><option value="all">Periodo completo</option>{(dataset.evaluation_periods || []).map((period) => <option key={period.key} value={period.key}>{period.name} · {period.start_date} — {period.end_date}</option>)}</select></label>
        <label>Capital virtual<input type="number" min="1" step="100" value={config.initial_cash} onChange={(event) => onConfigChange({ initial_cash: Number(event.target.value) })}/></label>
        <label>Desde (opcional)<input type="date" disabled={config.period !== "all"} value={config.start_date} min={dataset.first_date} max={dataset.last_date} onChange={(event) => onConfigChange({ start_date: event.target.value })}/></label>
        <label>Hasta (opcional)<input type="date" disabled={config.period !== "all"} value={config.end_date} min={dataset.first_date} max={dataset.last_date} onChange={(event) => onConfigChange({ end_date: event.target.value })}/></label>
      </div>
      <div className="lab-strategy-note"><strong>{strategy.name} v{strategy.version}</strong><span>{strategy.description}</span><small>{dataset.name} · {dataset.observations ? `${dataset.observations} observaciones disponibles` : "procedencia pendiente"}</small><small>{updatedLabel}</small>{config.period !== "all" && <small>Ventana fija OOS: no se solapa con los otros periodos y no usa sus resultados para seleccionar parámetros.</small>}{dataset.key !== "SYNTHETIC" && dataset.point_in_time_safe === false && <small className="negative">{dataset.point_in_time_warning || "Esta fuente no demuestra integridad point-in-time completa."}</small>}{dataset.stale && <small className="negative">Dataset desactualizado ({dataset.stale_days} días desde la última fecha); no se han inventado precios recientes.</small>}</div>
      {Object.keys(strategy.defaults).length > 0 && <div className="lab-parameters"><h3>Parámetros</h3>{Object.entries(strategy.defaults).map(([key, defaultValue]) => <label key={key}>{parameterLabels[key] || key}<input type="number" step="0.1" value={config.params[key] ?? defaultValue} onChange={(event) => onConfigChange({ params: { ...config.params, [key]: Number(event.target.value) } })}/></label>)}</div>}
      <div className="bot-controls lab-actions"><button className="btn btn-accent" disabled={busy || !dataset.available} onClick={onRun}><Play size={16}/> Ejecutar experimento</button><button className="btn btn-muted" disabled={busy || !dataset.available} onClick={onCompare}><BarChart3 size={16}/> Comparar estrategias</button></div>
      {busy && <div className="lab-running"><span className="spinner"/> Ejecutando simulaciones virtuales…</div>}
    </section>
    {result && <>
      <section className="panel lab-result-head"><div className="panel-heading"><div><h2><CheckCircle2 size={20}/> Resultado visualizado: {result.strategy_name}</h2><p>ID: <code>{result.experiment_id}</code> · {humanDate(result.start_date)} — {humanDate(result.end_date)}</p></div><span className="dark-tag">{result.provenance.provider || "Dataset local"}</span></div><div className="metrics lab-metrics">
        <div className="metric primary"><div className="metric-label"><Wallet size={16}/> Patrimonio final</div><div className="metric-value">{usd(result.metrics.equity)}</div><div className="metric-foot"><span className="chip outline">Inicial: {usd(result.initial_cash)}</span></div></div>
        <div className="metric"><div className="metric-label"><TrendingUp size={16}/> Rentabilidad</div><div className={`metric-value ${result.metrics.return_pct >= 0 ? "positive" : "negative"}`}>{result.metrics.return_pct >= 0 ? "+" : "−"}{num(Math.abs(result.metrics.return_pct))} %</div><div className="metric-foot muted">Benchmark efectivo: 0 %</div></div>
        <div className="metric"><div className="metric-label"><ArrowUpRight size={16}/> Resultado realizado</div><div className={`metric-value ${result.metrics.realized_pnl >= 0 ? "positive" : "negative"}`}>{signedUsd(result.metrics.realized_pnl)}</div><div className="metric-foot muted">{result.metrics.closed_trades} cierres</div></div>
        <div className="metric"><div className="metric-label"><ArrowDownLeft size={16}/> Drawdown máximo</div><div className="metric-value negative">−{num(result.metrics.max_drawdown_pct)} %</div><div className="metric-foot muted">{usd(result.metrics.max_drawdown_value)} desde el pico</div></div>
        <div className="metric"><div className="metric-label"><CircleDollarSign size={16}/> Comisiones</div><div className="metric-value negative">{usd(result.metrics.total_fees)}</div><div className="metric-foot muted">Deslizamiento: {num(result.slippage_pct, 3)} %</div></div>
        <div className="metric"><div className="metric-label"><CircleDollarSign size={16}/> Dividendos</div><div className="metric-value positive">{usd(result.metrics.dividend_income ?? 0)}</div><div className="metric-foot muted">Eventos aplicados: {result.corporate_actions?.length ?? 0}</div></div>
        <div className="metric"><div className="metric-label"><Activity size={16}/> Volatilidad anualizada</div><div className="metric-value">{num(result.metrics.volatility_pct)} %</div><div className="metric-foot muted">Factor: {result.metrics.annualization_factor} sesiones/año</div></div>
        <div className="metric"><div className="metric-label"><History size={16}/> Operaciones</div><div className="metric-value">{result.metrics.trade_count}</div><div className="metric-foot muted">Win rate: {num(result.metrics.win_rate_pct)} %</div></div>
        <div className="metric"><div className="metric-label"><Database size={16}/> No realizado</div><div className={`metric-value ${result.metrics.unrealized_pnl >= 0 ? "positive" : "negative"}`}>{signedUsd(result.metrics.unrealized_pnl)}</div><div className="metric-foot muted">Liquidación al cierre</div></div>
      </div><div className="lab-stat-strip"><span>Observaciones efectivas<strong>{result.metrics.observations}</strong></span><span>Factor de anualización<strong>{result.metrics.annualization_factor} sesiones/año</strong></span><span>Volatilidad calculada<strong>{num(result.metrics.volatility_pct)} % anualizada</strong></span></div></section>
      <section className="panel chart-panel lab-chart"><div className="panel-heading"><div><h2>Curva del experimento</h2><p>Equity virtual frente al capital inicial constante.</p></div><span className="dark-tag"><span className="legend-dot"/> {result.strategy_name}</span></div><EquityChart points={result.history} benchmark={result.initial_cash}/></section>
      <section className="panel lab-audit"><div className="panel-heading"><div><h2><ShieldCheck size={19}/> Trazabilidad</h2><p>Dataset: {result.provenance.source || "fuente local"} · SHA-256: {result.provenance.sha256 || "n/a"}</p></div><span className="dark-tag">{result.trades.length} órdenes</span></div>{result.trades.length ? <div className="table-scroll"><table><thead><tr><th>Fecha</th><th>Acción</th><th>Cantidad</th><th>Precio</th><th>Comisión</th><th>Motivo</th></tr></thead><tbody>{result.trades.map((trade) => <tr key={trade.id}><td>{humanDate(trade.date)}</td><td><SignalTag signal={trade.side}/></td><td>{num(trade.quantity, 4)}</td><td>{usd(trade.price)}</td><td>{usd(trade.fee)}</td><td>{trade.reason}</td></tr>)}</tbody></table></div> : <div className="no-data">La estrategia no generó órdenes en el periodo seleccionado.</div>}</section>
    </>}
    {comparison.length > 0 && <section className="panel lab-comparison"><div className="panel-heading"><div><h2><BarChart3 size={19}/> Comparador</h2><p>Mismo dataset, periodo, capital, comisión y deslizamiento para cada estrategia. La fila resaltada coincide con el resultado visualizado.</p></div><span className="dark-tag">{comparison.length} estrategias</span></div><div className="table-scroll"><table><thead><tr><th>Estrategia</th><th>Equity</th><th>Rentabilidad</th><th>Benchmark efectivo</th><th>Drawdown</th><th>Volatilidad</th><th>Operaciones</th><th>Win rate</th></tr></thead><tbody>{comparison.map((item) => <tr className={item.experiment_id === result?.experiment_id ? "comparison-active" : ""} key={item.experiment_id}><td><strong>{item.strategy_name}</strong></td><td>{usd(item.metrics.equity)}</td><td className={item.metrics.return_pct >= 0 ? "positive" : "negative"}>{item.metrics.return_pct >= 0 ? "+" : "−"}{num(Math.abs(item.metrics.return_pct))} %</td><td>{num(item.metrics.cash_benchmark_return_pct)} %</td><td className="negative">−{num(item.metrics.max_drawdown_pct)} %</td><td>{num(item.metrics.volatility_pct)} %</td><td>{item.metrics.trade_count}</td><td>{num(item.metrics.win_rate_pct)} %</td></tr>)}</tbody></table></div></section>}
    {!result && comparison.length === 0 && <div className="no-data padded">Configura un experimento para comenzar. El laboratorio no modifica la simulación principal.</div>}
  </div>;
}

export default function Dashboard() {
  const [data, setData] = useState<State | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [auto, setAuto] = useState(false);
  const [tab, setTab] = useState<"dashboard" | "trades" | "about" | "lab" | "agents" | "news" | "market" | "coordinator" | "portfolios" | "performance">("dashboard");
  const [labCatalog, setLabCatalog] = useState<LabCatalog | null>(null);
  const [labResult, setLabResult] = useState<LabResult | null>(null);
  const [labComparison, setLabComparison] = useState<LabResult[]>([]);
  const [labBusy, setLabBusy] = useState(false);
  const [labConfig, setLabConfig] = useState<LabConfig>({ dataset: "SYNTHETIC", symbol: "NUBE", strategy: "moving_average", period: "all", start_date: "", end_date: "", initial_cash: 15, params: { short_window: 5, long_window: 18, buy_threshold_pct: 1.4, sell_threshold_pct: -1.2 } });
  const [virtualOps, setVirtualOps] = useState<VirtualOperationRecord[]>([]);
  const [virtualOpsLoading, setVirtualOpsLoading] = useState(false);
  const [virtualOpsError, setVirtualOpsError] = useState("");
  const [portfolioFilter, setPortfolioFilter] = useState<"ALL" | "ML_ONLY" | "MULTIAGENT_PARTIAL" | "MULTIAGENT_STRICT">("ALL");
  const busyRef = useRef(false);

  const refresh = useCallback(async () => {
    try {
      const response = await fetch(`${API}/api/state`, { cache: "no-store" });
      if (!response.ok) throw new Error("La API no respondió correctamente.");
      setData(await response.json());
      setError("");
    } catch {
      setError("No se pudo conectar con Python. Inicia el backend en http://127.0.0.1:8000.");
    }
  }, []);

  const act = useCallback(async (endpoint: string, body?: object) => {
    if (busyRef.current) return;
    busyRef.current = true;
    setBusy(true);
    try {
      const response = await fetch(`${API}/api/${endpoint}`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body || {}),
      });
      if (!response.ok) throw new Error(response.status === 409 ? "La simulación llegó al último día." : "No se pudo ejecutar la operación.");
      const updated: State = await response.json();
      setData(updated);
      setError("");
      if (updated.finished) setAuto(false);
    } catch (e) {
      setAuto(false);
      setError(e instanceof Error ? e.message : "Error inesperado");
    } finally {
      busyRef.current = false;
      setBusy(false);
    }
  }, []);

  const loadLabCatalog = useCallback(async () => {
    try {
      const response = await fetch(`${API}/api/lab/catalog`, { cache: "no-store" });
      if (!response.ok) throw new Error("No se pudo cargar el catálogo del laboratorio.");
      const catalog: LabCatalog = await response.json();
      setLabCatalog(catalog);
      const defaultDataset = catalog.datasets.find((item) => item.key === labConfig.dataset && item.available) || catalog.datasets.find((item) => item.available);
      const defaultStrategy = catalog.strategies.find((item) => item.key === labConfig.strategy) || catalog.strategies[0];
      if (defaultDataset && defaultStrategy) setLabConfig((current) => ({ ...current, dataset: defaultDataset.key, symbol: defaultDataset.symbols[0] || current.symbol, strategy: defaultStrategy.key, params: current.params || defaultStrategy.defaults }));
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "No se pudo cargar el laboratorio.");
    }
  }, [labConfig.dataset, labConfig.strategy]);

  const runLab = useCallback(async (compare = false) => {
    if (labBusy) return;
    setLabBusy(true);
    try {
      const payload = { dataset: labConfig.dataset, symbol: labConfig.symbol, period: labConfig.period, start_date: labConfig.period === "all" ? (labConfig.start_date || undefined) : undefined, end_date: labConfig.period === "all" ? (labConfig.end_date || undefined) : undefined, initial_cash: labConfig.initial_cash, params: labConfig.params };
      const response = await fetch(`${API}/api/lab/${compare ? "compare" : "run"}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
      if (!response.ok) { const detail = await response.json().catch(() => ({})); throw new Error(detail.detail || "No se pudo ejecutar el experimento."); }
      if (compare) {
        const body: { experiments: LabResult[] } = await response.json();
        setLabComparison(body.experiments);
        setLabResult(body.experiments.find((experiment) => experiment.strategy === labConfig.strategy) || body.experiments[0] || null);
      } else {
        setLabResult(await response.json());
        setLabComparison([]);
      }
      setError("");
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Error ejecutando el laboratorio.");
    } finally {
      setLabBusy(false);
    }
  }, [labBusy, labConfig]);

  const loadVirtualOps = useCallback(async () => {
    setVirtualOpsLoading(true);
    try {
      const response = await fetch(`${API}/api/performance/center`, { cache: "no-store" });
      if (!response.ok) throw new Error("No se pudieron cargar las operaciones de las carteras virtuales.");
      const body = await response.json() as { portfolios?: PerformanceCenterPortfolio[] };
      const flattened: VirtualOperationRecord[] = (body.portfolios || []).flatMap((portfolio) =>
        (portfolio.operations || []).map((op) => {
          const upperSide = String(op.side || "HOLD").toUpperCase();
          const side: "BUY" | "SELL" | "HOLD" = upperSide === "BUY" || upperSide === "SELL" ? upperSide : "HOLD";
          return {
            operation_id: op.operation_id,
            portfolio_id: portfolio.portfolio_id,
            portfolio_name: portfolio.display_name,
            session: op.session,
            symbol: op.symbol,
            side,
            quantity: op.quantity,
            execution_price: op.execution_price,
            fee: op.fee,
            slippage_cost: op.slippage_cost,
          };
        }),
      );
      flattened.sort((a, b) =>
        b.session.localeCompare(a.session)
        || a.portfolio_name.localeCompare(b.portfolio_name)
        || a.symbol.localeCompare(b.symbol)
        || a.operation_id.localeCompare(b.operation_id),
      );
      setVirtualOps(flattened);
      setVirtualOpsError("");
    } catch (cause) {
      setVirtualOpsError(cause instanceof Error ? cause.message : "No se pudieron cargar las operaciones virtuales.");
    } finally {
      setVirtualOpsLoading(false);
    }
  }, []);

  useEffect(() => { void refresh(); }, [refresh]);
  useEffect(() => { if (tab === "lab" && !labCatalog) void loadLabCatalog(); }, [tab, labCatalog, loadLabCatalog]);
  useEffect(() => { if (tab === "trades") void loadVirtualOps(); }, [tab, loadVirtualOps]);
  useEffect(() => {
    if (!auto) return;
    const timer = window.setInterval(() => { void act("step"); }, 2000);
    return () => window.clearInterval(timer);
  }, [auto, act]);

  const profit = (data?.pnl ?? 0) >= 0;
  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand"><div className="brand-mark"><Bot size={23}/></div><div><div className="brand-name">QuantLab <span>AI</span></div><div className="brand-sub">Autonomous research lab</div></div></div>
        <div className="nav-heading">ESPACIO DE TRABAJO</div>
        <nav className="side-nav" aria-label="Navegación principal">
          <button className={tab === "dashboard" ? "selected" : ""} onClick={() => setTab("dashboard")}><BarChart3 size={18}/> Vista general <ChevronRight size={16} className="nav-arrow"/></button>
          <button className={tab === "trades" ? "selected" : ""} onClick={() => setTab("trades")}><History size={18}/> Operaciones <ChevronRight size={16} className="nav-arrow"/></button>
          <button className={tab === "lab" ? "selected" : ""} onClick={() => setTab("lab")}><FlaskConical size={18}/> Laboratorio <ChevronRight size={16} className="nav-arrow"/></button>
          <button className={tab === "agents" ? "selected" : ""} onClick={() => setTab("agents")}><Bot size={18}/> Agentes de IA <ChevronRight size={16} className="nav-arrow"/></button>
          <button className={tab === "news" ? "selected" : ""} onClick={() => setTab("news")}><Newspaper size={18}/> Observatorio de noticias <ChevronRight size={16} className="nav-arrow"/></button>
          <button className={tab === "market" ? "selected" : ""} onClick={() => setTab("market")}><Activity size={18}/> Agente de mercado <ChevronRight size={16} className="nav-arrow"/></button>
          <button className={tab === "coordinator" ? "selected" : ""} onClick={() => setTab("coordinator")}><GitMerge size={18}/> Centro Multiagente <ChevronRight size={16} className="nav-arrow"/></button>
          <button className={tab === "portfolios" ? "selected" : ""} onClick={() => setTab("portfolios")}><Wallet size={18}/> Centro de carteras <ChevronRight size={16} className="nav-arrow"/></button>
          <button className={tab === "performance" ? "selected" : ""} onClick={() => setTab("performance")}><BarChart3 size={18}/> Rendimiento <ChevronRight size={16} className="nav-arrow"/></button>
          <button className={tab === "about" ? "selected" : ""} onClick={() => setTab("about")}><Layers3 size={18}/> Metodología <ChevronRight size={16} className="nav-arrow"/></button>
        </nav>
        <div className="sidebar-bottom">
          <div className="demo-card"><FlaskConical size={19}/><strong>Entorno seguro</strong><span>Capital 100 % virtual. No hay conexión a cuentas ni plataformas de inversión.</span></div>
          <div className="version"><span className="status-dot"/> Motor local · v0.8.2</div>
        </div>
      </aside>
      <main className="main-area">
        <header className="topbar"><div className="breadcrumbs">Workspace <span>/</span> <b>{tab === "dashboard" ? "Dashboard" : tab === "trades" ? "Operaciones" : tab === "lab" ? "Laboratorio" : tab === "agents" ? "Agentes de IA" : tab === "news" ? "Observatorio de noticias" : tab === "market" ? "Agente de mercado" : tab === "coordinator" ? "Centro Multiagente" : tab === "portfolios" ? "Centro de carteras" : tab === "performance" ? "Rendimiento" : "Metodología"}</b></div><div className="top-meta"><span className="small-badge"><span className="status-dot"/> PAPER TRADING</span><span className="avatar">AI</span></div></header>
        <div className="main-content">
          <div className="page-head"><div><div className="eyebrow"><span className="eyebrow-line"/> QUANTLAB AI · EXPERIMENTO 001</div><h1>{tab === "dashboard" ? "Centro de operaciones" : tab === "trades" ? "Registro de operaciones" : tab === "lab" ? "Laboratorio de Estrategias" : tab === "agents" ? "Agentes de IA" : tab === "news" ? "Observatorio de noticias" : tab === "market" ? "Agente de mercado" : tab === "coordinator" ? "Centro Multiagente" : tab === "portfolios" ? "Centro de carteras virtuales" : tab === "performance" ? "Centro de rendimiento" : "Cómo decide el motor"}</h1><p>{tab === "trades" ? "Operaciones confirmadas de las carteras virtuales autónomas (virtual_operations) e historial legacy separado." : tab === "lab" ? "Backtesting reproducible con capital virtual · estrategias transparentes, sin IA entrenada." : tab === "agents" ? "Modelos locales, validación cronológica y simulaciones exclusivamente virtuales." : tab === "news" ? "Fuentes oficiales, trazabilidad temporal y análisis textual experimental." : tab === "market" ? "Condiciones estadísticas del universo observado, sin predicción de precios ni órdenes." : tab === "coordinator" ? "Alineación temporal y política conservadora de tres agentes, sin ejecutar operaciones." : tab === "portfolios" ? "Tres carteras separadas, persistentes y auditables, exclusivamente con capital virtual." : tab === "performance" ? "Métricas reproducibles desde los ledgers virtuales, evaluaciones prospectivas y backtests existentes." : `Simulación autónoma con $15 virtuales · ${data?.data_source === "HISTORICAL_CSV" ? "Precios históricos reales importados (no cotizaciones en vivo)." : "Datos sintéticos, no cotizaciones reales."}`}</p></div><span className="date-chip"><Clock3 size={15}/>{data ? humanDate(data.date) : "Sin datos"}</span></div>
          {error && <div className="alert"><Activity size={17}/>{error}<button onClick={() => void refresh()}>Reintentar</button></div>}
          {!data ? <div className="empty-loading"><span className="spinner"/> Esperando conexión al motor Python…</div> : <>
            {tab === "dashboard" && <>
              <div className="metrics">
                <div className="metric primary"><div className="metric-label"><Wallet size={16}/> Valor total virtual</div><div className="metric-value">{usd(data.equity)}</div><div className="metric-foot"><span className="chip outline">Capital inicial: {usd(data.initial_cash)}</span></div></div>
                <div className="metric"><div className="metric-label"><TrendingUp size={16}/> Resultado acumulado</div><div className={`metric-value ${profit ? "positive" : "negative"}`}>{data.pnl >= 0 ? "+" : "−"}{usd(Math.abs(data.pnl))}</div><div className="metric-foot"><span className={`trend-chip ${profit ? "green" : "red"}`}>{profit ? <ArrowUpRight size={15}/> : <ArrowDownLeft size={15}/>} {data.pnl_pct > 0 ? "+" : ""}{num(data.pnl_pct)} %</span> Desde el inicio</div></div>
                <div className="metric"><div className="metric-label"><CircleDollarSign size={16}/> Efectivo disponible</div><div className="metric-value">{usd(data.cash)}</div><div className="metric-foot muted">No comprometido en posiciones</div></div>
                <div className="metric"><div className="metric-label"><Activity size={16}/> Progreso</div><div className="metric-value">{data.day} <span className="value-suffix">/ {data.max_days} días</span></div><div className="progress-line"><div style={{ width: `${100 * data.day / data.max_days}%` }}/></div></div>
              </div>
              <section className="panel"><div className="panel-heading"><div><h2><CircleDollarSign size={19}/> Métricas contables</h2><p>Calculadas desde el ledger virtual, con comisiones y deslizamiento incluidos una sola vez.</p></div><span className="dark-tag"><span className="legend-dot"/> Ledger</span></div><div className="metrics">
                <div className="metric primary"><div className="metric-label"><Wallet size={16}/> Capital disponible</div><div className="metric-value">{usd(data.metrics.cash)}</div><div className="metric-foot muted">Efectivo no comprometido</div></div>
                <div className="metric"><div className="metric-label"><TrendingUp size={16}/> Patrimonio total</div><div className="metric-value">{usd(data.metrics.equity)}</div><div className="metric-foot muted">Efectivo + posiciones</div></div>
                <div className="metric"><div className="metric-label"><ArrowUpRight size={16}/> Resultado realizado</div><div className={`metric-value ${data.metrics.realized_pnl >= 0 ? "positive" : "negative"}`}>{data.metrics.realized_pnl >= 0 ? "+" : "−"}{usd(Math.abs(data.metrics.realized_pnl))}</div><div className="metric-foot muted">Ventas cerradas</div></div>
                <div className="metric"><div className="metric-label"><Activity size={16}/> Resultado no realizado</div><div className={`metric-value ${data.metrics.unrealized_pnl >= 0 ? "positive" : "negative"}`}>{data.metrics.unrealized_pnl >= 0 ? "+" : "−"}{usd(Math.abs(data.metrics.unrealized_pnl))}</div><div className="metric-foot muted">Posiciones abiertas</div></div>
                <div className="metric"><div className="metric-label"><CircleDollarSign size={16}/> Comisiones</div><div className="metric-value negative">{usd(data.metrics.total_fees)}</div><div className="metric-foot muted">Acumuladas en el ledger</div></div>
                <div className="metric"><div className="metric-label"><TrendingUp size={16}/> Rentabilidad</div><div className={`metric-value ${data.metrics.return_pct >= 0 ? "positive" : "negative"}`}>{data.metrics.return_pct >= 0 ? "+" : "−"}{num(Math.abs(data.metrics.return_pct))} <span className="value-suffix">%</span></div><div className="metric-foot muted">Respecto al capital inicial</div></div>
                <div className="metric"><div className="metric-label"><ArrowDownLeft size={16}/> Drawdown máximo</div><div className="metric-value negative">{data.metrics.max_drawdown_pct > 0 ? "−" : ""}{num(data.metrics.max_drawdown_pct)} <span className="value-suffix">%</span></div><div className="metric-foot muted">Caída desde el máximo histórico</div></div>
              </div></section>
              <div className="main-grid">
                <section className="panel chart-panel"><div className="panel-heading"><div><h2>Rendimiento de la cartera</h2><p>Valor del portafolio a lo largo de la simulación</p></div><span className="dark-tag"><span className="legend-dot"/> Equity (USD)</span></div><EquityChart points={data.history}/></section>
                <section className="panel bot-panel"><div className="panel-heading"><div><h2><Bot size={20}/> Motor automático</h2><p>Controla el tiempo simulado</p></div><span className="engine-status"><span/> {auto ? "EJECUTANDO" : data.finished ? "FINALIZADO" : "LISTO"}</span></div>
                  <div className="bot-visual"><div className="rings ring-1"/><div className="rings ring-2"/><div className="bot-circle"><Bot size={38}/></div></div>
                  <p className="bot-description">Cada avance calcula señales, aplica límites y registra decisiones. No utiliza dinero real.</p>
                  <div className="bot-controls"><button className="btn btn-accent" disabled={busy || data.finished} onClick={() => { if (auto) { setAuto(false); } else { setAuto(true); } }}>{auto ? <Pause size={17}/> : <Play size={17}/>} {auto ? "Pausar agente" : "Iniciar agente"}</button><button className="btn btn-muted" disabled={busy || auto || data.finished} onClick={() => void act("step")}><ArrowRight size={17}/> 1 día</button><button className="btn btn-muted" disabled={busy || auto || data.finished} onClick={() => void act("run", { steps: 10 })}><Zap size={17}/> +10 días</button></div>
                  <div className="bot-foot"><ShieldCheck size={16}/> El modo automático funciona mientras esta página esté abierta.</div>
                </section>
              </div>
              <div className="bottom-grid">
                <section className="panel"><div className="panel-heading"><div><h2>Mercado de simulación</h2><p>{data.data_source === "HISTORICAL_CSV" ? "Acciones reales · Precios históricos, no en vivo" : "Activos completamente ficticios"}</p></div><span className="dark-tag">3 activos</span></div><div className="market-list">{data.market.map((m) => <div className="market-row" key={m.symbol}><div className="symbol-logo" style={{ color: m.color, background: `${m.color}17` }}>{m.symbol.slice(0, 1)}</div><div className="market-company"><strong>{m.name}</strong><span>{m.symbol} · {m.sector}</span></div><div className="market-price"><strong>{usd(m.price)}</strong><span className={m.change_pct >= 0 ? "positive" : "negative"}>{m.change_pct > 0 ? "+" : ""}{num(m.change_pct)} %</span></div><SignalTag signal={m.signal.action}/></div>)}</div></section>
                <section className="panel"><div className="panel-heading"><div><h2>Últimas decisiones</h2><p>Razonamiento del motor, por activo</p></div><button className="panel-link" onClick={() => setTab("trades")}>Ver operaciones <ArrowRight size={15}/></button></div><div className="decision-list">{data.decisions.length ? data.decisions.slice(0, 5).map((d) => <div className="decision-row" key={d.id}><span className="decision-symbol">{d.symbol}</span><span className="decision-text">{d.reason}</span><SignalTag signal={d.action}/></div>) : <div className="no-data">Avanza un día para que el motor registre sus primeras decisiones.</div>}</div></section>
              </div>
            </>}
            {tab === "lab" && <StrategyLab catalog={labCatalog} config={labConfig} result={labResult} comparison={labComparison} busy={labBusy} onConfigChange={(next) => setLabConfig((current) => ({ ...current, ...next }))} onRun={() => void runLab()} onCompare={() => void runLab(true)} />}
            {tab === "agents" && <AgentPanel api={API} />}
            {tab === "news" && <NewsPanel api={API} />}
            {tab === "market" && <MarketRegimePanel api={API} />}
            {tab === "coordinator" && <MultiagentCoordinatorPanel api={API} />}
            {tab === "portfolios" && <VirtualPortfolioPanel api={API} />}
            {tab === "performance" && <PerformanceCenterPanel api={API} />}
            {tab === "trades" && (() => {
              const filteredVirtualOps = portfolioFilter === "ALL"
                ? virtualOps
                : virtualOps.filter((op) => op.portfolio_name === portfolioFilter);
              const filterOptions: Array<{ key: "ALL" | "ML_ONLY" | "MULTIAGENT_PARTIAL" | "MULTIAGENT_STRICT"; label: string }> = [
                { key: "ALL", label: `Todas (${virtualOps.length})` },
                { key: "ML_ONLY", label: `ML_ONLY (${virtualOps.filter((op) => op.portfolio_name === "ML_ONLY").length})` },
                { key: "MULTIAGENT_PARTIAL", label: `MULTIAGENT_PARTIAL (${virtualOps.filter((op) => op.portfolio_name === "MULTIAGENT_PARTIAL").length})` },
                { key: "MULTIAGENT_STRICT", label: `MULTIAGENT_STRICT (${virtualOps.filter((op) => op.portfolio_name === "MULTIAGENT_STRICT").length})` },
              ];
              return <div className="coordinator-layout">
                <section className="panel records-panel">
                  <div className="panel-heading">
                    <div>
                      <h2><Wallet size={19}/> Operaciones confirmadas · Carteras virtuales autónomas</h2>
                      <p>Fills confirmados desde <code>virtual_operations</code> (<code>virtual-portfolios.sqlite3</code>), sin duplicar órdenes pendientes.</p>
                    </div>
                    <span className="dark-tag">{filteredVirtualOps.length} operaciones confirmadas</span>
                  </div>
                  <div className="coordinator-actions">
                    {filterOptions.map((option) => (
                      <button
                        key={option.key}
                        className={`btn ${portfolioFilter === option.key ? "btn-accent" : "btn-muted"}`}
                        onClick={() => setPortfolioFilter(option.key)}
                      >
                        {option.label}
                      </button>
                    ))}
                    <button className="btn btn-muted" disabled={virtualOpsLoading} onClick={() => void loadVirtualOps()}>
                      <RefreshCcw size={15}/> Actualizar
                    </button>
                  </div>
                  {virtualOpsError && <div className="alert"><Activity size={17}/>{virtualOpsError}</div>}
                  {virtualOpsLoading && !virtualOps.length ? (
                    <div className="empty-loading"><span className="spinner"/> Cargando operaciones confirmadas…</div>
                  ) : filteredVirtualOps.length ? (
                    <div className="table-scroll">
                      <table>
                        <thead>
                          <tr>
                            <th>Fecha</th>
                            <th>Cartera</th>
                            <th>Activo</th>
                            <th>Acción</th>
                            <th>Cantidad</th>
                            <th>Precio ejecución</th>
                            <th>Comisión</th>
                            <th>Slippage</th>
                          </tr>
                        </thead>
                        <tbody>
                          {filteredVirtualOps.map((op) => (
                            <tr key={op.operation_id}>
                              <td>{humanDate(op.session)}</td>
                              <td><span className="chip outline">{op.portfolio_name}</span></td>
                              <td><strong>{op.symbol}</strong></td>
                              <td><SignalTag signal={op.side}/></td>
                              <td>{op.quantity == null ? "n/d" : num(op.quantity, 4)}</td>
                              <td>{op.execution_price == null ? "n/d" : usd(op.execution_price)}</td>
                              <td>{op.fee == null ? "n/d" : usd(op.fee)}</td>
                              <td>{op.slippage_cost == null ? "n/d" : usd(op.slippage_cost, 4)}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  ) : (
                    <div className="no-data padded">
                      {portfolioFilter === "ALL"
                        ? "Aún no hay operaciones confirmadas en las carteras virtuales autónomas."
                        : `Sin operaciones confirmadas para la cartera ${portfolioFilter}.`}
                    </div>
                  )}
                  <div className="records-foot">
                    <div className="bot-controls">
                      <button className="btn btn-muted" onClick={() => setTab("portfolios")}><Wallet size={16}/> Ir a Centro de carteras</button>
                      <button className="btn btn-muted" onClick={() => setTab("dashboard")}><ArrowRight size={16}/> Volver al panel</button>
                    </div>
                  </div>
                </section>
                <section className="panel">
                  <div className="panel-heading">
                    <div>
                      <h2><History size={19}/> Historial legacy · Simulador v0.1 / v0.2</h2>
                      <p>Operaciones del simulador manual clásico (<code>/api/state</code>), independientes del ledger de carteras virtuales autónomas.</p>
                    </div>
                    <span className="dark-tag">{data.trades.length} registros legacy</span>
                  </div>
                  {data.trades.length ? (
                    <div className="table-scroll">
                      <table>
                        <thead>
                          <tr>
                            <th>Fecha</th>
                            <th>Activo</th>
                            <th>Acción</th>
                            <th>Cantidad</th>
                            <th>Precio</th>
                            <th>Comisión</th>
                            <th>Motivo</th>
                          </tr>
                        </thead>
                        <tbody>
                          {data.trades.map((t) => (
                            <tr key={t.id}>
                              <td>{humanDate(t.date)}</td>
                              <td><strong>{t.symbol}</strong></td>
                              <td><SignalTag signal={t.side}/></td>
                              <td>{num(t.quantity, 4)}</td>
                              <td>{usd(t.price)}</td>
                              <td>{usd(t.fee)}</td>
                              <td>{t.reason}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  ) : (
                    <div className="no-data">Sin operaciones en el simulador legacy v0.1/v0.2.</div>
                  )}
                </section>
              </div>;
            })()}
            {tab === "about" && <div className="about-grid"><div className="panel about-panel"><h2><Database size={21}/> Datos del experimento</h2><p>{data.data_source === "HISTORICAL_CSV" ? "Se usan precios de cierre históricos importados en CSV, sin información futura para las decisiones. No son precios en vivo ni representan precios de ejecución garantizados." : "Se generan precios sintéticos reproducibles para tres empresas inventadas. Las fechas son históricas solo para representar una secuencia temporal: no son cotizaciones reales."}</p><h2><Activity size={21}/> Reglas del agente</h2><p>El motor compara la media de los últimos cinco días contra la de dieciocho días. Compra si la primera supera la segunda en más de 1,4 %, y vende si cae más de 1,2 % por debajo. De otro modo espera. La decisión usa el cierre del día anterior y se simula su ejecución al cierre del siguiente día.</p><h2><ShieldCheck size={21}/> Riesgos y límites</h2><p>Máximo 35 % del patrimonio por compra, solo compras financiadas con saldo disponible, sin apalancamiento ni ventas en corto. Se simula una comisión de US$0,02 por orden y un deslizamiento del 0,05 %.</p><h2><Bot size={21}/> ¿Es una IA entrenada?</h2><p>Todavía no. Esta v0.2 es un motor determinista y explicable. Un siguiente paso sería conectar datos públicos verificables y evaluar modelos predictivos sin darles acceso a operaciones reales.</p></div><div className="panel reset-panel"><RefreshCcw size={24}/><h2>Repetir el experimento</h2><p>El reinicio borra las operaciones y decisiones guardadas para recuperar los US$15 virtuales iniciales.</p><button className="btn btn-muted" disabled={busy || auto} onClick={() => { if (window.confirm("¿Reiniciar todos los resultados de la simulación?")) void act("reset"); }}>Reiniciar simulación</button><span>Esta acción no afecta cuentas ni dinero real.</span></div></div>}
            <div className="footer"><span><FlaskConical size={14}/> QuantLab AI · v0.8.2 · Solo educación y pruebas</span><span>{tab === "lab" || tab === "agents" || tab === "news" || tab === "market" || tab === "coordinator" || tab === "portfolios" || tab === "performance" ? "Investigación reproducible · Sin dinero real · Sin garantías" : data.data_source === "HISTORICAL_CSV" ? "Datos históricos · Sin dinero real · Sin garantías" : "Datos sintéticos · Sin dinero real · Sin garantías"}</span></div>
          </>}
        </div>
      </main>
    </div>
  );
}
