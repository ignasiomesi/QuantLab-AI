"use client";

import { useEffect, useState } from "react";
import { Activity, BrainCircuit, CheckCircle2, CircleAlert, Database, Play, RefreshCcw, ShieldCheck } from "lucide-react";
import MemoryPanel from "./MemoryPanel";

type Label = "BUY" | "SELL" | "HOLD";
type AgentMetrics = { rows: number; accuracy: number | null; balanced_accuracy: number | null; f1_macro: number | null };
type ClassMetric = { precision: number; recall: number; f1: number; support: number; predicted_count: number; actual_share: number; predicted_share: number };
type Distribution = { counts: Record<Label, number>; shares: Record<Label, number> };
type ModelCompatibility = {
  status: "compatible" | "incompatible" | "not_demonstrable" | string;
  compatible: boolean;
  reason_code: string;
  reason: string;
  model?: { training_dataset_id?: string; training_dataset_sha256?: string; model_id?: string; model_version?: string };
  training_dataset?: { dataset_id?: string; content_sha256?: string; last_date?: string; as_of?: string } | null;
  inference_dataset?: { dataset_id?: string; content_sha256?: string; last_date?: string; as_of?: string } | null;
  dataset_relation?: string | null;
  checks?: Record<string, unknown>;
  automatic_retraining?: boolean;
  incremental_inference?: boolean;
};
type PredictiveDiagnostics = AgentMetrics & {
  labels: Label[];
  confusion_matrix: number[][];
  class_metrics: Record<Label, ClassMetric>;
  actual_distribution: Distribution;
  predicted_distribution: Distribution;
  majority_baseline: { always_class: Label | null; accuracy: number | null; balanced_accuracy: number | null; f1_macro: number | null };
  errors: { count: number; error_rate: number | null };
  calibration: { rows: number; sample_sufficient: boolean; brier_score_multiclass: number | null; expected_calibration_error: number | null; status: string; warning: string; reliability_curve: Array<{ lower: number; upper: number; rows: number; mean_confidence: number | null; accuracy: number | null }> };
  stability: { blocks: Array<{ block: number; start_date: string; end_date: string; rows: number; accuracy: number | null; error_rate: number | null }>; predicted_share_range: Record<Label, { min: number; max: number }>; dominant_class: Label | null; dominant_share: number | null };
};
type AgentModel = {
  model_id: string;
  model_version: string;
  model_type: string;
  dataset: string;
  dataset_id: string;
  dataset_sha256: string;
  provider: string;
  point_in_time_safe: boolean;
  point_in_time_status: string;
  point_in_time_warning: string;
  symbol: string;
  trained_at_utc: string;
  random_state: number;
  hyperparameters: { C: number; max_iter: number };
  feature_schema: { names: string[]; warmup_sessions: number; uses_future_features: boolean };
  target: { horizon_sessions: number; buy_threshold: number; sell_threshold: number; labels: string[]; uses_future_only_for_label: boolean };
  periods: Record<string, { start_date: string; end_date: string }>;
  training: { rows: number; class_counts: Record<string, number>; purged_rows: number };
  validation: AgentMetrics;
  test: AgentMetrics & { reserved_for_final_evaluation: boolean };
  confidence_calibrated: boolean;
  model_compatibility?: ModelCompatibility;
};
type AgentDecision = { id: number; date: string; symbol: string; action: string; predicted_action: string; confidence: number; reason: string; observed_through: string; actual_label: string | null; actual_forward_return: number | null; explanation: Array<{ feature: string; value: number; contribution: number }> };
type AgentResult = { experiment_id: string; evaluation_id?: string; model_id: string; model_version: string; symbol: string; evaluation_period: string; start_date: string; end_date: string; initial_cash: number; metrics: AgentMetrics & { equity: number; return_pct: number; max_drawdown_pct: number; total_fees: number; trade_count: number; predictive?: PredictiveDiagnostics }; predictive_metrics: PredictiveDiagnostics; financial_diagnostics?: { fees_total: number; estimated_slippage_cost: number | null; trade_count: number; buy_count: number; sell_count: number; time_in_market_pct: number; trade_frequency_per_observation: number; max_concentration_pct: number; decision_counts: Record<Label, number>; predicted_decision_counts: Record<Label, number> }; evaluation_diagnostics?: { predictive: PredictiveDiagnostics; financial: AgentResult["financial_diagnostics"] }; evaluation_policy?: { test_previously_examined: boolean; point_in_time_safe: boolean; point_in_time_status: string; prospective: boolean }; model_metadata: AgentModel; decisions: AgentDecision[]; trades: Array<{ id: number; date: string; side: string; quantity: number; price: number; fee: number; reason: string }>; };
type Comparison = { name: string; equity: number; return_pct: number; max_drawdown_pct: number; trade_count: number; predictive?: AgentMetrics };
type EvaluationSummary = { evaluation_id: string; created_at_utc: string; model_version: string; symbol: string; evaluation_period: string; metrics: { equity?: number; return_pct?: number; max_drawdown_pct?: number }; predictive_metrics: PredictiveDiagnostics; evaluation_policy?: AgentResult["evaluation_policy"] };
type TrackingForecast = { forecast_id: string; symbol: string; model_id: string; model_version: string; observation_date: string; target_date: string | null; predicted_action: Label; original_prediction?: Label; risk_action?: Label; risk_reason?: string; confidence: number; status: "pending" | "evaluated"; created_at_utc: string; evaluation?: { actual_label: Label; actual_forward_return: number; correct: boolean; financial_result?: { return_pct?: number; ending_cash?: number } }; point_in_time_safe: boolean };
type Tracking = { latest_known_session: string; next_valid_session: string | null; stale_sessions: number | null; context_error: string | null; provider: { configured: boolean; automatic_refresh: boolean; refresh_mode: string; message: string }; forecasts: TrackingForecast[]; metrics: { evaluated: number; pending: number; overall: { rows: number; accuracy: number | null; financial_return_pct: number | null }; by_symbol: Record<string, { rows: number; accuracy: number | null; financial_return_pct: number | null }> }; limitations: string[] };
type AutomationCycle = { cycle_id: string; completed_at_utc: string | null; status: string; duration_ms: number | null; provider_latest_date: string | null; errors: string[]; generated?: unknown[]; evaluated?: number; waiting?: number };
type ExecutionRun = { run_id: string; task_name: string; started_at_utc: string; finished_at_utc?: string | null; status: string; mode?: string; duration_ms?: number | null; exit_code?: number | null; exit_code_hex?: string | null; completion_confirmed: boolean; error?: string | null };
type ExecutionObservability = { latest: ExecutionRun | null; runs: ExecutionRun[]; unfinished: ExecutionRun[]; recent_failures: ExecutionRun[]; has_unconfirmed_execution: boolean; source: string; limitations?: string[] };
type AutomationStatus = { configured: boolean; status: "registered" | "running" | "disabled" | "absent" | "unverifiable" | string; task_name: string; task?: { verification?: string; exists?: boolean | null; enabled?: boolean | null; state?: string | null; last_run_time?: string | null; next_run_time?: string | null; last_task_result?: number | null; runtime_state_verifiable?: boolean; source?: string; error?: string }; schedule: { time: string | null; timezone: string; frequency: string; next_run_time?: string | null; verified?: boolean; source?: string | null } | null; last_execution: AutomationCycle | null; last_market_update: string | null; pending_forecasts: number; evaluated_forecasts: number; recent_errors: Array<{ cycle_id: string; completed_at_utc: string | null; status: string; errors: string[] }>; message: string; execution_observability?: ExecutionObservability };
type ChampionSelection = { symbol: string; model_id: string; selected_at_utc: string; selected_by: string; reason: string; content_sha256: string };

const LABELS: Label[] = ["BUY", "SELL", "HOLD"];
const money = (value: number) => new Intl.NumberFormat("es-CL", { style: "currency", currency: "USD", minimumFractionDigits: 2, maximumFractionDigits: 2 }).format(value);
const percent = (value: number | null | undefined) => value == null ? "n/d" : `${(value * (Math.abs(value) <= 1 ? 100 : 1)).toFixed(2)} %`;
const dateLabel = (value: string) => new Date(`${value.slice(0, 10)}T12:00:00`).toLocaleDateString("es-CL", { day: "2-digit", month: "short", year: "numeric" });
const dateTimeLabel = (value: string) => new Date(value).toLocaleString("es-CL", { dateStyle: "medium", timeStyle: "short" });
const shortId = (value: string) => `${value.slice(0, 8)}…`;

export default function AgentPanel({ api }: { api: string }) {
  const [models, setModels] = useState<AgentModel[]>([]);
  const [selectedModel, setSelectedModel] = useState("");
  const [symbol, setSymbol] = useState<"AAPL" | "MSFT" | "NVDA">("AAPL");
  const [period, setPeriod] = useState<"validation" | "test">("test");
  const [result, setResult] = useState<AgentResult | null>(null);
  const [comparison, setComparison] = useState<Comparison[]>([]);
  const [history, setHistory] = useState<EvaluationSummary[]>([]);
  const [tracking, setTracking] = useState<Tracking | null>(null);
  const [automation, setAutomation] = useState<AutomationStatus | null>(null);
  const [selections, setSelections] = useState<ChampionSelection[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  const loadModels = async () => {
    const response = await fetch(`${api}/api/agents/models`, { cache: "no-store" });
    if (!response.ok) throw new Error("No se pudo consultar el registro de modelos.");
    const body: { models: AgentModel[] } = await response.json();
    setModels(body.models);
    const matching = body.models.find((model) => model.symbol === symbol);
    if (matching) setSelectedModel(matching.model_id);
  };

  const loadHistory = async () => {
    const response = await fetch(`${api}/api/agents/evaluations`, { cache: "no-store" });
    if (!response.ok) throw new Error("No se pudo consultar el historial de evaluaciones.");
    const body: { evaluations: EvaluationSummary[] } = await response.json();
    setHistory(body.evaluations);
  };

  const loadTracking = async () => {
    const response = await fetch(`${api}/api/agents/tracking`, { cache: "no-store" });
    if (!response.ok) throw new Error("No se pudo consultar el seguimiento prospectivo.");
    setTracking(await response.json() as Tracking);
  };

  const loadAutomation = async () => {
    const response = await fetch(`${api}/api/agents/automation`, { cache: "no-store" });
    if (!response.ok) throw new Error("No se pudo consultar el estado de automatizacion.");
    setAutomation(await response.json() as AutomationStatus);
  };

  const loadSelections = async () => {
    const response = await fetch(`${api}/api/agents/versions`, { cache: "no-store" });
    if (!response.ok) throw new Error("No se pudo consultar la selección manual de modelos.");
    const body = await response.json() as { selections?: ChampionSelection[] };
    setSelections(body.selections || []);
  };

  useEffect(() => { void Promise.all([loadModels(), loadHistory(), loadTracking(), loadAutomation(), loadSelections()]).catch((cause: unknown) => setError(cause instanceof Error ? cause.message : "No se pudo cargar Agentes de IA.")); }, []);

  const train = async () => {
    setBusy(true);
    setError("");
    try {
      const response = await fetch(`${api}/api/agents/train`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ dataset: "HISTORICAL_RAW_PIT", symbol }) });
      const body = await response.json();
      if (!response.ok) throw new Error(body.detail || "No se pudo entrenar el modelo.");
      await loadModels();
      setSelectedModel(body.model_id);
      setResult(null);
      setComparison([]);
      await loadTracking();
    } catch (cause: unknown) {
      setError(cause instanceof Error ? cause.message : "Error entrenando el modelo.");
    } finally { setBusy(false); }
  };

  const run = async (compare = false) => {
    if (!selectedModel) return;
    setBusy(true);
    setError("");
    try {
      const response = await fetch(`${api}/api/agents/${compare ? "compare" : "run"}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ model_id: selectedModel, evaluation_period: period, initial_cash: 15 }) });
      const body = await response.json();
      if (!response.ok) throw new Error(body.detail || "No se pudo ejecutar el agente.");
      if (compare) {
        setResult(body.agent);
        setComparison([body.agent, ...body.baselines]);
      } else {
        setResult(body);
        setComparison([]);
      }
      await loadHistory();
    } catch (cause: unknown) {
      setError(cause instanceof Error ? cause.message : "Error ejecutando el agente.");
    } finally { setBusy(false); }
  };

  const loadEvaluation = async (evaluationId: string) => {
    setBusy(true);
    setError("");
    try {
      const response = await fetch(`${api}/api/agents/evaluations/${evaluationId}`, { cache: "no-store" });
      const body = await response.json();
      if (!response.ok) throw new Error(body.detail || "No se pudo cargar la evaluación.");
      setResult(body);
      setComparison([]);
    } catch (cause: unknown) {
      setError(cause instanceof Error ? cause.message : "Error cargando la evaluación.");
    } finally { setBusy(false); }
  };

  const createProspectiveForecast = async () => {
    if (!selectedModel) return;
    setBusy(true);
    setError("");
    try {
      const response = await fetch(`${api}/api/agents/forecast`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ model_id: selectedModel }) });
      const body = await response.json();
      if (!response.ok) throw new Error(body.detail || "No se pudo registrar el pronóstico prospectivo.");
      await loadTracking();
    } catch (cause: unknown) {
      setError(cause instanceof Error ? cause.message : "Error creando el pronóstico prospectivo.");
    } finally { setBusy(false); }
  };

  const evaluateProspectiveForecasts = async () => {
    setBusy(true);
    setError("");
    try {
      const response = await fetch(`${api}/api/agents/forecasts/evaluate`, { method: "POST" });
      const body = await response.json();
      if (!response.ok) throw new Error(body.detail || "No se pudieron evaluar los pronósticos.");
      await loadTracking();
    } catch (cause: unknown) {
      setError(cause instanceof Error ? cause.message : "Error evaluando pronósticos.");
    } finally { setBusy(false); }
  };

  const selectAaplChampion = async () => {
    if (symbol !== "AAPL" || !selectedModel) return;
    setBusy(true);
    setError("");
    try {
      const response = await fetch(`${api}/api/agents/versions/selections`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ symbol: "AAPL", model_id: selectedModel, reason: "Selección manual explícita para resolver la ambigüedad de Champions AAPL." }) });
      const body = await response.json();
      if (!response.ok) throw new Error(body.detail || "No se pudo seleccionar el Champion AAPL.");
      await loadSelections();
    } catch (cause: unknown) {
      setError(cause instanceof Error ? cause.message : "Error seleccionando Champion AAPL.");
    } finally { setBusy(false); }
  };

  const selected = models.find((model) => model.model_id === selectedModel) || null;
  const compatibility = selected?.model_compatibility || null;
  const compatibilityPanel = compatibility ? <div className={`alert ${compatibility.compatible ? "agent-success" : "agent-warning"}`}><ShieldCheck size={17}/> <strong>Compatibilidad de snapshot: {compatibility.status}</strong><br/>{compatibility.reason}<br/><span className="agent-note">Entrenamiento: {compatibility.training_dataset?.dataset_id || compatibility.model?.training_dataset_id || "no demostrable"} · Inferencia: {compatibility.inference_dataset?.dataset_id || "no disponible"} · {compatibility.dataset_relation || "sin relación verificada"}</span></div> : null;
  const automationPanel = automation ? <section className="panel agent-history"><div className="panel-heading"><div><h2><Activity size={18}/> Estado de automatizacion</h2><p>Seguimiento local del ciclo diario; no crea tareas ni ejecuta operaciones reales.</p></div><span className="dark-tag">{automation.status === "running" ? "EJECUTANDO" : automation.status === "registered" ? "REGISTRADA" : automation.status === "disabled" ? "DESHABILITADA" : automation.status === "absent" ? "AUSENTE" : "NO VERIFICABLE"}</span></div><div className="metrics agent-metrics"><div className="metric"><div className="metric-label">Ultima ejecucion</div><div className="metric-value">{automation.last_execution?.completed_at_utc ? dateLabel(automation.last_execution.completed_at_utc) : "Nunca"}</div></div><div className="metric"><div className="metric-label">Ultima actualizacion de mercado</div><div className="metric-value">{automation.last_market_update ? dateLabel(automation.last_market_update) : "n/d"}</div></div><div className="metric"><div className="metric-label">Estado del ciclo</div><div className="metric-value">{automation.last_execution?.status || "Sin ejecuciones"}</div></div><div className="metric"><div className="metric-label">Proxima ejecucion prevista</div><div className="metric-value">{automation.schedule?.next_run_time ? dateTimeLabel(automation.schedule.next_run_time) : automation.schedule?.time ? `${automation.schedule.time} (${automation.schedule.timezone})` : "No verificable"}</div></div><div className="metric"><div className="metric-label">Pronosticos pendientes</div><div className="metric-value">{automation.pending_forecasts}</div></div><div className="metric"><div className="metric-label">Pronosticos evaluados</div><div className="metric-value">{automation.evaluated_forecasts}</div></div></div>{automation.status === "absent" && <div className="alert agent-warning"><ShieldCheck size={17}/> {automation.message} Ejecuta manualmente el instalador de Windows cuando quieras activarla.</div>}{automation.status === "unverifiable" && <div className="alert agent-warning"><ShieldCheck size={17}/> {automation.message}</div>}{automation.recent_errors.length > 0 && <div className="alert"><CircleAlert size={17}/> Errores recientes: {automation.recent_errors.map((item) => item.errors.join("; ")).join(" | ")}</div>}<p className="agent-note">Tarea: {automation.task_name} · Verificacion: {automation.task?.verification || automation.status} · Estado Windows: {automation.task?.state || "n/d"} · Proxima ejecucion: {automation.task?.next_run_time || "n/d"} · Modo PAPER ONLY.</p></section> : null;
  const execution = automation?.execution_observability;
  const executionPanel = execution ? <section className="panel agent-history"><div className="panel-heading"><div><h2><Activity size={18}/> Registro de ejecuciones</h2><p>Resultado confirmado por el proceso local; una tarea registrada no implica que el ciclo haya terminado correctamente.</p></div><span className="dark-tag">{execution.unfinished.length ? `${execution.unfinished.length} sin cierre` : "Trazabilidad activa"}</span></div><div className="metrics agent-metrics"><div className="metric"><div className="metric-label">Último proceso</div><div className="metric-value">{execution.latest ? `${execution.latest.status}${execution.latest.completion_confirmed ? " · confirmado" : " · sin cierre"}` : "Sin registros"}</div></div><div className="metric"><div className="metric-label">Inicio</div><div className="metric-value">{execution.latest ? dateTimeLabel(execution.latest.started_at_utc) : "n/d"}</div></div><div className="metric"><div className="metric-label">Duración</div><div className="metric-value">{execution.latest?.duration_ms == null ? "n/d" : `${execution.latest.duration_ms.toFixed(0)} ms`}</div></div><div className="metric"><div className="metric-label">Código</div><div className="metric-value">{execution.latest?.exit_code_hex || "n/d"}</div></div></div>{execution.has_unconfirmed_execution && <div className="alert agent-warning"><ShieldCheck size={17}/> Hay una ejecución iniciada sin finalización confirmada. No se presenta como éxito.</div>}{execution.latest?.error && <div className="alert"><CircleAlert size={17}/> Último error: {execution.latest.error}</div>}<p className="agent-note">Registros: {execution.runs.length} · fallos recientes: {execution.recent_failures.length} · fuente: {execution.source}</p></section> : null;
  const diagnostics = result?.evaluation_diagnostics?.predictive || result?.predictive_metrics;
  const financial = result?.financial_diagnostics || result?.evaluation_diagnostics?.financial;
  const diagnosticsPanel = diagnostics ? <section className="panel agent-diagnostics"><div className="panel-heading"><div><h2><Activity size={18}/> Diagnostico predictivo</h2><p>La clasificacion y la rentabilidad son dimensiones distintas. Las probabilidades no estan calibradas.</p></div><span className="dark-tag">{diagnostics.rows} observaciones</span></div><div className="agent-diagnostic-grid"><div><h3>Distribucion real vs. predicha</h3><div className="table-scroll"><table><thead><tr><th>Clase</th><th>Real</th><th>Predicha</th><th>Precision</th><th>Recall</th><th>F1</th></tr></thead><tbody>{LABELS.map((label) => <tr key={label}><td><strong>{label}</strong></td><td>{diagnostics.actual_distribution.counts[label]} ({percent(diagnostics.actual_distribution.shares[label])})</td><td>{diagnostics.predicted_distribution.counts[label]} ({percent(diagnostics.predicted_distribution.shares[label])})</td><td>{percent(diagnostics.class_metrics[label].precision)}</td><td>{percent(diagnostics.class_metrics[label].recall)}</td><td>{percent(diagnostics.class_metrics[label].f1)}</td></tr>)}</tbody></table></div><p className="agent-note">Macro F1 {percent(diagnostics.f1_macro)} · balanced accuracy {percent(diagnostics.balanced_accuracy)} · baseline mayoritaria {diagnostics.majority_baseline.always_class || "n/d"}: {percent(diagnostics.majority_baseline.accuracy)}</p></div><div><h3>Matriz de confusion</h3><div className="table-scroll"><table className="agent-confusion"><thead><tr><th>Real / Pred.</th>{LABELS.map((label) => <th key={label}>{label}</th>)}</tr></thead><tbody>{LABELS.map((label, row) => <tr key={label}><th>{label}</th>{LABELS.map((predicted, column) => <td key={predicted}>{diagnostics.confusion_matrix[row]?.[column] ?? 0}</td>)}</tr>)}</tbody></table></div><p className="agent-note">Errores: {diagnostics.errors.count} ({percent(diagnostics.errors.error_rate)})</p></div></div><div className="agent-diagnostic-grid"><div><h3>Calibracion</h3><p>Brier multiclass: <strong>{diagnostics.calibration.brier_score_multiclass == null ? "n/d" : diagnostics.calibration.brier_score_multiclass.toFixed(4)}</strong> · ECE: {diagnostics.calibration.expected_calibration_error == null ? "n/d" : diagnostics.calibration.expected_calibration_error.toFixed(4)}</p><p className="agent-note">{diagnostics.calibration.warning} Estado: {diagnostics.calibration.status}.</p><div className="table-scroll"><table><thead><tr><th>Rango</th><th>N</th><th>Confianza</th><th>Exactitud</th></tr></thead><tbody>{diagnostics.calibration.reliability_curve.map((bin) => <tr key={`${bin.lower}-${bin.upper}`}><td>{bin.lower.toFixed(1)}-{bin.upper.toFixed(1)}</td><td>{bin.rows}</td><td>{percent(bin.mean_confidence)}</td><td>{percent(bin.accuracy)}</td></tr>)}</tbody></table></div></div><div><h3>Estabilidad temporal</h3><div className="table-scroll"><table><thead><tr><th>Bloque</th><th>Periodo</th><th>N</th><th>Accuracy</th><th>Error</th></tr></thead><tbody>{diagnostics.stability.blocks.map((block) => <tr key={block.block}><td>{block.block}</td><td>{dateLabel(block.start_date)} - {dateLabel(block.end_date)}</td><td>{block.rows}</td><td>{percent(block.accuracy)}</td><td>{percent(block.error_rate)}</td></tr>)}</tbody></table></div><p className="agent-note">Clase dominante: {diagnostics.stability.dominant_class || "n/d"} ({percent(diagnostics.stability.dominant_share)}).</p></div></div></section> : null;
  const financialPanel = financial ? <section className="panel agent-diagnostics"><div className="panel-heading"><div><h2>Diagnostico de operaciones</h2><p>Costes y exposicion de la simulacion virtual, separados de la calidad del clasificador.</p></div></div><div className="metrics agent-metrics"><div className="metric"><div className="metric-label">Comisiones acumuladas</div><div className="metric-value">{money(financial.fees_total)}</div></div><div className="metric"><div className="metric-label">Deslizamiento estimado</div><div className="metric-value">{financial.estimated_slippage_cost == null ? "n/d" : money(financial.estimated_slippage_cost)}</div></div><div className="metric"><div className="metric-label">Tiempo en mercado</div><div className="metric-value">{financial.time_in_market_pct.toFixed(1)} %</div></div><div className="metric"><div className="metric-label">Concentracion maxima</div><div className="metric-value">{financial.max_concentration_pct.toFixed(1)} %</div></div></div><p className="agent-note">Decisiones ejecutadas BUY {financial.decision_counts.BUY} · SELL {financial.decision_counts.SELL} · HOLD {financial.decision_counts.HOLD} · {financial.trade_count} operaciones ({financial.trade_frequency_per_observation.toFixed(3)} por observacion).</p></section> : null;
  const historyPanel = <section className="panel agent-history"><div className="panel-heading"><div><h2><Database size={18}/> Historial persistente de evaluaciones</h2><p>Registro append-only con modelo, hash de dataset, periodo, metricas y politica temporal.</p></div><span className="dark-tag">{history.length} registros</span></div>{history.length ? <div className="table-scroll"><table><thead><tr><th>Fecha</th><th>Activo</th><th>Periodo</th><th>Accuracy</th><th>F1 macro</th><th>Equity</th><th></th></tr></thead><tbody>{history.map((item) => <tr key={item.evaluation_id}><td>{dateLabel(item.created_at_utc)}</td><td><strong>{item.symbol}</strong></td><td>{item.evaluation_period}</td><td>{percent(item.predictive_metrics.accuracy)}</td><td>{percent(item.predictive_metrics.f1_macro)}</td><td>{item.metrics.equity == null ? "n/d" : money(item.metrics.equity)}</td><td><button className="btn btn-muted btn-small" disabled={busy} onClick={() => void loadEvaluation(item.evaluation_id)}>Cargar {shortId(item.evaluation_id)}</button></td></tr>)}</tbody></table></div> : <div className="no-data padded">Todavia no hay evaluaciones persistidas. Ejecuta el agente para crear el primer registro.</div>}</section>;
  const trackingPanel = tracking ? <section className="panel agent-history"><div className="panel-heading"><div><h2><Activity size={18}/> Seguimiento del agente</h2><p>Pronósticos prospectivos inmutables; la probabilidad mostrada por el modelo no está calibrada ni representa una garantía.</p></div><span className="dark-tag">{tracking.metrics.pending} pendientes · {tracking.metrics.evaluated} evaluados</span></div><div className="metrics agent-metrics"><div className="metric"><div className="metric-label">Última sesión usada</div><div className="metric-value">{dateLabel(tracking.latest_known_session)}</div></div><div className="metric"><div className="metric-label">Próxima sesión válida</div><div className="metric-value">{tracking.next_valid_session ? dateLabel(tracking.next_valid_session) : "No disponible"}</div></div><div className="metric"><div className="metric-label">Accuracy prospectiva</div><div className="metric-value">{percent(tracking.metrics.overall.accuracy)}</div></div><div className="metric"><div className="metric-label">Resultado financiero acumulado</div><div className="metric-value">{tracking.metrics.overall.financial_return_pct == null ? "n/d" : `${tracking.metrics.overall.financial_return_pct.toFixed(2)} %`}</div></div></div>{tracking.context_error && <div className="alert agent-warning"><ShieldCheck size={17}/>{tracking.context_error}</div>}<div className="bot-controls agent-actions"><button className="btn btn-accent" disabled={busy || !selectedModel || Boolean(tracking.context_error)} onClick={() => void createProspectiveForecast()}><Play size={16}/> Registrar próximo pronóstico</button><button className="btn btn-muted" disabled={busy} onClick={() => void evaluateProspectiveForecasts()}><RefreshCcw size={16}/> Evaluar sesiones confirmadas</button></div>{tracking.forecasts.length ? <div className="table-scroll"><table><thead><tr><th>Creado</th><th>Activo/modelo</th><th>Observado</th><th>Objetivo</th><th>Modelo</th><th>Riesgo</th><th>Estado</th><th>Resultado</th></tr></thead><tbody>{tracking.forecasts.map((forecast) => <tr key={forecast.forecast_id}><td>{dateLabel(forecast.created_at_utc)}</td><td><strong>{forecast.symbol}</strong><br/><span className="agent-note">{forecast.model_version}</span></td><td>{dateLabel(forecast.observation_date)}</td><td>{forecast.target_date ? dateLabel(forecast.target_date) : "n/d"}</td><td><span className={`signal-tag ${forecast.predicted_action.toLowerCase()}`}>{forecast.predicted_action}</span><br/><span className="agent-note">{(forecast.confidence * 100).toFixed(1)} % · no calibrada</span></td><td>{forecast.risk_action || "n/d"}<br/><span className="agent-note">{forecast.risk_reason || ""}</span></td><td>{forecast.status === "pending" ? "Pendiente" : "Evaluado"}</td><td>{forecast.evaluation ? `${forecast.evaluation.actual_label} · ${forecast.evaluation.correct ? "correcto" : "error"}` : "Aún no disponible"}</td></tr>)}</tbody></table></div> : <div className="no-data padded">Aún no hay pronósticos prospectivos registrados.</div>}<p className="agent-note">{tracking.provider.message} {tracking.provider.configured ? "Credencial configurada sin mostrarla." : "Falta configurar la credencial para importar nuevas sesiones."}</p></section> : null;
  return <div className="agent-layout">
    <MemoryPanel api={api} />
    {compatibilityPanel}
    {result?.evaluation_policy?.test_previously_examined && <div className="alert agent-warning"><ShieldCheck size={17}/> La prueba final ya fue examinada anteriormente; estas metricas son descriptivas y no deben usarse para seleccionar parametros.</div>}
    {automationPanel}
    {executionPanel}
    {trackingPanel}
    {historyPanel}
    {diagnosticsPanel}
    {financialPanel}
    <section className="panel agent-hero"><div><div className="eyebrow"><span className="eyebrow-line"/> AGENTES DE IA · v0.8.1</div><h2><BrainCircuit size={22}/> Agente ML experimental</h2><p>Regresión logística regularizada, entrenada cronológicamente sobre datos RAW. Produce BUY, SELL o HOLD y pasa por una política de riesgo virtual.</p></div><span className="dark-tag"><span className="legend-dot"/> PAPER ONLY</span></section>
    {error && <div className="alert"><CircleAlert size={17}/>{error}<button onClick={() => { setError(""); void loadModels(); }}>Reintentar</button></div>}
    <section className="panel agent-controls"><div className="panel-heading"><div><h2><RefreshCcw size={18}/> Entrenamiento e inferencia</h2><p>El periodo de prueba no se usa para ajustar parámetros. El entrenamiento guarda un artefacto local reproducible.</p></div></div><div className="agent-form"><label>Activo<select value={symbol} onChange={(event) => { const next = event.target.value as typeof symbol; setSymbol(next); const match = models.find((model) => model.symbol === next); setSelectedModel(match?.model_id || ""); }}><option value="AAPL">AAPL</option><option value="MSFT">MSFT</option><option value="NVDA">NVDA</option></select></label><label>Modelo<select value={selectedModel} onChange={(event) => setSelectedModel(event.target.value)}><option value="">Selecciona un modelo</option>{models.map((model) => <option key={model.model_id} value={model.model_id}>{model.symbol} · {model.model_version} · {dateLabel(model.trained_at_utc)}</option>)}</select></label><label>Evaluación<select value={period} onChange={(event) => setPeriod(event.target.value as typeof period)}><option value="validation">Validación</option><option value="test">Prueba final reservada</option></select></label></div><div className="bot-controls agent-actions"><button className="btn btn-accent" disabled={busy} onClick={() => void train()}><RefreshCcw size={16}/> Entrenar {symbol}</button><button className="btn btn-muted" disabled={busy || !selectedModel} onClick={() => void run()}><Play size={16}/> Ejecutar agente</button><button className="btn btn-muted" disabled={busy || !selectedModel} onClick={() => void run(true)}><Activity size={16}/> Comparar estrategias</button></div><div className="alert agent-warning"><ShieldCheck size={17}/> Champion AAPL seleccionado manualmente: {selections.find((item) => item.symbol === "AAPL")?.model_id || "sin selección"}. La selección no reentrena ni modifica modelos; solo resuelve una ambigüedad explícita.</div><div className="bot-controls agent-actions"><button className="btn btn-muted" disabled={busy || symbol !== "AAPL" || !selectedModel} onClick={() => void selectAaplChampion()}>Seleccionar Champion AAPL</button></div></section>
    {!models.length && !busy && <div className="no-data padded">Todavía no hay modelos registrados. Entrena el primer modelo local para comenzar.</div>}
    {selected && <section className="panel agent-model"><div className="panel-heading"><div><h2><Database size={18}/> {selected.symbol} · {selected.model_version}</h2><p>{selected.model_type} · entrenado {dateLabel(selected.trained_at_utc)} · semilla {selected.random_state}</p></div><span className="dark-tag">{selected.training.rows} muestras</span></div><div className="agent-meta-grid"><span>Dataset<strong>{selected.dataset_id}</strong></span><span>Características<strong>{selected.feature_schema.names.length} causales</strong></span><span>Purga temporal<strong>{selected.training.purged_rows} filas</strong></span><span>Confianza calibrada<strong>{selected.confidence_calibrated ? "Sí" : "No"}</strong></span></div><div className="metrics agent-metrics"><div className="metric"><div className="metric-label">Validación · accuracy</div><div className="metric-value">{percent(selected.validation.accuracy)}</div></div><div className="metric"><div className="metric-label">Validación · F1 macro</div><div className="metric-value">{percent(selected.validation.f1_macro)}</div></div><div className="metric"><div className="metric-label">Prueba reservada · accuracy</div><div className="metric-value">{percent(selected.test.accuracy)}</div></div><div className="metric"><div className="metric-label">Prueba reservada · F1 macro</div><div className="metric-value">{percent(selected.test.f1_macro)}</div></div></div></section>}
    {selected && !selected.point_in_time_safe && <div className="alert agent-warning"><ShieldCheck size={17}/> Fuente RAW limitada por un <code>as_of</code> único; no se demuestra integridad point-in-time completa.</div>}
    {result && <><section className="panel agent-result"><div className="panel-heading"><div><h2><CheckCircle2 size={19}/> Resultado · {result.symbol} · {result.evaluation_period}</h2><p>{dateLabel(result.start_date)} — {dateLabel(result.end_date)} · US$15 virtuales · {result.trades.length} órdenes</p></div><span className="dark-tag">{result.model_version}</span></div><div className="metrics agent-metrics"><div className="metric primary"><div className="metric-label">Patrimonio final</div><div className="metric-value">{money(result.metrics.equity)}</div></div><div className="metric"><div className="metric-label">Rentabilidad</div><div className={`metric-value ${result.metrics.return_pct >= 0 ? "positive" : "negative"}`}>{result.metrics.return_pct.toFixed(2)} %</div></div><div className="metric"><div className="metric-label">Drawdown máximo</div><div className="metric-value negative">−{result.metrics.max_drawdown_pct.toFixed(2)} %</div></div><div className="metric"><div className="metric-label">Métricas predictivas</div><div className="metric-value">{percent(result.predictive_metrics.accuracy)}</div></div></div></section>{comparison.length > 0 && <section className="panel"><div className="panel-heading"><div><h2>Comparación equivalente</h2><p>Mismo activo, periodo, capital, comisión y deslizamiento. La fila ML no implica superioridad.</p></div></div><div className="table-scroll"><table><thead><tr><th>Modelo/estrategia</th><th>Equity</th><th>Rentabilidad</th><th>Drawdown</th><th>Operaciones</th></tr></thead><tbody>{comparison.map((item) => <tr key={item.name}><td><strong>{item.name}</strong></td><td>{money(item.equity)}</td><td className={item.return_pct >= 0 ? "positive" : "negative"}>{item.return_pct.toFixed(2)} %</td><td className="negative">−{item.max_drawdown_pct.toFixed(2)} %</td><td>{item.trade_count}</td></tr>)}</tbody></table></div></section>}<section className="panel agent-decisions"><div className="panel-heading"><div><h2><ShieldCheck size={18}/> Decisiones individuales</h2><p>Las características pertenecen al cierre observado anterior; el resultado posterior se muestra solo como evaluación.</p></div><span className="dark-tag">{result.decisions.length} señales</span></div><div className="table-scroll"><table><thead><tr><th>Fecha</th><th>Señal</th><th>Confianza</th><th>Observado hasta</th><th>Resultado posterior</th><th>Explicación</th></tr></thead><tbody>{result.decisions.slice(-24).map((decision) => <tr key={decision.id}><td>{dateLabel(decision.date)}</td><td><span className={`signal-tag ${decision.action.toLowerCase()}`}>{decision.action}</span></td><td>{(decision.confidence * 100).toFixed(1)} %</td><td>{dateLabel(decision.observed_through)}</td><td>{decision.actual_label || "n/d"}{decision.actual_forward_return == null ? "" : ` · ${(decision.actual_forward_return * 100).toFixed(2)} %`}</td><td>{decision.explanation.length ? decision.explanation.map((item) => `${item.feature}: ${item.contribution.toFixed(3)}`).join(" · ") : decision.reason}</td></tr>)}</tbody></table></div></section></>}
  </div>;
}
