"use client";

import { useCallback, useEffect, useState } from "react";
import { Activity, BrainCircuit, CircleAlert, Database, LineChart, RefreshCcw, ShieldCheck } from "lucide-react";

type RegimeStatus = {
  available: boolean;
  agent_id: string;
  model_id?: string;
  model_version: string;
  model_type?: string;
  trained_at_utc?: string;
  reason?: string;
  automatic_retraining: boolean;
  training?: { rows: number; symbols: Record<string, number>; cluster_profiles: RegimeProfile[] };
  validation?: { rows: number; counts: Record<string, number>; used_for_training: boolean; used_for_selection: boolean };
  test?: { rows: number; counts: Record<string, number>; reserved_for_final_evaluation: boolean };
  dataset?: { dataset_id?: string; dataset_version?: string; sha256?: string; first_date?: string; last_date?: string; observations?: number; point_in_time_safe?: boolean; point_in_time_status?: string; point_in_time_warning?: string };
  model_compatibility?: { status: string; compatible: boolean; reason: string; reason_code?: string; training_dataset?: { dataset_id?: string; last_date?: string } | null; inference_dataset?: { dataset_id?: string; last_date?: string } | null; dataset_relation?: string | null } | null;
  feature_schema?: { names: string[]; lookback_sessions: number };
  limitations?: string[];
};
type RegimeProfile = {
  label: string;
  cluster_index: number;
  development_observations: number;
  development_share: number;
  center: Record<string, number>;
  descriptors: Record<string, string>;
};
type RegimeAnalysis = {
  analysis_id: string;
  symbol: string;
  model_id: string;
  model_version: string;
  implementation: string;
  observed_session: string;
  dataset: { dataset_id: string; dataset_version?: string; sha256: string; point_in_time_safe: boolean; point_in_time_status: string };
  regime: { label: string; cluster_index: number; descriptors: Record<string, string>; development_profile?: RegimeProfile } | null;
  features: Record<string, number>;
  evidence: { assignment_weight?: number; normalized_entropy?: number; distance_to_cluster_centroid?: number; assignment_weight_semantics?: string };
  uncertainty: string;
  warnings: string[];
  abstained: boolean;
  abstention_reason: string | null;
  temporal_integrity: { future_data_used: boolean; features_observed_through?: string; point_in_time_safe: boolean };
};

const dateLabel = (value: string | null | undefined) => value
  ? new Date(`${value}${value.length === 10 ? "T12:00:00Z" : ""}`).toLocaleString("es-CL", { dateStyle: "medium", timeStyle: value.length === 10 ? undefined : "short", timeZone: "UTC" })
  : "No disponible";
const featureLabel: Record<string, string> = {
  volatility_20d: "Volatilidad 20 sesiones",
  return_1d: "Retorno 1 sesión",
  return_5d: "Retorno 5 sesiones",
  trend_persistence_10d: "Persistencia de tendencia",
  volume_change_5d: "Cambio de volumen",
  cross_asset_dispersion_5d: "Dispersión del universo",
  cross_asset_correlation_20d: "Correlación del universo",
  uncertainty_index: "Índice de incertidumbre",
};

export default function MarketRegimePanel({ api }: { api: string }) {
  const [status, setStatus] = useState<RegimeStatus | null>(null);
  const [history, setHistory] = useState<RegimeAnalysis[]>([]);
  const [analyses, setAnalyses] = useState<RegimeAnalysis[]>([]);
  const [symbol, setSymbol] = useState<"" | "AAPL" | "MSFT" | "NVDA">("");
  const [busy, setBusy] = useState(false);
  const [training, setTraining] = useState(false);
  const [error, setError] = useState("");

  const load = useCallback(async () => {
    const [statusResponse, historyResponse] = await Promise.all([
      fetch(`${api}/api/market-regime/status`, { cache: "no-store" }),
      fetch(`${api}/api/market-regime/analyses?limit=18`, { cache: "no-store" }),
    ]);
    if (!statusResponse.ok || !historyResponse.ok) throw new Error("No se pudo cargar el estado del agente de mercado.");
    const statusBody: { status: RegimeStatus } = await statusResponse.json();
    const historyBody: { analyses: RegimeAnalysis[] } = await historyResponse.json();
    setStatus(statusBody.status);
    setHistory(historyBody.analyses);
  }, [api]);

  useEffect(() => { void load().catch((cause: unknown) => setError(cause instanceof Error ? cause.message : "Error cargando el agente de mercado.")); }, [load]);

  const train = async () => {
    if (training) return;
    setTraining(true);
    setError("");
    try {
      const response = await fetch(`${api}/api/market-regime/train`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ n_components: 3, random_state: 42 }) });
      const body: { detail?: string } = await response.json();
      if (!response.ok) throw new Error(body.detail || "No se pudo entrenar el modelo de regímenes.");
      await load();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Error entrenando el modelo de regímenes.");
    } finally { setTraining(false); }
  };

  const analyze = async () => {
    if (busy) return;
    setBusy(true);
    setError("");
    try {
      const response = await fetch(`${api}/api/market-regime/analyze`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ symbol: symbol || null }) });
      const body: { analyses?: RegimeAnalysis[]; detail?: string } = await response.json();
      if (!response.ok) throw new Error(body.detail || "No se pudo analizar el mercado.");
      setAnalyses(body.analyses || []);
      await load();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Error analizando el mercado.");
    } finally { setBusy(false); }
  };

  const visibleAnalyses = analyses.length ? analyses : history.slice(0, 3);
  return <section className="panel market-regime-panel">
    <div className="panel-heading">
      <div><h2><LineChart size={20}/> Agente de mercado</h2><p>Agrupa condiciones estadísticas observadas; no predice precios ni genera órdenes.</p></div>
      <span className="dark-tag"><span className="legend-dot"/> PAPER ONLY</span>
    </div>
    <div className="market-regime-status-grid">
      <span>Estado<strong className={status?.available ? "positive" : "negative"}>{status?.available ? "Disponible" : "Pendiente"}</strong></span>
      <span>Modelo<strong>{status?.model_version || "GMM no entrenado"}</strong></span>
      <span>Entrenamiento<strong>{status?.training?.rows ?? 0} observaciones de desarrollo</strong></span>
      <span>Memoria<strong>{history.length} análisis visibles</strong></span>
    </div>
    {status?.model_compatibility && <div className={status.model_compatibility.compatible ? "news-warning" : "news-error"}><ShieldCheck size={16}/> Compatibilidad del snapshot: <strong>{status.model_compatibility.status}</strong>. {status.model_compatibility.reason} <span>Entrenamiento: {status.model_compatibility.training_dataset?.dataset_id || "n/d"} · Inferencia: {status.model_compatibility.inference_dataset?.dataset_id || "n/d"}</span></div>}
    <div className="market-regime-actions">
      <label>Activo<select value={symbol} onChange={(event) => setSymbol(event.target.value as typeof symbol)}><option value="">AAPL, MSFT y NVDA</option><option value="AAPL">AAPL</option><option value="MSFT">MSFT</option><option value="NVDA">NVDA</option></select></label>
      <button className="btn btn-muted" disabled={training} onClick={() => void train()}><BrainCircuit size={16}/> {training ? "Entrenando..." : "Entrenar con desarrollo"}</button>
      <button className="btn btn-accent" disabled={busy || !status?.available} onClick={() => void analyze()}><RefreshCcw size={16}/> {busy ? "Analizando..." : "Analizar sesión actual"}</button>
    </div>
    <p className="market-regime-note"><ShieldCheck size={14}/> El entrenamiento es manual y reproducible. No se reentrena automáticamente ni usa el periodo de prueba para seleccionar parámetros.</p>
    {error && <div className="news-error"><CircleAlert size={16}/>{error}</div>}
    {!status?.available && <div className="news-warning"><CircleAlert size={16}/>{status?.reason || "El agente se abstiene hasta disponer de un artefacto local validado."}</div>}
    {status?.available && status.dataset?.point_in_time_safe === false && <div className="news-warning"><CircleAlert size={16}/> Dataset {status.dataset.point_in_time_status || "no verificado"}: la fuente histórica está acotada por as_of, pero no demuestra integridad point-in-time completa.</div>}
    {visibleAnalyses.length > 0 && <>
      <div className="market-regime-cards">
        {visibleAnalyses.map((item) => <article className="market-regime-card" key={item.analysis_id}>
          <div className="panel-heading"><div><h3><Activity size={16}/> {item.symbol}</h3><p>Sesión observada: {dateLabel(item.observed_session)}</p></div><span className={`news-sentiment ${item.abstained ? "abstain" : item.uncertainty.toLowerCase()}`}>{item.abstained ? "ABSTAIN" : item.regime?.label}</span></div>
          <div className="market-regime-card-grid"><span>Incertidumbre<strong>{item.uncertainty}</strong></span><span>Peso de asignación<strong>{item.evidence.assignment_weight?.toFixed(3) ?? "n/d"}</strong></span><span>Volatilidad<strong>{item.features.volatility_20d !== undefined ? `${(item.features.volatility_20d * 100).toFixed(2)} %` : "n/d"}</strong></span><span>Retorno 5 sesiones<strong>{item.features.return_5d !== undefined ? `${(item.features.return_5d * 100).toFixed(2)} %` : "n/d"}</strong></span></div>
          {item.regime && <div className="market-regime-descriptors"><strong>Descripción aprendida en desarrollo</strong>{Object.entries(item.regime.descriptors).map(([key, value]) => <span key={key}>{key}: {value}</span>)}</div>}
          {item.abstained && <p className="market-regime-note">{item.abstention_reason}</p>}
          <p className="market-regime-note">{item.temporal_integrity.future_data_used ? "Advertencia: se detectó información futura." : "Sin datos posteriores a la sesión observada."} La asignación no es una probabilidad financiera calibrada.</p>
        </article>)}
      </div>
      <section className="market-regime-evidence"><div className="panel-heading"><div><h3><Database size={17}/> Características de la sesión</h3><p>Valores usados por símbolo, con correcciones de acciones corporativas disponibles.</p></div></div>{visibleAnalyses.map((item) => <div className="market-regime-feature-row" key={item.analysis_id}><strong>{item.symbol}</strong>{Object.entries(item.features).map(([key, value]) => <span key={key}>{featureLabel[key] || key}: {Number(value).toFixed(4)}</span>)}</div>)}</section>
    </>}
    {status?.training?.cluster_profiles && <section className="market-regime-evidence"><div className="panel-heading"><div><h3><Database size={17}/> Regímenes del desarrollo</h3><p>Perfiles descriptivos del GMM; no son etiquetas económicas universales.</p></div></div><div className="market-regime-profile-grid">{status.training.cluster_profiles.map((profile) => <div className="market-regime-profile" key={profile.label}><strong>{profile.label}</strong><span>{profile.development_observations} observaciones · {(profile.development_share * 100).toFixed(1)} %</span>{Object.entries(profile.descriptors).map(([key, value]) => <small key={key}>{key}: {value}</small>)}</div>)}</div></section>}
    <section className="market-regime-history"><div className="panel-heading"><div><h3><Database size={17}/> Historial persistente</h3><p>Registros inmutables y reproducibles; no modifican pronósticos ni noticias.</p></div></div>{history.length ? <div className="table-scroll"><table><thead><tr><th>Sesión</th><th>Activo</th><th>Régimen</th><th>Incertidumbre</th><th>Modelo</th><th>Abstención</th></tr></thead><tbody>{history.map((item) => <tr key={item.analysis_id}><td>{dateLabel(item.observed_session)}</td><td><strong>{item.symbol}</strong></td><td>{item.regime?.label || "n/d"}</td><td>{item.uncertainty}</td><td><small>{item.model_version}</small></td><td>{item.abstained ? "Sí" : "No"}</td></tr>)}</tbody></table></div> : <div className="no-data padded">Todavía no hay análisis persistentes.</div>}</section>
    {status?.limitations?.map((limitation) => <p className="market-regime-note" key={limitation}>{limitation}</p>)}
  </section>;
}
