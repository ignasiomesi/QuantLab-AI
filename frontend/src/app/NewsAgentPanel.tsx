"use client";

import { useCallback, useEffect, useState } from "react";
import { BrainCircuit, CircleAlert, Database, RefreshCcw, ShieldCheck } from "lucide-react";

type AgentStatus = {
  default_agent: "heuristic" | "finbert";
  heuristic: { agent_id: string; model_version: string; implementation: string; available: boolean; predictive: boolean };
  finbert: { agent_id: string; model_id: string; model_version: string; implementation: string; available: boolean; language: string; artifact_sha256?: string; availability_reason: string; local_only: boolean };
  limitations: string[];
};
type Evidence = { news_id: string; title: string; source: string; url: string; sentiment: string };
type NewsAnalysis = {
  analysis_id: string;
  agent_id: string;
  model_id: string;
  model_version: string;
  implementation: "heuristic" | "real_nlp";
  symbol: string | null;
  created_at_utc: string;
  decision_timestamp_utc: string;
  mode: string;
  data_used: { news_count: number; news_ids: string[]; max_age_hours: number };
  sentiment: { label: string; items: number; positive: number; negative: number; neutral: number; contradiction: boolean };
  comparison?: { heuristic_label: string; nlp_label: string; total_items: number; item_disagreements: number; heuristic_distribution: Record<string, number>; nlp_distribution: Record<string, number> };
  relevance: string;
  uncertainty: string;
  evidence: Evidence[];
  explanation: string;
  abstained: boolean;
  abstention_reason: string | null;
  temporal_integrity: { status: string; point_in_time_safe: boolean; mode: string };
  predictive: boolean;
  outcome: Record<string, string> | null;
};

const dateLabel = (value: string | null | undefined) => value
  ? new Date(value).toLocaleString("es-CL", { dateStyle: "medium", timeStyle: "short", timeZone: "UTC" }) + " UTC"
  : "No disponible";

export default function NewsAgentPanel({ api }: { api: string }) {
  const [status, setStatus] = useState<AgentStatus | null>(null);
  const [history, setHistory] = useState<NewsAnalysis[]>([]);
  const [analysis, setAnalysis] = useState<NewsAnalysis | null>(null);
  const [symbol, setSymbol] = useState<"" | "AAPL" | "MSFT" | "NVDA">("");
  const [agent, setAgent] = useState<"auto" | "heuristic" | "finbert">("auto");
  const [mode, setMode] = useState<"prospective" | "research">("prospective");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  const load = useCallback(async () => {
    const [statusResponse, historyResponse] = await Promise.all([
      fetch(`${api}/api/news-agent/status`, { cache: "no-store" }),
      fetch(`${api}/api/news-agent/analyses?limit=12`, { cache: "no-store" }),
    ]);
    if (!statusResponse.ok || !historyResponse.ok) throw new Error("No se pudo cargar el estado del agente de noticias.");
    const statusBody: { status: AgentStatus } = await statusResponse.json();
    const historyBody: { analyses: NewsAnalysis[] } = await historyResponse.json();
    setStatus(statusBody.status);
    setHistory(historyBody.analyses);
    if (!analysis && historyBody.analyses.length) setAnalysis(historyBody.analyses[0]);
  }, [api, analysis]);

  useEffect(() => { void load().catch((cause: unknown) => setError(cause instanceof Error ? cause.message : "Error cargando el agente de noticias.")); }, [load]);

  const run = async () => {
    if (busy) return;
    setBusy(true);
    setError("");
    try {
      const response = await fetch(`${api}/api/news-agent/analyze`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ symbol: symbol || null, agent, mode, min_recent: 1, max_age_hours: mode === "prospective" ? 24 : 7200 }),
      });
      const body: { analysis?: NewsAnalysis; detail?: string } = await response.json();
      if (!response.ok) throw new Error(body.detail || "No se pudo ejecutar el análisis.");
      setAnalysis(body.analysis || null);
      await load();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Error ejecutando el agente de noticias.");
    } finally { setBusy(false); }
  };

  const finbertReady = Boolean(status?.finbert.available);
  return <section className="panel news-agent-panel">
    <div className="panel-heading">
      <div><h2><BrainCircuit size={20}/> Agente de noticias</h2><p>Analiza el texto observado y conserva evidencia temporal; no recomienda ni ejecuta operaciones.</p></div>
      <span className="dark-tag"><span className="legend-dot"/> PAPER ONLY</span>
    </div>
    <div className="news-agent-status-grid">
      <span>Implementación activa<strong>{status?.default_agent === "finbert" ? "NLP local" : "Heurística"}</strong></span>
      <span>Modelo NLP<strong>{finbertReady ? status?.finbert.model_id || "Disponible" : "No instalado"}</strong></span>
      <span>Versión heurística<strong>{status?.heuristic.model_version || "n/d"}</strong></span>
      <span>Memoria<strong>{history.length} análisis visibles</strong></span>
    </div>
    <div className="news-agent-form">
      <label>Empresa<select value={symbol} onChange={(event) => setSymbol(event.target.value as typeof symbol)}><option value="">Todas</option><option value="AAPL">AAPL</option><option value="MSFT">MSFT</option><option value="NVDA">NVDA</option></select></label>
      <label>Implementación<select value={agent} onChange={(event) => setAgent(event.target.value as typeof agent)}><option value="auto">Automática segura</option><option value="heuristic">Heurística</option><option value="finbert" disabled={!finbertReady}>ModernFinBERT local{finbertReady ? "" : " (no disponible)"}</option></select></label>
      <label>Modo<select value={mode} onChange={(event) => setMode(event.target.value as typeof mode)}><option value="prospective">Prospectivo observado</option><option value="research">Investigación retrospectiva</option></select></label>
    </div>
    <div className="bot-controls news-agent-actions"><button className="btn btn-accent" disabled={busy} onClick={() => void run()}><RefreshCcw size={16} className={busy ? "news-spin" : ""}/> {busy ? "Analizando..." : "Analizar noticias guardadas"}</button><span>La consulta no descarga noticias ni altera el ciclo prospectivo del primer agente.</span></div>
    {error && <div className="news-error"><CircleAlert size={16}/>{error}</div>}
    {analysis && <div className="news-agent-result">
      <div className="panel-heading"><div><h3><ShieldCheck size={17}/> Resultado {analysis.symbol || "general"}</h3><p>{dateLabel(analysis.created_at_utc)} · decisión: {dateLabel(analysis.decision_timestamp_utc)}</p></div><span className={`news-sentiment ${analysis.sentiment.label.toLowerCase()}`}>{analysis.sentiment.label}</span></div>
      <div className="news-agent-result-grid"><span>Modelo<strong>{analysis.implementation === "real_nlp" ? `NLP real local · ${analysis.model_id}` : "Heurística experimental"} · {analysis.model_version}</strong></span><span>Noticias<strong>{analysis.data_used.news_count}</strong></span><span>Relevancia<strong>{analysis.relevance}</strong></span><span>Incertidumbre<strong>{analysis.uncertainty}</strong></span></div>
      {analysis.comparison && <div className="news-agent-comparison"><strong>Comparación con heurística</strong><span>Heurística: {analysis.comparison.heuristic_label}</span><span>NLP: {analysis.comparison.nlp_label}</span><span>Discrepancias por noticia: {analysis.comparison.item_disagreements} / {analysis.comparison.total_items}</span></div>}
      <p className="news-agent-explanation">{analysis.explanation}</p>
      {analysis.abstained && <div className="news-warning"><CircleAlert size={16}/>{analysis.abstention_reason || "El agente se abstuvo por evidencia insuficiente."}</div>}
      <div className="news-integrity"><Database size={14}/> {analysis.temporal_integrity.status}. Point-in-time seguro: {analysis.temporal_integrity.point_in_time_safe ? "sí" : "no demostrado"}.</div>
      {analysis.evidence.length > 0 && <div className="news-agent-evidence"><strong>Evidencia y fuentes</strong>{analysis.evidence.map((item) => <a key={item.news_id} href={item.url} target="_blank" rel="noreferrer"><span>{item.sentiment}</span> {item.title} · {item.source}</a>)}</div>}
    </div>}
    <div className="news-agent-history"><div className="panel-heading"><div><h3><Database size={17}/> Memoria persistente del agente de noticias</h3><p>Registros versionados; las evaluaciones posteriores solo se agregan cuando el timestamp es válido.</p></div></div>{history.length ? <div className="table-scroll"><table><thead><tr><th>Fecha</th><th>Agente</th><th>Activo</th><th>Sentimiento</th><th>Noticias</th><th>Modo</th><th>Estado</th></tr></thead><tbody>{history.map((item) => <tr key={item.analysis_id} onClick={() => setAnalysis(item)}><td>{dateLabel(item.created_at_utc)}</td><td>{item.implementation === "real_nlp" ? "NLP local" : "Heurística"}<br/><small>{item.model_version}</small></td><td>{item.symbol || "General"}</td><td><span className={`news-sentiment ${item.sentiment.label.toLowerCase()}`}>{item.sentiment.label}</span></td><td>{item.data_used.news_count}</td><td>{item.mode}</td><td>{item.abstained ? "Abstención" : "Descriptivo"}</td></tr>)}</tbody></table></div> : <div className="no-data padded">Todavía no hay análisis persistentes.</div>}</div>
    {status && <p className="agent-note">{status.finbert.available ? `${status.finbert.model_id} está disponible desde un artefacto local verificado.` : status.finbert.availability_reason} Las puntuaciones no están calibradas y el análisis no es una señal de inversión.</p>}
  </section>;
}
