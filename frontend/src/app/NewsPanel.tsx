"use client";

import { useCallback, useEffect, useState } from "react";
import { CircleAlert, ExternalLink, Newspaper, RefreshCcw, ShieldCheck } from "lucide-react";
import NewsAgentPanel from "./NewsAgentPanel";

type NewsItem = {
  news_id: string;
  source_name: string;
  source_kind: string;
  source_url: string;
  title: string;
  url: string;
  related_symbols: string[];
  published_at_utc: string | null;
  published_precision: string;
  first_observed_at_utc: string;
  category: string;
  summary: string;
  temporal_status: string;
  temporal_warning: string;
  analysis: {
    topics: string[];
    predictive: boolean;
    explanation: string;
    sentiment: { label: string; evidence: string[]; score: number };
  } | null;
};

type NewsSource = { key: string; name: string; url: string; source_kind: string; default_symbol: string | null; access_note: string };

const formatDate = (value: string | null) => value
  ? new Date(value).toLocaleString("es-CL", { dateStyle: "medium", timeStyle: "short", timeZone: "UTC" }) + " UTC"
  : "No informada";

export default function NewsPanel({ api }: { api: string }) {
  const [items, setItems] = useState<NewsItem[]>([]);
  const [sources, setSources] = useState<NewsSource[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [lastObserved, setLastObserved] = useState<string | null>(null);

  const load = useCallback(async () => {
    const [newsResponse, sourceResponse] = await Promise.all([
      fetch(`${api}/api/news?limit=60`, { cache: "no-store" }),
      fetch(`${api}/api/news/sources`, { cache: "no-store" }),
    ]);
    if (!newsResponse.ok || !sourceResponse.ok) throw new Error("No se pudo cargar el observatorio de noticias.");
    const newsBody: { news: NewsItem[] } = await newsResponse.json();
    const sourceBody: { sources: NewsSource[] } = await sourceResponse.json();
    setItems(newsBody.news);
    setSources(sourceBody.sources);
  }, [api]);

  useEffect(() => {
    void load().catch((cause: unknown) => setError(cause instanceof Error ? cause.message : "Error cargando noticias."));
  }, [load]);

  const ingest = async () => {
    if (busy) return;
    setBusy(true);
    setError("");
    try {
      const response = await fetch(`${api}/api/news/ingest`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ limit_per_source: 20 }),
      });
      const body: { observed_at_utc?: string; errors?: Array<{ error: string }> } = await response.json();
      if (!response.ok) throw new Error("No se pudieron consultar las fuentes oficiales.");
      setLastObserved(body.observed_at_utc || null);
      if (body.errors?.length) setError(`${body.errors.length} fuente(s) no respondieron; se conservaron los registros existentes.`);
      await load();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Error actualizando fuentes.");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="news-layout">
      <NewsAgentPanel api={api} />
      <section className="panel news-intro">
        <div className="panel-heading">
          <div><h2><Newspaper size={20}/> Observatorio de noticias</h2><p>Fuentes públicas oficiales para investigación textual, separadas del agente ML.</p></div>
          <span className="dark-tag"><span className="legend-dot"/> RESEARCH ONLY</span>
        </div>
        <div className="news-actions"><button className="btn btn-accent" disabled={busy} onClick={() => void ingest()}><RefreshCcw size={16} className={busy ? "news-spin" : ""}/> {busy ? "Consultando fuentes…" : "Actualizar fuentes"}</button><span>La consulta guarda solo metadata y resúmenes breves; no descarga artículos completos.</span></div>
        <div className="news-warning"><ShieldCheck size={17}/><span>El análisis es heurístico, experimental y no predictivo. Las noticias no generan operaciones ni recomendaciones.</span></div>
        {error && <div className="news-error"><CircleAlert size={16}/>{error}</div>}
        {lastObserved && <div className="news-observed">Última consulta manual: {formatDate(lastObserved)}</div>}
      </section>

      {items.length ? <section className="news-list">{items.map((item) => {
        const sentiment = item.analysis?.sentiment.label || "INSUFFICIENT_EVIDENCE";
        return <article className="panel news-card" key={item.news_id}>
          <div className="news-card-head"><div className="news-symbols">{item.related_symbols.length ? item.related_symbols.join(" · ") : "General"}</div><span className="dark-tag">{item.category}</span></div>
          <h3><a href={item.url} target="_blank" rel="noreferrer">{item.title}<ExternalLink size={13}/></a></h3>
          <div className="news-meta"><span>{item.source_name}</span><span>Publicación: {formatDate(item.published_at_utc)}</span><span>Observada: {formatDate(item.first_observed_at_utc)}</span></div>
          {item.summary && <p className="news-summary">{item.summary}</p>}
          <div className="news-analysis"><span className={`news-sentiment ${sentiment.toLowerCase()}`}>{sentiment}</span><span>{item.analysis?.topics.join(" · ") || "sin tema clasificado"}</span><span>{item.analysis?.explanation || "Sin evidencia textual suficiente."}</span></div>
          <div className="news-integrity"><CircleAlert size={14}/> {item.temporal_warning} <span>Estado: {item.temporal_status}</span></div>
        </article>;
      })}</section> : <section className="panel no-data padded"><Newspaper size={20}/> Aún no hay noticias almacenadas. Pulsa “Actualizar fuentes” cuando quieras consultar las fuentes públicas.</section>}

      <section className="panel news-sources"><div className="panel-heading"><div><h2>Fuentes verificadas</h2><p>Catálogo permitido; los fallos de una fuente no sustituyen datos ni generan información sintética.</p></div><span className="dark-tag">{sources.length} fuentes</span></div><div className="news-source-grid">{sources.map((source) => <a className="news-source" href={source.url} target="_blank" rel="noreferrer" key={source.key}><strong>{source.name}</strong><span>{source.default_symbol || "Macro"} · {source.source_kind}</span><small>{source.access_note}</small></a>)}</div></section>
    </div>
  );
}
