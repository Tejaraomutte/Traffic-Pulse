import { useEffect, useState, type FormEvent } from 'react'
import { CircleMarker, MapContainer, Popup, TileLayer } from 'react-leaflet'
import type { LatLngExpression } from 'leaflet'
import 'leaflet/dist/leaflet.css'
import './App.css'

type TrafficPost = {
  id: number
  source_type: string
  source_id: string | null
  text: string
  traffic_label: boolean | null
  incident_type: string | null
  sentiment: string | null
  severity: string | null
  location_text: string
  latitude: number | null
  longitude: number | null
  occurred_at: string | null
}

type Page<T> = {
  count: number
  next: string | null
  previous: string | null
  results: T[]
}

type Summary = {
  total_posts: number
  traffic_posts: number
  non_traffic_posts: number
  unlabeled_posts: number
  geocoded_posts: number
  timed_posts: number
}

type Health = {
  status: string
  classifier_ready: boolean
}

type Classification = {
  traffic_related: boolean
  traffic_probability: number
}

const mapCenter: LatLngExpression = [39.5, -98.35]

async function fetchJson<T extends object>(
  url: string,
  signal?: AbortSignal,
  init?: RequestInit,
): Promise<T> {
  const response = await fetch(url, { ...init, signal })
  const payload = await response.json() as T | { detail?: string }
  if (!response.ok) {
    const detail = 'detail' in payload && payload.detail
      ? payload.detail
      : `Request failed (${response.status})`
    throw new Error(detail)
  }
  return payload as T
}

function App() {
  const [summary, setSummary] = useState<Summary | null>(null)
  const [posts, setPosts] = useState<Page<TrafficPost> | null>(null)
  const [mapPosts, setMapPosts] = useState<Page<TrafficPost> | null>(null)
  const [health, setHealth] = useState<Health | null>(null)
  const [search, setSearch] = useState('')
  const [debouncedSearch, setDebouncedSearch] = useState('')
  const [trafficFilter, setTrafficFilter] = useState('all')
  const [page, setPage] = useState(1)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [draftText, setDraftText] = useState('')
  const [classification, setClassification] = useState<Classification | null>(null)
  const [classifyError, setClassifyError] = useState('')
  const [classifying, setClassifying] = useState(false)

  useEffect(() => {
    const timeout = window.setTimeout(() => {
      setDebouncedSearch(search.trim())
    }, 250)
    return () => window.clearTimeout(timeout)
  }, [search])

  useEffect(() => {
    const controller = new AbortController()
    const params = new URLSearchParams({
      page: String(page),
      page_size: '25',
      traffic: trafficFilter,
    })
    if (debouncedSearch) params.set('search', debouncedSearch)

    Promise.all([
      fetchJson<Summary>('/api/incidents/summary/', controller.signal),
      fetchJson<Page<TrafficPost>>(`/api/incidents/?${params}`, controller.signal),
      fetchJson<Page<TrafficPost>>('/api/incidents/map/?page_size=100', controller.signal),
      fetchJson<Health>('/api/health/', controller.signal),
    ])
      .then(([nextSummary, nextPosts, nextMapPosts, nextHealth]) => {
        setError('')
        setSummary(nextSummary)
        setPosts(nextPosts)
        setMapPosts(nextMapPosts)
        setHealth(nextHealth)
      })
      .catch((requestError: unknown) => {
        if (
          requestError instanceof Error
          && requestError.name !== 'AbortError'
        ) {
          setError(requestError.message)
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false)
      })

    return () => controller.abort()
  }, [page, trafficFilter, debouncedSearch])

  async function submitClassification(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    setClassifying(true)
    setClassifyError('')
    setClassification(null)
    try {
      const result = await fetchJson<Classification>('/api/classify/', undefined, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: draftText }),
      })
      setClassification(result)
    } catch (requestError) {
      setClassifyError(
        requestError instanceof Error ? requestError.message : 'Classification failed.',
      )
    } finally {
      setClassifying(false)
    }
  }

  const totalPages = posts ? Math.max(1, Math.ceil(posts.count / 25)) : 1

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <a className="brand" href="#overview" aria-label="TrafficPulse overview">
          <span className="brand-mark">TP</span>
          <span>Traffic<span className="brand-accent">Pulse</span></span>
        </a>
        <div className="workspace-label">WORKSPACE</div>
        <nav className="sidebar-nav">
          <a className="nav-link active" href="#overview"><span>◫</span> Overview</a>
          <a className="nav-link" href="#posts"><span>▤</span> Training posts</a>
          <a className="nav-link" href="#map"><span>⌖</span> Incident map</a>
          <a className="nav-link" href="#classifier"><span>⌁</span> Classifier</a>
        </nav>
        <div className="sidebar-bottom">
          <span className="status-dot" />
          <span>CSV dataset mode</span>
          <small>X integration is deferred</small>
        </div>
      </aside>

      <main className="main-content" id="overview">
        <header className="topbar">
          <div className="breadcrumb">Workspace <span>/</span> Overview</div>
          <div className="topbar-status">
            <span className={`status-dot ${health?.status === 'ok' ? '' : 'muted'}`} />
            {health?.status === 'ok' ? 'API connected' : 'Connecting to API'}
          </div>
        </header>

        <section className="page-heading">
          <div>
            <p className="eyebrow">TRAFFIC INTELLIGENCE</p>
            <h1>Incident overview</h1>
            <p className="subheading">
              Explore labeled traffic posts and the analysis pipeline.
            </p>
          </div>
          <span className="dataset-badge"><span className="badge-dot" /> Training dataset</span>
        </section>

        {error && (
          <div className="alert error-alert" role="alert">
            <strong>Could not load dashboard data.</strong> {error}
          </div>
        )}

        <section className="stats-grid" aria-label="Dataset summary">
          <StatCard label="Total posts" value={summary?.total_posts} icon="▤" accent="blue" />
          <StatCard label="Traffic-related" value={summary?.traffic_posts} icon="↗" accent="orange" />
          <StatCard label="Non-traffic" value={summary?.non_traffic_posts} icon="○" accent="slate" />
          <StatCard label="With coordinates" value={summary?.geocoded_posts} icon="⌖" accent="green" />
        </section>

        <div className="content-grid">
          <section className="panel map-panel" id="map">
            <div className="panel-heading">
              <div>
                <h2>Incident map</h2>
                <p>Only posts with actual coordinates are plotted.</p>
              </div>
              <span className="small-count">{summary?.geocoded_posts ?? '—'} mapped</span>
            </div>
            <div className="map-wrap">
              <MapContainer center={mapCenter} zoom={4} scrollWheelZoom={false}>
                <TileLayer
                  attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
                  url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
                />
                {mapPosts?.results.map((post) => (
                  post.latitude !== null && post.longitude !== null && (
                    <CircleMarker
                      key={post.id}
                      center={[post.latitude, post.longitude]}
                      radius={8}
                      pathOptions={{ color: '#f08a35', fillOpacity: 0.8 }}
                    >
                      <Popup>{post.text}</Popup>
                    </CircleMarker>
                  )
                ))}
              </MapContainer>
              {!loading && mapPosts?.count === 0 && (
                <div className="map-empty">
                  <span className="map-empty-icon">⌖</span>
                  <strong>No coordinates in this dataset</strong>
                  <span>Locations are text-only until coordinates are supplied.</span>
                </div>
              )}
            </div>
          </section>

          <section className="panel model-panel" id="classifier">
            <div className="panel-heading">
              <div>
                <h2>Traffic relevance</h2>
                <p>BERT binary classifier</p>
              </div>
              <span className={`model-badge ${health?.classifier_ready ? 'ready' : ''}`}>
                {health?.classifier_ready ? 'Model ready' : 'Training required'}
              </span>
            </div>
            <div className="model-summary">
              <div className="model-icon">AI</div>
              <div>
                <strong>Traffic / non-traffic</strong>
                <span>1 = traffic&nbsp; · &nbsp;0 = non-traffic</span>
              </div>
            </div>
            <form className="classify-form" onSubmit={submitClassification}>
              <label htmlFor="classify-text">Try a post</label>
              <textarea
                id="classify-text"
                maxLength={10000}
                onChange={(event) => setDraftText(event.target.value)}
                placeholder="Paste a post to check its traffic relevance…"
                value={draftText}
              />
              <button
                className="primary-button"
                disabled={!health?.classifier_ready || !draftText.trim() || classifying}
                type="submit"
              >
                {classifying ? 'Analyzing…' : 'Analyze post'}
              </button>
            </form>
            {!health?.classifier_ready && (
              <p className="hint">
                Fine-tune the model with <code>ml/train_classifier.py</code> to enable predictions.
              </p>
            )}
            {classification && (
              <div className="result-card" role="status">
                <strong>{classification.traffic_related ? 'Traffic-related' : 'Non-traffic'}</strong>
                <span>{Math.round(classification.traffic_probability * 100)}% traffic confidence</span>
              </div>
            )}
            {classifyError && <p className="inline-error" role="alert">{classifyError}</p>}
          </section>
        </div>

        <section className="panel posts-panel" id="posts">
          <div className="panel-heading posts-heading">
            <div>
              <h2>Training posts</h2>
              <p>{posts ? `${posts.count.toLocaleString()} labeled examples` : 'Loading examples…'}</p>
            </div>
            <div className="table-controls">
              <label className="search-box">
                <span aria-hidden="true">⌕</span>
                <input
                  onChange={(event) => {
                    setLoading(true)
                    setPage(1)
                    setSearch(event.target.value)
                  }}
                  placeholder="Search posts or locations"
                  value={search}
                />
              </label>
              <select
                aria-label="Filter by traffic label"
                onChange={(event) => {
                  setLoading(true)
                  setTrafficFilter(event.target.value)
                  setPage(1)
                }}
                value={trafficFilter}
              >
                <option value="all">All labels</option>
                <option value="true">Traffic-related</option>
                <option value="false">Non-traffic</option>
              </select>
            </div>
          </div>

          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th>Post</th>
                  <th>Traffic label</th>
                  <th>Incident type</th>
                  <th>Severity</th>
                  <th>Sentiment</th>
                  <th>Location / time</th>
                </tr>
              </thead>
              <tbody>
                {posts?.results.map((post) => (
                  <tr key={post.id}>
                    <td className="post-cell">
                      <span>{post.text}</span>
                      <small>{post.source_id ?? 'No source ID'}</small>
                    </td>
                    <td>
                      {post.traffic_label === null
                        ? <UnknownLabel />
                        : <span className={`traffic-label ${post.traffic_label ? 'traffic' : 'non-traffic'}`}>
                            {post.traffic_label ? 'Traffic' : 'Non-traffic'}
                          </span>}
                    </td>
                    <td><OptionalLabel value={post.incident_type} /></td>
                    <td><OptionalLabel value={post.severity} /></td>
                    <td><OptionalLabel value={post.sentiment} /></td>
                    <td className="location-cell">
                      <span>{post.location_text || 'Location unavailable'}</span>
                      <small>{post.occurred_at ?? 'Time unavailable'}</small>
                    </td>
                  </tr>
                ))}
                {!loading && posts?.results.length === 0 && (
                  <tr>
                    <td className="empty-table" colSpan={6}>No posts match this search.</td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>

          <footer className="table-footer">
            <span>
              {posts ? `Showing ${posts.count === 0 ? 0 : (page - 1) * 25 + 1}–${Math.min(page * 25, posts.count)} of ${posts.count.toLocaleString()}` : 'Loading'}
            </span>
            <div className="pagination-controls">
              <button disabled={page <= 1 || loading} onClick={() => {
                setLoading(true)
                setPage(page - 1)
              }} type="button">
                Previous
              </button>
              <span>Page {page} of {totalPages}</span>
              <button disabled={page >= totalPages || loading} onClick={() => {
                setLoading(true)
                setPage(page + 1)
              }} type="button">
                Next
              </button>
            </div>
          </footer>
        </section>

        <p className="data-note">
          Incident type, severity, sentiment, timestamps, and coordinates remain unassigned
          until labeled data or reliable metadata are available.
        </p>
      </main>
    </div>
  )
}

function StatCard({
  label,
  value,
  icon,
  accent,
}: {
  label: string
  value: number | undefined
  icon: string
  accent: string
}) {
  return (
    <article className="stat-card">
      <div className={`stat-icon ${accent}`}>{icon}</div>
      <div>
        <span className="stat-label">{label}</span>
        <strong>{value === undefined ? '—' : value.toLocaleString()}</strong>
      </div>
    </article>
  )
}

function OptionalLabel({ value }: { value: string | null }) {
  return value ? <span className="optional-value">{value.replaceAll('_', ' ')}</span> : <UnknownLabel />
}

function UnknownLabel() {
  return <span className="unknown-label">Not labeled</span>
}

export default App
