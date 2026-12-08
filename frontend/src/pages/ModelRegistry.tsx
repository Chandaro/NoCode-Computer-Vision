/**
 * ModelRegistry — cross-project view of every trained model.
 *
 * Aggregates finished YOLO / classification / custom-arch runs plus globally
 * registered external models via GET /api/registry/models. Filter by kind,
 * see the headline metric, weight-file presence, and jump back to the
 * project page that owns the model.
 */
import { useEffect, useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import { Boxes, ExternalLink, FolderOpen, Loader } from 'lucide-react'
import api from '../api'
import { PageHeader, Badge, Btn, Empty } from '../components/ui'

type Kind = 'detection' | 'classification' | 'custom' | 'external'

interface RegistryEntry {
  id: number
  kind: Kind
  name: string
  project_id: number | null
  project: string | null
  status: string
  created_at: string
  model_path: string
  model_exists: boolean
  metrics: Record<string, number>
  primary: { label: string; value: number } | null
  task?: string
  link: string | null
}

const KIND_META: Record<Kind, { label: string; color: 'green' | 'blue' | 'purple' | 'yellow' }> = {
  detection:      { label: 'Detection',      color: 'green'  },
  classification: { label: 'Classification', color: 'blue'   },
  custom:         { label: 'Custom arch',    color: 'purple' },
  external:       { label: 'External',       color: 'yellow' },
}

const FILTERS: Array<{ key: Kind | 'all'; label: string }> = [
  { key: 'all',            label: 'All'            },
  { key: 'detection',      label: 'Detection'      },
  { key: 'classification', label: 'Classification' },
  { key: 'custom',         label: 'Custom arch'    },
  { key: 'external',       label: 'External'       },
]

function fmtMetric(v: number): string {
  return v <= 1 ? `${(v * 100).toFixed(1)}%` : v.toFixed(4)
}

export default function ModelRegistry() {
  const [entries, setEntries] = useState<RegistryEntry[] | null>(null)
  const [error,   setError]   = useState('')
  const [filter,  setFilter]  = useState<Kind | 'all'>('all')

  useEffect(() => {
    api.get('/registry/models')
      .then(r => { setEntries(r.data); setError('') })
      .catch(() => { setEntries([]); setError("Can't reach the NoCode CV server.") })
  }, [])

  const shown = useMemo(
    () => (entries ?? []).filter(e => filter === 'all' || e.kind === filter),
    [entries, filter])

  const counts = useMemo(() => {
    const c: Record<string, number> = {}
    for (const e of entries ?? []) c[e.kind] = (c[e.kind] ?? 0) + 1
    return c
  }, [entries])

  return (
    <div style={{ maxWidth: 1080, margin: '0 auto' }}>
      <PageHeader
        title="Model Registry"
        subtitle="Every trained checkpoint across all projects, in one place."
        khmer="សៀវភៅគំរូ"
      />

      {/* Filter chips */}
      <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', marginBottom: 18 }}>
        {FILTERS.map(f => (
          <Btn key={f.key} onClick={() => setFilter(f.key)}
            style={{
              padding: '5px 12px', fontSize: 12,
              border: `1px solid ${filter === f.key ? 'var(--accent)' : 'var(--border)'}`,
              background: filter === f.key ? 'color-mix(in srgb, var(--accent) 18%, transparent)' : 'transparent',
              color: filter === f.key ? 'var(--text)' : 'var(--text2)',
            }}>
            {f.label}{f.key !== 'all' && counts[f.key] ? ` (${counts[f.key]})` : ''}
          </Btn>
        ))}
      </div>

      {error && <p style={{ color: 'var(--red, #f87171)', fontSize: 13, marginBottom: 14 }}>{error}</p>}

      {entries === null ? (
        <div role="status" style={{ display: 'flex', alignItems: 'center', gap: 10, color: 'var(--text3)', fontSize: 13, padding: '48px 0', justifyContent: 'center' }}>
          <span className="kh-blink"><Loader size={18} /></span> Scanning projects…
        </div>
      ) : shown.length === 0 ? (
        <Empty icon={Boxes} message="No models registered yet"
          sub="Train a YOLO, classification, or custom model — finished runs appear here automatically." />
      ) : (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          {shown.map(e => (
            <div key={`${e.kind}-${e.id}`} style={{
              display: 'flex', alignItems: 'center', gap: 14, padding: '12px 16px',
              border: '1px solid var(--border)', borderRadius: 10,
              background: 'color-mix(in srgb, var(--bg2) 60%, transparent)',
            }}>
              <Badge color={KIND_META[e.kind].color}>{KIND_META[e.kind].label}</Badge>

              <div style={{ minWidth: 0, flex: 1 }}>
                <div style={{ fontSize: 14, color: 'var(--text)', overflow: 'hidden',
                  textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                  {e.name}
                  {e.task ? <span style={{ color: 'var(--text3)', fontSize: 12 }}> · {e.task}</span> : null}
                </div>
                <div style={{ fontSize: 12, color: 'var(--text3)', marginTop: 2 }}>
                  {e.project
                    ? <Link to={`/projects/${e.project_id}/${e.kind === 'detection' ? 'train' : e.kind === 'classification' ? 'classify' : 'custom'}`}
                        style={{ color: 'var(--text2)', textDecoration: 'none' }}>
                        <FolderOpen size={11} style={{ verticalAlign: -1, marginRight: 4 }} />{e.project}
                      </Link>
                    : 'Global · any project'}
                  {e.created_at ? <span> · {e.created_at.slice(0, 16).replace('T', ' ')}</span> : null}
                </div>
              </div>

              {e.primary && (
                <div style={{ textAlign: 'right', fontSize: 13, color: 'var(--accent)',
                  fontFamily: 'JetBrains Mono Variable, JetBrains Mono, monospace', whiteSpace: 'nowrap' }}>
                  {fmtMetric(e.primary.value)}
                  <div style={{ fontSize: 10, color: 'var(--text3)' }}>{e.primary.label}</div>
                </div>
              )}

              <Badge color={e.model_exists ? 'green' : 'red'}>
                {e.model_exists ? 'weights on disk' : 'missing'}
              </Badge>

              {e.link && (
                <Link to={e.link} style={{ color: 'var(--text3)', display: 'flex' }}
                  title="Open in project">
                  <ExternalLink size={14} />
                </Link>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
