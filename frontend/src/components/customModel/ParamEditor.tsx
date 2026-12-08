/**
 * Auto-split from pages/CustomModel.tsx (batch 4 refactor).
 * Module: ParamEditor
 */
import type { Layer } from './types'

// ── Layer Param Editor ────────────────────────────────────────────────────────

export function ParamEditor({
  layer,
  onChange,
}: {
  layer: Layer
  onChange: (params: Record<string, number>) => void
}) {
  const p = layer.params

  const inp = (
    key: string, label: string,
    min: number, max: number, step = 1,
  ) => (
    <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 6 }}>
      <label style={{ fontSize: 11, color: 'var(--text2)', width: 80, flexShrink: 0 }}>{label}</label>
      <input
        type="number" min={min} max={max} step={step}
        value={p[key] ?? 0}
        onChange={e => onChange({ ...p, [key]: Number(e.target.value) })}
        style={{
          flex: 1, padding: '4px 8px', background: 'var(--surface3)',
          border: '1px solid var(--border2)', borderRadius: 4,
          color: 'var(--text)', fontSize: 12, fontFamily: 'inherit',
        }}
      />
    </div>
  )

  if (layer.type === 'conv2d') return (
    <div>
      {inp('filters',     'Filters',     1, 512)}
      {inp('kernel_size', 'Kernel',      1, 7)}
      {inp('stride',      'Stride',      1, 4)}
      {inp('padding',     'Padding',     0, 3)}
    </div>
  )
  if (layer.type === 'conv1x1') return (
    <div>{inp('filters', 'Filters', 1, 512)}</div>
  )
  if (layer.type === 'conv_block' || layer.type === 'residual_block' || layer.type === 'dwsep_block') return (
    <div>
      {inp('filters', 'Filters', 1, 512)}
      {inp('stride',  'Stride',  1, 2)}
    </div>
  )
  if (layer.type === 'groupnorm') return (
    <div>{inp('groups', 'Groups', 1, 32)}</div>
  )
  if (layer.type === 'maxpool2d' || layer.type === 'avgpool2d') return (
    <div>
      {inp('kernel_size', 'Kernel', 2, 4)}
      {inp('stride',      'Stride', 1, 4)}
    </div>
  )
  if (layer.type === 'dropout') return (
    <div>
      <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 6 }}>
        <label style={{ fontSize: 11, color: 'var(--text2)', width: 80 }}>Dropout p</label>
        <input
          type="range" min={0} max={1} step={0.05}
          value={p.p ?? 0.5}
          onChange={e => onChange({ ...p, p: Number(e.target.value) })}
          style={{ flex: 1 }}
        />
        <span style={{ fontSize: 11, color: 'var(--text)', fontFamily: 'monospace', width: 32 }}>
          {(p.p ?? 0.5).toFixed(2)}
        </span>
      </div>
    </div>
  )
  if (layer.type === 'linear') return (
    <div>{inp('out_features', 'Out features', 1, 4096)}</div>
  )
  return <p style={{ fontSize: 11, color: 'var(--text3)', fontStyle: 'italic' }}>No parameters</p>
}

// ── Main Component ────────────────────────────────────────────────────────────
