import { useEffect, useRef, useState } from 'react'
import { useNavigate, useParams } from 'react-router-dom'
import { Upload, Loader, Eye, Layers, Lightbulb } from 'lucide-react'
import api, { type Project, type TrainingRun, type ExplainResult, type ExplainLayer } from '../api'
import { PageHeader, Card, Field, Select, Slider, Btn, Toggle, InfoBanner } from '../components/ui'

// Teaching page: run one photo through a detector and look at what happens inside.
// Heatmaps are EigenCAM (no gradients, works on any layer); feature maps are the raw
// per-filter outputs. All images are rendered server-side and loaded by URL.

const PRETRAINED = [
  { value: 'yolo26n.pt', label: 'YOLO26 Nano (newest)' },
  { value: 'yolo26s.pt', label: 'YOLO26 Small' },
  { value: 'yolo11n.pt', label: 'YOLO11 Nano' },
  { value: 'yolo11s.pt', label: 'YOLO11 Small' },
]

// Plain-language meaning of each block type, so the layer list reads like a story.
const BLOCK_INFO: Record<string, string> = {
  Conv:     'Slides small filters over the picture. When it steps 2 pixels at a time it also halves the size.',
  C3k2:     'A stack of filters with a shortcut around it. Refines what the earlier layers found.',
  C2f:      'A stack of filters with a shortcut around it. Refines what the earlier layers found.',
  SPPF:     'Pools the map at several sizes, so the model sees both small details and the wider scene.',
  C2PSA:    'Attention: lets far-apart parts of the picture share information ("this wheel belongs to that bus").',
  Upsample: 'Doubles the size of the map so coarse "what" information can be matched with fine "where" detail.',
  Concat:   'Joins this map with an earlier one (a skip connection), mixing detail and meaning.',
}

// Coarser maps = later in the network = more abstract features.
function stageOf(l: ExplainLayer): { name: string; meaning: string } {
  const stride = 640 / l.width
  if (stride <= 4)  return { name: 'Early', meaning: 'edges, colours and simple textures' }
  if (stride <= 8)  return { name: 'Middle', meaning: 'textures and object parts (wheels, faces, windows)' }
  return { name: 'Late', meaning: 'whole objects and the scene around them' }
}

function errMsg(e: unknown): string {
  const ax = e as { response?: { data?: { detail?: string } }; message?: string }
  return ax?.response?.data?.detail ?? ax?.message ?? 'unknown error'
}

export default function SeeInside() {
  const { id } = useParams<{ id: string }>()
  const projectId = Number(id)
  const navigate  = useNavigate()

  const [project, setProject] = useState<Project | null>(null)
  const [runs,    setRuns]    = useState<TrainingRun[]>([])
  // "p:yolo26n.pt" for a pre-trained model, "r:12" for training run #12
  const [choice,  setChoice]  = useState('p:yolo26n.pt')
  const [conf,    setConf]    = useState(0.25)

  const [imgSrc,  setImgSrc]  = useState('')
  const [result,  setResult]  = useState<ExplainResult | null>(null)
  const [running, setRunning] = useState(false)
  const [error,   setError]   = useState('')
  const fileRef = useRef<HTMLInputElement>(null)
  const [lastFile, setLastFile] = useState<File | null>(null)

  // Heatmap controls (-1 = layers feeding the detection head)
  const [heatLayer,  setHeatLayer]  = useState(-1)
  const [focus,      setFocus]      = useState(false)
  const [heatAlpha,  setHeatAlpha]  = useState(0.5)
  const [showBoxes,  setShowBoxes]  = useState(true)
  const [heatLoading, setHeatLoading] = useState(false)

  // Layer explorer
  const [layerPos,   setLayerPos]   = useState(0)   // position in result.layers
  const [count,      setCount]      = useState('16')
  const [featLoading, setFeatLoading] = useState(false)

  useEffect(() => {
    api.get(`/projects/${projectId}`).then(r => setProject(r.data)).catch(() => {})
    api.get(`/projects/${projectId}/training/runs`).then(r => {
      setRuns((r.data as TrainingRun[]).filter(run => run.status === 'done' && run.model_path))
    }).catch(() => {})
  }, [projectId])

  const run = async (file: File) => {
    setLastFile(file)
    setRunning(true); setError('')
    try {
      const fd = new FormData()
      fd.append('file', file)
      fd.append('conf', String(conf))
      if (choice.startsWith('r:')) {
        fd.append('run_id', choice.slice(2)); fd.append('project_id', String(projectId))
      } else {
        fd.append('model_name', choice.slice(2))
      }
      const res = await api.post('/explain/run', fd)
      const data: ExplainResult = res.data
      setResult(data)
      setHeatLayer(-1); setHeatLoading(true); setFeatLoading(true)
      // Start the explorer on an early layer: edges are the easiest thing to recognise.
      setLayerPos(Math.min(2, data.layers.length - 1))
    } catch (e) {
      setError(errMsg(e))
    } finally { setRunning(false) }
  }

  const pick = (f: File) => { setImgSrc(URL.createObjectURL(f)); setResult(null); run(f) }

  const layer  = result?.layers[layerPos]
  const stage  = layer ? stageOf(layer) : null
  const heatUrl = result
    ? `/api/explain/${result.result_id}/heatmap?layer=${heatLayer}&focus=${focus}` : ''
  const featUrl = result && layer
    ? `/api/explain/${result.result_id}/features?layer=${layer.index}&count=${count}` : ''
  const heatLabel = heatLayer === -1
    ? `the whole detector (layers ${result?.head_layers.join(', ')})` : `layer ${heatLayer}`

  return (
    <div style={{ maxWidth: 1080, margin: '0 auto' }}>
      <PageHeader back={() => navigate(`/projects/${projectId}/images`)}
        title="See Inside the Model" subtitle={project?.name} />

      <InfoBanner>
        A detector is a stack of <strong>layers</strong>. Each one turns the picture into a set of
        <strong> feature maps</strong>: grids that light up where a learned pattern appears. Early layers
        react to edges and colours; later ones react to parts and whole objects. Upload a photo to watch
        that happen, and to see <strong>where the model looks</strong> when it finds something.
      </InfoBanner>

      <div style={{ display: 'grid', gridTemplateColumns: '260px 1fr', gap: 16 }}>

        {/* ── Sidebar ── */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          <Card style={{ padding: 16, display: 'flex', flexDirection: 'column', gap: 14 }}>
            <Field label="Model">
              <Select value={choice} onChange={setChoice}>
                <optgroup label="Pre-trained (80 everyday objects)">
                  {PRETRAINED.map(m => <option key={m.value} value={`p:${m.value}`}>{m.label}</option>)}
                </optgroup>
                {runs.length > 0 && (
                  <optgroup label="My trained models">
                    {runs.map(r => (
                      <option key={r.id} value={`r:${r.id}`}>
                        Run #{r.id} · {r.model_base}
                        {r.results?.mAP50 ? ` · ${(r.results.mAP50 * 100).toFixed(1)}%` : ''}
                      </option>
                    ))}
                  </optgroup>
                )}
              </Select>
            </Field>

            <div>
              <Slider label="Confidence" value={conf} onChange={setConf}
                min={0.05} max={0.9} step={0.05} format={v => `${Math.round(v * 100)}%`} />
              <p style={{ fontSize: 10, color: 'var(--text3)', lineHeight: 1.5, marginTop: 4 }}>
                Only boxes the model is at least this sure about are shown.
              </p>
            </div>

            <Btn variant="primary" onClick={() => fileRef.current?.click()} disabled={running}
              style={{ justifyContent: 'center' }}>
              {running ? <><Loader size={12} className="animate-spin" /> Looking inside…</>
                       : <><Upload size={12} /> {imgSrc ? 'Try another photo' : 'Upload a photo'}</>}
            </Btn>
            {result && lastFile && (
              <Btn size="sm" variant="ghost" disabled={running} style={{ justifyContent: 'center' }}
                onClick={() => run(lastFile)}>
                Re-run with these settings
              </Btn>
            )}
            <input ref={fileRef} type="file" accept="image/*" style={{ display: 'none' }}
              onChange={e => { const f = e.target.files?.[0]; if (f) pick(f); e.target.value = '' }} />

            {result && (
              <p style={{ fontSize: 10, color: 'var(--text3)', lineHeight: 1.5 }}>
                {result.model} · {result.layers.length} layers · ran on {result.device === 'cuda' ? 'GPU' : 'CPU'}
              </p>
            )}
          </Card>

          <Card style={{ padding: 14 }}>
            <p style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 12, fontWeight: 600,
              color: 'var(--text2)', marginBottom: 6 }}>
              <Lightbulb size={12} /> Things to try
            </p>
            <ul style={{ fontSize: 11, color: 'var(--text3)', lineHeight: 1.6, paddingLeft: 16, margin: 0 }}>
              <li>Drag the layer slider from left to right and watch the maps get smaller and more abstract.</li>
              <li>Turn on <em>Focus on found objects</em> to see which part of each object mattered most.</li>
              <li>Try your own trained model. If it looks at the background instead of the object,
                it may be "cheating" (e.g. spotting boats by finding water). Add more varied photos.</li>
            </ul>
          </Card>
        </div>

        {/* ── Main ── */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          {error && (
            <Card style={{ padding: 12 }}>
              <p style={{ fontSize: 12, color: 'var(--danger)' }}>{error}</p>
            </Card>
          )}

          {!imgSrc ? (
            <Card style={{ padding: 16 }}>
              <div onClick={() => fileRef.current?.click()} style={{
                border: '2px dashed var(--border2)', borderRadius: 8, padding: 56, cursor: 'pointer',
                display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 10,
              }}>
                <Eye size={36} style={{ color: 'var(--text3)', opacity: 0.35 }} />
                <p style={{ fontSize: 13, color: 'var(--text3)' }}>Upload a photo to look inside the model</p>
                <p style={{ fontSize: 11, color: 'var(--text3)', opacity: 0.7 }}>
                  Photos with people, cars or animals work well with the pre-trained models
                </p>
              </div>
            </Card>
          ) : (
            <>
              {/* Where it looks */}
              <Card style={{ padding: 16, display: 'flex', flexDirection: 'column', gap: 12 }}>
                <div>
                  <p style={{ fontSize: 14, fontWeight: 600, color: 'var(--text)' }}>Where the model looks</p>
                  <p style={{ fontSize: 11, color: 'var(--text3)', lineHeight: 1.5, marginTop: 2 }}>
                    Red = the strongest pattern in {heatLabel}; blue = little activity. Made with
                    EigenCAM, which needs no extra training.
                  </p>
                </div>

                <div style={{ position: 'relative', lineHeight: 0 }}>
                  <img src={imgSrc} alt="your photo"
                    style={{ width: '100%', display: 'block', borderRadius: 6, border: '1px solid var(--border)' }} />
                  {result && (
                    <img key={heatUrl} src={heatUrl} alt="heatmap"
                      onLoad={() => setHeatLoading(false)} onError={() => setHeatLoading(false)}
                      style={{ position: 'absolute', inset: 0, width: '100%', height: '100%',
                        opacity: heatAlpha, borderRadius: 6, pointerEvents: 'none' }} />
                  )}
                  {result && showBoxes && result.detections.map((d, i) => (
                    <div key={i} style={{
                      position: 'absolute', left: `${d.x * 100}%`, top: `${d.y * 100}%`,
                      width: `${d.w * 100}%`, height: `${d.h * 100}%`,
                      border: '2px solid #fff', borderRadius: 2, pointerEvents: 'none',
                      boxShadow: '0 0 0 1px rgba(0,0,0,0.5)',
                    }}>
                      <span style={{ position: 'absolute', top: 0, left: -2, transform: 'translateY(-100%)',
                        background: '#fff', color: '#111', fontSize: 10, fontWeight: 600,
                        padding: '1px 5px', borderRadius: 2, whiteSpace: 'nowrap', lineHeight: 1.4 }}>
                        {d.class_name} {Math.round(d.conf * 100)}%
                      </span>
                    </div>
                  ))}
                  {(running || heatLoading) && (
                    <div style={{ position: 'absolute', inset: 0, display: 'flex', alignItems: 'center',
                      justifyContent: 'center', gap: 8, background: 'rgba(0,0,0,0.3)', borderRadius: 6,
                      color: '#fff', fontSize: 13, lineHeight: 1.4 }}>
                      <Loader size={16} className="animate-spin" />
                      {running ? 'Running the photo through every layer…' : 'Drawing heatmap…'}
                    </div>
                  )}
                </div>

                {result && (
                  <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 12, alignItems: 'end' }}>
                    <Field label="Heatmap from">
                      <Select value={String(heatLayer)} onChange={v => { setHeatLoading(true); setHeatLayer(Number(v)) }}>
                        <option value="-1">Whole detector (recommended)</option>
                        {result.layers.map(l => (
                          <option key={l.index} value={l.index}>Layer {l.index} · {l.type}</option>
                        ))}
                      </Select>
                    </Field>
                    <Slider label="Heatmap strength" value={heatAlpha} onChange={setHeatAlpha}
                      min={0} max={1} step={0.05} format={v => `${Math.round(v * 100)}%`} />
                    <Toggle checked={focus} label="Focus on found objects"
                      onChange={v => { setHeatLoading(true); setFocus(v) }} />
                    <Toggle checked={showBoxes} onChange={setShowBoxes} label="Show boxes" />
                  </div>
                )}
                {result && result.detections.length === 0 && (
                  <p style={{ fontSize: 12, color: 'var(--text3)' }}>
                    Nothing found above {Math.round(conf * 100)}% confidence. The heatmap still shows
                    what the model paid attention to. Try lowering the confidence.
                  </p>
                )}
              </Card>

              {/* Layer explorer */}
              {result && layer && stage && (
                <Card style={{ padding: 16, display: 'flex', flexDirection: 'column', gap: 12 }}>
                  <div style={{ display: 'flex', alignItems: 'baseline', justifyContent: 'space-between', gap: 12 }}>
                    <p style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 14, fontWeight: 600, color: 'var(--text)' }}>
                      <Layers size={14} /> Layer explorer
                    </p>
                    <span style={{ fontSize: 11, color: 'var(--text3)' }}>
                      layer {layerPos + 1} of {result.layers.length}
                    </span>
                  </div>

                  <input type="range" min={0} max={result.layers.length - 1} step={1} value={layerPos}
                    aria-label="Layer"
                    onChange={e => { setFeatLoading(true); setLayerPos(Number(e.target.value)) }}
                    style={{ width: '100%', accentColor: 'var(--accent)' }} />
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 10, color: 'var(--text3)', marginTop: -6 }}>
                    <span>← input photo</span><span>closer to the answer →</span>
                  </div>

                  <div style={{ padding: '10px 12px', background: 'var(--surface2)', borderRadius: 6,
                    fontSize: 12, color: 'var(--text2)', lineHeight: 1.6 }}>
                    <strong style={{ color: 'var(--text)' }}>Layer {layer.index} · {layer.type}</strong>
                    {' '}· {layer.channels} filters · {layer.width}×{layer.height} map
                    <br />
                    <span style={{ color: 'var(--accent)' }}>{stage.name} layer</span>: tends to respond to {stage.meaning}.
                    <br />
                    {BLOCK_INFO[layer.type] ?? 'A building block of the network.'}
                    {layer.type === 'Concat' && layer.inputs.length > 1 && (
                      <> Here it joins layers {layer.inputs.join(' and ')}.</>
                    )}
                  </div>

                  <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
                    <span style={{ fontSize: 12, color: 'var(--text2)' }}>
                      The {count} most active filters (bright = this filter found its pattern here):
                    </span>
                    <div style={{ width: 110 }}>
                      <Select value={count} onChange={v => { setFeatLoading(true); setCount(v) }}>
                        <option value="9">9 filters</option>
                        <option value="16">16 filters</option>
                        <option value="36">36 filters</option>
                        <option value="64">64 filters</option>
                      </Select>
                    </div>
                    <Btn size="sm" variant="ghost" style={{ border: '1px solid var(--border)' }}
                      onClick={() => { setHeatLoading(true); setHeatLayer(layer.index) }}
                      disabled={heatLayer === layer.index}>
                      Show this layer's heatmap ↑
                    </Btn>
                  </div>

                  <div style={{ position: 'relative', lineHeight: 0, maxWidth: 560 }}>
                    <img key={featUrl} src={featUrl} alt={`feature maps of layer ${layer.index}`}
                      onLoad={() => setFeatLoading(false)} onError={() => setFeatLoading(false)}
                      style={{ width: '100%', display: 'block', borderRadius: 6, imageRendering: 'pixelated' }} />
                    {featLoading && (
                      <div style={{ position: 'absolute', inset: 0, display: 'flex', alignItems: 'center',
                        justifyContent: 'center', background: 'rgba(0,0,0,0.3)', borderRadius: 6 }}>
                        <Loader size={16} className="animate-spin" style={{ color: '#fff' }} />
                      </div>
                    )}
                  </div>
                </Card>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  )
}
