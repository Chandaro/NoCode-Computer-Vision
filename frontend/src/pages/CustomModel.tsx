import { ParamEditor } from '../components/customModel/ParamEditor'
import { buildActivationSequence } from '../components/customModel/activationOps'
import { LAYER_CATEGORY, LAYER_DESCRIPTIONS, LAYER_DISPLAY, getParamsPreview } from '../components/customModel/layerInfo'
import { ALL_LAYER_TYPES, DEFAULT_LAYERS, DEFAULT_PARAMS, LAYER_CSS, PRESETS, SPACING } from '../components/customModel/layers'
import { buildScene, draw2DScene, easeInOut } from '../components/customModel/scene3d'
import { computeAllShapes, estimateParams, isValidShape, uid } from '../components/customModel/shapes'
import type { CustomConfig, CustomRun, Layer, LayerType } from '../components/customModel/types'
import { setSampleInputImage } from '../components/customModel/sampleImage'
import { useEffect, useRef, useState, useCallback } from 'react'
import { useNavigate, useParams } from 'react-router-dom'
import * as THREE from 'three'
import api from '../api'
import { PageHeader, Btn, Badge } from '../components/ui'
import ConvBuilderGuide from '../components/ConvBuilderGuide'
import EstimateCard from '../components/EstimateCard'
import { Cpu } from 'lucide-react'
import {
  LineChart, Line, BarChart, Bar, Cell,
  XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid,
} from 'recharts'

// ── Main Component ────────────────────────────────────────────────────────────

export default function CustomModel() {
  const { id } = useParams<{ id: string }>()
  const projectId = Number(id)
  const navigate  = useNavigate()

  // Project info
  const [projectName, setProjectName] = useState('…')

  // Config state
  const [layers,   setLayers]   = useState<Layer[]>(DEFAULT_LAYERS)
  const [inputH,   setInputH]   = useState(96)
  const [inputW,   setInputW]   = useState(96)
  // Transfer learning ('pretrained' layers[0]) vs from-scratch ('custom')
  const archMode: 'custom' | 'pretrained' =
    layers[0]?.type === 'pretrained' ? 'pretrained' : 'custom'
  const backbone = layers[0]?.type === 'pretrained' ? (layers[0].params.model ?? 0) : 0
  const freeze   = layers[0]?.type === 'pretrained' ? (layers[0].params.freeze ?? 0) : 0
  const customLayersRef = useRef<Layer[]>(DEFAULT_LAYERS)
  const [modelName, setModelName] = useState('My Model')
  const [savedConfig, setSavedConfig] = useState<CustomConfig | null>(null)
  const [loading, setLoading] = useState(false)
  const [numClasses, setNumClasses] = useState(2)

  // Selected layer
  const [selectedId, setSelectedId] = useState<string | null>(null)

  // Training state
  const [epochs,    setEpochs]    = useState(20)
  const [batch,     setBatch]     = useState(32)
  const [lr,        setLr]        = useState(0.001)
  const [valSplit,  setValSplit]   = useState(0.2)
  const [patience,  setPatience]  = useState(0)
  // Optimizer
  const [optimizer,    setOptimizer]    = useState('Adam')
  const [weightDecay,  setWeightDecay]  = useState(0.0)
  const [momentum,     setMomentum]     = useState(0.9)
  const [warmupEpochs, setWarmupEpochs] = useState(0)
  // Augmentation
  // LR Scheduler
  const [lrScheduler, setLrScheduler] = useState('cosine')
  const [stepSize,    setStepSize]    = useState(10)
  const [stepGamma,   setStepGamma]   = useState(0.1)
  // Regularisation
  const [labelSmoothing, setLabelSmoothing] = useState(0.0)
  // Quality
  const [useAmp,       setUseAmp]       = useState(true)
  const [gradClip,     setGradClip]     = useState(1.0)
  const [classWeights, setClassWeights] = useState(false)
  // Augmentation
  const [showAug,    setShowAug]    = useState(false)
  const [fliplr,     setFliplr]     = useState(0.5)
  const [flipud,     setFlipud]     = useState(0.0)
  const [degrees,    setDegrees]    = useState(0.0)
  const [translate,  setTranslate]  = useState(0.0)
  const [scale,      setScale]      = useState(0.0)
  const [brightness, setBrightness] = useState(0.2)
  const [contrast,   setContrast]   = useState(0.2)
  const [saturation, setSaturation] = useState(0.2)
  const [erasing,    setErasing]    = useState(0.0)
  const [mixup,      setMixup]      = useState(0.0)
  // Chart
  const [chartData, setChartData] = useState<{epoch:number; accuracy:number; trainLoss:number; valLoss:number}[]>([])
  // All runs (for comparison)
  const [allRuns, setAllRuns] = useState<CustomRun[]>([])

  const [activeRun, setActiveRun] = useState<CustomRun | null>(null)
  const [logs,   setLogs]   = useState<string[]>([])
  const [estimate, setEstimate] = useState<any | null>(null)

  // ── Inference ─────────────────────────────────────────────────────────────
  const [inferRunId,    setInferRunId]    = useState('')
  const [inferFile,     setInferFile]     = useState<File | null>(null)
  const [inferPreview,  setInferPreview]  = useState<string | null>(null)
  const [inferRunning,  setInferRunning]  = useState(false)
  const [inferResult,   setInferResult]   = useState<{top1:{class_name:string;probability:number};top5:{class_name:string;probability:number}[]} | null>(null)
  const [gradcam,       setGradcam]       = useState<{overlay_b64:string;heatmap_b64:string;class_name:string;probability:number} | null>(null)
  const [gradcamRunning, setGradcamRunning] = useState(false)
  const [gradcamErr,    setGradcamErr]    = useState('')
  const [onnxExporting, setOnnxExporting] = useState<number | null>(null)
  const [expandedRun,   setExpandedRun]   = useState<number | null>(null)
  const inferFileRef = useRef<HTMLInputElement>(null)
  const logRef  = useRef<HTMLDivElement>(null)
  const sseRef  = useRef<EventSource | null>(null)

  // Pre-flight resource estimate (debounced) — for custom CNN or backbone
  useEffect(() => {
    const t = setTimeout(() => {
      api.get(`/projects/${projectId}/custom/estimate`, {
        params: {
          input_h: inputH, input_w: inputW, batch,
          pretrained: archMode === 'pretrained',
          backbone, freeze: archMode === 'pretrained' && freeze === 0,
          params: estimateParams(layers, inputH, inputW),
        },
      }).then(r => setEstimate(r.data)).catch(() => setEstimate(null))
    }, 300)
    return () => clearTimeout(t)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [projectId, inputH, inputW, batch, archMode, backbone, freeze, layers])

  // Add layer dropdown
  const [showAddMenu, setShowAddMenu] = useState(false)
  const [hoveredAddType, setHoveredAddType] = useState<LayerType | null>(null)

  // Drag-and-drop reorder state
  const [dragIdx,     setDragIdx]     = useState<number | null>(null)
  const [dragOverIdx, setDragOverIdx] = useState<number | null>(null)
  const dragIdxRef  = useRef<number | null>(null)
  const didDragRef  = useRef(false)

  // Three.js refs
  const canvasRef       = useRef<HTMLDivElement>(null)
  const rendererRef     = useRef<THREE.WebGLRenderer | null>(null)
  const sceneRef        = useRef<THREE.Scene | null>(null)
  const cameraRef       = useRef<THREE.PerspectiveCamera | null>(null)
  const animFrameRef    = useRef<number>(0)
  const particlesRef    = useRef<THREE.Mesh[]>([])
  const cameraUpdateRef = useRef<() => void>(() => {})
  const [autoRotate, setAutoRotate] = useState(true)
  const autoRotateRef = useRef(true)
  const [viewMode, setViewMode] = useState<'color' | 'image'>('color')
  const [viewDim,  setViewDim]  = useState<'3d' | '2d'>('3d')
  // Bumped when a real dataset sample image finishes loading, to force the
  // 3D / 2D scenes to regenerate their input texture with the real image.
  const [sampleVersion, setSampleVersion] = useState(0)
  const [sampleLoading, setSampleLoading] = useState(false)
  const canvas2DRef = useRef<HTMLCanvasElement>(null)

  // Orbit state — slightly dramatic angle by default
  const orbitRef = useRef({ theta: 0.5, phi: 0.92, radius: 13, dragging: false, lastX: 0, lastY: 0 })

  // Free-fly camera (Blender/UE style)
  const [flyMode, setFlyMode] = useState(false)
  const flyModeRef = useRef(false)
  const flyRef = useRef({
    yaw: Math.PI,
    pitch: -0.15,
    pos: new THREE.Vector3(0, 1.5, 8),
    keys: new Set<string>(),
    speed: 0.12,
  })

  // Debounce timer
  const autoSaveTimer = useRef<ReturnType<typeof setTimeout> | null>(null)

  // ── Load project + configs ────────────────────────────────────────────────

  useEffect(() => {
    const load = async () => {
      setLoading(true)
      try {
        const [pRes, cfgRes, runsRes] = await Promise.all([
          api.get(`/projects/${projectId}`),
          api.get(`/projects/${projectId}/custom/configs`),
          api.get(`/projects/${projectId}/custom/runs`),
        ])
        setProjectName(pRes.data.name)
        setNumClasses(pRes.data.classes?.length ?? 2)
        setAllRuns(runsRes.data)
        const cfgs: CustomConfig[] = cfgRes.data
        if (cfgs.length > 0) {
          const cfg = cfgs[cfgs.length - 1]
          setSavedConfig(cfg)
          setModelName(cfg.name)
          setLayers(cfg.layers.length > 0 ? cfg.layers : DEFAULT_LAYERS)
          setInputH(cfg.input_h)
          setInputW(cfg.input_w)
        }
      } finally {
        setLoading(false)
      }
    }
    load()
  }, [projectId])

  // ── Auto-save debounce ────────────────────────────────────────────────────

  const triggerAutoSave = useCallback(() => {
    if (autoSaveTimer.current) clearTimeout(autoSaveTimer.current)
    autoSaveTimer.current = setTimeout(async () => {
      try {
        const body = { name: modelName, layers, input_h: inputH, input_w: inputW }
        if (savedConfig) {
          const res = await api.put(`/projects/${projectId}/custom/configs/${savedConfig.id}`, body)
          setSavedConfig(res.data)
        } else {
          const res = await api.post(`/projects/${projectId}/custom/configs`, body)
          setSavedConfig(res.data)
        }
      } catch (e) {
        // Silently ignore
      }
    }, 1000)
  }, [projectId, modelName, layers, inputH, inputW, savedConfig])

  useEffect(() => {
    if (!loading) triggerAutoSave()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [layers, inputH, inputW, modelName])

  // ── Three.js setup ────────────────────────────────────────────────────────

  useEffect(() => {
    if (!canvasRef.current) return

    const container = canvasRef.current
    const w = container.clientWidth
    const h = container.clientHeight

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false })
    renderer.setPixelRatio(window.devicePixelRatio)
    renderer.setSize(w, h)
    renderer.setClearColor(0x0d0d0f, 1)
    renderer.toneMapping        = THREE.ACESFilmicToneMapping
    renderer.toneMappingExposure = 1.3
    container.appendChild(renderer.domElement)
    rendererRef.current = renderer

    const scene = new THREE.Scene()
    sceneRef.current = scene

    const camera = new THREE.PerspectiveCamera(58, w / h, 0.01, 500)
    cameraRef.current = camera

    const animate = () => {
      animFrameRef.current = requestAnimationFrame(animate)

      if (flyModeRef.current) {
        // Free-fly movement
        const { yaw, pitch, pos, keys, speed } = flyRef.current
        const cosP = Math.cos(pitch), sinP = Math.sin(pitch)
        const sinY = Math.sin(yaw),   cosY = Math.cos(yaw)
        const forward = new THREE.Vector3(cosP * sinY, sinP, cosP * cosY)
        const right   = new THREE.Vector3(Math.sin(yaw - Math.PI / 2), 0, Math.cos(yaw - Math.PI / 2))
        if (keys.has('w') || keys.has('arrowup'))    pos.addScaledVector(forward,  speed)
        if (keys.has('s') || keys.has('arrowdown'))  pos.addScaledVector(forward, -speed)
        if (keys.has('a') || keys.has('arrowleft'))  pos.addScaledVector(right,   -speed)
        if (keys.has('d') || keys.has('arrowright')) pos.addScaledVector(right,    speed)
        if (keys.has('e'))                           pos.y += speed
        if (keys.has('q'))                           pos.y -= speed
        camera.position.copy(pos)
        camera.lookAt(pos.clone().add(forward))
      } else {
        // Orbit auto-rotate
        if (!orbitRef.current.dragging && autoRotateRef.current) {
          orbitRef.current.theta += 0.004
          cameraUpdateRef.current()
        }
      }

      // Animate signal particles along connections
      for (const particle of particlesRef.current) {
        const { startZ, endZ, speed, xPhase, yPhase } = particle.userData
        particle.userData.progress = (particle.userData.progress + speed) % 1
        const t = easeInOut(particle.userData.progress)
        particle.position.z = startZ + (endZ - startZ) * t
        particle.position.x = Math.sin(particle.userData.progress * Math.PI * 2 + xPhase) * 0.08
        particle.position.y = Math.sin(particle.userData.progress * Math.PI     + yPhase) * 0.12
      }

      renderer.render(scene, camera)
    }
    animate()

    // Resize observer
    const ro = new ResizeObserver(() => {
      const nw = container.clientWidth
      const nh = container.clientHeight
      renderer.setSize(nw, nh)
      camera.aspect = nw / nh
      camera.updateProjectionMatrix()
    })
    ro.observe(container)

    return () => {
      cancelAnimationFrame(animFrameRef.current)
      ro.disconnect()
      renderer.dispose()
      if (container.contains(renderer.domElement)) {
        container.removeChild(renderer.domElement)
      }
      // Clear refs so scene-build effects skip while in pretrained mode
      rendererRef.current = null
      sceneRef.current    = null
      cameraRef.current   = null
    }
    // Re-run when switching between custom (3D canvas mounted) and pretrained
    // (canvas unmounted): tears down the WebGL loop in pretrained mode and
    // rebuilds it when returning to Build Your Own.
  }, [archMode])

  // Load a random sample image from the project dataset for the input layer.
  // Callable on demand (Shuffle button) and on mount. Cache-busts so each call
  // gets a fresh random pick. Keeps the synthetic "house" default on failure.
  const loadSampleImage = useCallback(() => {
    setSampleLoading(true)
    const img = new Image()
    img.onload = () => {
      setSampleInputImage(img)
      setSampleLoading(false)
      setSampleVersion(v => v + 1)   // trigger scene rebuild with the real image
    }
    img.onerror = () => {
      setSampleInputImage(null)     // no dataset image → keep synthetic default
      setSampleLoading(false)
      setSampleVersion(v => v + 1)
    }
    img.src = `/api/projects/${projectId}/classification/dataset/sample?t=${Date.now()}`
  }, [projectId])

  // Load one on mount / project change
  useEffect(() => {
    setSampleInputImage(null)
    loadSampleImage()
  }, [projectId, loadSampleImage])

  // Pretrained backbones expect ≥96px input. If we land in pretrained mode from a
  // saved small-custom config, bump the input up so training does not crash.
  useEffect(() => {
    if (archMode === 'pretrained' && (inputH < 96 || inputW < 96)) {
      setInputH(224); setInputW(224)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [archMode])

  // Rebuild scene when layers / input size / sample image change
  useEffect(() => {
    if (!sceneRef.current || !cameraRef.current) return
    const activations = viewMode === 'image' ? buildActivationSequence(layers, numClasses) : null
    buildScene(sceneRef.current, layers, inputH, inputW, particlesRef, numClasses, viewMode, activations)
    updateCamera()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [layers, inputH, inputW, numClasses, viewMode, sampleVersion])

  // ── Camera orbit ──────────────────────────────────────────────────────────

  const updateCamera = useCallback(() => {
    const camera = cameraRef.current
    if (!camera) return
    const { theta, phi, radius } = orbitRef.current
    const totalSlots = layers.length + 2  // +1 input, +1 output head
    const target = new THREE.Vector3(0, 0, -(totalSlots - 1) * SPACING / 2)
    camera.position.set(
      target.x + radius * Math.sin(phi) * Math.sin(theta),
      target.y + radius * Math.cos(phi),
      target.z + radius * Math.sin(phi) * Math.cos(theta),
    )
    camera.lookAt(target)
  }, [layers.length])

  // ── Free-fly camera ────────────────────────────────────────────────────────

  const enterFlyMode = useCallback(() => {
    const cam = cameraRef.current
    if (!cam) return
    // Sync position + orientation from current orbit camera
    flyRef.current.pos.copy(cam.position)
    const dir = new THREE.Vector3()
    cam.getWorldDirection(dir)
    flyRef.current.yaw   = Math.atan2(dir.x, dir.z)
    flyRef.current.pitch = Math.asin(Math.max(-1, Math.min(1, dir.y)))
    flyRef.current.keys.clear()
    flyModeRef.current = true
    setFlyMode(true)
    canvasRef.current?.requestPointerLock()
  }, [])

  const exitFlyMode = useCallback(() => {
    flyModeRef.current = false
    flyRef.current.keys.clear()
    setFlyMode(false)
    if (document.pointerLockElement) document.exitPointerLock()
  }, [])

  // Fly mode: keyboard + pointer-lock mouse look
  useEffect(() => {
    if (!flyMode) return

    const onKeyDown = (e: KeyboardEvent) => {
      flyRef.current.keys.add(e.key.toLowerCase())
      if (e.key === 'Escape') exitFlyMode()
      // Prevent WASD from scrolling the page
      if (['w','a','s','d','q','e','arrowup','arrowdown','arrowleft','arrowright'].includes(e.key.toLowerCase()))
        e.preventDefault()
    }
    const onKeyUp = (e: KeyboardEvent) => flyRef.current.keys.delete(e.key.toLowerCase())

    const onMouseMove = (e: MouseEvent) => {
      if (document.pointerLockElement !== canvasRef.current) return
      flyRef.current.yaw  -= e.movementX * 0.002
      flyRef.current.pitch = Math.max(-Math.PI / 2 + 0.05,
        Math.min(Math.PI / 2 - 0.05, flyRef.current.pitch - e.movementY * 0.002))
    }

    const onPointerLockChange = () => {
      if (!document.pointerLockElement) exitFlyMode()
    }

    const onWheel = (e: WheelEvent) => {
      e.preventDefault()
      flyRef.current.speed = Math.max(0.02, Math.min(1.5, flyRef.current.speed * (e.deltaY > 0 ? 1.15 : 0.87)))
    }

    window.addEventListener('keydown', onKeyDown)
    window.addEventListener('keyup', onKeyUp)
    window.addEventListener('mousemove', onMouseMove)
    document.addEventListener('pointerlockchange', onPointerLockChange)
    canvasRef.current?.addEventListener('wheel', onWheel, { passive: false })

    return () => {
      window.removeEventListener('keydown', onKeyDown)
      window.removeEventListener('keyup', onKeyUp)
      window.removeEventListener('mousemove', onMouseMove)
      document.removeEventListener('pointerlockchange', onPointerLockChange)
      canvasRef.current?.removeEventListener('wheel', onWheel)
      flyRef.current.keys.clear()
    }
  }, [flyMode, exitFlyMode])

  // 2D diagram: redraw whenever layers, input size, mode, or view switches to 2D
  useEffect(() => {
    if (viewDim !== '2d' || !canvas2DRef.current) return
    const c   = canvas2DRef.current
    const par = c.parentElement!
    const w   = par.clientWidth  || 800
    const h   = par.clientHeight || 420
    c.width   = w
    c.height  = h
    if (w > 0 && h > 0) {
      const activations = viewMode === 'image' ? buildActivationSequence(layers, numClasses) : null
      draw2DScene(c, layers, inputH, inputW, numClasses, activations)
    }
  }, [viewDim, layers, inputH, inputW, numClasses, viewMode, sampleVersion])

  // Keep cameraUpdateRef current so the animation loop can call it without stale closure
  useEffect(() => {
    cameraUpdateRef.current = updateCamera
  }, [updateCamera])

  // Re-run when layers.length changes
  useEffect(() => { updateCamera() }, [layers.length, updateCamera])

  // ── Mouse orbit handlers ──────────────────────────────────────────────────

  useEffect(() => {
    const container = canvasRef.current
    if (!container) return

    const onDown = (e: MouseEvent) => {
      if (flyModeRef.current) return
      orbitRef.current.dragging = true
      orbitRef.current.lastX    = e.clientX
      orbitRef.current.lastY    = e.clientY
    }
    const onMove = (e: MouseEvent) => {
      if (flyModeRef.current || !orbitRef.current.dragging) return
      const dx = e.clientX - orbitRef.current.lastX
      const dy = e.clientY - orbitRef.current.lastY
      orbitRef.current.lastX  = e.clientX
      orbitRef.current.lastY  = e.clientY
      orbitRef.current.theta -= dx * 0.005
      orbitRef.current.phi    = Math.max(0.1, Math.min(Math.PI - 0.1, orbitRef.current.phi + dy * 0.005))
      updateCamera()
    }
    const onUp   = () => { orbitRef.current.dragging = false }
    const onWheel = (e: WheelEvent) => {
      e.preventDefault()
      orbitRef.current.radius = Math.max(3, Math.min(25, orbitRef.current.radius + e.deltaY * 0.01))
      updateCamera()
    }

    container.addEventListener('mousedown', onDown)
    window.addEventListener('mousemove', onMove)
    window.addEventListener('mouseup', onUp)
    container.addEventListener('wheel', onWheel, { passive: false })

    return () => {
      container.removeEventListener('mousedown', onDown)
      window.removeEventListener('mousemove', onMove)
      window.removeEventListener('mouseup', onUp)
      container.removeEventListener('wheel', onWheel)
    }
  }, [updateCamera])

  // ── Log auto-scroll ───────────────────────────────────────────────────────

  useEffect(() => {
    if (logRef.current) {
      logRef.current.scrollTop = logRef.current.scrollHeight
    }
  }, [logs])

  // ── Training ──────────────────────────────────────────────────────────────

  const loadAllRuns = () =>
    api.get(`/projects/${projectId}/custom/runs`).then(r => setAllRuns(r.data))

  const startTraining = async () => {
    if (!savedConfig) {
      alert('Config is still saving, please wait a moment.')
      return
    }
    setLogs([]); setChartData([])
    try {
      const res = await api.post(`/projects/${projectId}/custom/runs`, {
        config_id: savedConfig.id,
        epochs, batch, lr,
        val_split: valSplit, patience,
        optimizer, weight_decay: weightDecay, momentum, warmup_epochs: warmupEpochs,
        lr_scheduler: lrScheduler, step_size: stepSize, step_gamma: stepGamma,
        label_smoothing: labelSmoothing,
        amp: useAmp, grad_clip: gradClip, class_weights: classWeights,
        fliplr, flipud, degrees, translate, scale,
        brightness, contrast, saturation, erasing, mixup,
      })
      const run: CustomRun = res.data
      setActiveRun(run)
      openSSE(run.id)
    } catch (e: unknown) {
      const msg = (e as { response?: { data?: { detail?: string } } })?.response?.data?.detail ?? String(e)
      setLogs([`Error: ${msg}`])
    }
  }

  const stopRun = async () => {
    if (!activeRun) return
    await api.post(`/projects/${projectId}/custom/runs/${activeRun.id}/stop`)
    setActiveRun(prev => prev ? { ...prev, status: 'stopped' } : prev)
    sseRef.current?.close()
  }

  const deleteRun = async () => {
    if (!activeRun || activeRun.status === 'running') return
    await api.delete(`/projects/${projectId}/custom/runs/${activeRun.id}`)
    setActiveRun(null); setLogs([]); loadAllRuns()
  }

  const exportOnnx = async (runId: number) => {
    setOnnxExporting(runId)
    try {
      const res = await api.post(`/projects/${projectId}/custom/runs/${runId}/export-onnx`,
        {}, { responseType: 'blob' })
      const url = URL.createObjectURL(res.data)
      const a = document.createElement('a')
      a.href = url; a.download = `custom_model_run${runId}.onnx`; a.click()
      URL.revokeObjectURL(url)
    } finally { setOnnxExporting(null) }
  }

  const runInference = async () => {
    if (!inferFile || !inferRunId) return
    setInferRunning(true); setInferResult(null); setGradcam(null); setGradcamErr('')
    try {
      const fd = new FormData()
      fd.append('file', inferFile)
      const res = await api.post(
        `/projects/${projectId}/custom/runs/${inferRunId}/infer`, fd,
        { headers: { 'Content-Type': 'multipart/form-data' } }
      )
      setInferResult(res.data)
    } finally { setInferRunning(false) }
  }

  const runGradcam = async () => {
    if (!inferFile || !inferRunId) return
    setGradcamRunning(true); setGradcam(null); setGradcamErr('')
    try {
      const fd = new FormData()
      fd.append('file', inferFile)
      const res = await api.post(
        `/projects/${projectId}/custom/runs/${inferRunId}/gradcam`, fd,
        { headers: { 'Content-Type': 'multipart/form-data' } }
      )
      if (res.data && res.data.overlay_b64) {
        setGradcam(res.data)
      } else {
        setGradcamErr('Grad-CAM endpoint not available — restart the backend, then try again.')
      }
    } catch (e: any) {
      const status = e?.response?.status
      if (status === 405 || status === 404) {
        setGradcamErr('Grad-CAM endpoint not available — restart the backend, then try again.')
      } else {
        setGradcamErr(e?.response?.data?.detail ?? e?.message ?? 'Grad-CAM failed')
      }
    } finally { setGradcamRunning(false) }
  }

  const openSSE = (runId: number) => {
    sseRef.current?.close()
    const es = new EventSource(`/api/projects/${projectId}/custom/runs/${runId}/stream`)
    sseRef.current = es
    es.onmessage = (e) => {
      const data = e.data as string
      if (data === '__END__') {
        es.close()
        api.get(`/projects/${projectId}/custom/runs/${runId}`)
          .then(r => { setActiveRun(r.data); loadAllRuns() })
          .catch(() => {})
        return
      }
      if (data.startsWith('__PROGRESS__:')) {
        // format: epoch/total:acc:train_loss:val_loss
        const parts = data.split(':')
        const [ep, total] = parts[1].split('/')
        const acc   = parseFloat(parts[2])
        const tloss = parseFloat(parts[3] ?? '0')
        const vloss = parseFloat(parts[4] ?? '0')
        setActiveRun(prev => prev ? { ...prev, status: 'running' } : prev)
        setChartData(prev => [...prev, { epoch: Number(ep), accuracy: acc, trainLoss: tloss, valLoss: vloss }])
        setLogs(prev => [...prev.filter(l => !l.startsWith('[PROG]')),
          `[PROG] Epoch ${ep}/${total} — acc ${(acc * 100).toFixed(1)}%  loss ${vloss.toFixed(4)}`])
        return
      }
      if (data.startsWith('__BATCH__:')) {
        // within-epoch progress: __BATCH__:epoch/total:frac
        const [, ep, frac] = data.split(':')
        const [e, t] = ep.split('/')
        const pc = Math.round(Number(frac) * 100)
        setActiveRun(prev => prev ? { ...prev, status: 'running' } : prev)
        setLogs(prev => [...prev.filter(l => !l.startsWith('[PROG]')),
          `[PROG] Epoch ${e}/${t} — ${pc}% …`])
        return
      }
      if (data === '__FAILED__') {
        setActiveRun(prev => prev ? { ...prev, status: 'failed' } : prev)
        return
      }
      if (data.startsWith('__DONE__:')) {
        setActiveRun(prev => prev ? { ...prev, status: 'done' } : prev)
        return
      }
      setLogs(prev => [...prev, data])
    }
    es.onerror = () => {
      es.close()
      setLogs(prev => [...prev, 'Stream disconnected'])
    }
  }

  // Cleanup SSE on unmount
  useEffect(() => () => { sseRef.current?.close() }, [])

  // ── Layer editor helpers ──────────────────────────────────────────────────

  const addLayer = (type: LayerType) => {
    const layer: Layer = { id: uid(), type, params: { ...DEFAULT_PARAMS[type] } }
    setLayers(prev => [...prev, layer])
    setSelectedId(layer.id)
    setShowAddMenu(false)
  }

  // ── Transfer learning helpers ────────────────────────────────────────────────
  const switchArchMode = (mode: 'custom' | 'pretrained') => {
    setSelectedId(null)
    if (mode === 'pretrained') {
      customLayersRef.current = layers          // stash the from-scratch layers
      setLayers([{ id: uid(), type: 'pretrained', params: { model: backbone, freeze } }])
      // Pretrained backbones expect a larger input than the tiny default
      if (inputH < 96) { setInputH(224); setInputW(224) }
    } else {
      setLayers(customLayersRef.current.length ? customLayersRef.current : DEFAULT_LAYERS)
    }
  }
  const setBackbone = (m: number) =>
    setLayers([{ id: layers[0]?.id ?? uid(), type: 'pretrained', params: { model: m, freeze } }])
  const setFreeze = (f: number) =>
    setLayers([{ id: layers[0]?.id ?? uid(), type: 'pretrained', params: { model: backbone, freeze: f } }])

  const deleteLayer = (layerId: string) => {
    setLayers(prev => prev.filter(l => l.id !== layerId))
    setSelectedId(prev => prev === layerId ? null : prev)
  }

  const updateLayerParams = (layerId: string, params: Record<string, number>) => {
    setLayers(prev => prev.map(l => l.id === layerId ? { ...l, params } : l))
  }

  // ── Drag-and-drop handlers ────────────────────────────────────────────────

  const onLayerDragStart = (e: React.DragEvent, index: number) => {
    didDragRef.current = true
    dragIdxRef.current = index
    setDragIdx(index)
    e.dataTransfer.effectAllowed = 'move'
    // Dim the ghost image slightly
    const el = e.currentTarget as HTMLElement
    setTimeout(() => { el.style.opacity = '0.35' }, 0)
  }

  const onLayerDragOver = (e: React.DragEvent, index: number) => {
    e.preventDefault()
    e.dataTransfer.dropEffect = 'move'
    if (dragOverIdx !== index) setDragOverIdx(index)
  }

  const onLayerDrop = (e: React.DragEvent, toIndex: number) => {
    e.preventDefault()
    const from = dragIdxRef.current
    if (from !== null && from !== toIndex) {
      setLayers(prev => {
        const next = [...prev]
        const [item] = next.splice(from, 1)
        next.splice(toIndex, 0, item)
        return next
      })
    }
    setDragIdx(null); setDragOverIdx(null); dragIdxRef.current = null
    setTimeout(() => { didDragRef.current = false }, 60)
  }

  const onLayerDragEnd = (e: React.DragEvent) => {
    ;(e.currentTarget as HTMLElement).style.opacity = ''
    setDragIdx(null); setDragOverIdx(null); dragIdxRef.current = null
    setTimeout(() => { didDragRef.current = false }, 60)
  }

  // Compute shapes for all layers (for display)
  const allShapes = computeAllShapes(layers, inputH, inputW)
  // allShapes[0] = input, allShapes[i+1] = output of layers[i]
  const totalParams = estimateParams(layers, inputH, inputW)
  // Architecture is invalid if any layer produced an impossible shape ([-1]):
  // e.g. too many pools shrank the image to nothing, or a conv after flatten.
  const architectureValid = allShapes.every(s => isValidShape(s))

  // Status badge color
  const statusColor = (s: string): 'green' | 'yellow' | 'red' | 'gray' | 'blue' => {
    if (s === 'done')    return 'green'
    if (s === 'running') return 'blue'
    if (s === 'failed')  return 'red'
    if (s === 'pending') return 'yellow'
    return 'gray'
  }

  // ── Render ────────────────────────────────────────────────────────────────

  const panelStyle = {
    background: 'var(--surface)',
    border: '1px solid var(--border)',
    borderRadius: 8,
    display: 'flex',
    flexDirection: 'column' as const,
    overflow: 'hidden',
  }

  const sectionLabel = (text: string) => (
    <div style={{ display: 'flex', alignItems: 'center', gap: 8, padding: '12px 12px 6px', flexShrink: 0 }}>
      <span style={{ width: 3, height: 12, borderRadius: 2,
        background: 'linear-gradient(180deg, var(--accent), #a78bfa)',
        boxShadow: '0 0 6px var(--accent)' }} />
      <p className="font-tech" style={{
        fontSize: 11, fontWeight: 700, letterSpacing: '0.12em',
        textTransform: 'uppercase' as const, color: 'var(--text2)', margin: 0,
      }}>{text}</p>
    </div>
  )

  return (
    <div style={{ maxWidth: '100%', height: 'calc(100vh - 80px)', display: 'flex', flexDirection: 'column' }}>
      <PageHeader
        back={() => navigate(`/projects/${projectId}/images`)}
        title={`Conv Builder — ${projectName}`}
        subtitle="Build a custom CNN architecture and train it"
        actions={
          <Btn variant="ghost" size="sm" onClick={() => navigate(`/projects/${projectId}/images`)}>
            <Cpu size={13} /> Back to images
          </Btn>
        }
      />

      <div style={{ padding: '8px 0 10px', flexShrink: 0 }}>
        <ConvBuilderGuide />
        <div style={{ padding: '9px 14px', background: 'rgba(224,168,58,0.08)',
          border: '1px solid rgba(224,168,58,0.22)', borderRadius: 8,
          fontSize: 12, color: '#a5b4fc', lineHeight: 1.6 }}>
          ℹ️ Uses the same classification dataset as the <strong>Image Classification</strong> page — upload images per class there first, then come back to build and train your custom CNN.
        </div>
      </div>

      <div style={{ flex: 1, display: 'flex', gap: 8, overflow: 'hidden', minHeight: 0 }}>

        {/* ── Left panel: Layer Editor ───────────────────────────────────── */}
        <div style={{
          width: 272, flexShrink: 0, display: 'flex', flexDirection: 'column',
          background: '#09090f', border: '1px solid rgba(255,255,255,0.07)',
          borderRadius: 10, overflow: 'hidden',
        }}>

          {/* ── Header: model name + params + input size ────────────────────── */}
          <div style={{ padding: '12px 13px 10px', borderBottom: '1px solid rgba(255,255,255,0.055)', flexShrink: 0 }}>
            <input
              className="font-tech"
              value={modelName} onChange={e => setModelName(e.target.value)}
              placeholder="Model name"
              style={{
                width: '100%', background: 'transparent', border: 'none', outline: 'none',
                color: 'rgba(225,225,235,0.92)', fontSize: 13, fontWeight: 700,
                letterSpacing: '0.03em', padding: 0, marginBottom: 6, display: 'block',
              }}
            />
            <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
              <span style={{ fontSize: 10, color: 'rgba(100,100,125,0.85)', fontFamily: 'JetBrains Mono Variable, JetBrains Mono, monospace', flex: 1 }}>
                {totalParams.toLocaleString()} params
              </span>
              {[['H', inputH, setInputH], ['W', inputW, setInputW]].map(([lbl, val, set]) => (
                <div key={String(lbl)} style={{ display: 'flex', alignItems: 'center', gap: 3 }}>
                  <span style={{ fontSize: 9, color: 'rgba(100,100,125,0.6)', letterSpacing: '0.05em' }}>{String(lbl)}</span>
                  <input
                    type="number" min={32} max={256} step={32}
                    value={val as number}
                    onChange={e => (set as React.Dispatch<React.SetStateAction<number>>)(Number(e.target.value))}
                    style={{
                      width: 38, padding: '3px 5px', textAlign: 'center',
                      background: 'rgba(255,255,255,0.06)', border: '1px solid rgba(255,255,255,0.09)',
                      borderRadius: 4, color: 'rgba(200,200,218,0.9)', fontSize: 10,
                      fontFamily: 'JetBrains Mono Variable, JetBrains Mono, monospace', outline: 'none',
                    }}
                  />
                </div>
              ))}
            </div>
          </div>

          {/* ── Architecture mode toggle ─────────────────────────────────────── */}
          <div style={{ padding: '8px 10px', borderBottom: '1px solid rgba(255,255,255,0.04)', flexShrink: 0 }}>
            <div style={{ display: 'flex', gap: 0, borderRadius: 8, overflow: 'hidden',
              border: '1px solid var(--border)' }}>
              {([
                { key: 'custom' as const, label: '🧱 Build Your Own' },
                { key: 'pretrained' as const, label: '⚡ Transfer Learning' },
              ]).map(({ key, label }) => (
                <button key={key} onClick={() => switchArchMode(key)}
                  className="font-tech"
                  style={{
                    flex: 1, padding: '7px 4px', border: 'none', cursor: 'pointer',
                    fontSize: 11, fontWeight: 700, letterSpacing: '0.03em',
                    background: archMode === key ? 'var(--accent)' : 'transparent',
                    color: archMode === key ? 'var(--on-accent)' : 'var(--text3)',
                    transition: 'all 0.15s',
                  }}>
                  {label}
                </button>
              ))}
            </div>
          </div>

          {/* ── Pretrained backbone config ───────────────────────────────────── */}
          {archMode === 'pretrained' && (
            <div style={{ flex: 1, overflowY: 'auto', padding: '12px 11px' }}>
              <div style={{
                background: 'linear-gradient(135deg, rgba(99,102,241,0.1), rgba(99,102,241,0.03))',
                border: '1px solid rgba(99,102,241,0.3)', borderRadius: 10, padding: 14, marginBottom: 12,
              }}>
                <p className="font-tech" style={{ fontSize: 12, fontWeight: 700, color: 'var(--text)',
                  marginBottom: 4 }}>Pretrained Backbone</p>
                <p style={{ fontSize: 11, color: 'var(--text2)', lineHeight: 1.6 }}>
                  Start from a model already trained on millions of images. It learns your
                  classes far faster and more accurately than training from scratch, especially
                  with few images per class.
                </p>
              </div>

              {/* Backbone picker */}
              <p className="font-tech" style={{ fontSize: 10, fontWeight: 700, letterSpacing: '0.1em',
                textTransform: 'uppercase', color: 'var(--text3)', marginBottom: 7 }}>Backbone</p>
              {([
                { i: 0, name: 'ResNet-18', desc: 'Balanced. Strong all-round baseline.', params: '11.7M' },
                { i: 1, name: 'MobileNet V3', desc: 'Tiny & fast. Best for edge / mobile.', params: '2.5M' },
                { i: 2, name: 'EfficientNet-B0', desc: 'Highest accuracy for its size.', params: '5.3M' },
              ]).map(b => (
                <button key={b.i} onClick={() => setBackbone(b.i)}
                  style={{
                    width: '100%', textAlign: 'left', padding: '9px 11px', marginBottom: 6,
                    borderRadius: 9, cursor: 'pointer',
                    background: backbone === b.i ? 'rgba(99,102,241,0.14)' : 'rgba(255,255,255,0.02)',
                    border: `1px solid ${backbone === b.i ? 'rgba(99,102,241,0.5)' : 'var(--border)'}`,
                    transition: 'all 0.12s',
                  }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                    <span style={{ width: 12, height: 12, borderRadius: '50%', flexShrink: 0,
                      border: `2px solid ${backbone === b.i ? 'var(--accent)' : 'var(--border2)'}`,
                      background: backbone === b.i ? 'var(--accent)' : 'transparent' }} />
                    <span className="font-tech" style={{ fontSize: 13, fontWeight: 700, color: 'var(--text)', flex: 1 }}>{b.name}</span>
                    <span style={{ fontSize: 10, color: 'var(--text3)', fontFamily: 'JetBrains Mono Variable, JetBrains Mono, monospace' }}>{b.params}</span>
                  </div>
                  <p style={{ fontSize: 11, color: 'var(--text3)', margin: '3px 0 0 20px', lineHeight: 1.4 }}>{b.desc}</p>
                </button>
              ))}

              {/* Freeze strategy */}
              <p className="font-tech" style={{ fontSize: 10, fontWeight: 700, letterSpacing: '0.1em',
                textTransform: 'uppercase', color: 'var(--text3)', margin: '12px 0 7px' }}>Training mode</p>
              {([
                { i: 0, name: 'Linear Probe', desc: 'Freeze the backbone, train only the new head. Fastest, great for small datasets.' },
                { i: 1, name: 'Fine-tune', desc: 'Train the whole network at a low rate. Slower, best accuracy with more data.' },
              ]).map(f => (
                <button key={f.i} onClick={() => setFreeze(f.i)}
                  style={{
                    width: '100%', textAlign: 'left', padding: '9px 11px', marginBottom: 6,
                    borderRadius: 9, cursor: 'pointer',
                    background: freeze === f.i ? 'rgba(34,197,94,0.12)' : 'rgba(255,255,255,0.02)',
                    border: `1px solid ${freeze === f.i ? 'rgba(34,197,94,0.45)' : 'var(--border)'}`,
                    transition: 'all 0.12s',
                  }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                    <span style={{ width: 12, height: 12, borderRadius: '50%', flexShrink: 0,
                      border: `2px solid ${freeze === f.i ? '#22c55e' : 'var(--border2)'}`,
                      background: freeze === f.i ? '#22c55e' : 'transparent' }} />
                    <span className="font-tech" style={{ fontSize: 13, fontWeight: 700, color: 'var(--text)' }}>{f.name}</span>
                  </div>
                  <p style={{ fontSize: 11, color: 'var(--text3)', margin: '3px 0 0 20px', lineHeight: 1.4 }}>{f.desc}</p>
                </button>
              ))}

              <p style={{ fontSize: 10, color: 'var(--text3)', lineHeight: 1.5, marginTop: 10,
                padding: '8px 10px', background: 'rgba(255,255,255,0.02)', borderRadius: 6 }}>
                Input auto-set to 224×224 (what these models expect). First run downloads the
                pretrained weights, then they are cached.
              </p>
            </div>
          )}

          {/* ── Presets (custom mode only) ───────────────────────────────────── */}
          {archMode === 'custom' && (<>
          <div style={{ padding: '8px 10px', borderBottom: '1px solid rgba(255,255,255,0.04)', flexShrink: 0 }}>
            <div style={{ fontSize: 9, fontWeight: 700, letterSpacing: '0.1em', textTransform: 'uppercase', color: 'rgba(100,100,125,0.6)', marginBottom: 7 }}>
              Presets
            </div>
            <div style={{ display: 'flex', gap: 4, overflowX: 'auto', paddingBottom: 1 }}>
              {PRESETS.map(p => (
                <button key={p.name} title={p.desc}
                  onClick={() => { if (window.confirm(`Load "${p.name}"?\n\n${p.desc}\n\nThis replaces your current layers.`)) { setLayers(p.make()); setSelectedId(null) } }}
                  style={{ flexShrink: 0, padding: '4px 10px', borderRadius: 5, background: `${p.color}14`, border: `1px solid ${p.color}2e`, color: p.color, fontSize: 10, fontWeight: 700, cursor: 'pointer', fontFamily: 'JetBrains Mono Variable, JetBrains Mono, monospace', letterSpacing: '0.02em', transition: 'all 0.12s' }}
                  onMouseEnter={e => { e.currentTarget.style.background = `${p.color}2c`; e.currentTarget.style.borderColor = `${p.color}66` }}
                  onMouseLeave={e => { e.currentTarget.style.background = `${p.color}14`; e.currentTarget.style.borderColor = `${p.color}2e` }}
                >{p.name}</button>
              ))}
            </div>
          </div>

          {/* ── Architecture block stack ─────────────────────────────────────── */}
          <div
            style={{ flex: 1, overflowY: 'auto', padding: '10px 9px 14px', cursor: dragIdx !== null ? 'grabbing' : 'auto' }}
            onDragOver={e => e.preventDefault()}
            onDrop={e => { e.preventDefault(); setDragIdx(null); setDragOverIdx(null); dragIdxRef.current = null }}
          >
            {/* INPUT terminal */}
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, padding: '6px 10px', borderRadius: 7, border: '1px dashed rgba(139,139,154,0.16)', background: 'rgba(139,139,154,0.035)' }}>
              <div style={{ width: 6, height: 6, borderRadius: '50%', background: '#8b8b9a', flexShrink: 0 }} />
              <span style={{ fontSize: 10, fontWeight: 700, color: 'rgba(139,139,154,0.75)', letterSpacing: '0.09em', fontFamily: 'JetBrains Mono Variable, JetBrains Mono, monospace', flex: 1 }}>INPUT</span>
              <span style={{ fontSize: 9, color: 'rgba(130,130,150,0.45)', fontFamily: 'monospace' }}>{`3×${inputH}×${inputW}`}</span>
            </div>

            {layers.map((layer, index) => {
              const outShape     = allShapes[index + 1]
              const valid        = isValidShape(outShape)
              const isSelected   = layer.id === selectedId
              const isDragging   = dragIdx === index
              const isDropTarget = dragOverIdx === index && dragIdx !== null && dragIdx !== index
              const color        = valid ? (LAYER_CSS[layer.type] ?? '#8b8b9a') : '#f87171'
              const shapeStr     = !valid ? '⚠ bad'
                : outShape.length === 1 ? `${outShape[0]}`
                : `${outShape[0]}×${outShape[1]}×${outShape[2]}`
              const desc         = LAYER_DESCRIPTIONS[layer.type]

              return (
                <div key={layer.id}>
                  {/* Connector spine + drop indicator */}
                  <div style={{ position: 'relative', height: 12, display: 'flex', justifyContent: 'center', alignItems: 'center' }}>
                    {isDropTarget ? (
                      <div className="drop-indicator" style={{
                        position: 'absolute', inset: '3px 6px',
                        borderRadius: 3, height: 4,
                        background: `linear-gradient(90deg, transparent, ${color}, transparent)`,
                        boxShadow: `0 0 10px ${color}`,
                      }} />
                    ) : (
                      <div style={{ width: 2, height: '100%', borderRadius: 2,
                        background: `linear-gradient(${LAYER_CSS[layers[index - 1]?.type] ?? color}, ${color})`,
                        opacity: 0.3 }} />
                    )}
                  </div>

                  {/* Block card */}
                  <div
                    className="layer-card"
                    draggable
                    onDragStart={e => onLayerDragStart(e, index)}
                    onDragOver={e => onLayerDragOver(e, index)}
                    onDrop={e => onLayerDrop(e, index)}
                    onDragEnd={onLayerDragEnd}
                    onMouseEnter={e => {
                      if (isDragging || dragIdx !== null) return
                      const el = e.currentTarget
                      el.style.transform = 'translateY(-2px)'
                      el.style.boxShadow = `0 8px 22px -6px ${color}55, 0 0 0 1px ${color}55`
                      el.style.borderColor = `${color}77`
                    }}
                    onMouseLeave={e => {
                      const el = e.currentTarget
                      el.style.transform = 'none'
                      el.style.boxShadow = isSelected ? `0 0 0 1px ${color}44` : 'none'
                      el.style.borderColor = isSelected ? `${color}55` : 'rgba(255,255,255,0.07)'
                    }}
                    style={{
                      display: 'flex', borderRadius: 10, overflow: 'hidden',
                      border: `1px solid ${isSelected ? color + '55' : 'rgba(255,255,255,0.07)'}`,
                      background: isSelected
                        ? `linear-gradient(135deg, ${color}1f, ${color}0d)`
                        : `linear-gradient(135deg, ${color}14, ${color}07)`,
                      opacity: isDragging ? 0.35 : 1,
                      boxShadow: isSelected ? `0 0 0 1px ${color}44` : 'none',
                      transform: isDragging ? 'scale(0.98) rotate(-1.2deg)' : 'none',
                      transition: 'transform 0.16s cubic-bezier(0.16,1,0.3,1), box-shadow 0.16s, border-color 0.16s, background 0.16s, opacity 0.16s',
                      willChange: 'transform',
                    }}
                  >
                    {/* Glowing accent bar */}
                    <div style={{
                      width: 4, flexShrink: 0,
                      background: `linear-gradient(180deg, ${color}, ${color}aa)`,
                      boxShadow: `0 0 8px ${color}99`,
                    }} />

                    {/* Drag handle */}
                    <div
                      style={{
                        width: 22, flexShrink: 0, cursor: 'grab',
                        display: 'flex', alignItems: 'center', justifyContent: 'center',
                        opacity: 0.35, transition: 'opacity 0.12s',
                      }}
                      onMouseEnter={e => { e.currentTarget.style.opacity = '0.8' }}
                      onMouseLeave={e => { e.currentTarget.style.opacity = '0.35' }}
                      title="Drag to reorder"
                    >
                      <svg width="8" height="13" viewBox="0 0 8 12" fill="none">
                        {([[2,1],[6,1],[2,5],[6,5],[2,9],[6,9]] as [number,number][]).map(([cx,cy],i) => (
                          <circle key={i} cx={cx} cy={cy} r="1.4" fill={color} />
                        ))}
                      </svg>
                    </div>

                    {/* Content */}
                    <div
                      style={{ flex: 1, padding: '9px 10px 8px 4px', minWidth: 0, cursor: dragIdx !== null ? 'grabbing' : 'pointer' }}
                      onClick={() => { if (didDragRef.current) return; setSelectedId(isSelected ? null : layer.id) }}
                    >
                      {/* Row 1: name + category tag + shape + delete */}
                      <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                        <span className="font-tech" style={{
                          fontSize: 15, fontWeight: 700, letterSpacing: '0.03em',
                          lineHeight: 1,
                          color: valid ? 'var(--text)' : '#f87171',
                          flex: 1, minWidth: 0, textShadow: valid ? `0 0 12px ${color}44` : 'none',
                        }}>
                          {LAYER_DISPLAY[layer.type] ?? layer.type}
                        </span>
                        {valid && (
                          <span style={{
                            fontSize: 9, fontWeight: 700, letterSpacing: '0.07em',
                            fontFamily: 'JetBrains Mono Variable, JetBrains Mono, monospace',
                            color: color,
                            background: `${color}26`,
                            border: `1px solid ${color}55`,
                            padding: '1px 6px', borderRadius: 4,
                            flexShrink: 0, lineHeight: '15px',
                            textShadow: `0 0 6px ${color}66`,
                          }}>
                            {LAYER_CATEGORY[layer.type] ?? ''}
                          </span>
                        )}
                        <span style={{
                          fontSize: 10, fontFamily: 'JetBrains Mono Variable, JetBrains Mono, monospace',
                          lineHeight: 1, color: 'var(--text3)', flexShrink: 0,
                          fontVariantNumeric: 'tabular-nums',
                        }}>
                          {shapeStr}
                        </span>
                        <button
                          onClick={e => { e.stopPropagation(); deleteLayer(layer.id) }}
                          style={{
                            width: 16, height: 16, flexShrink: 0,
                            background: 'none', border: 'none', padding: 0,
                            color: 'var(--text3)', cursor: 'pointer', fontSize: 10,
                            display: 'flex', alignItems: 'center', justifyContent: 'center',
                            borderRadius: 3, transition: 'color 0.1s',
                          }}
                          onMouseEnter={e => { (e.currentTarget as HTMLElement).style.color = '#f87171' }}
                          onMouseLeave={e => { (e.currentTarget as HTMLElement).style.color = 'var(--text3)' }}
                        >✕</button>
                      </div>

                      {/* Row 2: params preview */}
                      {!isSelected && (
                        <div style={{
                          fontSize: 10, marginTop: 4,
                          color: 'var(--text3)',
                          fontFamily: 'JetBrains Mono Variable, JetBrains Mono, monospace',
                          letterSpacing: '-0.01em',
                          overflow: 'hidden', textOverflow: 'ellipsis',
                          whiteSpace: 'nowrap', lineHeight: 1.3,
                        }}>
                          {getParamsPreview(layer)}
                        </div>
                      )}

                      {/* Expanded: desc + param editor */}
                      {isSelected && (
                        <div style={{ marginTop: 10, paddingTop: 10, borderTop: '1px solid var(--border)' }}>
                          {desc && (
                            <div style={{
                              marginBottom: 10, padding: '9px 11px',
                              background: 'var(--surface2)',
                              borderRadius: 6,
                              borderLeft: `2px solid ${color}`,
                            }}>
                              <p style={{ fontSize: 11, fontWeight: 600, color: 'var(--text)', marginBottom: 5 }}>{desc.label}</p>
                              <p style={{ fontSize: 11, color: 'var(--text2)', lineHeight: 1.6, marginBottom: 5 }}>{desc.what}</p>
                              <p style={{ fontSize: 11, color: 'var(--text3)', lineHeight: 1.5, fontStyle: 'italic' }}>{desc.analogy}</p>
                            </div>
                          )}
                          <ParamEditor layer={layer} onChange={params => updateLayerParams(layer.id, params)} />
                        </div>
                      )}
                    </div>
                  </div>
                </div>
              )
            })}

            {/* Connector to output */}
            {layers.length > 0 && (
              <div style={{ height: 12, display: 'flex', justifyContent: 'center' }}>
                <div style={{ width: 1, height: '100%', background: 'linear-gradient(rgba(100,100,120,0.25), rgba(34,197,94,0.35))' }} />
              </div>
            )}

            {/* OUTPUT terminal */}
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, padding: '6px 10px', borderRadius: 7, border: '1px dashed rgba(34,197,94,0.18)', background: 'rgba(34,197,94,0.04)' }}>
              <div style={{ width: 6, height: 6, borderRadius: '50%', background: '#22c55e', flexShrink: 0 }} />
              <span style={{ fontSize: 10, fontWeight: 700, color: 'rgba(34,197,94,0.75)', letterSpacing: '0.09em', fontFamily: 'JetBrains Mono Variable, JetBrains Mono, monospace', flex: 1 }}>OUTPUT</span>
              <span style={{ fontSize: 9, color: 'rgba(34,197,94,0.45)', fontFamily: 'monospace' }}>{numClasses} classes</span>
            </div>
          </div>

          {/* ── Add layer footer ─────────────────────────────────────────────── */}
          <div style={{ padding: '8px 9px', borderTop: '1px solid rgba(255,255,255,0.055)', flexShrink: 0, position: 'relative' }}>
            <button
              onClick={() => setShowAddMenu(prev => !prev)}
              onMouseEnter={e => { if (!showAddMenu) {
                e.currentTarget.style.borderColor = 'rgba(139,92,246,0.55)'
                e.currentTarget.style.color = '#a78bfa'
                e.currentTarget.style.boxShadow = '0 4px 16px -6px rgba(139,92,246,0.6)'
              } }}
              onMouseLeave={e => { if (!showAddMenu) {
                e.currentTarget.style.borderColor = 'rgba(255,255,255,0.1)'
                e.currentTarget.style.color = 'rgba(190,190,210,0.8)'
                e.currentTarget.style.boxShadow = 'none'
              } }}
              style={{
                width: '100%', padding: '9px', borderRadius: 9,
                background: showAddMenu
                  ? 'linear-gradient(135deg, rgba(139,92,246,0.22), rgba(99,102,241,0.14))'
                  : 'linear-gradient(135deg, rgba(139,92,246,0.1), rgba(99,102,241,0.05))',
                border: `1px solid ${showAddMenu ? 'rgba(139,92,246,0.55)' : 'rgba(255,255,255,0.1)'}`,
                color: showAddMenu ? '#a78bfa' : 'rgba(190,190,210,0.8)',
                fontSize: 12, fontWeight: 600, cursor: 'pointer',
                display: 'flex', alignItems: 'center', justifyContent: 'center', gap: 6,
                transition: 'all 0.15s',
              }}
            >
              <span style={{
                fontSize: 16, lineHeight: 1, transition: 'transform 0.2s',
                transform: showAddMenu ? 'rotate(45deg)' : 'none', display: 'inline-block',
              }}>+</span> Add Layer
            </button>
            {showAddMenu && (
              <div style={{
                position: 'absolute', bottom: 'calc(100% + 4px)', left: 9, right: 9,
                background: '#0f0f1a', border: '1px solid rgba(255,255,255,0.1)',
                borderRadius: 8, overflow: 'hidden', zIndex: 100,
                boxShadow: '0 -8px 32px rgba(0,0,0,0.5)',
              }}>
                {hoveredAddType && LAYER_DESCRIPTIONS[hoveredAddType] && (
                  <div style={{ padding: '9px 11px', borderBottom: '1px solid rgba(255,255,255,0.07)', background: `${LAYER_CSS[hoveredAddType]}0e` }}>
                    <p style={{ fontSize: 10, fontWeight: 700, color: LAYER_CSS[hoveredAddType] ?? 'var(--accent)', marginBottom: 3 }}>
                      {LAYER_DESCRIPTIONS[hoveredAddType].label}
                    </p>
                    <p style={{ fontSize: 10, color: 'rgba(140,140,165,0.75)', lineHeight: 1.5, marginBottom: 3 }}>{LAYER_DESCRIPTIONS[hoveredAddType].what}</p>
                    <p style={{ fontSize: 10, color: 'rgba(120,120,145,0.65)', lineHeight: 1.4 }}>{LAYER_DESCRIPTIONS[hoveredAddType].analogy}</p>
                  </div>
                )}
                {ALL_LAYER_TYPES.map(lt => (
                  <button
                    key={lt}
                    onClick={() => addLayer(lt)}
                    style={{
                      display: 'flex', alignItems: 'center', gap: 8,
                      width: '100%', padding: '7px 11px',
                      background: 'transparent', border: 'none',
                      color: 'rgba(200,200,218,0.85)', fontSize: 11, cursor: 'pointer',
                      textAlign: 'left', transition: 'background 0.1s',
                      fontFamily: 'inherit',
                    }}
                    onMouseEnter={e => { e.currentTarget.style.background = `${LAYER_CSS[lt]}14`; setHoveredAddType(lt) }}
                    onMouseLeave={e => { e.currentTarget.style.background = 'transparent'; setHoveredAddType(null) }}
                  >
                    <div style={{ width: 8, height: 8, borderRadius: 2, background: LAYER_CSS[lt] ?? '#8b8b9a', flexShrink: 0 }} />
                    <span style={{ flex: 1, fontFamily: 'JetBrains Mono Variable, JetBrains Mono, monospace', fontSize: 11 }}>{LAYER_DISPLAY[lt] ?? lt}</span>
                    <span style={{ fontSize: 9, color: 'rgba(100,100,125,0.6)', fontFamily: 'JetBrains Mono Variable, JetBrains Mono, monospace' }}>
                      {Object.keys(DEFAULT_PARAMS[lt]).length > 0 ? Object.entries(DEFAULT_PARAMS[lt]).map(([k, v]) => `${k}=${v}`).join(' ') : 'no params'}
                    </span>
                  </button>
                ))}
              </div>
            )}
          </div>
          </>)}
        </div>

        {/* ── Center: Canvas (3D or 2D) ───────────────────────────────────── */}
        <div style={{ flex: 1, position: 'relative', borderRadius: 8, overflow: 'hidden', border: '1px solid var(--border)', background: '#0b0919' }}>
          {archMode === 'pretrained' ? (
            <div style={{ width: '100%', height: '100%', display: 'flex', flexDirection: 'column',
              alignItems: 'center', justifyContent: 'center', gap: 22, padding: 24 }}>
              {/* Backbone flow diagram */}
              <div style={{ display: 'flex', alignItems: 'center', gap: 14, flexWrap: 'wrap', justifyContent: 'center' }}>
                {[
                  { label: 'Your Image', sub: `3×${inputH}×${inputW}`, c: '#6b7280' },
                  { label: ['ResNet-18','MobileNet V3','EfficientNet-B0'][backbone],
                    sub: freeze === 0 ? 'frozen · pretrained' : 'fine-tuning', c: '#6366f1', big: true },
                  { label: 'New Head', sub: `${numClasses} classes`, c: '#22c55e' },
                ].map((s, i, arr) => (
                  <div key={i} style={{ display: 'flex', alignItems: 'center', gap: 14 }}>
                    <div style={{ textAlign: 'center' }}>
                      <div style={{
                        width: (s as any).big ? 150 : 100, height: (s as any).big ? 150 : 100,
                        borderRadius: 14, display: 'flex', flexDirection: 'column',
                        alignItems: 'center', justifyContent: 'center', gap: 5,
                        background: `linear-gradient(135deg, ${s.c}26, ${s.c}0a)`,
                        border: `2px solid ${s.c}`, boxShadow: `0 0 28px ${s.c}44`,
                      }}>
                        <span className="font-tech" style={{ fontSize: (s as any).big ? 13 : 11,
                          fontWeight: 700, color: s.c, textAlign: 'center', padding: '0 8px' }}>{s.label}</span>
                      </div>
                      <p style={{ fontSize: 11, color: 'var(--text3)', marginTop: 6,
                        fontFamily: 'JetBrains Mono Variable, JetBrains Mono, monospace' }}>{s.sub}</p>
                    </div>
                    {i < arr.length - 1 && (
                      <span style={{ fontSize: 26, color: 'var(--text3)' }}>→</span>
                    )}
                  </div>
                ))}
              </div>
              <p style={{ fontSize: 12, color: 'var(--text2)', maxWidth: 460, textAlign: 'center', lineHeight: 1.7 }}>
                The <strong style={{ color: 'var(--text)' }}>backbone</strong> already knows how to
                see edges, textures, and shapes from millions of images.
                {freeze === 0
                  ? ' Only the small new head learns your classes, so training is fast.'
                  : ' The whole network adjusts gently to your data for the best accuracy.'}
                {' '}Set epochs and learning rate on the right, then press Train.
              </p>
            </div>
          ) : (<>
          <div ref={canvasRef} style={{ width: '100%', height: '100%', cursor: 'grab', display: viewDim === '3d' ? 'block' : 'none' }} />
          <canvas ref={canvas2DRef} style={{ width: '100%', height: '100%', display: viewDim === '2d' ? 'block' : 'none' }} />

          {/* Canvas controls */}
          <div style={{ position: 'absolute', top: 10, right: 10, display: 'flex', gap: 6 }}>
            <button
              onClick={() => setViewDim(v => v === '3d' ? '2d' : '3d')}
              style={{
                padding: '4px 10px', borderRadius: 5,
                background: viewDim === '2d' ? 'rgba(168,85,247,0.25)' : 'rgba(15,15,18,0.85)',
                border: `1px solid ${viewDim === '2d' ? '#a855f7' : 'var(--border2)'}`,
                color: viewDim === '2d' ? '#a855f7' : 'var(--text2)',
                fontSize: 11, cursor: 'pointer', backdropFilter: 'blur(4px)',
              }}
            >
              {viewDim === '3d' ? '▦ 2D View' : '⬡ 3D View'}
            </button>
            <button
              onClick={() => setViewMode(v => v === 'color' ? 'image' : 'color')}
              style={{
                padding: '4px 10px', borderRadius: 5,
                background: viewMode === 'image' ? 'rgba(251,146,60,0.25)' : 'rgba(15,15,18,0.85)',
                border: `1px solid ${viewMode === 'image' ? '#fb923c' : 'var(--border2)'}`,
                color: viewMode === 'image' ? '#fb923c' : 'var(--text2)',
                fontSize: 11, cursor: 'pointer', backdropFilter: 'blur(4px)',
              }}
              title="Toggle between color blocks and educational activation textures"
            >
              {viewMode === 'image' ? '◉ Activations' : '◎ Activations'}
            </button>
            <button
              onClick={loadSampleImage}
              disabled={sampleLoading}
              style={{
                padding: '4px 10px', borderRadius: 5,
                background: 'rgba(15,15,18,0.85)',
                border: '1px solid var(--border2)',
                color: 'var(--text2)', fontSize: 11,
                cursor: sampleLoading ? 'default' : 'pointer',
                backdropFilter: 'blur(4px)', opacity: sampleLoading ? 0.5 : 1,
              }}
              title="Load a different random image from your dataset as the input sample"
            >
              {sampleLoading ? '⟳ Loading…' : '🎲 Shuffle Image'}
            </button>
            {viewDim === '3d' && <>
              <button
                onClick={() => { const n = !autoRotate; setAutoRotate(n); autoRotateRef.current = n }}
                disabled={flyMode}
                style={{
                  padding: '4px 10px', borderRadius: 5,
                  background: autoRotate && !flyMode ? 'rgba(224,168,58,0.25)' : 'rgba(15,15,18,0.85)',
                  border: `1px solid ${autoRotate && !flyMode ? 'var(--accent)' : 'var(--border2)'}`,
                  color: autoRotate && !flyMode ? 'var(--accent)' : 'var(--text2)',
                  fontSize: 11, cursor: flyMode ? 'default' : 'pointer',
                  backdropFilter: 'blur(4px)', opacity: flyMode ? 0.4 : 1,
                }}
              >
                {autoRotate ? '⟳ Auto-rotate' : '⟳ Rotate off'}
              </button>
              <button
                onClick={() => flyMode ? exitFlyMode() : enterFlyMode()}
                style={{
                  padding: '4px 10px', borderRadius: 5,
                  background: flyMode ? 'rgba(34,197,94,0.25)' : 'rgba(15,15,18,0.85)',
                  border: `1px solid ${flyMode ? '#22c55e' : 'var(--border2)'}`,
                  color: flyMode ? '#22c55e' : 'var(--text2)',
                  fontSize: 11, cursor: 'pointer', backdropFilter: 'blur(4px)',
                }}
                title="Free fly — WASD move · mouse look · Q/E up/down · scroll speed · Esc exit"
              >
                {flyMode ? '✈ Exit Fly' : '✈ Fly Mode'}
              </button>
              <button
                onClick={() => { if (flyMode) exitFlyMode(); orbitRef.current = { ...orbitRef.current, theta: 0.5, phi: 0.92, radius: 13 }; updateCamera() }}
                style={{
                  padding: '4px 10px', borderRadius: 5,
                  background: 'rgba(15,15,18,0.85)', border: '1px solid var(--border2)',
                  color: 'var(--text2)', fontSize: 11, cursor: 'pointer', backdropFilter: 'blur(4px)',
                }}
              >
                Reset View
              </button>
            </>}
          </div>

          {/* Help hint */}
          <div style={{
            position: 'absolute', bottom: 10, left: '50%', transform: 'translateX(-50%)',
            fontSize: 10, color: 'rgba(140,140,158,0.5)',
            pointerEvents: 'none',
          }}>
            {viewDim === '2d' ? 'Architecture diagram — 2D view'
              : flyMode ? 'WASD move · mouse look · Q/E up/down · scroll speed · Esc exit'
              : 'Drag to orbit · Scroll to zoom · ✈ Fly Mode to move freely'}
          </div>
          </>)}
        </div>

        {/* ── Right panel: Training ───────────────────────────────────────── */}
        <div style={{ ...panelStyle, width: 260, flexShrink: 0, overflowY: 'auto' }}>
          {sectionLabel('Training')}

          {/* ── Numeric inputs helper ── */}
          {(() => {
            const numInput = (label: string, val: number, set: (v: number) => void,
              min: number, max: number, step: number) => (
              <div key={label} style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                <label style={{ fontSize: 11, color: 'var(--text2)', width: 74, flexShrink: 0 }}>{label}</label>
                <input type="number" min={min} max={max} step={step} value={val}
                  onChange={e => set(Number(e.target.value))}
                  style={{ flex: 1, padding: '4px 6px', background: 'var(--surface2)',
                    border: '1px solid var(--border)', borderRadius: 5,
                    color: 'var(--text)', fontSize: 11 }} />
              </div>
            )
            const secHdr = (t: string) => (
              <p style={{ fontSize: 9, fontWeight: 600, color: 'var(--text3)',
                textTransform: 'uppercase', letterSpacing: '0.07em', marginTop: 6 }}>{t}</p>
            )
            return (
              <div style={{ padding: '0 12px 10px', display: 'flex', flexDirection: 'column', gap: 7 }}>
                {secHdr('Basic')}
                {numInput('Epochs',   epochs,   setEpochs,   1,    200,  1)}
                {numInput('Batch',    batch,    setBatch,    4,    128,  4)}
                {numInput('LR',       lr,       setLr,       0.00001, 0.1, 0.0001)}
                {numInput('Val Split %', valSplit * 100, v => setValSplit(v / 100), 10, 40, 5)}
                {numInput('Patience', patience, setPatience, 0,    100,  1)}

                {secHdr('Optimizer')}
                <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                  <label style={{ fontSize: 11, color: 'var(--text2)', width: 74, flexShrink: 0 }}>Algorithm</label>
                  <select value={optimizer} onChange={e => setOptimizer(e.target.value)}
                    style={{ flex: 1, padding: '4px 6px', background: 'var(--surface2)',
                      border: '1px solid var(--border)', borderRadius: 5,
                      color: 'var(--text)', fontSize: 11 }}>
                    <option value="Adam">Adam</option>
                    <option value="AdamW">AdamW</option>
                    <option value="SGD">SGD</option>
                  </select>
                </div>
                {numInput('Weight Decay', weightDecay,  setWeightDecay,  0,   0.01,  0.0001)}
                {numInput('Momentum',     momentum,     setMomentum,     0.5, 0.99,  0.01)}
                {numInput('Warmup Ep',    warmupEpochs, setWarmupEpochs, 0,   20,    1)}

                {secHdr('LR Scheduler')}
                <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                  <label style={{ fontSize: 11, color: 'var(--text2)', width: 74, flexShrink: 0 }}>Schedule</label>
                  <select value={lrScheduler} onChange={e => setLrScheduler(e.target.value)}
                    style={{ flex: 1, background: 'var(--surface2)', border: '1px solid var(--border)',
                      borderRadius: 4, color: 'var(--text)', padding: '3px 6px', fontSize: 11 }}>
                    <option value="cosine">Cosine</option>
                    <option value="onecycle">One Cycle (best)</option>
                    <option value="step">Step LR</option>
                    <option value="none">None</option>
                  </select>
                </div>
                {lrScheduler === 'step' && (<>
                  {numInput('Step Size',  stepSize,  setStepSize,  1, 50,  1)}
                  {numInput('Step Gamma', stepGamma, setStepGamma, 0.01, 0.9, 0.01)}
                </>)}

                {secHdr('Regularisation')}
                {numInput('Label Smooth', labelSmoothing, setLabelSmoothing, 0, 0.3, 0.01)}

                {secHdr('Quality')}
                {[['Mixed precision', useAmp, setUseAmp, 'Faster training, less memory (GPU only)'],
                  ['Class weighting', classWeights, setClassWeights, 'Balances uneven class sizes']].map(
                  ([label, val, set, hint]) => (
                  <label key={label as string} title={hint as string}
                    style={{ display: 'flex', alignItems: 'center', gap: 9, cursor: 'pointer',
                      userSelect: 'none', marginBottom: 6 }}>
                    <div onClick={() => (set as any)((v: boolean) => !v)}
                      style={{ width: 30, height: 17, borderRadius: 9, flexShrink: 0,
                        background: val ? 'var(--accent)' : 'var(--surface3)',
                        border: `1px solid ${val ? 'var(--accent)' : 'var(--border2)'}`,
                        position: 'relative', transition: 'background 0.15s' }}>
                      <div style={{ position: 'absolute', top: 2, left: val ? 13 : 2,
                        width: 11, height: 11, borderRadius: '50%', background: '#fff',
                        transition: 'left 0.15s' }} />
                    </div>
                    <span style={{ fontSize: 11, color: 'var(--text2)' }}>{label as string}</span>
                  </label>
                ))}
                {numInput('Grad Clip', gradClip, setGradClip, 0, 5, 0.5)}

                {secHdr('Augmentation')}
                <button onClick={() => setShowAug(v => !v)}
                  style={{ textAlign: 'left', fontSize: 11, color: 'var(--accent)',
                    background: 'none', border: 'none', cursor: 'pointer', padding: 0 }}>
                  {showAug ? '▲ Hide' : '▼ Show augmentation'}
                </button>
                {showAug && (<>
                  {numInput('Flip LR',    fliplr,     setFliplr,     0, 1,   0.05)}
                  {numInput('Flip UD',    flipud,     setFlipud,     0, 1,   0.05)}
                  {numInput('Rotation °', degrees,    setDegrees,    0, 180, 5)}
                  {numInput('Translate',  translate,  setTranslate,  0, 0.5, 0.05)}
                  {numInput('Scale',      scale,      setScale,      0, 0.5, 0.05)}
                  {numInput('Brightness', brightness, setBrightness, 0, 0.8, 0.05)}
                  {numInput('Contrast',   contrast,   setContrast,   0, 0.8, 0.05)}
                  {numInput('Saturation', saturation, setSaturation, 0, 0.8, 0.05)}
                  {numInput('Erasing',    erasing,    setErasing,    0, 0.9, 0.05)}
                  {numInput('Mixup',      mixup,      setMixup,      0, 1,   0.05)}
                </>)}
              </div>
            )
          })()}

          <div style={{ padding: '0 12px 10px', display: 'flex', flexDirection: 'column', gap: 6 }}>
            {!architectureValid && (
              <div style={{
                padding: '8px 10px', borderRadius: 6, fontSize: 11, lineHeight: 1.5,
                background: 'rgba(248,113,113,0.1)', border: '1px solid rgba(248,113,113,0.3)',
                color: '#f87171',
              }}>
                ⚠ Your network is invalid — a layer marked <strong>bad</strong> shrinks the
                image to nothing. Remove some Max/Avg Pool layers or increase the input size.
              </div>
            )}
            {estimate && (
              <div style={{ marginBottom: 8 }}>
                <EstimateCard estimate={estimate} onUseBatch={setBatch} />
              </div>
            )}
            <Btn
              variant="primary"
              onClick={startTraining}
              disabled={activeRun?.status === 'running' || activeRun?.status === 'pending' || !architectureValid}
              style={{ width: '100%', justifyContent: 'center' }}
            >
              {activeRun?.status === 'running' ? 'Training…'
                : !architectureValid ? 'Fix network to train' : 'Train'}
            </Btn>
            {activeRun?.status === 'running' && (
              <Btn variant="ghost" size="sm" onClick={stopRun}
                style={{ width: '100%', justifyContent: 'center', color: 'var(--warn)' }}>
                ■ Stop
              </Btn>
            )}
            {activeRun && activeRun.status !== 'running' && (
              <Btn variant="ghost" size="sm" onClick={deleteRun}
                style={{ width: '100%', justifyContent: 'center', color: 'var(--error, #f87171)' }}>
                🗑 Delete run
              </Btn>
            )}
          </div>

          {/* Status */}
          {activeRun && (
            <div style={{ padding: '0 12px 10px', display: 'flex', alignItems: 'center', gap: 8 }}>
              <span style={{ fontSize: 12, color: 'var(--text2)' }}>Status:</span>
              <Badge color={statusColor(activeRun.status)}>{activeRun.status}</Badge>
            </div>
          )}

          {sectionLabel('Logs')}

          {/* Log terminal */}
          <div
            ref={logRef}
            style={{
              height: 200, overflowY: 'auto', margin: '0 10px 10px',
              background: '#07070a', border: '1px solid var(--border)',
              borderRadius: 5, padding: '8px 10px',
              fontFamily: 'JetBrains Mono Variable, JetBrains Mono, monospace', fontSize: 11, lineHeight: 1.65,
              flexShrink: 0,
            }}
          >
            {logs.length === 0
              ? <span style={{ color: 'var(--text3)' }}>Waiting…</span>
              : logs.map((l, i) => (
                <div
                  key={i}
                  style={{
                    color: l.startsWith('[ERROR]') || l.toLowerCase().includes('error') ? 'var(--danger)'
                      : l.startsWith('[DONE]') ? 'var(--success)'
                      : l.startsWith('[WARN]') || l.startsWith('[STOPPED]') ? 'var(--warn)'
                      : 'var(--text2)',
                  }}
                >
                  {l}
                </div>
              ))}
          </div>

          {/* ── Live accuracy chart ── */}
          {chartData.length > 1 && (
            <div style={{ margin: '0 10px 10px', flexShrink: 0 }}>
              {sectionLabel('Validation Accuracy')}
              <div style={{
                background: 'var(--surface2)', border: '1px solid var(--border)',
                borderRadius: 6, padding: '12px 8px 8px',
              }}>
                <ResponsiveContainer width="100%" height={140}>
                  <LineChart data={chartData} margin={{ left: -16 }}>
                    <CartesianGrid strokeDasharray="2 2" stroke="var(--border)" />
                    <XAxis dataKey="epoch" stroke="var(--text3)" tick={{ fontSize: 10 }} />
                    <YAxis stroke="var(--text3)" tick={{ fontSize: 10 }} domain={[0, 1]}
                      tickFormatter={(v: number) => `${Math.round(v * 100)}%`} />
                    <Tooltip
                      contentStyle={{ background: 'var(--surface)', border: '1px solid var(--border)', borderRadius: 6, fontSize: 11 }}
                      formatter={(v: unknown) => [`${((v as number) * 100).toFixed(2)}%`, 'Accuracy']}
                    />
                    <Line type="monotone" dataKey="accuracy" stroke="var(--accent)"
                      strokeWidth={2} dot={false} name="Accuracy" />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}

          {/* ── Run comparison bar chart ── */}
          {allRuns.filter(r => r.status === 'done').length > 1 && (
            <div style={{ margin: '0 10px 10px', flexShrink: 0 }}>
              {sectionLabel('Run Comparison — Accuracy')}
              <div style={{
                background: 'var(--surface2)', border: '1px solid var(--border)',
                borderRadius: 6, padding: '12px 8px 8px',
              }}>
                <ResponsiveContainer width="100%" height={110}>
                  <BarChart
                    data={allRuns.filter(r => r.status === 'done').map(r => {
                      const res = r.results as Record<string, unknown>
                      const acc = typeof res?.top1_acc === 'number' ? res.top1_acc * 100
                        : typeof res?.val_acc === 'number' ? res.val_acc * 100
                        : typeof res?.accuracy === 'number' ? res.accuracy * 100 : 0
                      return { name: `#${r.id}`, acc }
                    })}
                    margin={{ left: -16 }}
                  >
                    <CartesianGrid strokeDasharray="2 2" stroke="var(--border)" />
                    <XAxis dataKey="name" stroke="var(--text3)" tick={{ fontSize: 10 }} />
                    <YAxis stroke="var(--text3)" tick={{ fontSize: 10 }} domain={[0, 100]}
                      tickFormatter={(v: number) => `${v}%`} />
                    <Tooltip
                      contentStyle={{ background: 'var(--surface)', border: '1px solid var(--border)', borderRadius: 6, fontSize: 11 }}
                      formatter={(v: unknown) => [`${(v as number).toFixed(1)}%`, 'Accuracy']}
                    />
                    <Bar dataKey="acc" radius={[3, 3, 0, 0]}>
                      {allRuns.filter(r => r.status === 'done').map((_, i) => (
                        <Cell key={i} fill={['#e0a83a','#ea8fa2','#4fb3a9','#f0913a','#9b7fd1','#86c27a'][i % 6]} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}

          {/* ── Loss chart ── */}
          {chartData.length > 1 && (
            <div style={{ margin: '0 10px 10px', flexShrink: 0 }}>
              {sectionLabel('Train & Val Loss')}
              <div style={{ background: 'var(--surface2)', border: '1px solid var(--border)', borderRadius: 6, padding: '12px 8px 8px' }}>
                <ResponsiveContainer width="100%" height={130}>
                  <LineChart data={chartData} margin={{ left: -16 }}>
                    <CartesianGrid strokeDasharray="2 2" stroke="var(--border)" />
                    <XAxis dataKey="epoch" stroke="var(--text3)" tick={{ fontSize: 10 }} />
                    <YAxis stroke="var(--text3)" tick={{ fontSize: 10 }} tickFormatter={(v: number) => v.toFixed(2)} />
                    <Tooltip contentStyle={{ background: 'var(--surface)', border: '1px solid var(--border)', borderRadius: 6, fontSize: 11 }}
                      formatter={(v: unknown) => [(v as number).toFixed(4)]} />
                    <Line type="monotone" dataKey="trainLoss" stroke="#f97316" strokeWidth={2} dot={false} name="Train Loss" strokeDasharray="4 2" />
                    <Line type="monotone" dataKey="valLoss"   stroke="#22c55e" strokeWidth={2} dot={false} name="Val Loss" />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}

          {/* ── Run history ── */}
          {allRuns.length > 0 && (() => {
            const bestAcc = Math.max(
              ...allRuns.map(r => (typeof (r.results as any)?.top1_acc === 'number'
                ? (r.results as any).top1_acc : 0)), 0)
            return (
            <div style={{ margin: '0 10px 10px', flexShrink: 0 }}>
              {sectionLabel('Run History')}
              <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                {[...allRuns].reverse().map(run => {
                  const res      = run.results as Record<string, unknown>
                  const acc1     = typeof res?.top1_acc === 'number' ? res.top1_acc : null
                  const perClass = (res?.per_class && typeof res.per_class === 'object' && !Array.isArray(res.per_class))
                    ? res.per_class as Record<string, Record<string, number>> : null
                  const cm       = Array.isArray(res?.confusion_matrix) ? res.confusion_matrix as number[][] : null
                  const isExp    = expandedRun === run.id
                  const isBest   = acc1 !== null && acc1 === bestAcc && bestAcc > 0
                  const isRunning = run.status === 'running' || run.status === 'pending'
                  // accuracy → colour
                  const accColor = acc1 === null ? 'var(--text3)'
                    : acc1 >= 0.8 ? '#22c55e' : acc1 >= 0.6 ? '#eab308' : '#fb923c'

                  return (
                    <div key={run.id}
                      onMouseEnter={e => { e.currentTarget.style.transform = 'translateY(-1px)';
                        e.currentTarget.style.borderColor = isBest ? '#22c55e88' : 'var(--border2)' }}
                      onMouseLeave={e => { e.currentTarget.style.transform = 'none';
                        e.currentTarget.style.borderColor = isBest ? '#22c55e55' : 'var(--border)' }}
                      style={{
                        background: isBest
                          ? 'linear-gradient(135deg, rgba(34,197,94,0.1), rgba(34,197,94,0.03))'
                          : 'linear-gradient(135deg, rgba(255,255,255,0.03), rgba(255,255,255,0.01))',
                        border: `1px solid ${isBest ? '#22c55e55' : 'var(--border)'}`,
                        borderRadius: 10, overflow: 'hidden',
                        transition: 'transform 0.15s, border-color 0.15s',
                      }}>
                      <div style={{ display: 'flex', alignItems: 'center', gap: 10, padding: '10px 12px' }}>

                        {/* Accuracy badge (left) */}
                        <div style={{ flexShrink: 0, textAlign: 'center', minWidth: 52 }}>
                          {acc1 !== null ? (
                            <>
                              <p className="font-tech" style={{ fontSize: 18, fontWeight: 800,
                                color: accColor, lineHeight: 1, margin: 0,
                                textShadow: `0 0 12px ${accColor}55` }}>
                                {(acc1 * 100).toFixed(0)}<span style={{ fontSize: 10 }}>%</span>
                              </p>
                              <p style={{ fontSize: 8, color: 'var(--text3)', textTransform: 'uppercase',
                                letterSpacing: '0.08em', margin: '2px 0 0' }}>accuracy</p>
                            </>
                          ) : (
                            <div style={{ width: 22, height: 22, margin: '0 auto',
                              border: '2px solid var(--border2)',
                              borderTopColor: isRunning ? 'var(--accent)' : 'transparent',
                              borderRadius: '50%',
                              animation: isRunning ? 'spin 0.8s linear infinite' : 'none' }} />
                          )}
                        </div>

                        {/* Middle: id + config + accuracy bar */}
                        <div style={{ flex: 1, minWidth: 0 }}>
                          <div style={{ display: 'flex', alignItems: 'center', gap: 6, marginBottom: 4 }}>
                            <span className="font-tech" style={{ fontSize: 12, fontWeight: 700, color: 'var(--text)' }}>
                              Run #{run.id}
                            </span>
                            {isBest && <span style={{ fontSize: 10, color: '#22c55e' }} title="Best run">★</span>}
                            <Badge color={statusColor(run.status)}>{run.status}</Badge>
                          </div>
                          <div style={{ fontSize: 10, color: 'var(--text3)', fontFamily: 'JetBrains Mono Variable, JetBrains Mono, monospace', marginBottom: 5 }}>
                            {run.epochs} ep · lr {run.lr}
                          </div>
                          {/* accuracy bar */}
                          {acc1 !== null && (
                            <div style={{ height: 4, borderRadius: 2, background: 'rgba(255,255,255,0.06)', overflow: 'hidden' }}>
                              <div style={{ height: '100%', width: `${acc1 * 100}%`, borderRadius: 2,
                                background: accColor, boxShadow: `0 0 6px ${accColor}` }} />
                            </div>
                          )}
                        </div>
                      </div>

                      {/* Action row */}
                      <div style={{ display: 'flex', gap: 4, flexWrap: 'wrap', padding: '0 12px 10px' }}>
                          {run.status === 'done' && (perClass || cm) && (
                            <Btn variant="ghost" size="sm" onClick={() => setExpandedRun(isExp ? null : run.id)}>
                              {isExp ? '▲ Hide' : '▦ Confusion'}
                            </Btn>
                          )}
                          {run.status === 'done' && run.model_path && (<>
                            <Btn variant="secondary" size="sm"
                              href={`/api/projects/${projectId}/custom/runs/${run.id}/download`}>
                              ↓ .pth
                            </Btn>
                            <Btn variant="secondary" size="sm"
                              disabled={onnxExporting === run.id}
                              onClick={() => exportOnnx(run.id)}>
                              {onnxExporting === run.id ? '…' : '↓ .onnx'}
                            </Btn>
                          </>)}
                          {run.status === 'running' && (
                            <Btn variant="ghost" size="sm" onClick={stopRun} style={{ color: 'var(--warn)' }}>■ Stop</Btn>
                          )}
                          <span style={{ flex: 1 }} />
                          {run.status !== 'running' && (
                            <Btn variant="ghost" size="sm"
                              onClick={async () => { await api.delete(`/projects/${projectId}/custom/runs/${run.id}`); loadAllRuns() }}
                              style={{ color: 'var(--error,#f87171)' }}>🗑</Btn>
                          )}
                      </div>

                      {/* Expanded: per-class metrics + confusion matrix */}
                      {isExp && (
                        <div style={{ padding: '0 10px 10px', borderTop: '1px solid var(--border)' }}>
                          {perClass && (
                            <>
                              <p style={{ fontSize: 10, color: 'var(--text3)', margin: '8px 0 4px', textTransform: 'uppercase', letterSpacing: '0.05em' }}>Per-Class Metrics</p>
                              <div style={{ overflowX: 'auto' }}>
                                <table style={{ borderCollapse: 'collapse', fontSize: 10, width: '100%' }}>
                                  <thead>
                                    <tr style={{ borderBottom: '1px solid var(--border)' }}>
                                      {['Class','Acc','Prec','Rec','F1','N'].map(h => (
                                        <th key={h} style={{ padding: '2px 6px', color: 'var(--text3)', fontWeight: 500, textAlign: h === 'Class' ? 'left' : 'center' }}>{h}</th>
                                      ))}
                                    </tr>
                                  </thead>
                                  <tbody>
                                    {Object.entries(perClass).map(([cls, m]) => (
                                      <tr key={cls} style={{ borderBottom: '1px solid var(--border)' }}>
                                        <td style={{ padding: '3px 6px', color: 'var(--text2)', fontWeight: 500 }}>{cls}</td>
                                        {(['accuracy','precision','recall','f1'] as const).map(k => {
                                          const v = m[k] as number
                                          return (
                                            <td key={k} style={{ padding: '3px 6px', textAlign: 'center', fontFamily: 'JetBrains Mono Variable, JetBrains Mono, monospace',
                                              color: v >= 0.7 ? 'var(--success,#22c55e)' : v < 0.4 ? 'var(--danger,#f87171)' : 'var(--warn,#f59e0b)' }}>
                                              {(v * 100).toFixed(0)}%
                                            </td>
                                          )
                                        })}
                                        <td style={{ padding: '3px 6px', textAlign: 'center', color: 'var(--text3)', fontFamily: 'JetBrains Mono Variable, JetBrains Mono, monospace' }}>{m.support}</td>
                                      </tr>
                                    ))}
                                  </tbody>
                                </table>
                              </div>
                            </>
                          )}
                          {cm && (
                            <>
                              <p style={{ fontSize: 10, color: 'var(--text3)', margin: '8px 0 4px', textTransform: 'uppercase', letterSpacing: '0.05em' }}>Confusion Matrix</p>
                              <div style={{ overflowX: 'auto' }}>
                                <table style={{ borderCollapse: 'collapse', fontSize: 10 }}>
                                  <tbody>
                                    {cm.map((row, i) => {
                                      const rowTotal = row.reduce((a, b) => a + b, 0)
                                      return (
                                        <tr key={i}>
                                          {row.map((val, j) => {
                                            const intensity = rowTotal > 0 ? val / rowTotal : 0
                                            return (
                                              <td key={j} style={{ padding: '2px 6px', textAlign: 'center',
                                                background: i === j ? `rgba(34,197,94,${intensity * 0.6})` : intensity > 0.1 ? `rgba(248,113,113,${intensity * 0.5})` : 'transparent',
                                                color: intensity > 0.4 ? '#fff' : 'var(--text2)',
                                                fontFamily: 'JetBrains Mono Variable, JetBrains Mono, monospace', borderRadius: 3 }}>
                                                {val}
                                              </td>
                                            )
                                          })}
                                        </tr>
                                      )
                                    })}
                                  </tbody>
                                </table>
                              </div>
                            </>
                          )}
                        </div>
                      )}
                    </div>
                  )
                })}
              </div>
            </div>
          )})()}

          {/* ── Inference ── */}
          {allRuns.filter(r => r.status === 'done').length > 0 && (
            <div style={{ margin: '0 10px 14px', flexShrink: 0 }}>
              {sectionLabel('Test Model')}
              <div style={{ background: 'var(--surface2)', border: '1px solid var(--border)', borderRadius: 6, padding: 10, display: 'flex', flexDirection: 'column', gap: 8 }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                  <label style={{ fontSize: 11, color: 'var(--text2)', flexShrink: 0, width: 30 }}>Run</label>
                  <select value={inferRunId} onChange={e => setInferRunId(e.target.value)}
                    style={{ flex: 1, background: 'var(--surface)', border: '1px solid var(--border)', borderRadius: 4, color: 'var(--text)', padding: '3px 6px', fontSize: 11 }}>
                    <option value="">Select run…</option>
                    {allRuns.filter(r => r.status === 'done').map(r => {
                      const acc = (r.results as Record<string,unknown>)?.top1_acc
                      return <option key={r.id} value={r.id}>#{r.id}{typeof acc === 'number' ? ` · ${(acc*100).toFixed(1)}%` : ''}</option>
                    })}
                  </select>
                </div>
                <div style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
                  <Btn variant="secondary" size="sm" onClick={() => inferFileRef.current?.click()}>
                    ↑ Image
                  </Btn>
                  <input ref={inferFileRef} type="file" accept="image/*" style={{ display: 'none' }}
                    onChange={e => {
                      const f = e.target.files?.[0]
                      if (f) { setInferFile(f); setInferPreview(URL.createObjectURL(f)); setInferResult(null) }
                    }} />
                  <span style={{ fontSize: 10, color: 'var(--text3)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                    {inferFile?.name ?? 'No file'}
                  </span>
                </div>
                {inferPreview && (
                  <img src={inferPreview} alt="preview"
                    style={{ width: '100%', maxHeight: 100, objectFit: 'cover', borderRadius: 4, border: '1px solid var(--border)' }} />
                )}
                <div style={{ display: 'flex', gap: 6 }}>
                  <Btn variant="primary" size="sm" onClick={runInference}
                    disabled={!inferFile || !inferRunId || inferRunning}
                    style={{ flex: 1, justifyContent: 'center' }}>
                    {inferRunning ? '⏳ Running…' : '▶ Classify'}
                  </Btn>
                  <Btn variant="secondary" size="sm" onClick={runGradcam}
                    disabled={!inferFile || !inferRunId || gradcamRunning}
                    style={{ flex: 1, justifyContent: 'center' }}>
                    {gradcamRunning ? '⏳…' : '🔥 Grad-CAM'}
                  </Btn>
                </div>
                {inferResult && (
                  <div>
                    <div style={{ background: 'var(--surface)', border: '1px solid var(--border)', borderRadius: 5, padding: '8px 10px', marginBottom: 6 }}>
                      <p style={{ fontSize: 10, color: 'var(--text3)', marginBottom: 2 }}>Top prediction</p>
                      <p style={{ fontSize: 14, fontWeight: 600, color: 'var(--text)' }}>{inferResult.top1?.class_name}</p>
                      <p style={{ fontSize: 13, fontFamily: 'JetBrains Mono Variable, JetBrains Mono, monospace', color: 'var(--accent)' }}>
                        {((inferResult.top1?.probability ?? 0) * 100).toFixed(1)}%
                      </p>
                    </div>
                    {inferResult.top5.slice(1).map((p, i) => (
                      <div key={i} style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11, color: 'var(--text2)', padding: '2px 0', borderTop: i === 0 ? '1px solid var(--border)' : 'none' }}>
                        <span>{p.class_name}</span>
                        <span style={{ fontFamily: 'JetBrains Mono Variable, JetBrains Mono, monospace', color: 'var(--text3)', fontSize: 10 }}>
                          {(p.probability * 100).toFixed(1)}%
                        </span>
                      </div>
                    ))}
                  </div>
                )}

                {/* Grad-CAM heatmap */}
                {gradcamErr && (
                  <p style={{ fontSize: 11, color: '#f87171' }}>{gradcamErr}</p>
                )}
                {gradcam && (
                  <div style={{ marginTop: 4 }}>
                    <p style={{ fontSize: 10, color: 'var(--text3)', marginBottom: 4 }}>
                      Where the model looked — red = most important
                    </p>
                    <img src={'data:image/png;base64,' + gradcam.overlay_b64} alt="grad-cam"
                      style={{ width: '100%', borderRadius: 6, border: '1px solid var(--border)', display: 'block' }} />
                    <p style={{ fontSize: 11, color: 'var(--text2)', marginTop: 5 }}>
                      Predicted <strong style={{ color: 'var(--text)' }}>{gradcam.class_name}</strong>
                      {' '}({(gradcam.probability * 100).toFixed(1)}%). The bright areas are the
                      pixels that pushed the model toward this answer.
                    </p>
                  </div>
                )}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
