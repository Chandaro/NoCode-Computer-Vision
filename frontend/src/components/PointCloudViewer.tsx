/**
 * PointCloudViewer — interactive Three.js WebGL viewer for point clouds.
 *
 * Props:
 *   plyUrl      — binary PLY endpoint (preferred: small transfer, fast parse)
 *   fetchUrl    — JSON {n, pos, col} endpoint (legacy fallback)
 *   downloadUrl — full-res PLY download endpoint; adds a Download button
 *   pointSize   — dot radius (1–6, default 2)
 *   height      — container height in px (default 500)
 *
 * Controls: left drag = rotate · scroll = zoom · right drag = pan · ✈ Fly mode
 * Extras: EDL shading, X/Y/Z cross-section clipping, PLY export, 2-point distance measurement, color-by-height mode.
 */
import { useEffect, useRef, useState } from 'react'
import { Download, Loader, Palette, RotateCcw, Ruler } from 'lucide-react'
import api from '../api'

type ClipAxis = 'off' | 'x' | 'y' | 'z'

interface Props {
  /** JSON {n, pos, col} endpoint (legacy). Ignored when plyUrl is set. */
  fetchUrl?:    string
  /** Binary PLY endpoint — preferred: ~10x smaller transfer, no JSON parse. */
  plyUrl?:      string
  /** Full-resolution PLY download link (opens in a new tab). */
  downloadUrl?: string
  pointSize:    number
  height?:      number
}

export default function PointCloudViewer({ fetchUrl, plyUrl, downloadUrl, pointSize, height = 500 }: Props) {
  const mountRef  = useRef<HTMLDivElement>(null)
  const rendRef   = useRef<any>(null)
  const edlRef    = useRef(true)              // read inside the render loop
  const [edl,     setEdl]      = useState(true)
  const [fly,     setFly]      = useState(false)
  const [clipAxis, setClipAxis] = useState<ClipAxis>('off')
  const [clipT,    setClipT]    = useState(1)   // 0 = keep nothing … 1 = keep everything
  const [loading, setLoading]  = useState(true)
  const [count,   setCount]    = useState(0)
  const [error,   setError]    = useState('')
  const [measure, setMeasure]  = useState(false)
  const [dist,    setDist]     = useState<number | null>(null)
  const [colorMode, setColorMode] = useState<'rgb' | 'height'>('rgb')
  const measureRef = useRef(false)   // read inside canvas pointer handlers

  useEffect(() => { edlRef.current = edl }, [edl])
  useEffect(() => { measureRef.current = measure }, [measure])

  const resetCamera = () => {
    const r = rendRef.current
    if (r?.camera && r?.controls) {
      r.camera.position.set(0, 0, 2)
      r.controls.target.set(0, 0, 0)
      r.controls.update()
    }
  }

  useEffect(() => {
    const container = mountRef.current
    if (!container) return
    let cancelled = false
    let cleanup: (() => void) | undefined

    ;(async () => {
      try {
        // ── Three.js ──────────────────────────────────────────────────────
        const THREE = await import('three')
        const { OrbitControls } = await import(
          'three/examples/jsm/controls/OrbitControls.js' as any
        )
        if (cancelled) return

        // ── Fetch data ───────────────────────────────────────────────────
        // Preferred: binary PLY (ArrayBuffer → PLYLoader, zero JSON parse).
        // Fallback: JSON {n, pos, col} flat number arrays.
        let geo: any
        let n = 0
        if (plyUrl) {
          const buf = await api.get(plyUrl, { responseType: 'arraybuffer' })
          if (cancelled) return
          const { PLYLoader } = await import(
            'three/examples/jsm/loaders/PLYLoader.js' as any
          )
          geo = new PLYLoader().parse(buf.data)
          n = geo.getAttribute('position')?.count ?? 0
        } else {
          const res = await api.get(fetchUrl!)
          if (cancelled) return
          const { n: cnt, pos, col } = res.data as { n: number; pos: number[]; col: number[] }
          n = Number(cnt) || 0
          if (!n || !pos?.length) throw new Error("No point cloud data returned")
          geo = new THREE.BufferGeometry()
          geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(pos), 3))
          geo.setAttribute('color',    new THREE.BufferAttribute(new Float32Array(col), 3))
        }
        setCount(n)
        setColorMode('rgb')
        if (!n) throw new Error("No point cloud data returned")

        const W = container.clientWidth
        const H = container.clientHeight

        const scene    = new THREE.Scene()
        scene.background = new THREE.Color(0x0d1117)

        const camera   = new THREE.PerspectiveCamera(60, W / H, 0.001, 100)
        camera.position.set(0, 0, 2)

        const renderer = new THREE.WebGLRenderer({ antialias: true })
        renderer.setSize(W, H)
        renderer.setPixelRatio(window.devicePixelRatio)
        // Render the stored RGB values 1:1 (like CloudCompare/MeshLab) instead of
        // sRGB-encoding them, which washes the colours out.
        renderer.outputColorSpace = THREE.LinearSRGBColorSpace
        renderer.localClippingEnabled = true   // per-material cross-section planes
        container.appendChild(renderer.domElement)

        const controls = new OrbitControls(camera, renderer.domElement)
        controls.enableDamping = true
        controls.dampingFactor = 0.06
        controls.screenSpacePanning = true

        // ── Geometry ──────────────────────────────────────────────────────
        geo.computeBoundingBox()
        geo.computeBoundingSphere()

        // Centre at origin
        const box    = geo.boundingBox!
        const centre = new THREE.Vector3()
        box.getCenter(centre)
        geo.translate(-centre.x, -centre.y, -centre.z)

        // Fit camera to bounding sphere
        const radius = geo.boundingSphere?.radius ?? 1
        camera.position.set(0, 0, radius * 2.5)
        controls.minDistance = radius * 0.05
        controls.maxDistance = radius * 12

        const mat = new THREE.PointsMaterial({
          size: pointSize * 0.0026,
          vertexColors: true,
          sizeAttenuation: true,
        })
        // Render round points (discard the square corners) so the cloud reads as
        // a smooth surface like professional viewers, not a grid of tiles.
        mat.onBeforeCompile = (shader: any) => {
          shader.fragmentShader = shader.fragmentShader.replace(
            '#include <clipping_planes_fragment>',
            `#include <clipping_planes_fragment>
             vec2 cxy = 2.0 * gl_PointCoord - 1.0;
             if (dot(cxy, cxy) > 1.0) discard;`
          )
        }
        const pts = new THREE.Points(geo, mat)
        scene.add(pts)

        // ── Eye-Dome Lighting post-process ────────────────────────────────
        // Render the cloud to an offscreen target that also captures depth,
        // then darken pixels that sit farther than their screen neighbours.
        // This adds the crisp, shape-defining shading pro viewers use.
        const dbSize = renderer.getDrawingBufferSize(new THREE.Vector2())
        const depthTexture = new THREE.DepthTexture(dbSize.x, dbSize.y)
        depthTexture.type = THREE.UnsignedIntType
        const rt = new THREE.WebGLRenderTarget(dbSize.x, dbSize.y, {
          depthTexture, depthBuffer: true,
          minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter,
        })

        const edlMat = new THREE.ShaderMaterial({
          uniforms: {
            tDiffuse:   { value: rt.texture },
            tDepth:     { value: depthTexture },
            uTexel:     { value: new THREE.Vector2(1 / dbSize.x, 1 / dbSize.y) },
            uNear:      { value: camera.near },
            uFar:       { value: camera.far },
            uStrength:  { value: 18.0 },
            uRadius:    { value: 1.3 },
          },
          vertexShader: `
            varying vec2 vUv;
            void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }
          `,
          fragmentShader: `
            varying vec2 vUv;
            uniform sampler2D tDiffuse;
            uniform sampler2D tDepth;
            uniform vec2  uTexel;
            uniform float uNear, uFar, uStrength, uRadius;
            // Window-space depth [0,1] -> scale-invariant log2 of eye-space depth.
            float logEye(float d) {
              float z = d * 2.0 - 1.0;
              float eye = (2.0 * uNear * uFar) / (uFar + uNear - z * (uFar - uNear));
              return log2(eye);
            }
            void main() {
              vec4 color = texture2D(tDiffuse, vUv);
              float c = logEye(texture2D(tDepth, vUv).x);
              vec2 offs[4];
              offs[0] = vec2( 1.0, 0.0); offs[1] = vec2(-1.0, 0.0);
              offs[2] = vec2( 0.0, 1.0); offs[3] = vec2( 0.0,-1.0);
              float resp = 0.0;
              for (int i = 0; i < 4; i++) {
                float n = logEye(texture2D(tDepth, vUv + offs[i] * uTexel * uRadius).x);
                resp += max(0.0, c - n);
              }
              resp *= 0.25;
              float shade = exp(-resp * uStrength);
              gl_FragColor = vec4(color.rgb * shade, color.a);
            }
          `,
        })
        const postScene  = new THREE.Scene()
        const postCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1)
        postScene.add(new THREE.Mesh(new THREE.PlaneGeometry(2, 2), edlMat))

        // ── Free-fly camera (WASD + mouse look), like the Conv Builder ─────
        const canvasEl = renderer.domElement
        const up = new THREE.Vector3(0, 1, 0)
        const flySt = { on: false, keys: new Set<string>(), yaw: 0, pitch: 0,
                        speed: radius * 0.012 }

        const syncFlyFromCamera = () => {
          const dir = new THREE.Vector3()
          camera.getWorldDirection(dir)
          flySt.yaw   = Math.atan2(dir.x, dir.z)
          flySt.pitch = Math.asin(Math.max(-1, Math.min(1, dir.y)))
        }
        const enterFly = () => {
          flySt.on = true; controls.enabled = false
          syncFlyFromCamera(); flySt.keys.clear()
          canvasEl.requestPointerLock?.()
          setFly(true)
        }
        const exitFly = () => {
          flySt.on = false; controls.enabled = true; flySt.keys.clear()
          if (document.pointerLockElement) document.exitPointerLock()
          const dir = new THREE.Vector3(); camera.getWorldDirection(dir)
          controls.target.copy(camera.position).addScaledVector(dir, radius)
          controls.update()
          setFly(false)
        }
        const toggleFly = () => (flySt.on ? exitFly() : enterFly())

        const onKeyDown = (e: KeyboardEvent) => {
          if (!flySt.on) return
          flySt.keys.add(e.key.toLowerCase())
          if (e.key === 'Escape') exitFly()
          if (['w','a','s','d','q','e'].includes(e.key.toLowerCase())) e.preventDefault()
        }
        const onKeyUp = (e: KeyboardEvent) => flySt.keys.delete(e.key.toLowerCase())
        const onMouseMove = (e: MouseEvent) => {
          if (!flySt.on || document.pointerLockElement !== canvasEl) return
          flySt.yaw  -= e.movementX * 0.002
          flySt.pitch = Math.max(-Math.PI/2 + 0.05,
            Math.min(Math.PI/2 - 0.05, flySt.pitch - e.movementY * 0.002))
        }
        const onPLChange = () => { if (flySt.on && !document.pointerLockElement) exitFly() }
        const onWheelFly = (e: WheelEvent) => {
          if (!flySt.on) return
          e.preventDefault()
          flySt.speed = Math.max(radius * 0.001,
            Math.min(radius * 0.1, flySt.speed * (e.deltaY > 0 ? 1.15 : 0.87)))
        }
        window.addEventListener('keydown', onKeyDown)
        window.addEventListener('keyup', onKeyUp)
        window.addEventListener('mousemove', onMouseMove)
        document.addEventListener('pointerlockchange', onPLChange)
        canvasEl.addEventListener('wheel', onWheelFly, { passive: false })
        // ---- Measurement tool: click 2 points on the cloud -> distance ----
        // Pointer clicks (not drags) are raycast against the point cloud;
        // markers + a line are drawn in world space and the 3D distance shown.
        const raycaster = new THREE.Raycaster()
        raycaster.params.Points.threshold = Math.max(radius * 0.005, pointSize * 0.004)
        const markerGeo  = new THREE.SphereGeometry(radius * 0.012, 12, 12)
        const markerMatA = new THREE.MeshBasicMaterial({ color: 0x22c55e, depthTest: false })
        const markerMatB = new THREE.MeshBasicMaterial({ color: 0xf85149, depthTest: false })
        const lineMat    = new THREE.LineBasicMaterial({ color: 0xffd166, depthTest: false })
        const measureGroup = new THREE.Group()
        scene.add(measureGroup)
        let markerA: any = null   // THREE.Mesh  (namespace not available: dynamic import)
        let markerB: any = null   // THREE.Mesh
        let lineObj: any = null   // THREE.Line
        const clearMeasure = () => {
          if (markerA) measureGroup.remove(markerA)
          if (markerB) measureGroup.remove(markerB)
          if (lineObj) { measureGroup.remove(lineObj); lineObj.geometry.dispose() }
          markerA = null; markerB = null; lineObj = null
          setDist(null)
        }
        let downX = 0, downY = 0
        const onDown = (e: PointerEvent) => { downX = e.clientX; downY = e.clientY }
        const onUp = (e: PointerEvent) => {
          if (!measureRef.current || flySt.on || e.button !== 0) return
          // Ignore drags - those are camera rotations handled by OrbitControls
          if (Math.hypot(e.clientX - downX, e.clientY - downY) > 4) return
          const rect = canvasEl.getBoundingClientRect()
          const ndc = new THREE.Vector2(
            ((e.clientX - rect.left) / rect.width) * 2 - 1,
            -((e.clientY - rect.top) / rect.height) * 2 + 1)
          raycaster.setFromCamera(ndc, camera)
          const hits = raycaster.intersectObject(pts)
          if (!hits.length) return
          const p = (hits[0] as any).point.clone()
          const aPos = markerA?.position
          if (!aPos) {
            markerA = new THREE.Mesh(markerGeo, markerMatA)
            markerA.position.copy(p)
            measureGroup.add(markerA)
            setDist(null)
          } else if (!markerB) {
            markerB = new THREE.Mesh(markerGeo, markerMatB)
            markerB.position.copy(p)
            measureGroup.add(markerB)
            lineObj = new THREE.Line(
              new THREE.BufferGeometry().setFromPoints([aPos, p]), lineMat)
            measureGroup.add(lineObj)
            setDist(aPos.distanceTo(p))
          } else {
            // Third click restarts the measurement
            clearMeasure()
            markerA = new THREE.Mesh(markerGeo, markerMatA)
            markerA.position.copy(p)
            measureGroup.add(markerA)
          }
        }
        canvasEl.addEventListener('pointerdown', onDown)
        canvasEl.addEventListener('pointerup', onUp)
        // ---- Color-by-height mode (jet colormap over the Y axis) ----
        const origCol = geo.getAttribute('color')
        const jet = (t: number): [number, number, number] => [
          Math.max(0, Math.min(1, 1.5 - Math.abs(4 * t - 3))),
          Math.max(0, Math.min(1, 1.5 - Math.abs(4 * t - 2))),
          Math.max(0, Math.min(1, 1.5 - Math.abs(4 * t - 1))),
        ]
        const applyColorMode = (mode: 'rgb' | 'height') => {
          const posAttr = geo.getAttribute('position')
          if (mode === 'height') {
            geo.computeBoundingBox()
            const bb = geo.boundingBox!
            const span = Math.max(bb.max.y - bb.min.y, 1e-9)
            const arr = new Float32Array(posAttr.count * 3)
            for (let i = 0; i < posAttr.count; i++) {
              const [r, g, b] = jet((posAttr.getY(i) - bb.min.y) / span)
              arr[i * 3] = r; arr[i * 3 + 1] = g; arr[i * 3 + 2] = b
            }
            geo.setAttribute('color', new THREE.BufferAttribute(arr, 3))
          } else if (origCol) {
            geo.setAttribute('color', origCol)
          } else {
            const white = new Float32Array(posAttr.count * 3).fill(1)
            geo.setAttribute('color', new THREE.BufferAttribute(white, 3))
          }
          ;(geo.getAttribute('color') as any).needsUpdate = true
        }



        // ── Animation ─────────────────────────────────────────────────────
        let animId = 0
        const animate = () => {
          animId = requestAnimationFrame(animate)
          if (flySt.on) {
            const cp = Math.cos(flySt.pitch), sp = Math.sin(flySt.pitch)
            const forward = new THREE.Vector3(Math.sin(flySt.yaw) * cp, sp,
                                              Math.cos(flySt.yaw) * cp)
            const right = new THREE.Vector3().crossVectors(forward, up).normalize()
            const k = flySt.keys, s = flySt.speed
            if (k.has('w')) camera.position.addScaledVector(forward,  s)
            if (k.has('s')) camera.position.addScaledVector(forward, -s)
            if (k.has('d')) camera.position.addScaledVector(right,    s)
            if (k.has('a')) camera.position.addScaledVector(right,   -s)
            if (k.has('e')) camera.position.y += s
            if (k.has('q')) camera.position.y -= s
            camera.lookAt(camera.position.clone().add(forward))
          } else {
            controls.update()
          }
          if (edlRef.current) {
            edlMat.uniforms.uNear.value = camera.near
            edlMat.uniforms.uFar.value  = camera.far
            renderer.setRenderTarget(rt)
            renderer.clear()
            renderer.render(scene, camera)
            renderer.setRenderTarget(null)
            renderer.render(postScene, postCamera)
          } else {
            renderer.setRenderTarget(null)
            renderer.render(scene, camera)
          }
        }
        animate()

        const onResize = () => {
          const w = container.clientWidth, h = container.clientHeight
          if (!w || !h) return
          camera.aspect = w / h
          camera.updateProjectionMatrix()
          renderer.setSize(w, h)
          const db = renderer.getDrawingBufferSize(new THREE.Vector2())
          rt.setSize(db.x, db.y)
          edlMat.uniforms.uTexel.value.set(1 / db.x, 1 / db.y)
        }
        // ResizeObserver covers window resize AND layout-only container changes
        // (sidebar toggles, page transitions) that a window 'resize' listener misses.
        const ro = new ResizeObserver(onResize)
        ro.observe(container)

        // WebGL context loss (common on hybrid-GPU laptops) — show a message
        // instead of leaving a frozen black canvas.
        const onCtxLost = (e: Event) => {
          e.preventDefault()
          cancelAnimationFrame(animId)
          setError('WebGL context was lost — reload the page to restore the viewer')
        }
        canvasEl.addEventListener('webglcontextlost', onCtxLost)

        // ── Cross-section clipping (keep x/y/z <= value, slider 0-1) ─────
        geo.computeBoundingBox()               // re-centred box after translate
        const bbMin = geo.boundingBox!.min, bbMax = geo.boundingBox!.max
        const setClip = (axis: ClipAxis, t: number) => {
          if (axis === 'off') { mat.clippingPlanes = []; return }
          const i = axis === 'x' ? 0 : axis === 'y' ? 1 : 2
          const lo = [bbMin.x, bbMin.y, bbMin.z][i]
          const hi = [bbMax.x, bbMax.y, bbMax.z][i]
          const nrm = new THREE.Vector3(); nrm.setComponent(i, -1)
          mat.clippingPlanes = [new THREE.Plane(nrm, lo + t * (hi - lo))]
        }

        rendRef.current = { camera, controls, mat, renderer, animId, toggleFly, setClip, clearMeasure, setColorMode: applyColorMode }
        setLoading(false)

        cleanup = () => {
          cancelAnimationFrame(animId)
          ro.disconnect()
          canvasEl.removeEventListener('webglcontextlost', onCtxLost)
          window.removeEventListener('keydown', onKeyDown)
          window.removeEventListener('keyup', onKeyUp)
          window.removeEventListener('mousemove', onMouseMove)
          document.removeEventListener('pointerlockchange', onPLChange)
          canvasEl.removeEventListener('wheel', onWheelFly)
          canvasEl.removeEventListener('pointerdown', onDown)
          canvasEl.removeEventListener('pointerup', onUp)
          measureGroup.traverse((o: any) => { if ((o as any).geometry) (o as any).geometry.dispose() })
          markerGeo.dispose(); markerMatA.dispose(); markerMatB.dispose(); lineMat.dispose()
          if (document.pointerLockElement) document.exitPointerLock()
          controls.dispose(); renderer.dispose(); geo.dispose(); mat.dispose()
          rt.dispose(); depthTexture.dispose(); edlMat.dispose()
          if (container.contains(renderer.domElement))
            container.removeChild(renderer.domElement)
        }
      } catch (e: any) {
        if (!cancelled) {
          setError(e?.response?.data?.detail ?? e?.message ?? 'Failed to load')
          setLoading(false)
        }
      }
    })()

    return () => {
      cancelled = true
      cleanup?.()
    }
  }, [fetchUrl, plyUrl])

  // Live point size update
  useEffect(() => {
    if (rendRef.current?.mat)
      rendRef.current.mat.size = pointSize * 0.0026
  }, [pointSize])

  return (
    <div style={{ position: 'relative' }}>
      <div ref={mountRef} style={{
        width: '100%', height, borderRadius: 8, overflow: 'hidden',
        cursor: measure ? 'crosshair' : 'default',
        border: '1px solid var(--border)', background: '#100e22',
      }} />

      {loading && !error && (
        <div style={{ position: 'absolute', inset: 0, display: 'flex', flexDirection: 'column',
          alignItems: 'center', justifyContent: 'center',
          background: 'rgba(13,17,23,0.88)', borderRadius: 8, gap: 10 }}>
          <Loader size={22} className="animate-spin" style={{ color: 'var(--accent)' }} />
          <p style={{ fontSize: 12, color: 'var(--text2)' }}>Building 3D view…</p>
        </div>
      )}

      {error && (
        <div style={{ position: 'absolute', inset: 0, display: 'flex', alignItems: 'center',
          justifyContent: 'center', background: 'rgba(13,17,23,0.88)', borderRadius: 8 }}>
          <p style={{ fontSize: 12, color: '#f85149', padding: 24, textAlign: 'center' }}>{error}</p>
        </div>
      )}

      {!loading && !error && (
        <>
          <div style={{ position: 'absolute', top: 10, left: 12,
            fontSize: 11, color: 'rgba(255,255,255,0.45)',
            fontFamily: 'JetBrains Mono Variable, JetBrains Mono, monospace', pointerEvents: 'none' }}>
            {(count ?? 0).toLocaleString()} pts
          </div>
          <div style={{ position: 'absolute', top: 10, right: 10, display: 'flex', gap: 6 }}>
            <button onClick={() => {
                const v = !measure
                setMeasure(v)
                if (!v) rendRef.current?.clearMeasure?.()
              }}
              title="Measure - click two points on the cloud to get the 3D distance"
              style={{ padding: '5px 9px',
                border: `1px solid ${measure ? 'rgba(45,212,191,0.8)' : 'rgba(255,255,255,0.15)'}`,
                borderRadius: 5, background: measure ? 'rgba(45,212,191,0.25)' : 'rgba(0,0,0,0.55)',
                color: measure ? '#fff' : 'rgba(255,255,255,0.7)', cursor: 'pointer',
                fontSize: 11, display: 'flex', alignItems: 'center', gap: 4 }}>
              <Ruler size={11} /> Measure
            </button>
            <button onClick={() => {
                const m = colorMode === 'rgb' ? 'height' : 'rgb'
                setColorMode(m)
                rendRef.current?.setColorMode?.(m)
              }}
              title="Color by height (Y axis, jet colormap) - click again to restore original colors"
              style={{ padding: '5px 9px',
                border: `1px solid ${colorMode === 'height' ? 'rgba(168,85,247,0.8)' : 'rgba(255,255,255,0.15)'}`,
                borderRadius: 5, background: colorMode === 'height' ? 'rgba(168,85,247,0.25)' : 'rgba(0,0,0,0.55)',
                color: colorMode === 'height' ? '#fff' : 'rgba(255,255,255,0.7)', cursor: 'pointer',
                fontSize: 11, display: 'flex', alignItems: 'center', gap: 4 }}>
              <Palette size={11} /> Height
            </button>
            <button onClick={() => rendRef.current?.toggleFly?.()}
              title="Fly mode — WASD move · mouse look · Q/E up/down · Esc exit"
              style={{ padding: '5px 9px',
                border: `1px solid ${fly ? 'rgba(34,197,94,0.8)' : 'rgba(255,255,255,0.15)'}`,
                borderRadius: 5, background: fly ? 'rgba(34,197,94,0.25)' : 'rgba(0,0,0,0.55)',
                color: fly ? '#fff' : 'rgba(255,255,255,0.7)', cursor: 'pointer',
                fontSize: 11, display: 'flex', alignItems: 'center', gap: 4 }}>
              ✈ {fly ? 'Exit Fly' : 'Fly'}
            </button>
            <button onClick={() => setEdl(v => !v)}
              title="Eye-Dome Lighting — depth shading for sharper shapes"
              style={{ padding: '5px 9px',
                border: `1px solid ${edl ? 'rgba(224,168,58,0.8)' : 'rgba(255,255,255,0.15)'}`,
                borderRadius: 5, background: edl ? 'rgba(224,168,58,0.25)' : 'rgba(0,0,0,0.55)',
                color: edl ? '#fff' : 'rgba(255,255,255,0.7)', cursor: 'pointer',
                fontSize: 11, display: 'flex', alignItems: 'center', gap: 4 }}>
              ◐ EDL
            </button>
            <button onClick={resetCamera} title="Reset camera"
              style={{ padding: '5px 9px', border: '1px solid rgba(255,255,255,0.15)',
                borderRadius: 5, background: 'rgba(0,0,0,0.55)',
                color: 'rgba(255,255,255,0.7)', cursor: 'pointer',
                fontSize: 11, display: 'flex', alignItems: 'center', gap: 4 }}>
              <RotateCcw size={11} /> Reset
            </button>
            {downloadUrl && (
              <button onClick={() => window.open(downloadUrl, '_blank')}
                title="Download full-resolution PLY (opens in MeshLab, Blender, CloudCompare)"
                style={{ padding: '5px 9px', border: '1px solid rgba(255,255,255,0.15)',
                  borderRadius: 5, background: 'rgba(0,0,0,0.55)',
                  color: 'rgba(255,255,255,0.7)', cursor: 'pointer',
                  fontSize: 11, display: 'flex', alignItems: 'center', gap: 4 }}>
                <Download size={11} /> PLY
              </button>
            )}
          </div>
          {!loading && !error && (
            <div style={{ position: 'absolute', top: 42, right: 10,
              display: 'flex', alignItems: 'center', gap: 5,
              padding: '5px 8px', borderRadius: 5, background: 'rgba(0,0,0,0.55)',
              border: '1px solid rgba(255,255,255,0.12)' }}>
              <span style={{ fontSize: 10, color: 'rgba(255,255,255,0.5)' }}>Clip</span>
              {(['x', 'y', 'z'] as const).map(ax => (
                <button key={ax}
                  onClick={() => { const next = clipAxis === ax ? 'off' : ax; setClipAxis(next); rendRef.current?.setClip?.(next, clipT) }}
                  title={`Cross-section along ${ax.toUpperCase()} axis`}
                  style={{ padding: '3px 7px',
                    border: `1px solid ${clipAxis === ax ? 'rgba(96,165,250,0.9)' : 'rgba(255,255,255,0.15)'}`,
                    borderRadius: 4, background: clipAxis === ax ? 'rgba(96,165,250,0.3)' : 'transparent',
                    color: clipAxis === ax ? '#fff' : 'rgba(255,255,255,0.6)', cursor: 'pointer',
                    fontSize: 10, textTransform: 'uppercase' }}>
                  {ax}
                </button>
              ))}
              {clipAxis !== 'off' && (
                <input type="range" min={0} max={100} value={Math.round(clipT * 100)}
                  onChange={e => { const t = Number(e.target.value) / 100; setClipT(t); rendRef.current?.setClip?.(clipAxis, t) }}
                  style={{ width: 90, accentColor: 'rgb(96,165,250)' }}
                  title="Clip position" />
              )}
            </div>
          )}
          {colorMode === 'height' && (
            <div style={{ position: 'absolute', bottom: 10, left: '50%',
              transform: 'translateX(-50%)', display: 'flex', alignItems: 'center',
              gap: 6, padding: '4px 10px', borderRadius: 5,
              background: 'rgba(0,0,0,0.55)', border: '1px solid rgba(255,255,255,0.12)',
              fontSize: 10, color: 'rgba(255,255,255,0.6)', whiteSpace: 'nowrap' }}>
              low
              <span style={{ width: 110, height: 8, borderRadius: 4,
                background: 'linear-gradient(90deg, #00007f, #0000ff, #00ffff, #7fff7f, #ffff00, #ff7f00, #7f0000)' }} />
              high
            </div>
          )}
          {dist !== null && (
            <div style={{ position: 'absolute', bottom: 32, left: '50%',
              transform: 'translateX(-50%)', display: 'flex', alignItems: 'center',
              gap: 8, padding: '6px 12px', borderRadius: 6, background: 'rgba(0,0,0,0.72)',
              border: '1px solid rgba(45,212,191,0.5)', fontSize: 12, color: '#fff',
              whiteSpace: 'nowrap' }}>
              <span style={{ fontSize: 10, color: 'rgba(45,212,191,0.9)' }}>DIST</span>
              <span style={{ fontFamily: 'JetBrains Mono Variable, JetBrains Mono, monospace' }}>
                {dist >= 1000 ? dist.toFixed(1) : dist.toFixed(4)} units
              </span>
              <button onClick={() => rendRef.current?.clearMeasure?.()}
                title="Clear measurement"
                style={{ padding: '1px 6px', border: '1px solid rgba(255,255,255,0.2)',
                  borderRadius: 4, background: 'transparent',
                  color: 'rgba(255,255,255,0.7)', cursor: 'pointer', fontSize: 10 }}>
                clear
              </button>
            </div>
          )}
          {measure && (
            <div style={{ position: 'absolute', bottom: 10, right: 12, fontSize: 10,
              color: 'rgba(45,212,191,0.85)', pointerEvents: 'none' }}>
              measure: click 2 points (drag still orbits)
            </div>
          )}
          <div style={{ position: 'absolute', bottom: 10, left: 12,
            fontSize: 10, color: 'rgba(255,255,255,0.35)', pointerEvents: 'none' }}>
            {fly
              ? '✈ WASD: move · Mouse: look · Q/E: up/down · Scroll: speed · Esc: exit'
              : '🖱 Left drag: rotate · Scroll: zoom · Right drag: pan · ✈ Fly to move freely'}
          </div>
        </>
      )}
    </div>
  )
}
