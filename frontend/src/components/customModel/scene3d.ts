/**
 * Auto-split from pages/CustomModel.tsx (batch 4 refactor).
 * Module: scene3d
 */
import { LAYER_DISPLAY } from './layerInfo'
import { LAYER_COLORS, LAYER_CSS, SPACING } from './layers'
import { computeAllShapes, isValidShape } from './shapes'
import type { Layer } from './types'
import { getSampleInputImage } from './sampleImage'
import * as THREE from 'three'

// ── Three.js: create label sprite ─────────────────────────────────────────────

export function makeLabel(text1: string, text2: string, color: string): THREE.Sprite {
  const W = 256, H = 72
  const canvas = document.createElement('canvas')
  canvas.width  = W
  canvas.height = H
  const ctx = canvas.getContext('2d')!
  ctx.clearRect(0, 0, W, H)
  ctx.font      = '400 22px "Koulen", Impact, sans-serif'
  ctx.fillStyle = color
  ctx.textAlign = 'center'
  ctx.fillText(text1, W / 2, 26)
  ctx.font      = '17px "JetBrains Mono Variable", monospace'
  ctx.fillStyle = 'rgba(200,200,220,0.7)'
  ctx.fillText(text2, W / 2, 52)
  const tex    = new THREE.CanvasTexture(canvas)
  const mat    = new THREE.SpriteMaterial({ map: tex, transparent: true, depthWrite: false })
  const sprite = new THREE.Sprite(mat)
  sprite.scale.set((W / H) * 0.9, 0.9, 1)
  return sprite
}

export function easeInOut(t: number): number {
  return t < 0.5 ? 2 * t * t : -1 + (4 - 2 * t) * t
}

// ── Real image processing pipeline for 2D Activations view ──────────────────

// ── 2D architecture diagram renderer ─────────────────────────────────────────

export function draw2DScene(
  canvas: HTMLCanvasElement,
  layers: Layer[],
  inputH: number,
  inputW: number,
  numClasses: number,
  activationCanvases: HTMLCanvasElement[] | null = null,
) {
  const ctx  = canvas.getContext('2d')!
  const CW   = canvas.width
  const CH   = canvas.height

  ctx.fillStyle = '#0b0919'
  ctx.fillRect(0, 0, CW, CH)

  const shapes   = [...computeAllShapes(layers, inputH, inputW), [numClasses]]
  const N        = shapes.length
  const CENTER_Y = CH * 0.44
  const MAX_VIS_H = CH * 0.52
  const PLANE_W   = 20
  const DX        = 3.8   // depth offset per channel-plane, x
  const DY        = -2.8  // depth offset per channel-plane, y
  const MAX_PL    = 9
  const MARGIN    = 44

  // ── Compute visual params ────────────────────────────────────────────────────
  const vis = shapes.map((shape, i) => {
    const layerType = i === 0 ? 'input' : i <= layers.length ? layers[i - 1].type : 'output'
    const color     = layerType === 'output' ? '#22c55e' : (LAYER_CSS[layerType] ?? '#8b8b9a')
    const label     = layerType === 'output' ? 'output' : (LAYER_DISPLAY[layerType] ?? layerType)

    if (!isValidShape(shape)) return { visH: 20, nPl: 1, color, label, shapeStr: '⚠', layerType }

    let visH: number, nPl: number, shapeStr: string
    if (shape.length === 3) {
      const [C, H, W] = shape
      visH     = Math.max(18, Math.min((Math.max(H, W) / inputH) * MAX_VIS_H * 1.6, MAX_VIS_H))
      nPl      = Math.min(C, MAX_PL)
      shapeStr = `${C}×${H}×${W}`
    } else {
      visH     = Math.max(18, Math.min((shape[0] / 128) * MAX_VIS_H, MAX_VIS_H))
      nPl      = 1
      shapeStr = `${shape[0]}`
    }
    return { visH, nPl, color, label, shapeStr, layerType }
  })

  // ── Horizontal layout ────────────────────────────────────────────────────────
  const blobW    = vis.map(v => PLANE_W + (v.nPl - 1) * DX)
  const totalBW  = blobW.reduce((a, b) => a + b, 0)
  const gap      = Math.max(14, (CW - 2 * MARGIN - totalBW) / Math.max(N - 1, 1))
  const blobX: number[] = []
  let cx = MARGIN
  for (let i = 0; i < N; i++) { blobX.push(cx); cx += blobW[i] + gap }

  // ── Draw trapezoid connectors (behind blobs) ─────────────────────────────────
  for (let i = 1; i < N; i++) {
    const pv = vis[i - 1], cv = vis[i]
    const x1 = blobX[i - 1] + PLANE_W
    const x2 = blobX[i]
    if (x2 <= x1 + 2) continue
    const connColor = cv.layerType === 'output' ? '#22c55e' : (LAYER_CSS[cv.layerType] ?? '#8b8b9a')

    ctx.beginPath()
    ctx.moveTo(x1, CENTER_Y - pv.visH / 2)
    ctx.lineTo(x2, CENTER_Y - cv.visH / 2)
    ctx.lineTo(x2, CENTER_Y + cv.visH / 2)
    ctx.lineTo(x1, CENTER_Y + pv.visH / 2)
    ctx.closePath()
    const grd = ctx.createLinearGradient(x1, 0, x2, 0)
    grd.addColorStop(0, connColor + '28')
    grd.addColorStop(1, connColor + '10')
    ctx.fillStyle = grd
    ctx.fill()
    ctx.strokeStyle = connColor + '44'
    ctx.lineWidth = 0.5
    ctx.stroke()
  }

  // ── Draw blobs ───────────────────────────────────────────────────────────────
  for (let i = 0; i < N; i++) {
    const { visH, nPl, color } = vis[i]
    const x = blobX[i]

    // Top cap
    if (nPl > 1) {
      const lox = (nPl - 1) * DX, loy = (nPl - 1) * DY
      ctx.beginPath()
      ctx.moveTo(x,          CENTER_Y - visH / 2)
      ctx.lineTo(x + PLANE_W, CENTER_Y - visH / 2)
      ctx.lineTo(x + PLANE_W + lox, CENTER_Y - visH / 2 + loy)
      ctx.lineTo(x + lox,          CENTER_Y - visH / 2 + loy)
      ctx.closePath()
      ctx.fillStyle = color + '25'
      ctx.fill()
      ctx.strokeStyle = color + '55'
      ctx.lineWidth = 0.8
      ctx.stroke()

      // Right cap
      ctx.beginPath()
      ctx.moveTo(x + PLANE_W,       CENTER_Y - visH / 2)
      ctx.lineTo(x + PLANE_W + lox, CENTER_Y - visH / 2 + loy)
      ctx.lineTo(x + PLANE_W + lox, CENTER_Y + visH / 2 + loy)
      ctx.lineTo(x + PLANE_W,       CENTER_Y + visH / 2)
      ctx.closePath()
      ctx.fillStyle = color + '1a'
      ctx.fill()
      ctx.strokeStyle = color + '44'
      ctx.stroke()
    }

    // Planes back → front
    for (let pi = nPl - 1; pi >= 0; pi--) {
      const ox      = pi * DX
      const oy      = pi * DY
      const t       = nPl > 1 ? pi / (nPl - 1) : 0
      const isFront = pi === 0
      const px      = x + ox
      const py      = CENTER_Y - visH / 2 + oy

      ctx.shadowColor = isFront ? color : 'transparent'
      ctx.shadowBlur  = isFront ? 12 : 0

      const actCanvas = activationCanvases?.[i]
      if (actCanvas && isFront) {
        ctx.save()
        ctx.beginPath()
        ctx.rect(px, py, PLANE_W, visH)
        ctx.clip()
        ctx.globalAlpha = 0.94
        ctx.drawImage(actCanvas, px, py, PLANE_W, visH)
        ctx.globalAlpha = 1.0
        ctx.restore()
      } else {
        const grd = ctx.createLinearGradient(px, py, px + PLANE_W, py + visH)
        const a1  = isFront ? 'cc' : (0x30 + Math.floor(t * 0x40)).toString(16).padStart(2, '0')
        const a2  = isFront ? '88' : (0x20 + Math.floor(t * 0x30)).toString(16).padStart(2, '0')
        grd.addColorStop(0, color + a1)
        grd.addColorStop(1, color + a2)
        ctx.fillStyle = grd
        ctx.fillRect(px, py, PLANE_W, visH)
      }

      ctx.shadowBlur  = 0
      ctx.strokeStyle = color + (isFront ? 'ee' : '40')
      ctx.lineWidth   = isFront ? 1.2 : 0.5
      ctx.strokeRect(px, py, PLANE_W, visH)
    }
  }

  // ── Labels ───────────────────────────────────────────────────────────────────
  for (let i = 0; i < N; i++) {
    const { visH, nPl, color, label, shapeStr } = vis[i]
    const lx = blobX[i] + PLANE_W / 2 + ((nPl - 1) * DX) / 2
    const ly = CENTER_Y + visH / 2 + 18

    ctx.font      = 'bold 10px "JetBrains Mono Variable", monospace'
    ctx.fillStyle = color
    ctx.textAlign = 'center'
    ctx.shadowColor = color
    ctx.shadowBlur  = 6
    ctx.fillText(label, lx, ly)
    ctx.shadowBlur  = 0

    ctx.font      = '9px "JetBrains Mono Variable", monospace'
    ctx.fillStyle = 'rgba(140,140,160,0.65)'
    ctx.fillText(shapeStr, lx, ly + 13)
  }
}

// ── Educational texture generator ─────────────────────────────────────────────
// Each texture visually simulates what that layer type does to the data.
// makeLayerTextureCanvas returns the raw canvas (shared by 2D and 3D views).
// makeLayerTexture wraps it as a Three.js texture for the 3D renderer.

export function makeLayerTextureCanvas(layerType: string, colorHex: number, seed: number): HTMLCanvasElement {
  const S = 64
  const canvas = document.createElement('canvas')
  canvas.width = canvas.height = S
  const ctx = canvas.getContext('2d')!
  const r = (colorHex >> 16) & 0xff
  const g = (colorHex >> 8)  & 0xff
  const b =  colorHex        & 0xff

  // Seeded deterministic RNG (mulberry32)
  let _s = seed ^ 0xdeadbeef
  const rng = () => {
    _s |= 0; _s = _s + 0x6D2B79F5 | 0
    let t = Math.imul(_s ^ (_s >>> 15), 1 | _s)
    t = t + Math.imul(t ^ (t >>> 7), 61 | t) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }

  ctx.fillStyle = '#04040a'
  ctx.fillRect(0, 0, S, S)

  switch (layerType) {
    case 'input': {
      // If a real dataset image is loaded, draw it (cover-fit). Otherwise
      // fall back to the synthetic "house" sky/ground gradient.
      const sampleImg = getSampleInputImage()
      if (sampleImg && sampleImg.complete && sampleImg.naturalWidth > 0) {
        const img = sampleImg
        const iw = img.naturalWidth, ih = img.naturalHeight
        const scale = Math.max(S / iw, S / ih)        // cover
        const dw = iw * scale, dh = ih * scale
        try {
          ctx.drawImage(img, (S - dw) / 2, (S - dh) / 2, dw, dh)
          break
        } catch {
          // drawImage can throw if the image is tainted; fall through to default
        }
      }
      // Default synthetic image (sky / object / ground gradient with texture)
      const gy = ctx.createLinearGradient(0, 0, 0, S)
      gy.addColorStop(0,    'rgba(25,70,160,1)')
      gy.addColorStop(0.35, 'rgba(70,170,70,1)')
      gy.addColorStop(0.65, 'rgba(90,130,50,1)')
      gy.addColorStop(1,    'rgba(55,35,15,1)')
      ctx.fillStyle = gy
      ctx.fillRect(0, 0, S, S)
      for (let i = 0; i < 500; i++) {
        const x = rng() * S, y = rng() * S, v = (rng() - 0.5) * 0.4
        ctx.fillStyle = `rgba(${Math.min(255, 128 + v * 255 | 0)},${Math.min(255, 100 + v * 200 | 0)},${Math.min(255, 40 + v * 100 | 0)},0.2)`
        ctx.fillRect(x, y, 2, 2)
      }
      break
    }
    case 'conv2d': {
      // Gabor-like edge-detection activation map
      const angle = rng() * Math.PI, freq = 4 + rng() * 4
      for (let y = 0; y < S; y++) {
        for (let x = 0; x < S; x += 2) {
          const nx = x / S - 0.5, ny = y / S - 0.5
          const v = Math.sin(freq * (nx * Math.cos(angle) + ny * Math.sin(angle)) * Math.PI * 6) * 0.5 + 0.5
          const pv = Math.pow(v, 1.8)
          if (pv > 0.05) {
            ctx.fillStyle = `rgba(${r * pv | 0},${g * pv | 0},${b * pv | 0},${0.2 + pv * 0.8})`
            ctx.fillRect(x, y, 2, 1)
          }
        }
      }
      break
    }
    case 'relu': {
      // ReLU zeros negatives — sparse bright patches on dark
      const angle = rng() * Math.PI, freq = 4 + rng() * 4
      for (let y = 0; y < S; y++) {
        for (let x = 0; x < S; x += 2) {
          const nx = x / S - 0.5, ny = y / S - 0.5
          const raw = Math.sin(freq * (nx * Math.cos(angle) + ny * Math.sin(angle)) * Math.PI * 6)
          const v = Math.max(0, raw)   // ReLU: kill negatives
          if (v > 0.05) {
            ctx.fillStyle = `rgba(${r * v | 0},${g * v | 0},${b * v | 0},${v * 0.95})`
            ctx.fillRect(x, y, 2, 1)
          }
        }
      }
      break
    }
    case 'maxpool2d': {
      // Blocky pixels — spatial compression with bright "winner" highlights
      const bs = 8
      for (let by = 0; by < S; by += bs) {
        for (let bx = 0; bx < S; bx += bs) {
          const v = 0.25 + rng() * 0.75
          ctx.fillStyle = `rgba(${r * v | 0},${g * v | 0},${b * v | 0},${0.5 + v * 0.4})`
          ctx.fillRect(bx + 1, by + 1, bs - 2, bs - 2)
          // Max pixel highlight
          ctx.fillStyle = 'rgba(255,255,255,0.45)'
          ctx.fillRect(bx + (rng() * (bs - 3) | 0), by + (rng() * (bs - 3) | 0), 2, 2)
        }
      }
      break
    }
    case 'avgpool2d': {
      // Smooth blurry blocks — averaging effect
      const bs = 7
      for (let by = 0; by < S; by += bs) {
        for (let bx = 0; bx < S; bx += bs) {
          const v = 0.2 + rng() * 0.55
          for (let dy = 0; dy < bs; dy++) {
            for (let dx = 0; dx < bs; dx++) {
              const d = Math.sqrt((dx - bs/2)**2 + (dy - bs/2)**2) / bs
              const lv = v * (1 - d * 0.4)
              ctx.fillStyle = `rgba(${r * lv | 0},${g * lv | 0},${b * lv | 0},0.7)`
              ctx.fillRect(bx + dx, by + dy, 1, 1)
            }
          }
        }
      }
      break
    }
    case 'batchnorm2d': {
      // Normalized: even distribution across the full range
      for (let y = 0; y < S; y++) {
        for (let x = 0; x < S; x++) {
          const v = 0.15 + ((x + y) / (S * 2)) * 0.75
          ctx.fillStyle = `rgba(${r * v | 0},${g * v | 0},${b * v | 0},0.8)`
          ctx.fillRect(x, y, 1, 1)
        }
      }
      break
    }
    case 'dropout': {
      // ~50% neurons zeroed — visible sparse gaps
      for (let y = 0; y < S; y += 3) {
        for (let x = 0; x < S; x += 3) {
          if (rng() > 0.5) {
            const v = 0.4 + rng() * 0.6
            ctx.fillStyle = `rgba(${Math.min(255, r * v * 2 | 0)},${Math.min(255, g * v * 2 | 0)},${Math.min(255, b * v * 2 | 0)},0.9)`
            ctx.fillRect(x, y, 2, 2)
          }
        }
      }
      break
    }
    case 'sigmoid': {
      // S-curve mapping: values squashed to (0,1) — horizontal gradient
      for (let y = 0; y < S; y++) {
        for (let x = 0; x < S; x++) {
          const raw = (x / S - 0.5) * 8
          const v = 0.05 + (1 / (1 + Math.exp(-raw))) * 0.95
          ctx.fillStyle = `rgba(${r * v | 0},${g * v | 0},${b * v | 0},0.85)`
          ctx.fillRect(x, y, 1, 1)
        }
      }
      break
    }
    case 'gelu': {
      // GELU: similar to sigmoid but slightly asymmetric smooth curve
      for (let y = 0; y < S; y++) {
        for (let x = 0; x < S; x++) {
          const raw = (x / S - 0.5) * 8
          const gelu = raw * 0.5 * (1 + Math.tanh(0.7978845 * (raw + 0.044715 * raw ** 3)))
          const v = Math.max(0, Math.min(1, gelu / 4 + 0.5))
          ctx.fillStyle = `rgba(${r * v | 0},${g * v | 0},${b * v | 0},0.85)`
          ctx.fillRect(x, y, 1, 1)
        }
      }
      break
    }
    default: {
      for (let i = 0; i < S * S / 4; i++) {
        const x = rng() * S, y = rng() * S, v = rng()
        ctx.fillStyle = `rgba(${r * v | 0},${g * v | 0},${b * v | 0},0.6)`
        ctx.fillRect(x, y, 2, 2)
      }
    }
  }

  return canvas
}

export function makeLayerTexture(layerType: string, colorHex: number, seed: number): THREE.CanvasTexture {
  return new THREE.CanvasTexture(makeLayerTextureCanvas(layerType, colorHex, seed))
}

// ── Three.js scene builder ────────────────────────────────────────────────────

// ── Three.js scene builder ────────────────────────────────────────────────────

export function buildScene(
  scene: THREE.Scene,
  layers: Layer[],
  inputH: number,
  inputW: number,
  particlesRef: React.MutableRefObject<THREE.Mesh[]>,
  numClasses: number,
  viewMode: 'color' | 'image',
  activationCanvases: HTMLCanvasElement[] | null = null,
) {
  while (scene.children.length > 0) scene.remove(scene.children[0])
  particlesRef.current = []

  // Global lighting
  scene.add(new THREE.AmbientLight(0x0a0a1a, 6))
  const sun = new THREE.DirectionalLight(0xffffff, 0.5)
  sun.position.set(4, 10, 6)
  scene.add(sun)

  // Depth fog (light, so distant layers stay legible)
  scene.fog = new THREE.FogExp2(0x0d0d0f, 0.011)

  const shapes   = computeAllShapes(layers, inputH, inputW)
  const MAX_PLANES = 6        // fewer stacked planes = clearer, less visual noise
  const NORM_MAX   = 1.4
  const BOX_DEPTH  = 0.055

  for (let si = 0; si < shapes.length; si++) {
    const shape     = shapes[si]
    const z         = -si * SPACING
    const layerType = si === 0 ? 'input' : layers[si - 1].type
    const colorHex  = LAYER_COLORS[layerType] ?? 0x8b8b9a
    const colorCSS  = LAYER_CSS[layerType]    ?? '#8b8b9a'
    const valid     = isValidShape(shape)

    if (!valid) {
      const geo  = new THREE.BoxGeometry(0.5, 0.5, 0.5)
      const mat  = new THREE.MeshStandardMaterial({ color: 0xef4444, emissive: 0xef4444, emissiveIntensity: 0.9 })
      const mesh = new THREE.Mesh(geo, mat)
      mesh.position.set(0, 0, z)
      scene.add(mesh)
      continue
    }

    // Colored point light per layer — illuminates nearby planes
    const pl = new THREE.PointLight(colorHex, 1.8, 7)
    pl.position.set(0.6, 0.4, z)
    scene.add(pl)

    if (shape.length === 1) {
      const N      = shape[0]
      const height = Math.min(N / 64 * 2.2, 3.4)
      const width  = 0.2

      const geo = new THREE.BoxGeometry(width, height, BOX_DEPTH)
      const mat = new THREE.MeshStandardMaterial({
        color: colorHex, emissive: colorHex, emissiveIntensity: 0.55,
        transparent: true, opacity: 0.88, roughness: 0.2, metalness: 0.7,
      })
      const mesh = new THREE.Mesh(geo, mat)
      mesh.position.set(0, 0, z)
      scene.add(mesh)

      const edgesGeo  = new THREE.EdgesGeometry(geo)
      const edgesMesh = new THREE.LineSegments(edgesGeo,
        new THREE.LineBasicMaterial({ color: colorHex, transparent: true, opacity: 1.0 }))
      edgesMesh.position.copy(mesh.position)
      scene.add(edgesMesh)

      const labelType = si === 0 ? 'input' : layers[si - 1].type
      const sprite    = makeLabel(LAYER_DISPLAY[labelType] ?? labelType, `${N}`, colorCSS)
      const labelDrop = 0.62 + (si % 2) * 0.95
      sprite.position.set(0, -(height / 2) - labelDrop, z)
      scene.add(sprite)

    } else {
      const [C, H, W] = shape
      const maxDim    = Math.max(H, W, 1)
      const sc        = NORM_MAX / maxDim
      const planeH    = H * sc
      const planeW    = W * sc
      const nPlanes   = Math.min(C, MAX_PLANES)

      for (let pi = 0; pi < nPlanes; pi++) {
        const t   = nPlanes > 1 ? pi / (nPlanes - 1) : 0
        const ox  = pi * 0.06
        const oy  = pi * 0.022
        const oz  = pi * 0.05

        const geo = new THREE.BoxGeometry(planeW, planeH, BOX_DEPTH)
        const actCanvas = activationCanvases?.[si]
        const mat = (viewMode === 'image' && actCanvas)
          ? new THREE.MeshBasicMaterial({
              map: new THREE.CanvasTexture(actCanvas),
              transparent: true, opacity: 0.55 + t * 0.45,
              side: THREE.DoubleSide,
            })
          : viewMode === 'image'
          ? new THREE.MeshBasicMaterial({
              map: makeLayerTexture(layerType, colorHex, si * 100 + pi),
              transparent: true, opacity: 0.55 + t * 0.45,
              side: THREE.DoubleSide,
            })
          : new THREE.MeshStandardMaterial({
              color: colorHex, emissive: colorHex,
              emissiveIntensity: 0.18 + t * 0.45,
              transparent: true, opacity: 0.14 + t * 0.38,
              roughness: 0.15, metalness: 0.55, side: THREE.DoubleSide,
            })
        const mesh = new THREE.Mesh(geo, mat)
        mesh.position.set(ox, oy, z + oz)
        scene.add(mesh)

        const edgesGeo = new THREE.EdgesGeometry(geo)
        const edges    = new THREE.LineSegments(edgesGeo,
          new THREE.LineBasicMaterial({ color: colorHex, transparent: true, opacity: 0.35 + t * 0.6 }))
        edges.position.copy(mesh.position)
        scene.add(edges)
      }

      const labelType = si === 0 ? 'input' : layers[si - 1].type
      const shapeText = `${C}×${H}×${W}`
      const sprite    = makeLabel(LAYER_DISPLAY[labelType] ?? labelType, shapeText, colorCSS)
      // Alternate label height so neighbouring labels never overlap on screen
      const labelDrop = 0.65 + (si % 2) * 0.95
      sprite.position.set(0, -(planeH / 2) - labelDrop, z)
      scene.add(sprite)
    }

    // Connectors + flowing particles to previous slot
    if (si > 0 && isValidShape(shapes[si - 1]) && valid) {
      const prevShape    = shapes[si - 1]
      const prevZ        = -(si - 1) * SPACING
      const connColorHex = LAYER_COLORS[layers[si - 1].type] ?? 0x8b8b9a

      const getPlaneDims = (sh: number[]) => {
        if (sh.length === 1) return { w: 0.2, h: Math.min(sh[0] / 64 * 2.2, 3.4) }
        const [, H2, W2] = sh
        const maxD = Math.max(H2, W2, 1)
        const s    = NORM_MAX / maxD
        return { w: W2 * s, h: H2 * s }
      }
      const prev = getPlaneDims(prevShape)
      const curr = getPlaneDims(shape)

      const corners: [THREE.Vector3, THREE.Vector3][] = [
        [new THREE.Vector3(-prev.w / 2, -prev.h / 2, prevZ), new THREE.Vector3(-curr.w / 2, -curr.h / 2, z)],
        [new THREE.Vector3( prev.w / 2, -prev.h / 2, prevZ), new THREE.Vector3( curr.w / 2, -curr.h / 2, z)],
        [new THREE.Vector3(-prev.w / 2,  prev.h / 2, prevZ), new THREE.Vector3(-curr.w / 2,  curr.h / 2, z)],
        [new THREE.Vector3( prev.w / 2,  prev.h / 2, prevZ), new THREE.Vector3( curr.w / 2,  curr.h / 2, z)],
      ]
      for (const [a, b] of corners) {
        const geo = new THREE.BufferGeometry().setFromPoints([a, b])
        scene.add(new THREE.Line(geo,
          new THREE.LineBasicMaterial({ color: connColorHex, transparent: true, opacity: 0.28 })))
      }

      // Animated signal particles
      const pGeo = new THREE.SphereGeometry(0.048, 7, 7)
      const pMat = new THREE.MeshStandardMaterial({
        color: connColorHex, emissive: connColorHex,
        emissiveIntensity: 1.8, roughness: 0.0, metalness: 1.0,
      })
      for (let p = 0; p < 4; p++) {
        const particle      = new THREE.Mesh(pGeo, pMat)
        particle.userData   = {
          startZ: prevZ, endZ: z,
          progress: p / 4,
          speed: 0.006 + Math.random() * 0.003,
          xPhase: Math.random() * Math.PI * 2,
          yPhase: Math.random() * Math.PI * 2,
        }
        scene.add(particle)
        particlesRef.current.push(particle)
      }
    }
  }

  // ── Output classifier head (always appended by backend) ───────────────────
  const outColorHex = 0x22c55e
  const outColorCSS = '#22c55e'
  const lastShape   = shapes[shapes.length - 1]
  const outZ        = -shapes.length * SPACING
  const outHeight   = Math.min(numClasses / 4 * 0.8, 3.4)
  const outWidth    = 0.2

  const outPl = new THREE.PointLight(outColorHex, 2.0, 7)
  outPl.position.set(0.6, 0.4, outZ)
  scene.add(outPl)

  const outGeo  = new THREE.BoxGeometry(outWidth, outHeight, BOX_DEPTH)
  const outMat  = new THREE.MeshStandardMaterial({
    color: outColorHex, emissive: outColorHex, emissiveIntensity: 0.7,
    transparent: true, opacity: 0.9, roughness: 0.15, metalness: 0.75,
  })
  const outMesh = new THREE.Mesh(outGeo, outMat)
  outMesh.position.set(0, 0, outZ)
  scene.add(outMesh)

  const outEdgesGeo  = new THREE.EdgesGeometry(outGeo)
  const outEdgesMesh = new THREE.LineSegments(outEdgesGeo,
    new THREE.LineBasicMaterial({ color: outColorHex, transparent: true, opacity: 1.0 }))
  outEdgesMesh.position.copy(outMesh.position)
  scene.add(outEdgesMesh)

  const outSprite = makeLabel('output', `${numClasses} classes`, outColorCSS)
  outSprite.position.set(0, -(outHeight / 2) - 0.62, outZ)
  scene.add(outSprite)

  // Connector + particles from last user layer to output
  if (isValidShape(lastShape)) {
    const prevZ        = -(shapes.length - 1) * SPACING
    const connColorHex = layers.length > 0 ? (LAYER_COLORS[layers[layers.length - 1].type] ?? outColorHex) : outColorHex

    const getPlaneDims = (sh: number[]) => {
      if (sh.length === 1) return { w: 0.2, h: Math.min(sh[0] / 64 * 2.2, 3.4) }
      const [, H2, W2] = sh
      const maxD = Math.max(H2, W2, 1)
      const s    = NORM_MAX / maxD
      return { w: W2 * s, h: H2 * s }
    }
    const prev = getPlaneDims(lastShape)
    const curr = { w: outWidth, h: outHeight }

    const corners: [THREE.Vector3, THREE.Vector3][] = [
      [new THREE.Vector3(-prev.w / 2, -prev.h / 2, prevZ), new THREE.Vector3(-curr.w / 2, -curr.h / 2, outZ)],
      [new THREE.Vector3( prev.w / 2, -prev.h / 2, prevZ), new THREE.Vector3( curr.w / 2, -curr.h / 2, outZ)],
      [new THREE.Vector3(-prev.w / 2,  prev.h / 2, prevZ), new THREE.Vector3(-curr.w / 2,  curr.h / 2, outZ)],
      [new THREE.Vector3( prev.w / 2,  prev.h / 2, prevZ), new THREE.Vector3( curr.w / 2,  curr.h / 2, outZ)],
    ]
    for (const [a, b] of corners) {
      scene.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints([a, b]),
        new THREE.LineBasicMaterial({ color: outColorHex, transparent: true, opacity: 0.28 })))
    }

    const pGeo2 = new THREE.SphereGeometry(0.048, 7, 7)
    const pMat2 = new THREE.MeshStandardMaterial({
      color: outColorHex, emissive: outColorHex, emissiveIntensity: 1.8, roughness: 0, metalness: 1,
    })
    for (let p = 0; p < 4; p++) {
      const particle    = new THREE.Mesh(pGeo2, pMat2)
      particle.userData = {
        startZ: prevZ, endZ: outZ,
        progress: p / 4,
        speed: 0.006 + Math.random() * 0.003,
        xPhase: Math.random() * Math.PI * 2,
        yPhase: Math.random() * Math.PI * 2,
      }
      scene.add(particle)
      particlesRef.current.push(particle)
    }
    void connColorHex
  }
}

// ── Compact params preview for collapsed blocks ───────────────────────────────
