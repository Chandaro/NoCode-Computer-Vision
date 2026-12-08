/**
 * Auto-split from pages/CustomModel.tsx (batch 4 refactor).
 * Module: activationOps
 */
import type { Layer } from './types'
import { getSampleInputImage } from './sampleImage'

// ── Real image processing pipeline for 2D Activations view ──────────────────

export function createBaseImage(size: number): HTMLCanvasElement {
  const c = document.createElement('canvas')
  c.width = c.height = size
  const ctx = c.getContext('2d')!

  // If a real dataset image is loaded, use it as the base. Every downstream
  // activation (conv, relu, pool…) is then computed from the real image.
  const sampleImg = getSampleInputImage()
  if (sampleImg && sampleImg.complete && sampleImg.naturalWidth > 0) {
    const img = sampleImg
    const iw = img.naturalWidth, ih = img.naturalHeight
    const scale = Math.max(size / iw, size / ih)   // cover-fit
    const dw = iw * scale, dh = ih * scale
    try {
      ctx.drawImage(img, (size - dw) / 2, (size - dh) / 2, dw, dh)
      return c
    } catch {
      // tainted canvas — fall through to the synthetic default below
    }
  }

  const sky = ctx.createLinearGradient(0, 0, 0, size * 0.45)
  sky.addColorStop(0, '#1a3a6e'); sky.addColorStop(1, '#4a90d9')
  ctx.fillStyle = sky; ctx.fillRect(0, 0, size, size * 0.45)

  const gnd = ctx.createLinearGradient(0, size * 0.45, 0, size)
  gnd.addColorStop(0, '#4a7c3f'); gnd.addColorStop(1, '#2d4a1e')
  ctx.fillStyle = gnd; ctx.fillRect(0, size * 0.45, size, size)

  ctx.fillStyle = '#c0784a'; ctx.fillRect(size * 0.3, size * 0.3, size * 0.4, size * 0.25)
  ctx.fillStyle = '#8b3a2a'
  ctx.beginPath(); ctx.moveTo(size * 0.25, size * 0.3)
  ctx.lineTo(size * 0.5, size * 0.08); ctx.lineTo(size * 0.75, size * 0.3)
  ctx.closePath(); ctx.fill()

  ctx.fillStyle = '#f0d080'
  ctx.fillRect(size * 0.38, size * 0.37, size * 0.09, size * 0.09)
  ctx.fillRect(size * 0.53, size * 0.37, size * 0.09, size * 0.09)
  ctx.fillStyle = '#4a2010'; ctx.fillRect(size * 0.44, size * 0.42, size * 0.12, size * 0.13)

  ctx.fillStyle = '#ffe066'
  ctx.beginPath(); ctx.arc(size * 0.12, size * 0.12, size * 0.06, 0, Math.PI * 2); ctx.fill()
  return c
}

export function cloneCanvas(src: HTMLCanvasElement): HTMLCanvasElement {
  const c = document.createElement('canvas')
  c.width = src.width; c.height = src.height
  c.getContext('2d')!.drawImage(src, 0, 0)
  return c
}

export function applyConv2dOp(src: HTMLCanvasElement, kernelIdx: number): HTMLCanvasElement {
  const W = src.width, H = src.height
  const inp = src.getContext('2d')!.getImageData(0, 0, W, H).data
  const kernels = [
    [-1, 0, 1, -2, 0, 2, -1, 0, 1],   // Sobel-X
    [-1, -2, -1, 0, 0, 0, 1, 2, 1],   // Sobel-Y
    [0, -1, 0, -1, 4, -1, 0, -1, 0],  // Laplacian
    [0, -1, 0, -1, 5, -1, 0, -1, 0],  // Sharpen
    [-2, -1, 0, -1, 1, 1, 0, 1, 2],   // Emboss
  ]
  const kernel = kernels[kernelIdx % kernels.length]
  const dst = document.createElement('canvas')
  dst.width = W; dst.height = H
  const dstCtx = dst.getContext('2d')!
  const dstData = dstCtx.createImageData(W, H)
  const out = dstData.data
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      let r = 0, g = 0, b = 0
      for (let ky = -1; ky <= 1; ky++) {
        for (let kx = -1; kx <= 1; kx++) {
          const px = Math.max(0, Math.min(W - 1, x + kx))
          const py = Math.max(0, Math.min(H - 1, y + ky))
          const ki = (ky + 1) * 3 + (kx + 1)
          const pi = (py * W + px) * 4
          r += inp[pi] * kernel[ki]; g += inp[pi+1] * kernel[ki]; b += inp[pi+2] * kernel[ki]
        }
      }
      const i = (y * W + x) * 4
      out[i] = Math.max(0, Math.min(255, r + 128))
      out[i+1] = Math.max(0, Math.min(255, g + 128))
      out[i+2] = Math.max(0, Math.min(255, b + 128))
      out[i+3] = 255
    }
  }
  dstCtx.putImageData(dstData, 0, 0)
  return dst
}

export function applyReLUOp(src: HTMLCanvasElement): HTMLCanvasElement {
  const W = src.width, H = src.height
  const inp = src.getContext('2d')!.getImageData(0, 0, W, H).data
  const dst = document.createElement('canvas')
  dst.width = W; dst.height = H
  const dstCtx = dst.getContext('2d')!
  const dstData = dstCtx.createImageData(W, H)
  const out = dstData.data
  for (let i = 0; i < inp.length; i += 4) {
    out[i]   = inp[i]   > 128 ? inp[i]   : 0
    out[i+1] = inp[i+1] > 128 ? inp[i+1] : 0
    out[i+2] = inp[i+2] > 128 ? inp[i+2] : 0
    out[i+3] = 255
  }
  dstCtx.putImageData(dstData, 0, 0)
  return dst
}

export function applyGELUOp(src: HTMLCanvasElement): HTMLCanvasElement {
  const W = src.width, H = src.height
  const inp = src.getContext('2d')!.getImageData(0, 0, W, H).data
  const dst = document.createElement('canvas')
  dst.width = W; dst.height = H
  const dstCtx = dst.getContext('2d')!
  const dstData = dstCtx.createImageData(W, H)
  const out = dstData.data
  for (let i = 0; i < inp.length; i += 4) {
    for (let c = 0; c < 3; c++) {
      const x = (inp[i+c] / 128) - 1
      const gelu = x * 0.5 * (1 + Math.tanh(0.7978845 * (x + 0.044715 * x ** 3)))
      out[i+c] = Math.max(0, Math.min(255, (gelu + 1) * 128))
    }
    out[i+3] = 255
  }
  dstCtx.putImageData(dstData, 0, 0)
  return dst
}

export function applySigmoidOp(src: HTMLCanvasElement): HTMLCanvasElement {
  const W = src.width, H = src.height
  const inp = src.getContext('2d')!.getImageData(0, 0, W, H).data
  const dst = document.createElement('canvas')
  dst.width = W; dst.height = H
  const dstCtx = dst.getContext('2d')!
  const dstData = dstCtx.createImageData(W, H)
  const out = dstData.data
  for (let i = 0; i < inp.length; i += 4) {
    for (let c = 0; c < 3; c++) {
      const x = (inp[i+c] / 128) - 1
      const sig = 1 / (1 + Math.exp(-x * 4))
      out[i+c] = Math.max(0, Math.min(255, sig * 255))
    }
    out[i+3] = 255
  }
  dstCtx.putImageData(dstData, 0, 0)
  return dst
}

export function applyMaxPoolOp(src: HTMLCanvasElement, stride: number): HTMLCanvasElement {
  const W = src.width, H = src.height
  const inp = src.getContext('2d')!.getImageData(0, 0, W, H).data
  const dW = Math.max(1, Math.floor(W / stride)), dH = Math.max(1, Math.floor(H / stride))
  const dst = document.createElement('canvas'); dst.width = dW; dst.height = dH
  const dstCtx = dst.getContext('2d')!
  const dstData = dstCtx.createImageData(dW, dH); const out = dstData.data
  for (let y = 0; y < dH; y++) {
    for (let x = 0; x < dW; x++) {
      let mR = 0, mG = 0, mB = 0
      for (let ky = 0; ky < stride; ky++) for (let kx = 0; kx < stride; kx++) {
        const pi = (Math.min(H-1, y*stride+ky) * W + Math.min(W-1, x*stride+kx)) * 4
        mR = Math.max(mR, inp[pi]); mG = Math.max(mG, inp[pi+1]); mB = Math.max(mB, inp[pi+2])
      }
      const i = (y * dW + x) * 4
      out[i] = mR; out[i+1] = mG; out[i+2] = mB; out[i+3] = 255
    }
  }
  dstCtx.putImageData(dstData, 0, 0)
  const res = document.createElement('canvas'); res.width = W; res.height = H
  const rctx = res.getContext('2d')!; rctx.imageSmoothingEnabled = false
  rctx.drawImage(dst, 0, 0, W, H); return res
}

export function applyAvgPoolOp(src: HTMLCanvasElement, stride: number): HTMLCanvasElement {
  const W = src.width, H = src.height
  const inp = src.getContext('2d')!.getImageData(0, 0, W, H).data
  const dW = Math.max(1, Math.floor(W / stride)), dH = Math.max(1, Math.floor(H / stride))
  const dst = document.createElement('canvas'); dst.width = dW; dst.height = dH
  const dstCtx = dst.getContext('2d')!
  const dstData = dstCtx.createImageData(dW, dH); const out = dstData.data
  const n = stride * stride
  for (let y = 0; y < dH; y++) {
    for (let x = 0; x < dW; x++) {
      let sR = 0, sG = 0, sB = 0
      for (let ky = 0; ky < stride; ky++) for (let kx = 0; kx < stride; kx++) {
        const pi = (Math.min(H-1, y*stride+ky) * W + Math.min(W-1, x*stride+kx)) * 4
        sR += inp[pi]; sG += inp[pi+1]; sB += inp[pi+2]
      }
      const i = (y * dW + x) * 4
      out[i] = sR/n; out[i+1] = sG/n; out[i+2] = sB/n; out[i+3] = 255
    }
  }
  dstCtx.putImageData(dstData, 0, 0)
  const res = document.createElement('canvas'); res.width = W; res.height = H
  const rctx = res.getContext('2d')!; rctx.imageSmoothingEnabled = true
  rctx.drawImage(dst, 0, 0, W, H); return res
}

export function applyBatchNormOp(src: HTMLCanvasElement): HTMLCanvasElement {
  const W = src.width, H = src.height
  const inp = src.getContext('2d')!.getImageData(0, 0, W, H).data
  const N = W * H
  const mean = [0, 0, 0]
  for (let i = 0; i < inp.length; i += 4) { mean[0] += inp[i]; mean[1] += inp[i+1]; mean[2] += inp[i+2] }
  mean[0] /= N; mean[1] /= N; mean[2] /= N
  const variance = [0, 0, 0]
  for (let i = 0; i < inp.length; i += 4) {
    variance[0] += (inp[i]-mean[0])**2; variance[1] += (inp[i+1]-mean[1])**2; variance[2] += (inp[i+2]-mean[2])**2
  }
  const std = variance.map(v => Math.sqrt(v / N) + 1e-5)
  const dst = document.createElement('canvas'); dst.width = W; dst.height = H
  const dstCtx = dst.getContext('2d')!
  const dstData = dstCtx.createImageData(W, H); const out = dstData.data
  for (let i = 0; i < inp.length; i += 4) {
    for (let c = 0; c < 3; c++) out[i+c] = Math.max(0, Math.min(255, ((inp[i+c]-mean[c])/std[c]) * 40 + 128))
    out[i+3] = 255
  }
  dstCtx.putImageData(dstData, 0, 0); return dst
}

export function applyDropoutOp(src: HTMLCanvasElement, p: number, seed: number): HTMLCanvasElement {
  const W = src.width, H = src.height
  const inp = src.getContext('2d')!.getImageData(0, 0, W, H).data
  let _s = seed ^ 0xdeadbeef
  const rng = () => {
    _s |= 0; _s = _s + 0x6D2B79F5 | 0
    let t = Math.imul(_s ^ (_s >>> 15), 1 | _s)
    t = t + Math.imul(t ^ (t >>> 7), 61 | t) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
  const dst = document.createElement('canvas'); dst.width = W; dst.height = H
  const dstCtx = dst.getContext('2d')!
  const dstData = dstCtx.createImageData(W, H); const out = dstData.data
  for (let i = 0; i < inp.length; i += 4) {
    const drop = rng() < p
    out[i] = drop ? 0 : inp[i]; out[i+1] = drop ? 0 : inp[i+1]
    out[i+2] = drop ? 0 : inp[i+2]; out[i+3] = 255
  }
  dstCtx.putImageData(dstData, 0, 0); return dst
}

export function buildActivationSequence(layers: Layer[], numClasses: number): HTMLCanvasElement[] {
  const SIZE = 64
  const canvases: HTMLCanvasElement[] = []
  let current = createBaseImage(SIZE)
  canvases.push(cloneCanvas(current))

  let convIdx = 0
  for (const layer of layers) {
    switch (layer.type) {
      case 'conv2d':    current = applyConv2dOp(current, convIdx++); break
      case 'relu':      current = applyReLUOp(current); break
      case 'gelu':      current = applyGELUOp(current); break
      case 'sigmoid':   current = applySigmoidOp(current); break
      case 'maxpool2d': current = applyMaxPoolOp(current, layer.params.stride ?? layer.params.kernel_size ?? 2); break
      case 'avgpool2d': current = applyAvgPoolOp(current, layer.params.stride ?? layer.params.kernel_size ?? 2); break
      case 'batchnorm2d': current = applyBatchNormOp(current); break
      case 'dropout':   current = applyDropoutOp(current, layer.params.p ?? 0.5, convIdx * 37); break
      case 'flatten': {
        const flat = document.createElement('canvas'); flat.width = SIZE; flat.height = SIZE
        const fctx = flat.getContext('2d')!
        fctx.fillStyle = '#04040a'; fctx.fillRect(0, 0, SIZE, SIZE)
        for (let s = 0; s < 4; s++) fctx.drawImage(current, 0, s * SIZE / 4, SIZE, SIZE / 4)
        current = flat; break
      }
      case 'linear': {
        const lin = document.createElement('canvas'); lin.width = SIZE; lin.height = SIZE
        const lctx = lin.getContext('2d')!
        lctx.fillStyle = '#04040a'; lctx.fillRect(0, 0, SIZE, SIZE)
        const srcD = current.getContext('2d')!.getImageData(0, 0, current.width, current.height).data
        const nBars = Math.min(layer.params.out_features ?? 128, 48)
        for (let n = 0; n < nBars; n++) {
          const pIdx = Math.floor(n / nBars * srcD.length / 4) * 4
          const avg = (srcD[pIdx] + srcD[pIdx+1] + srcD[pIdx+2]) / 3
          const barH = (avg / 255) * (SIZE - 6)
          const bx = (n / nBars) * SIZE; const bw = SIZE / nBars
          lctx.fillStyle = `rgb(${srcD[pIdx]},${srcD[pIdx+1]},${srcD[pIdx+2]})`
          lctx.fillRect(bx, SIZE - barH - 3, Math.max(1, bw - 0.5), barH)
        }
        current = lin; break
      }
      default: current = cloneCanvas(current)
    }
    canvases.push(cloneCanvas(current))
  }

  // Output node: softmax probability bars
  const out = document.createElement('canvas'); out.width = SIZE; out.height = SIZE
  const octx = out.getContext('2d')!
  octx.fillStyle = '#04040a'; octx.fillRect(0, 0, SIZE, SIZE)
  const bw = SIZE / numClasses
  for (let c = 0; c < numClasses; c++) {
    const v = c === 0 ? 0.82 : 0.04 + Math.sin(c * 1.3) * 0.04 + 0.04
    octx.fillStyle = `hsl(${(c / numClasses) * 280 + 120},70%,52%)`
    octx.fillRect(c * bw + 1, SIZE * (1 - v) - 2, bw - 2, SIZE * v)
  }
  canvases.push(out)
  return canvases
}

// ── 2D architecture diagram renderer ─────────────────────────────────────────
