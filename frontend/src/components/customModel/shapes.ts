/**
 * Auto-split from pages/CustomModel.tsx (batch 4 refactor).
 * Module: shapes
 */
import type { Layer } from './types'

// ── Shape computation ─────────────────────────────────────────────────────────

export function computeOutputShape(layer: Layer, shape: number[]): number[] {
  const [C, H = 1, W = 1] = shape
  switch (layer.type) {
    case 'conv2d': {
      const { filters = 32, kernel_size = 3, stride = 1, padding = 1 } = layer.params
      return [
        filters,
        Math.floor((H + 2 * padding - kernel_size) / stride + 1),
        Math.floor((W + 2 * padding - kernel_size) / stride + 1),
      ]
    }
    case 'conv1x1':
      return [layer.params.filters ?? 32, H, W]
    case 'conv_block':
    case 'residual_block':
    case 'dwsep_block': {
      const filters = layer.params.filters ?? C
      const s = layer.params.stride ?? 1
      return [filters, Math.max(1, Math.floor(H / s)), Math.max(1, Math.floor(W / s))]
    }
    case 'maxpool2d':
    case 'avgpool2d': {
      const { kernel_size = 2 } = layer.params
      const s = layer.params.stride ?? kernel_size
      return [C, Math.max(1, Math.floor(H / s)), Math.max(1, Math.floor(W / s))]
    }
    case 'gap':
      return [C]   // global average pool → flatten to [C]
    case 'flatten':
      return [shape.reduce((a, b) => a * b, 1)]
    case 'linear':
      return [layer.params.out_features ?? 128]
    default:   // norms, activations, dropout, se_block: shape unchanged
      return shape
  }
}

export function isValidShape(shape: number[]): boolean {
  return shape.every(d => d > 0 && isFinite(d))
}

export function computeAllShapes(layers: Layer[], inputH: number, inputW: number) {
  const shapes: number[][] = []
  let shape: number[] = [3, inputH, inputW]
  let valid = true
  // Input shape
  shapes.push(shape)
  for (const layer of layers) {
    if (!valid) {
      shapes.push([-1])
      continue
    }
    const next = computeOutputShape(layer, shape)
    if (!isValidShape(next)) { valid = false; shapes.push([-1]); continue }
    shape = next
    shapes.push(shape)
  }
  return shapes
}

export function estimateParams(layers: Layer[], inputH: number, inputW: number): number {
  let total = 0
  let shape: number[] = [3, inputH, inputW]
  let valid = true
  for (const layer of layers) {
    if (!valid) break
    const next = computeOutputShape(layer, shape)
    if (!isValidShape(next)) { valid = false; break }
    if (layer.type === 'conv2d') {
      const { filters = 32, kernel_size = 3 } = layer.params
      total += filters * shape[0] * kernel_size * kernel_size + filters
    } else if (layer.type === 'batchnorm2d') {
      total += shape[0] * 4
    } else if (layer.type === 'linear') {
      const inF = shape.reduce((a, b) => a * b, 1)
      const outF = layer.params.out_features ?? 128
      total += inF * outF + outF
    }
    shape = next
  }
  return total
}

export function uid(): string {
  return Math.random().toString(36).slice(2, 9)
}
