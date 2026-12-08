/**
 * Auto-split from pages/CustomModel.tsx (batch 4 refactor).
 * Module: layers
 */
import { uid } from './shapes'
import type { Layer, LayerType } from './types'

// ── Constants ─────────────────────────────────────────────────────────────────

export const LAYER_CSS: Record<string, string> = {
  input:          '#6b7280',
  conv2d:         '#8b5cf6',   // vivid purple
  conv1x1:        '#a78bfa',   // light purple
  batchnorm2d:    '#22d3ee',   // cyan
  groupnorm:      '#06b6d4',   // teal-cyan
  maxpool2d:      '#38bdf8',   // sky blue
  avgpool2d:      '#0ea5e9',   // deeper blue
  gap:            '#0284c7',   // deep blue
  relu:           '#fb923c',   // orange
  gelu:           '#f97316',   // deep orange
  leakyrelu:      '#fdba74',   // light orange
  silu:           '#fb7185',   // rose
  mish:           '#f43f5e',   // red-rose
  hardswish:      '#fca5a5',   // light red
  elu:            '#fbbf24',   // amber-orange
  tanh:           '#facc15',   // yellow
  sigmoid:        '#ec4899',   // pink
  dropout:        '#eab308',   // amber
  flatten:        '#94a3b8',   // slate
  linear:         '#6366f1',   // indigo
  conv_block:     '#7c3aed',   // deep purple (blocks)
  residual_block: '#2dd4bf',   // emerald-teal
  dwsep_block:    '#14b8a6',   // teal
  se_block:       '#f59e0b',   // amber (attention)
}

export const LAYER_COLORS: Record<string, number> = Object.fromEntries(
  Object.entries(LAYER_CSS).map(([k, v]) => [k, parseInt(v.slice(1), 16)])
)

export const ALL_LAYER_TYPES: LayerType[] = [
  'conv2d', 'conv1x1', 'conv_block', 'residual_block', 'dwsep_block', 'se_block',
  'batchnorm2d', 'groupnorm',
  'maxpool2d', 'avgpool2d', 'gap',
  'relu', 'leakyrelu', 'gelu', 'silu', 'mish', 'hardswish', 'elu', 'tanh', 'sigmoid',
  'dropout', 'flatten', 'linear',
]

export const DEFAULT_PARAMS: Record<LayerType, Record<string, number>> = {
  conv2d:         { filters: 16, kernel_size: 3, stride: 1, padding: 1 },
  conv1x1:        { filters: 32 },
  batchnorm2d:    {},
  groupnorm:      { groups: 8 },
  maxpool2d:      { kernel_size: 2, stride: 2 },
  avgpool2d:      { kernel_size: 2, stride: 2 },
  gap:            {},
  relu:           {},
  gelu:           {},
  leakyrelu:      {},
  silu:           {},
  mish:           {},
  hardswish:      {},
  elu:            {},
  tanh:           {},
  sigmoid:        {},
  dropout:        { p: 0.5 },
  flatten:        {},
  linear:         { out_features: 128 },
  conv_block:     { filters: 32, stride: 1 },
  residual_block: { filters: 32, stride: 1 },
  dwsep_block:    { filters: 64, stride: 1 },
  se_block:       {},
  pretrained:     { model: 0, freeze: 0 },
}

// ── Architecture presets ──────────────────────────────────────────────────────

// ── Architecture presets ──────────────────────────────────────────────────────

export function mkLayer(type: LayerType, params: Record<string, number> = {}): Layer {
  return { id: uid(), type, params: { ...DEFAULT_PARAMS[type], ...params } }
}

export const PRESETS = [
  {
    name: 'Minimal',
    color: '#6b7280',
    desc: 'Tiny 1-block CNN — best for quick experiments',
    make: () => [
      mkLayer('conv2d', { filters: 16 }),
      mkLayer('relu'),
      mkLayer('maxpool2d'),
      mkLayer('flatten'),
      mkLayer('linear', { out_features: 64 }),
    ],
  },
  {
    name: 'LeNet',
    color: '#5865f2',
    desc: 'Classic 2-conv-block, solid baseline',
    make: () => [
      mkLayer('conv2d', { filters: 16 }),
      mkLayer('relu'),
      mkLayer('maxpool2d'),
      mkLayer('conv2d', { filters: 32 }),
      mkLayer('relu'),
      mkLayer('maxpool2d'),
      mkLayer('flatten'),
      mkLayer('linear', { out_features: 128 }),
    ],
  },
  {
    name: 'VGG-mini',
    color: '#f97316',
    desc: '3 deep conv blocks — good accuracy on complex images',
    make: () => [
      mkLayer('conv2d', { filters: 32 }),
      mkLayer('relu'),
      mkLayer('maxpool2d'),
      mkLayer('conv2d', { filters: 64 }),
      mkLayer('relu'),
      mkLayer('maxpool2d'),
      mkLayer('conv2d', { filters: 128 }),
      mkLayer('relu'),
      mkLayer('maxpool2d'),
      mkLayer('flatten'),
      mkLayer('linear', { out_features: 256 }),
      mkLayer('relu'),
      mkLayer('linear', { out_features: 128 }),
    ],
  },
  {
    name: 'BN Net',
    color: '#22c55e',
    desc: 'Conv + BatchNorm — faster, more stable training',
    make: () => [
      mkLayer('conv2d', { filters: 32 }),
      mkLayer('batchnorm2d'),
      mkLayer('relu'),
      mkLayer('maxpool2d'),
      mkLayer('conv2d', { filters: 64 }),
      mkLayer('batchnorm2d'),
      mkLayer('relu'),
      mkLayer('maxpool2d'),
      mkLayer('flatten'),
      mkLayer('linear', { out_features: 128 }),
    ],
  },
  {
    name: 'RegNet',
    color: '#eab308',
    desc: 'BN + Dropout — strong regularization, avoids overfitting',
    make: () => [
      mkLayer('conv2d', { filters: 32 }),
      mkLayer('batchnorm2d'),
      mkLayer('relu'),
      mkLayer('maxpool2d'),
      mkLayer('conv2d', { filters: 64 }),
      mkLayer('batchnorm2d'),
      mkLayer('relu'),
      mkLayer('maxpool2d'),
      mkLayer('flatten'),
      mkLayer('dropout', { p: 0.4 }),
      mkLayer('linear', { out_features: 128 }),
      mkLayer('relu'),
      mkLayer('dropout', { p: 0.25 }),
      mkLayer('linear', { out_features: 64 }),
    ],
  },
  {
    name: 'ResNet-mini',
    color: '#2dd4bf',
    desc: 'Residual blocks + Global Avg Pool — modern, deep, trains well',
    make: () => [
      mkLayer('conv_block', { filters: 32 }),
      mkLayer('residual_block', { filters: 32 }),
      mkLayer('residual_block', { filters: 64, stride: 2 }),
      mkLayer('residual_block', { filters: 128, stride: 2 }),
      mkLayer('gap'),
      mkLayer('linear', { out_features: 128 }),
    ],
  },
  {
    name: 'MobileNet-mini',
    color: '#14b8a6',
    desc: 'Depthwise-separable blocks — efficient, few parameters',
    make: () => [
      mkLayer('conv_block', { filters: 32, stride: 2 }),
      mkLayer('dwsep_block', { filters: 64 }),
      mkLayer('dwsep_block', { filters: 128, stride: 2 }),
      mkLayer('se_block'),
      mkLayer('dwsep_block', { filters: 128 }),
      mkLayer('gap'),
      mkLayer('linear', { out_features: 128 }),
    ],
  },
]

export const DEFAULT_LAYERS: Layer[] = [
  { id: 'l1', type: 'conv2d',   params: { filters: 16, kernel_size: 3, stride: 1, padding: 1 } },
  { id: 'l2', type: 'relu',     params: {} },
  { id: 'l3', type: 'maxpool2d',params: { kernel_size: 2, stride: 2 } },
  { id: 'l4', type: 'conv2d',   params: { filters: 32, kernel_size: 3, stride: 1, padding: 1 } },
  { id: 'l5', type: 'relu',     params: {} },
  { id: 'l6', type: 'maxpool2d',params: { kernel_size: 2, stride: 2 } },
  { id: 'l7', type: 'flatten',  params: {} },
  { id: 'l8', type: 'linear',   params: { out_features: 128 } },
]

export const SPACING = 3.0

// ── Shape computation ─────────────────────────────────────────────────────────
