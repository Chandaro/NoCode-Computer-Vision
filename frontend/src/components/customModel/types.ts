/**
 * Auto-split from pages/CustomModel.tsx (batch 4 refactor).
 * Module: types
 */

export // ── Types ─────────────────────────────────────────────────────────────────────

type LayerType =
  | 'conv2d' | 'conv1x1' | 'batchnorm2d' | 'groupnorm'
  | 'maxpool2d' | 'avgpool2d' | 'gap'
  | 'relu' | 'gelu' | 'leakyrelu' | 'silu' | 'mish' | 'hardswish' | 'elu' | 'tanh' | 'sigmoid'
  | 'dropout' | 'flatten' | 'linear'
  | 'conv_block' | 'residual_block' | 'dwsep_block' | 'se_block'
  | 'pretrained'

export interface Layer {
  id: string
  type: LayerType
  params: Record<string, number>
}

export interface CustomConfig {
  id: number
  project_id: number
  name: string
  layers: Layer[]
  input_h: number
  input_w: number
  created_at: string
}

export interface CustomRun {
  id: number
  config_id: number
  project_id: number
  status: string
  epochs: number
  batch: number
  lr: number
  model_path: string
  results: Record<string, unknown>
  created_at: string
}

// ── Constants ─────────────────────────────────────────────────────────────────
