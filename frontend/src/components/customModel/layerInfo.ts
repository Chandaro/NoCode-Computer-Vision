/**
 * Auto-split from pages/CustomModel.tsx (batch 4 refactor).
 * Module: layerInfo
 */
import type { Layer } from './types'

export const LAYER_DISPLAY: Record<string, string> = {
  conv2d:         'Conv 2D',
  conv1x1:        '1×1 Conv',
  batchnorm2d:    'Batch Norm',
  groupnorm:      'Group Norm',
  maxpool2d:      'Max Pool',
  avgpool2d:      'Avg Pool',
  gap:            'Global Avg Pool',
  relu:           'ReLU',
  gelu:           'GELU',
  leakyrelu:      'Leaky ReLU',
  silu:           'SiLU',
  mish:           'Mish',
  hardswish:      'Hardswish',
  elu:            'ELU',
  tanh:           'Tanh',
  sigmoid:        'Sigmoid',
  dropout:        'Dropout',
  flatten:        'Flatten',
  linear:         'Linear',
  conv_block:     'Conv Block',
  residual_block: 'Residual Block',
  dwsep_block:    'Depthwise Sep',
  se_block:       'SE Attention',
}

export const LAYER_CATEGORY: Record<string, string> = {
  conv2d:         'CONV',
  conv1x1:        'CONV',
  batchnorm2d:    'NORM',
  groupnorm:      'NORM',
  maxpool2d:      'POOL',
  avgpool2d:      'POOL',
  gap:            'POOL',
  relu:           'ACTIV',
  gelu:           'ACTIV',
  leakyrelu:      'ACTIV',
  silu:           'ACTIV',
  mish:           'ACTIV',
  hardswish:      'ACTIV',
  elu:            'ACTIV',
  tanh:           'ACTIV',
  sigmoid:        'ACTIV',
  dropout:        'REG',
  flatten:        'SHAPE',
  linear:         'DENSE',
  conv_block:     'BLOCK',
  residual_block: 'BLOCK',
  dwsep_block:    'BLOCK',
  se_block:       'BLOCK',
}

export const LAYER_DESCRIPTIONS: Record<string, { label: string; what: string; why: string; analogy: string }> = {
  conv2d: {
    label: 'Convolutional Layer',
    what: 'Slides a small learnable filter (kernel) over the image, computing dot products at each position to detect local patterns.',
    why: 'Each filter learns to detect one feature — edges, curves, textures. More filters = richer feature extraction.',
    analogy: 'Like scanning a photo with a small window that lights up when it sees a specific shape.',
  },
  batchnorm2d: {
    label: 'Batch Normalization',
    what: 'Normalizes each batch of activations to have zero mean and unit variance, then scales and shifts with learned parameters.',
    why: 'Prevents exploding/vanishing gradients, allows higher learning rates, and speeds up training significantly.',
    analogy: 'Like ensuring all values stay in a consistent range before each processing step.',
  },
  maxpool2d: {
    label: 'Max Pooling',
    what: 'Divides the feature map into small windows and keeps only the maximum value from each window.',
    why: 'Reduces spatial size, cuts computation, and makes features robust to small shifts/translations.',
    analogy: 'Like downsampling an image — keeps the strongest signal and discards fine detail.',
  },
  avgpool2d: {
    label: 'Average Pooling',
    what: 'Like max pooling but takes the average of values in each window instead of the maximum.',
    why: 'Produces smoother feature maps. Often used in the final stage before classification.',
    analogy: 'Takes a soft summary of a region rather than the sharpest peak.',
  },
  relu: {
    label: 'ReLU Activation',
    what: 'Sets all negative values to zero, keeps positive values unchanged: f(x) = max(0, x).',
    why: 'Adds non-linearity so the network can learn complex patterns. Simple yet very effective.',
    analogy: 'Like a gate — neuron is silent when negative, active when positive.',
  },
  gelu: {
    label: 'GELU Activation',
    what: 'A smooth, differentiable approximation of ReLU that slightly activates for small negative values.',
    why: 'Used in modern architectures (BERT, GPT). Tends to train slightly better than ReLU.',
    analogy: 'A smoother version of ReLU with a soft curve instead of a hard cutoff.',
  },
  sigmoid: {
    label: 'Sigmoid Activation',
    what: 'Squashes any input to a value between 0 and 1 using f(x) = 1 / (1 + e⁻ˣ).',
    why: 'Useful for binary classification outputs. Rarely used in hidden layers due to vanishing gradients.',
    analogy: 'Like a confidence meter that always reads between 0% and 100%.',
  },
  dropout: {
    label: 'Dropout',
    what: 'Randomly zeros out a fraction (p) of neurons during training. Disabled at inference time.',
    why: 'Prevents overfitting by forcing the network not to rely on any single neuron.',
    analogy: 'Like randomly muting inputs during training — the network learns to be robust.',
  },
  flatten: {
    label: 'Flatten',
    what: 'Reshapes a 3D tensor (Channels × Height × Width) into a single 1D vector.',
    why: 'Required to bridge spatial feature maps with fully connected layers.',
    analogy: 'Like unrolling a grid into a single list of numbers.',
  },
  linear: {
    label: 'Fully Connected (Linear)',
    what: 'Every input neuron connects to every output neuron with a learned weight.',
    why: 'Combines all extracted features to make a final decision or produce class scores.',
    analogy: 'Like combining all evidence to reach a final classification verdict.',
  },
}

// ── Three.js: create label sprite ─────────────────────────────────────────────

// ── Compact params preview for collapsed blocks ───────────────────────────────

export function getParamsPreview(layer: Layer): string {
  const p = layer.params
  switch (layer.type) {
    case 'conv2d':      return `${p.filters ?? 32}f · k${p.kernel_size ?? 3} · s${p.stride ?? 1} · p${p.padding ?? 1}`
    case 'conv1x1':     return `${p.filters ?? 32}f · 1×1 (channel mix)`
    case 'conv_block':  return `${p.filters ?? 32}f · Conv→BN→ReLU${(p.stride ?? 1) > 1 ? ` · s${p.stride}` : ''}`
    case 'residual_block': return `${p.filters ?? 32}f · skip connection${(p.stride ?? 1) > 1 ? ` · s${p.stride}` : ''}`
    case 'dwsep_block': return `${p.filters ?? 64}f · depthwise + 1×1${(p.stride ?? 1) > 1 ? ` · s${p.stride}` : ''}`
    case 'se_block':    return 'channel attention (keeps shape)'
    case 'maxpool2d':
    case 'avgpool2d':   return `kernel ${p.kernel_size ?? 2} · stride ${p.stride ?? 2}`
    case 'gap':         return 'C×H×W → C (one value per channel)'
    case 'linear':      return `→ ${p.out_features ?? 128} units`
    case 'dropout':     return `p = ${(p.p ?? 0.5).toFixed(2)}`
    case 'groupnorm':   return `${p.groups ?? 8} groups`
    case 'relu':        return 'max(0, x)'
    case 'leakyrelu':   return 'max(0.01x, x)'
    case 'gelu':        return 'x · Φ(x)'
    case 'silu':        return 'x · sigmoid(x)'
    case 'mish':        return 'x · tanh(softplus(x))'
    case 'hardswish':   return 'fast SiLU approximation'
    case 'elu':         return 'smooth negative slope'
    case 'tanh':        return 'squash to (-1, 1)'
    case 'sigmoid':     return '1 / (1 + e⁻ˣ)'
    case 'batchnorm2d': return 'µ=0 · σ=1 per channel'
    case 'flatten':     return 'C×H×W → flat vector'
    default:            return ''
  }
}

// ── Layer Param Editor ────────────────────────────────────────────────────────
