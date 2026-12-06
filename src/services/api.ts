/**
 * Bridge between the Vue UI and the Rust core.
 *
 * Inside Tauri, commands run against the real engine. In a plain browser
 * (development preview) a clearly-labelled preview implementation answers so
 * the interface can be exercised; it never pretends to really train.
 */

export interface DeviceInfo {
  kind: string
  name: string
  vram_mb: number
  backend: string
}

export interface HardwareReport {
  gpus: DeviceInfo[]
  ram_mb: number
  disk_free_mb: number
  recommended_backend: string
}

export interface ModelSummary {
  repo_id: string
  author: string
  task: string | null
  downloads: number
  likes: number
  gated: boolean
}

export interface DatasetReport {
  ok: boolean
  schema: string | null
  examples: number
  errors: string[]
  warnings: string[]
  duplicate_count: number
  estimated_tokens: number
}

export interface Preset {
  name: string
  label: string
  description: string
  epochs: number
  batch_size: number
  gradient_accumulation: number
  learning_rate: number
  max_seq_length: number
}

export interface MemoryEstimate {
  parameters: number
  total_estimated_mb: number
  fits: boolean
  headroom_mb: number
  is_estimate: boolean
  notes: string[]
}

export interface TrainingJobSpec {
  job_id: string
  model: string
  model_path?: string
  dataset_path: string
  method: string
  preset: string
  output_dir: string
  work_dir: string
}

export interface Project {
  id: string
  name: string
  goal: string
  created_at: string
  model: string | null
  dataset_path: string | null
  status: string
}

export type TrainingEventHandler = (event: Record<string, unknown>) => void

interface Bridge {
  previewMode: boolean
  detectHardware(): Promise<HardwareReport>
  listPresets(): Promise<Preset[]>
  searchModels(query: string, task?: string): Promise<ModelSummary[]>
  validateDataset(path: string): Promise<DatasetReport>
  validateJob(job: TrainingJobSpec): Promise<{ ok: boolean; errors: string[]; warnings: string[] }>
  estimateJob(job: Record<string, unknown>): Promise<MemoryEstimate>
  downloadModel(repoId: string, cacheDir: string): Promise<{ local_path: string }>
  startTraining(job: TrainingJobSpec, onEvent: TrainingEventHandler, engine?: string): Promise<void>
  cancelTraining(jobId: string): Promise<void>
  exportModel(job: Record<string, unknown>, format: string, destination: string, quantization?: string): Promise<Record<string, unknown>>
  compareModels(job: Record<string, unknown>, prompt: string): Promise<{ base_response: string; finetuned_response: string }>
  listProjects(): Promise<Project[]>
  createProject(project: Project): Promise<void>
  deleteProject(id: string): Promise<void>
}

declare global {
  interface Window {
    __TAURI__?: { core?: { invoke: (cmd: string, args?: Record<string, unknown>) => Promise<unknown> }, event?: { listen: (name: string, cb: (e: { payload: unknown }) => void) => void } }
  }
}

function tauriBridge(): Bridge {
  const invoke = window.__TAURI__!.core!.invoke
  return {
    previewMode: false,
    detectHardware: () => invoke('detect_hardware') as Promise<HardwareReport>,
    listPresets: async () => ((await invoke('list_presets')) as { presets: Preset[] }).presets,
    searchModels: (query, task) => invoke('search_models', { query, task }) as Promise<ModelSummary[]>,
    validateDataset: (path) => invoke('validate_dataset', { path }) as Promise<DatasetReport>,
    validateJob: (job) => invoke('validate_job', { job }) as Promise<{ ok: boolean; errors: string[]; warnings: string[] }>,
    estimateJob: (job) => invoke('estimate_job', { job }) as Promise<MemoryEstimate>,
    downloadModel: (repoId, cacheDir) => invoke('download_model', { repoId, cacheDir }) as Promise<{ local_path: string }>,
    startTraining: async (job, onEvent, engine) => {
      window.__TAURI__!.event!.listen('training-event', (e) => onEvent(e.payload as Record<string, unknown>))
      await invoke('start_training', { job, engine: engine ?? null })
    },
    cancelTraining: (jobId) => invoke('cancel_training', { jobId }) as Promise<void>,
    exportModel: (job, format, destination, quantization) =>
      invoke('export_model', { job, format, destination, quantization }) as Promise<Record<string, unknown>>,
    compareModels: (job, prompt) => invoke('compare_models', { job, prompt }) as Promise<{ base_response: string; finetuned_response: string }>,
    listProjects: () => invoke('list_projects') as Promise<Project[]>,
    createProject: (project) => invoke('create_project', { project }) as Promise<void>,
    deleteProject: (id) => invoke('delete_project', { id }) as Promise<void>,
  }
}

/** Preview implementation for browser development. Honest about being a preview. */
export function previewBridge(): Bridge {
  const projects: Project[] = []
  return {
    previewMode: true,
    detectHardware: async () => ({
      gpus: [],
      ram_mb: 0,
      disk_free_mb: 0,
      recommended_backend: 'cpu',
    }),
    listPresets: async () => [
      { name: 'quick', label: 'Quick', description: 'A small experiment to see what happens.', epochs: 1, batch_size: 1, gradient_accumulation: 8, learning_rate: 2e-4, max_seq_length: 512 },
      { name: 'balanced', label: 'Balanced', description: 'Good starting point for most projects.', epochs: 2, batch_size: 2, gradient_accumulation: 8, learning_rate: 2e-4, max_seq_length: 1024 },
      { name: 'quality', label: 'Higher quality', description: 'More training, potentially better results and more computer resources.', epochs: 3, batch_size: 4, gradient_accumulation: 8, learning_rate: 1e-4, max_seq_length: 2048 },
    ],
    searchModels: async (query) => {
      // The preview hits the real Hugging Face search API so results stay truthful.
      const response = await fetch(`https://huggingface.co/api/models?search=${encodeURIComponent(query)}&limit=12&sort=downloads&direction=-1`)
      if (!response.ok) return []
      const rows = await response.json()
      return rows.map((row: Record<string, unknown>) => ({
        repo_id: row.id ?? row.modelId,
        author: String(row.id ?? '').split('/')[0],
        task: (row.pipeline_tag as string) ?? null,
        downloads: (row.downloads as number) ?? 0,
        likes: (row.likes as number) ?? 0,
        gated: Boolean(row.gated),
      }))
    },
    validateDataset: async () => ({
      ok: false,
      schema: null,
      examples: 0,
      errors: ['Dataset files live on your computer; the browser preview cannot read them. Run the desktop app to validate a real dataset.'],
      warnings: [],
      duplicate_count: 0,
      estimated_tokens: 0,
    }),
    validateJob: async () => ({ ok: false, errors: ['Training runs in the desktop app, not the browser preview.'], warnings: [] }),
    estimateJob: async () => ({ parameters: 0, total_estimated_mb: 0, fits: false, headroom_mb: 0, is_estimate: true, notes: ['Estimation runs in the desktop app.'] }),
    downloadModel: async () => { throw new Error('Downloads run in the desktop app, not the browser preview.') },
    startTraining: async () => { throw new Error('Training runs in the desktop app, not the browser preview.') },
    cancelTraining: async () => {},
    exportModel: async () => { throw new Error('Export runs in the desktop app, not the browser preview.') },
    compareModels: async () => { throw new Error('Comparison runs in the desktop app, not the browser preview.') },
    listProjects: async () => [...projects],
    createProject: async (project) => { projects.push(project) },
    deleteProject: async (id) => {
      const index = projects.findIndex((p) => p.id === id)
      if (index >= 0) projects.splice(index, 1)
    },
  }
}

export const api: Bridge = window.__TAURI__?.core ? tauriBridge() : previewBridge()
