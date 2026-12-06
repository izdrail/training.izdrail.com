<template>
  <ion-page>
    <ion-header>
      <ion-toolbar>
        <ion-buttons slot="start"><ion-back-button default-href="/" /></ion-buttons>
        <ion-title>{{ goalLabel(goal) }}</ion-title>
        <ion-badge slot="end" v-if="api.previewMode" color="warning" style="margin-right: 12px">Web version</ion-badge>
      </ion-toolbar>
    </ion-header>
    <ion-content>
      <ion-segment v-model="step" scrollable>
        <ion-segment-button value="model"><ion-label>1. Model</ion-label></ion-segment-button>
        <ion-segment-button value="data" :disabled="!chosenModel"><ion-label>2. Examples</ion-label></ion-segment-button>
        <ion-segment-button value="prepare" :disabled="!datasetReport?.ok"><ion-label>3. Prepare</ion-label></ion-segment-button>
        <ion-segment-button value="train" :disabled="!jobValidation?.ok"><ion-label>4. Teach</ion-label></ion-segment-button>
        <ion-segment-button value="test" :disabled="!adapterPath"><ion-label>5. Test</ion-label></ion-segment-button>
        <ion-segment-button value="export" :disabled="!adapterPath"><ion-label>6. Save</ion-label></ion-segment-button>
      </ion-segment>

      <!-- Step 1: choose a model -->
      <div v-if="step === 'model'" class="ion-padding">
        <h2>Choose a model to teach</h2>
        <p>Search Hugging Face. We show what each model is good at and whether your computer can handle it.</p>
        <ion-searchbar v-model="modelQuery" placeholder="Try: Qwen3 0.6B, SmolLM, TinyLlama" @ion-change="search" />
        <ion-list v-if="searching"><ion-item><ion-label>Searching…</ion-label></ion-item></ion-list>
        <ion-list v-else>
          <ion-item v-for="m in models" :key="m.repo_id" button @click="chooseModel(m)">
            <ion-label>
              <h2>{{ m.repo_id }} <ion-badge v-if="m.gated" color="medium">needs HF login</ion-badge></h2>
              <p>{{ m.task ?? 'task not listed' }} · {{ formatCount(m.downloads) }} downloads · {{ formatCount(m.likes) }} likes</p>
            </ion-label>
            <ion-icon v-if="chosenModel?.repo_id === m.repo_id" slot="end" icon="checkmark-circle" color="primary" />
          </ion-item>
          <ion-item v-if="!searching && modelQuery && models.length === 0" lines="none">
            <ion-label color="medium">No models found for “{{ modelQuery }}”.</ion-label>
          </ion-item>
        </ion-list>
        <ion-card v-if="chosenModel">
          <ion-card-content>
            Using <strong>{{ chosenModel.repo_id }}</strong>
            <ion-button size="small" :disabled="downloading" @click="download">
              {{ downloading ? 'Downloading…' : 'Download to this computer' }}
            </ion-button>
            <p v-if="downloadError" class="metric-bad">{{ downloadError }}</p>
            <p v-if="localModelPath" class="metric-good">Saved locally — training will use this copy.</p>
          </ion-card-content>
        </ion-card>
      </div>

      <!-- Step 2: give examples -->
      <div v-if="step === 'data'" class="ion-padding">
        <h2>Give it examples</h2>
        <p>Pick a JSONL file of questions and answers. Each line looks like
          <code>{"instruction": "…", "output": "…"}</code> or a chat with <code>messages</code>.</p>
        <ion-item>
          <ion-input v-model="datasetPath" label="Dataset file" label-placement="stacked" placeholder="/path/to/examples.jsonl" />
          <ion-button slot="end" @click="validateDataset" :disabled="!datasetPath">Check it</ion-button>
        </ion-item>
        <ion-card v-if="datasetReport">
          <ion-card-content>
            <p :class="datasetReport.ok ? 'metric-good' : 'metric-bad'">
              {{ datasetReport.ok ? `Looks good: ${datasetReport.examples} examples (${datasetReport.schema}).` : 'This dataset needs fixing:' }}
            </p>
            <ul>
              <li v-for="e in datasetReport.errors" :key="e" class="metric-bad">{{ e }}</li>
              <li v-for="w in datasetReport.warnings" :key="w">{{ w }}</li>
            </ul>
          </ion-card-content>
        </ion-card>
      </div>

      <!-- Step 3: prepare -->
      <div v-if="step === 'prepare'" class="ion-padding">
        <h2>How much training should we do?</h2>
        <ion-grid>
          <ion-row>
            <ion-col size="12" size-md="4" v-for="p in presets" :key="p.name">
              <ion-card class="preset-card" :class="{ selected: preset === p.name }" button @click="selectPreset(p.name)">
                <ion-card-header><ion-card-title>{{ p.label }}</ion-card-title></ion-card-header>
                <ion-card-content>{{ p.description }}</ion-card-content>
              </ion-card>
            </ion-col>
          </ion-row>
        </ion-grid>
        <ion-accordion-group>
          <ion-accordion value="advanced">
            <ion-item slot="header"><ion-label>Advanced settings</ion-label></ion-item>
            <div slot="content" class="ion-padding">
              <ion-item>
                <ion-select v-model="method" label="Teaching method" label-placement="stacked">
                  <ion-select-option value="lora">LoRA — teach with a small add-on</ion-select-option>
                  <ion-select-option value="qlora">QLoRA — teach a compressed model using less GPU memory</ion-select-option>
                  <ion-select-option value="full">Full fine-tuning — update the model itself</ion-select-option>
                </ion-select>
              </ion-item>
            </div>
          </ion-accordion>
        </ion-accordion-group>
        <ion-card v-if="estimate">
          <ion-card-header><ion-card-title>Will it fit?</ion-card-title></ion-card-header>
          <ion-card-content>
            <p :class="estimate.fits ? 'metric-good' : 'metric-bad'">
              {{ estimate.fits
                ? `Estimated ${formatMb(estimate.total_estimated_mb)} needed — this should fit.`
                : `Estimated ${formatMb(estimate.total_estimated_mb)} needed — this probably will not fit.` }}
            </p>
            <ion-note>Estimates, not guarantees. Measured after the first real run.</ion-note>
            <ul><li v-for="n in estimate.notes" :key="n">{{ n }}</li></ul>
          </ion-card-content>
        </ion-card>
        <ion-card v-if="jobValidation && !jobValidation.ok">
          <ion-card-content>
            <p class="metric-bad">Before we can teach:</p>
            <ul><li v-for="e in jobValidation.errors" :key="e" class="metric-bad">{{ e }}</li></ul>
          </ion-card-content>
        </ion-card>
      </div>

      <!-- Step 4: teach -->
      <div v-if="step === 'train'" class="ion-padding">
        <h2>Teaching {{ chosenModel?.repo_id }}</h2>
        <label v-if="!training && !adapterPath" class="engine-pick">
          Training engine
          <select v-model="engine" data-testid="engine-select">
            <option value="hf-python">Python (Hugging Face), default</option>
            <option value="burn-rust">Burn (Rust), smoke test on a built-in tiny model</option>
          </select>
        </label>
        <ion-button v-if="!training && !adapterPath" size="large" @click="start">Start teaching</ion-button>
        <ion-progress-bar :value="progress" />
        <p>{{ statusLine }}</p>
        <LossChart :points="lossPoints" />
        <ion-button color="danger" fill="outline" :disabled="!training" @click="cancel">Stop teaching</ion-button>
        <p v-if="trainError" class="metric-bad">{{ trainError }}</p>
        <p v-if="adapterPath" class="metric-good">Training finished. The lesson is saved.</p>
      </div>

      <!-- Step 5: test -->
      <div v-if="step === 'test'" class="ion-padding">
        <h2>Test your AI</h2>
        <p>Ask both versions the same thing and see what changed.</p>
        <ion-item>
          <ion-input v-model="testPrompt" label="Ask something" label-placement="stacked" />
          <ion-button slot="end" :disabled="comparing || !testPrompt" @click="compare">Ask both</ion-button>
        </ion-item>
        <p v-if="comparing">Thinking…</p>
        <ion-grid v-if="comparison">
          <ion-row>
            <ion-col size="12" size-md="6">
              <ion-card>
                <ion-card-header><ion-card-title>Before teaching</ion-card-title></ion-card-header>
                <ion-card-content class="mono">{{ comparison.base_response || '(no answer)' }}</ion-card-content>
              </ion-card>
            </ion-col>
            <ion-col size="12" size-md="6">
              <ion-card>
                <ion-card-header><ion-card-title>After teaching</ion-card-title></ion-card-header>
                <ion-card-content class="mono">{{ comparison.finetuned_response || '(no answer)' }}</ion-card-content>
              </ion-card>
            </ion-col>
          </ion-row>
        </ion-grid>
        <p v-if="compareError" class="metric-bad">{{ compareError }}</p>
      </div>

      <!-- Step 6: save -->
      <div v-if="step === 'export'" class="ion-padding">
        <h2>Save and share</h2>
        <ion-list>
          <ion-item>
            <ion-label>
              <h2>Safetensors adapter</h2>
              <p>The small add-on you trained. Works with Hugging Face tools.</p>
            </ion-label>
            <ion-button slot="end" @click="doExport('safetensors')">Save adapter</ion-button>
          </ion-item>
          <ion-item>
            <ion-label>
              <h2>GGUF</h2>
              <p>For llama.cpp and LM Studio. Needs llama.cpp on this computer (LLAMA_CPP_DIR).</p>
            </ion-label>
            <ion-select slot="end" v-model="quantization" interface="popover" style="max-width: 110px">
              <ion-select-option v-for="q in ['Q4_K_M','Q5_K_M','Q8_0','F16']" :key="q" :value="q">{{ q }}</ion-select-option>
            </ion-select>
            <ion-button slot="end" @click="doExport('gguf')">Convert</ion-button>
          </ion-item>
        </ion-list>
        <p v-if="exportResult" class="metric-good mono">{{ exportResult }}</p>
        <p v-if="exportError" class="metric-bad">{{ exportError }}</p>
      </div>
    </ion-content>
  </ion-page>
</template>

<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import {
  IonPage, IonHeader, IonToolbar, IonTitle, IonContent, IonButtons, IonBackButton,
  IonSegment, IonSegmentButton, IonLabel, IonSearchbar, IonList, IonItem, IonBadge,
  IonCard, IonCardHeader, IonCardTitle, IonCardContent, IonButton, IonIcon, IonNote,
  IonInput, IonGrid, IonRow, IonCol, IonAccordion, IonAccordionGroup, IonSelect,
  IonSelectOption, IonProgressBar,
} from '@ionic/vue'
import { api, type DatasetReport, type MemoryEstimate, type ModelSummary, type Preset, type TrainingJobSpec } from '../services/api'
import { formatCount, formatMb, goalLabel } from '../services/format'
import LossChart from '../components/LossChart.vue'

const props = defineProps<{ goal?: string }>()
const goal = props.goal ?? 'talk'

const step = ref('model')
const modelQuery = ref('')
const models = ref<ModelSummary[]>([])
const searching = ref(false)
const chosenModel = ref<ModelSummary | null>(null)
const downloading = ref(false)
const downloadError = ref('')
const localModelPath = ref('')

const datasetPath = ref('')
const datasetReport = ref<DatasetReport | null>(null)

const presets = ref<Preset[]>([])
const preset = ref('balanced')
const method = ref('lora')
const estimate = ref<MemoryEstimate | null>(null)
const jobValidation = ref<{ ok: boolean; errors: string[]; warnings: string[] } | null>(null)

const training = ref(false)
const progress = ref(0)
const statusLine = ref('Ready when you are.')
const lossPoints = ref<number[]>([])
const adapterPath = ref('')
const trainError = ref('')

const testPrompt = ref('')
const comparing = ref(false)
const comparison = ref<{ base_response: string; finetuned_response: string } | null>(null)
const compareError = ref('')

const quantization = ref('Q4_K_M')
const exportResult = ref('')
const exportError = ref('')

const jobSpec = computed<TrainingJobSpec>(() => ({
  job_id: `job-${Date.now()}`,
  model: chosenModel.value?.repo_id ?? '',
  model_path: localModelPath.value || undefined,
  dataset_path: datasetPath.value,
  method: method.value,
  preset: preset.value,
  output_dir: 'vfs-output',
  work_dir: 'vfs-work',
}))

async function search() {
  if (!modelQuery.value.trim()) return
  searching.value = true
  try {
    models.value = await api.searchModels(modelQuery.value.trim(), 'text-generation')
  } finally {
    searching.value = false
  }
}

function chooseModel(m: ModelSummary) {
  chosenModel.value = m
}

async function download() {
  if (!chosenModel.value) return
  downloading.value = true
  downloadError.value = ''
  try {
    const result = await api.downloadModel(chosenModel.value.repo_id, 'vfs-models')
    localModelPath.value = result.local_path
  } catch (e) {
    downloadError.value = String(e)
  } finally {
    downloading.value = false
  }
}

async function validateDataset() {
  datasetReport.value = await api.validateDataset(datasetPath.value)
}

async function selectPreset(name: string) {
  preset.value = name
  jobValidation.value = await api.validateJob(jobSpec.value)
  if (jobValidation.value.ok) {
    estimate.value = await api.estimateJob({ ...jobSpec.value, parameters: 0 })
  }
}

const engine = ref('hf-python')

async function start() {
  training.value = true
  trainError.value = ''
  lossPoints.value = []
  progress.value = 0
  statusLine.value = 'Starting…'
  try {
    await api.startTraining(jobSpec.value, (event) => {
      switch (event.event) {
        case 'started': statusLine.value = 'Getting ready…'; break
        case 'model_loaded': statusLine.value = `Model loaded (${event.device ?? 'auto'}).`; break
        case 'dataset_prepared': statusLine.value = `Learning from ${event.examples} examples…`; break
        case 'step': {
          const stepN = Number(event.step); const total = Number(event.total_steps) || 1
          progress.value = stepN / total
          statusLine.value = `Step ${stepN} of ${total}`
          lossPoints.value = [...lossPoints.value, Number(event.loss)]
          break
        }
        case 'checkpoint_saved': statusLine.value = 'Progress saved.'; break
        case 'completed':
          progress.value = 1
          adapterPath.value = String(event.adapter_path)
          statusLine.value = 'Finished.'
          training.value = false
          step.value = 'test'
          break
        case 'failed':
          trainError.value = String(event.error)
          training.value = false
          break
        case 'cancelled':
          statusLine.value = 'Stopped. Nothing was lost — progress up to the last save is kept.'
          training.value = false
          break
      }
    }, engine.value)
  } catch (e) {
    trainError.value = String(e)
    training.value = false
  }
}

async function cancel() {
  await api.cancelTraining(jobSpec.value.job_id)
}

async function compare() {
  comparing.value = true
  compareError.value = ''
  try {
    comparison.value = await api.compareModels({ ...jobSpec.value, adapter_path: adapterPath.value }, testPrompt.value)
  } catch (e) {
    compareError.value = String(e)
  } finally {
    comparing.value = false
  }
}

async function doExport(format: string) {
  exportResult.value = ''
  exportError.value = ''
  try {
    const result = await api.exportModel({ ...jobSpec.value, adapter_path: adapterPath.value }, format, 'vfs-export', quantization.value)
    exportResult.value = `Saved: ${result.path}`
  } catch (e) {
    exportError.value = String(e)
  }
}

onMounted(async () => {
  presets.value = await api.listPresets()
})

defineExpose({ start })
</script>
