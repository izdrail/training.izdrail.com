<template>
  <ion-card>
    <ion-card-header>
      <ion-card-title>Your computer</ion-card-title>
      <ion-card-subtitle v-if="api.previewMode">Hardware is detected in the desktop app</ion-card-subtitle>
    </ion-card-header>
    <ion-card-content>
      <ion-list lines="none">
        <ion-item>
          <ion-label>GPU</ion-label>
          <ion-note slot="end" :class="hardware.gpus.length ? 'metric-good' : 'metric-bad'">
            {{ hardware.gpus.length ? hardware.gpus.map(g => `${g.name} · ${formatMb(g.vram_mb)} VRAM`).join(', ') : 'Not detected (CPU training only)' }}
          </ion-note>
        </ion-item>
        <ion-item>
          <ion-label>System memory</ion-label>
          <ion-note slot="end">{{ formatMb(hardware.ram_mb) }}</ion-note>
        </ion-item>
        <ion-item>
          <ion-label>Free storage</ion-label>
          <ion-note slot="end">{{ formatMb(hardware.disk_free_mb) }}</ion-note>
        </ion-item>
        <ion-item>
          <ion-label>Training backend</ion-label>
          <ion-note slot="end" class="mono">{{ hardware.recommended_backend }}</ion-note>
        </ion-item>
      </ion-list>
    </ion-card-content>
  </ion-card>
</template>

<script setup lang="ts">
import { onMounted, ref } from 'vue'
import { IonCard, IonCardHeader, IonCardTitle, IonCardSubtitle, IonCardContent, IonList, IonItem, IonLabel, IonNote } from '@ionic/vue'
import { api, type HardwareReport } from '../services/api'
import { formatMb } from '../services/format'

const hardware = ref<HardwareReport>({ gpus: [], ram_mb: 0, disk_free_mb: 0, recommended_backend: 'cpu' })

onMounted(async () => {
  hardware.value = await api.detectHardware()
})
</script>
