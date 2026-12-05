<template>
  <ion-page>
    <ion-header>
      <ion-toolbar>
        <ion-title>AI Workshop</ion-title>
        <ion-badge slot="end" v-if="api.previewMode" color="warning" style="margin-right: 12px">Browser preview</ion-badge>
      </ion-toolbar>
    </ion-header>
    <ion-content>
      <div class="workshop-hero">
        <h1>What would you like to teach your AI?</h1>
        <p>Choose something to get started. You can change your mind later.</p>
      </div>
      <ion-grid>
        <ion-row>
          <ion-col size="12" size-md="6" v-for="goal in goals" :key="goal.id">
            <ion-card class="goal-card" button @click="startWizard(goal.id)">
              <ion-icon :icon="goal.icon" />
              <ion-card-header>
                <ion-card-title>{{ goalLabel(goal.id) }}</ion-card-title>
              </ion-card-header>
              <ion-card-content>
                <p>{{ goal.blurb }}</p>
                <ion-note v-if="goal.id !== 'talk'" color="medium">Coming after the first release</ion-note>
              </ion-card-content>
            </ion-card>
          </ion-col>
        </ion-row>
      </ion-grid>

      <ion-list>
        <ion-list-header>
          <ion-label>Your projects</ion-label>
        </ion-list-header>
        <ion-item v-if="projects.length === 0" lines="none">
          <ion-label color="medium">No projects created yet</ion-label>
        </ion-item>
        <ion-item v-for="project in projects" :key="project.id">
          <ion-label>
            <h2>{{ project.name }}</h2>
            <p>{{ goalLabel(project.goal) }} &middot; {{ project.status }}</p>
          </ion-label>
          <ion-button slot="end" fill="clear" color="danger" @click="removeProject(project.id)">Delete</ion-button>
        </ion-item>
      </ion-list>

      <HardwarePanel />
    </ion-content>
  </ion-page>
</template>

<script setup lang="ts">
import { onMounted, ref } from 'vue'
import { useRouter } from 'vue-router'
import {
  IonPage, IonHeader, IonToolbar, IonTitle, IonContent, IonGrid, IonRow, IonCol,
  IonCard, IonCardHeader, IonCardTitle, IonCardContent, IonIcon, IonNote,
  IonList, IonListHeader, IonItem, IonLabel, IonBadge, IonButton,
} from '@ionic/vue'
import { api, type Project } from '../services/api'
import { GOALS, goalLabel } from '../services/format'
import HardwarePanel from '../components/HardwarePanel.vue'

const goals = GOALS
const projects = ref<Project[]>([])
const router = useRouter()

function startWizard(goal: string) {
  router.push({ name: 'wizard', params: { goal } })
}

async function removeProject(id: string) {
  await api.deleteProject(id)
  projects.value = await api.listProjects()
}

onMounted(async () => {
  projects.value = await api.listProjects()
})
</script>
