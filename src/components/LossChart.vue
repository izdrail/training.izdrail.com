<template>
  <svg :viewBox="`0 0 ${width} ${height}`" width="100%" :height="height" role="img" aria-label="Training loss chart">
    <polyline v-if="points.length > 1" :points="polyline" fill="none" stroke="#3d6df5" stroke-width="2" />
    <text v-if="points.length === 0" :x="width / 2" :y="height / 2" text-anchor="middle" fill="#9aa7bd" font-size="12">
      Loss appears here once training starts
    </text>
    <text v-if="latest !== null" :x="width - 6" :y="14" text-anchor="end" fill="#e8ecf4" font-size="11">
      loss {{ latest.toFixed(4) }}
    </text>
  </svg>
</template>

<script setup lang="ts">
import { computed } from 'vue'

const props = defineProps<{ points: number[] }>()
const width = 600
const height = 120

const latest = computed(() => (props.points.length ? props.points[props.points.length - 1] : null))

const polyline = computed(() => {
  const values = props.points
  const min = Math.min(...values)
  const max = Math.max(...values)
  const span = max - min || 1
  return values
    .map((v, i) => {
      const x = (i / (values.length - 1)) * (width - 8) + 4
      const y = height - 8 - ((v - min) / span) * (height - 24)
      return `${x.toFixed(1)},${y.toFixed(1)}`
    })
    .join(' ')
})
</script>
