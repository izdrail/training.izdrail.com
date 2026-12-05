export function formatMb(mb: number): string {
  if (mb <= 0) return '0 MB'
  if (mb < 1024) return `${Math.round(mb)} MB`
  return `${(mb / 1024).toFixed(1)} GB`
}

export function formatCount(n: number): string {
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}k`
  return String(n)
}

export function goalLabel(goal: string): string {
  switch (goal) {
    case 'talk': return 'Teach it to talk'
    case 'see': return 'Teach it to see'
    case 'listen': return 'Teach it to listen'
    case 'combine': return 'Teach it combinations'
    default: return goal
  }
}

export const GOALS = [
  { id: 'talk', icon: 'chatbubbles-outline', blurb: 'Questions, answers, conversations and stories' },
  { id: 'see', icon: 'eye-outline', blurb: 'Recognise pictures, animals and objects' },
  { id: 'listen', icon: 'mic-outline', blurb: 'Understand sounds and speech' },
  { id: 'combine', icon: 'layers-outline', blurb: 'Understand pictures and words together' },
]
