import { describe, expect, it } from 'vitest'
import { formatCount, formatMb, goalLabel, GOALS } from '../src/services/format'

describe('formatMb', () => {
  it('formats megabytes and gigabytes', () => {
    expect(formatMb(0)).toBe('0 MB')
    expect(formatMb(512)).toBe('512 MB')
    expect(formatMb(8192)).toBe('8.0 GB')
  })
})

describe('formatCount', () => {
  it('formats small and large counts', () => {
    expect(formatCount(42)).toBe('42')
    expect(formatCount(1500)).toBe('1.5k')
    expect(formatCount(2_300_000)).toBe('2.3M')
  })
})

describe('goalLabel', () => {
  it('labels every goal the workshop offers', () => {
    for (const goal of GOALS) {
      expect(goalLabel(goal.id)).not.toBe(goal.id)
    }
  })
  it('passes through unknown goals', () => {
    expect(goalLabel('dance')).toBe('dance')
  })
})
