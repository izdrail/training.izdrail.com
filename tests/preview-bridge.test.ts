import { describe, expect, it } from 'vitest'
import { previewBridge } from '../src/services/api'

describe('preview bridge', () => {
  it('declares itself as a preview', () => {
    expect(previewBridge().previewMode).toBe(true)
  })

  it('offers the three teaching presets from the plan', async () => {
    const presets = await previewBridge().listPresets()
    expect(presets.map((p) => p.name)).toEqual(['quick', 'balanced', 'quality'])
    expect(presets[0].epochs).toBe(1)
  })

  it('refuses to fake training in the browser', async () => {
    await expect(
      previewBridge().startTraining(
        { job_id: 'j', model: 'm', dataset_path: 'd', method: 'lora', preset: 'quick', output_dir: 'o', work_dir: 'w' },
        () => {},
      ),
    ).rejects.toThrow('desktop app')
  })

  it('keeps projects in memory', async () => {
    const bridge = previewBridge()
    await bridge.createProject({ id: 'p1', name: 'Test', goal: 'talk', created_at: 'now', model: null, dataset_path: null, status: 'draft' })
    expect(await bridge.listProjects()).toHaveLength(1)
    await bridge.deleteProject('p1')
    expect(await bridge.listProjects()).toHaveLength(0)
  })

  it('never fabricates dataset validation in preview', async () => {
    const report = await previewBridge().validateDataset('/tmp/x.jsonl')
    expect(report.ok).toBe(false)
    expect(report.errors[0]).toContain('preview')
  })
})
