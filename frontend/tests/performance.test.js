import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import { experiments, median } from '../src/performance.js'

for (const [name, file, build] of experiments) {
  test(name + ' has populated, finite measurements for every recorded choice', () => {
    const report = JSON.parse(readFileSync(new URL('../../benchmarks/' + file + '.json', import.meta.url)))
    const views = build(report)
    assert.ok(views.length)
    assert.equal(new Set(views.map(v => v.name)).size, views.length)
    for (const v of views) {
      assert.ok(v.rows.length)
      for (const r of v.rows) assert.ok(r.values.length && r.values.every(n => Number.isFinite(n) && n >= 0))
    }
    if (file === 'reference-m4-mps') {
      for (const s of report.summary.rows) {
        for (const [label, expected] of [['Workload duration', s.total_p50_ms], ['Request completion', s.req_p50_ms], ['Output throughput', s.throughput_p50_tok_s]]) {
          const chart = views.find(v => v.name === s.workload + ' · ' + label)
          const value = median(chart.rows.find(r => r.label === s.mode).values)
          assert.ok(Math.abs(value - expected) <= 0.00501)
        }
      }
    }
    if (file === 'load-m4-mps') {
      for (const [i, s] of report.saturation.per_rate.entries()) {
        assert.equal(median(views[0].rows[i].values).toFixed(3), s.median_goodput_rps.toFixed(3))
      }
    }
  })
}
