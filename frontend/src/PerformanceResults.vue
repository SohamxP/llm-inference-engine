<script setup>
import { computed, ref, watch } from 'vue'
import { Select, Button } from 'frappe-ui'
import { experiments, median } from './performance'

/** @type {Record<string, string>} */
const assets = import.meta.glob('../../benchmarks/{cache,admission,paged,paged-gqa,reference,load,load-sustained,routing}-m4-*.json', { eager: true, query: '?url', import: 'default' })
const experiment = ref(experiments[0][0])
const selection = ref('')
const report = ref(null)
const error = ref(false)
const retry = ref(0)
const selected = computed(() => experiments.find(([name]) => name === experiment.value))
const url = computed(() => assets['../../benchmarks/' + selected.value[1] + '.json'])
const views = computed(() => report.value ? selected.value[2](report.value) : [])
const chart = computed(() => views.value.find(v => v.name === selection.value))
const rows = computed(() => chart.value?.rows.map(r => ({
  label: r.label, value: median(r.values), low: Math.min(...r.values), high: Math.max(...r.values), n: r.values.length,
})) ?? [])
const peak = computed(() => Math.max(...rows.value.map(r => r.value), 0))
const format = n => n.toLocaleString('en-US', { maximumFractionDigits: 2 })
watch([url, retry], async ([path], _, cleanup) => {
  const controller = new AbortController()
  cleanup(() => controller.abort())
  report.value = null
  error.value = false
  try {
    const response = await fetch(path, { signal: controller.signal })
    if (!response.ok) throw Error()
    const data = await response.json()
    if (controller.signal.aborted) return
    report.value = data
    selection.value = views.value[0].name
  } catch {
    if (!controller.signal.aborted) error.value = true
  }
}, { immediate: true })
</script>

<template>
  <section class="panel evidence">
    <h2>Recorded benchmarks</h2>
    <div class="filters">
      <Select label="Experiment" v-model="experiment" :options="experiments.map(e => e[0])" />
      <Select v-if="chart" label="Measurement" v-model="selection" :options="views.map(v => v.name)" />
    </div>
    <p v-if="error" role="alert">Could not load this recording. <Button @click="retry++">Retry</Button></p>
    <small v-else-if="!chart" role="status">Loading recording…</small>
    <template v-else>
      <h3>{{ chart.name }} <small>{{ chart.unit }}</small></h3>
      <small>Apple M4 MacBook Air · {{ report.device }} · {{ report.model }} · revision {{ report.revision.slice(0, 8) }}<template v-if="report.dtype"> · {{ report.dtype }}</template></small>
      <p>{{ chart.detail }}</p>
      <ul :aria-label="chart.name">
        <li v-for="r in rows" :key="r.label">
          <div><strong>{{ r.label }}</strong><b>{{ format(r.value) }} {{ chart.unit }}</b></div>
          <div class="rail" aria-hidden="true"><i :style="{ width: (peak ? 100 * r.value / peak : 0) + '%' }"></i></div>
          <small v-if="r.n > 1">Median of {{ r.n }} · range {{ format(r.low) }}–{{ format(r.high) }} {{ chart.unit }}</small>
        </li>
      </ul>
      <a :href="url" :download="selected[1] + '.json'">Download raw benchmark JSON</a>
    </template>
    <details>
      <summary>Historical prefix and batch measurements</summary>
      <p>The M4 MPS report gives median first-token times of 42.51 ms with caching disabled and 6.94 ms on a warm 768-token prefix. Nine runs per mode exclude HTTP and queueing. Across six runs per mode on DistilGPT2, the four-request fixed batch report gives 603 tok/s versus 201 tok/s sequentially, excluding HTTP and scheduling. These README summaries lack archived trial samples.</p>
      <a href="https://github.com/SohamxP/llm-inference-engine/blob/7ca3c61/README.md#cross-request-prefix-caching">Prefix protocol and CPU/MPS results ↗</a>
      <a href="https://github.com/SohamxP/llm-inference-engine/blob/7ca3c61/README.md#reproduce-measurements">Batch protocol and CPU/MPS results ↗</a>
    </details>
  </section>
</template>

<style scoped>
.evidence { display: grid; align-content: start; gap: 14px; }
.filters { display: flex; flex-wrap: wrap; gap: 12px; }
h3 { font-size: 18px; font-weight: 600; }
h3 small { display: inline; }
p, summary, li, a { font-size: 14px; }
p { line-height: 1.55; color: var(--dim); }
li { padding: 8px 0; }
li div:first-child { display: flex; flex-wrap: wrap; gap: 6px; justify-content: space-between; }
li b, li strong { font-weight: 550; }
.rail { background: var(--surface-gray-2); margin: 4px 0; height: 6px; border-radius: 3px; }
.rail i { display: block; height: 100%; background: var(--blue); border-radius: inherit; }
a { color: var(--blue); text-decoration: underline; }
details { padding-top: 12px; border-top: 1px solid var(--line); }
details a { display: block; margin-top: 5px; }
details p { margin-top: 8px; }
summary { cursor: pointer; }
</style>
