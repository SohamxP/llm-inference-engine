<script setup>
import { computed, onUnmounted, ref } from 'vue'
import { Button, Badge } from 'frappe-ui'
import { ChartNoAxesColumn, Radio, Play, Square } from '@lucide/vue'
import { complete } from './engine'

defineProps({ online: Boolean, device: String, publicDemo: Boolean })

// Recorded medians from the README. Keep historical measurements separate from live runs.
const comparisons = [
  {
    name: 'KV cache',
    labels: ['Cache off', 'Cache on'],
    title: 'Generation time',
    unit: 'ms',
    values: [
      [6, 324.32, 144.44],
      [48, 403.04, 155.98],
      [192, 730.4, 159.26],
    ],
    detail: '32 generated tokens per prompt, ten runs per mode. Lower is better.',
  },
  {
    name: 'Batching',
    labels: ['Serial', 'Batch of four'],
    title: 'Aggregate throughput',
    unit: 'tok/s',
    values: [
      ['MPS', 201, 603],
      ['CPU', 167, 376],
    ],
    detail:
      'Four simultaneous requests with different prompt lengths, six runs per mode. Higher is better.',
  },
  {
    name: 'Prefix reuse',
    labels: ['Disabled', 'Warm hit'],
    title: 'Time to first token',
    unit: 'ms',
    values: [
      [64, 7.58, 5.35],
      [256, 17.11, 6.07],
      [768, 42.51, 6.94],
    ],
    detail: 'One changing token after a shared prefix, nine runs per mode. Lower is better.',
  },
]
const chart = ref(comparisons[0])
const peak = computed(() => Math.max(...chart.value.values.flatMap((row) => row.slice(1))))
const sizes = [1, 2, 4, 6]
const size = ref(4)
const rows = ref([])
const running = ref(false)
const elapsed = ref(0)
const count = computed(() => rows.value.reduce((total, row) => total + row.count, 0))
const rate = computed(() =>
  elapsed.value ? Math.round((1000 * count.value) / elapsed.value) : null,
)
let controller
onUnmounted(() => controller?.abort())

function selectSize(n) {
  size.value = n
  rows.value = []
  elapsed.value = 0
}

async function burst() {
  if (running.value) return
  controller = new AbortController()
  running.value = true
  elapsed.value = 0
  rows.value = Array.from({ length: size.value }, () => ({ count: 0, status: 'Waiting' }))
  const start = performance.now()
  const options = {
    prompt: 'The future of artificial intelligence is',
    max_new_tokens: 32,
    temperature: 0,
  }
  try {
    await Promise.all(
      rows.value.map(async (row) => {
        try {
          await complete(options, controller.signal, (event) => {
            row.count = event.count
            row.first = event.first
            row.duration = event.elapsed
            row.status = event.reason ? 'Complete' : 'Streaming'
            elapsed.value = performance.now() - start
          })
        } catch (error) {
          row.status = controller.signal.aborted ? 'Stopped' : 'Failed'
          if (row.status === 'Failed') row.error = error.message
        }
      }),
    )
  } finally {
    elapsed.value = performance.now() - start
    running.value = false
  }
}
</script>
<template>
  <div class="bench">
    <section class="panel">
      <div class="row">
        <h2><ChartNoAxesColumn />Recorded results</h2>
        <Badge label="Apple M4" />
      </div>
      <div class="choices">
        <button
          v-for="item in comparisons"
          :key="item.name"
          :aria-pressed="chart.name === item.name"
          @click="chart = item"
        >
          {{ item.name }}
        </button>
      </div>
      <h3>{{ chart.title }}</h3>
      <small>Median · {{ chart.name === 'Batching' ? 'CPU and MPS' : 'MPS' }} · DistilGPT2</small>
      <div class="legend">
        <span v-for="label in chart.labels" :key="label">{{ label }}</span>
      </div>
      <div v-for="row in chart.values" :key="row[0]" class="comparison">
        <b>{{ row[0] }}{{ typeof row[0] === 'number' ? ' tokens' : '' }}</b>
        <div v-for="(value, i) in row.slice(1)" :key="i" class="barline">
          <div><div :style="{ width: (100 * value) / peak + '%' }" /></div>
          <span>{{ value }} {{ chart.unit }}</span>
        </div>
      </div>
      <small>{{ chart.detail }} Timings exclude HTTP.</small>
    </section>
    <section v-if="publicDemo" class="panel">
      <h2><Radio />Live load test</h2>
      <p class="note">
        Concurrent load tests are available locally. This shared CPU demo reserves capacity for
        individual requests.
      </p>
      <small class="note"
        >Use the Playground for live timings or run the project locally to compare concurrent
        requests.</small
      >
    </section>
    <section v-else class="panel">
      <div class="row">
        <h2><Radio />Live load test</h2>
        <Badge v-if="device" theme="blue" :label="device" />
      </div>
      <div class="choices">
        <button
          v-for="n in sizes"
          :key="n"
          :disabled="running"
          :aria-pressed="size === n"
          @click="selectSize(n)"
        >
          {{ n }}×
        </button>
      </div>
      <div class="row">
        <h3>{{ size }} {{ size === 1 ? 'request' : 'concurrent requests' }}</h3>
        <Button v-if="running" theme="gray" variant="solid" @click="controller.abort()"
          ><template #prefix><Square /></template>Stop</Button
        >
        <Button v-else theme="blue" variant="solid" :disabled="!online" @click="burst"
          ><template #prefix><Play /></template>Run test</Button
        >
      </div>
      <small>Same prompt · Greedy decoding · Up to 32 tokens each</small>
      <div class="summary" aria-live="polite">
        <div>
          <small>Throughput</small><b>{{ rate ?? '—' }} <small>tok/s</small></b>
        </div>
        <div>
          <small>Generated</small><b>{{ count }} <small>tokens</small></b>
        </div>
        <div>
          <small>Elapsed</small><b>{{ elapsed ? Math.round(elapsed) : '—' }} <small>ms</small></b>
        </div>
      </div>
      <div class="request headings">
        <span>Request</span><span>First token</span><span>Last token</span><span>Status</span>
      </div>
      <div v-for="n in size" :key="n">
        <div class="request">
          <b>#{{ n }}</b>
          <span>{{ rows[n - 1]?.first ? Math.round(rows[n - 1].first) + ' ms' : '—' }}</span>
          <span>{{ rows[n - 1]?.duration ? Math.round(rows[n - 1].duration) + ' ms' : '—' }}</span>
          <span :class="{ success: rows[n - 1]?.status === 'Complete' }">{{
            rows[n - 1]?.status ?? 'Ready'
          }}</span>
        </div>
        <small class="error" v-if="rows[n - 1]?.error">{{ rows[n - 1].error }}</small>
      </div>
      <small class="note"
        >One burst measured in this browser, including connection and queue time. The engine runs up
        to four requests at once.</small
      >
    </section>
  </div>
</template>
<style scoped>
.bench .row button {
  background: var(--blue);
  color: white;
  min-height: 34px;
}
.bench .row button:hover {
  background: #164ee2;
}
.bench .row button:disabled {
  opacity: 0.55;
}
.bench small {
  color: #586881;
}

.bench {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 22px;
  padding-bottom: 40px;
  font-variant-numeric: tabular-nums;
}
.choices,
.summary {
  display: flex;
  background: #f2f5fa;
  border-radius: 10px;
  padding: 4px;
  margin: 21px 0 24px;
}
.choices button {
  flex: 1;
  font-size: 13px;
  color: #546078;
  font-weight: 540;
  border-radius: 7px;
  padding: 8px 0;
}
.choices button[aria-pressed='true'] {
  color: #2154e4;
  background: white;
  box-shadow: 0 1px 4px #26355121;
}
h3 {
  font-size: 15px;
  font-weight: 600;
  line-height: 30px;
  margin-right: auto;
}
.legend,
.barline,
.legend span {
  display: flex;
  align-items: center;
  gap: 9px;
  font-size: 12px;
}
.legend {
  margin: 22px 0;
  gap: 20px;
}
.legend span:before {
  content: '';
  width: 10px;
  height: 10px;
  border-radius: 3px;
}
.legend span:before,
.barline > div > div {
  background: #aabcdc;
}
.legend span + span:before,
.barline + .barline > div > div {
  background: var(--blue);
}
.comparison {
  font-size: 13px;
  margin: 19px 0;
}
.barline {
  margin-top: 5px;
}
.barline > div {
  flex: 1;
  background: #f3f6fb;
}
.barline > div,
.barline > div > div {
  height: 10px;
  border-radius: 4px;
}
.barline span {
  text-align: right;
  width: 88px;
}
.summary {
  background: #f4f7ff;
  justify-content: space-around;
  padding: 16px 2px;
}
.summary b {
  font-size: 21px;
  display: block;
  margin-top: 4px;
  font-weight: 600;
}
.summary b small {
  display: inline;
}
.request {
  display: grid;
  grid-template-columns: 0.9fr 1fr 1fr 1fr;
  padding: 12px 0;
  border-bottom: 1px solid var(--line);
  font-size: 13px;
}
.headings {
  color: var(--dim);
  font-size: 12px;
}
.request span:last-child {
  text-align: right;
}
.success {
  color: #008759;
}
.note {
  margin-top: 18px;
}
@media (max-width: 920px) {
  .bench {
    grid-template-columns: 1fr;
  }
}
@media (max-width: 520px) {
  .request,
  .choices button {
    font-size: 11px;
  }
  .summary b {
    font-size: 16px;
  }
  h3 {
    font-size: 13px;
  }
  .row {
    flex-wrap: wrap;
  }
}
</style>
