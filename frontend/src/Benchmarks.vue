<script setup>
import { computed, onUnmounted, ref } from 'vue'
import { Button, Badge } from 'frappe-ui'
import { Radio, Play, Square } from '@lucide/vue'
import PerformanceResults from './PerformanceResults.vue'
import { complete } from './engine'

defineProps({ online: Boolean, device: String, publicDemo: Boolean })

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
    <PerformanceResults />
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
        <Button v-else theme="gray" variant="solid" :disabled="!online" @click="burst"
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
.bench {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  align-items: start;
  gap: 22px;
  padding-bottom: 40px;
  font-variant-numeric: tabular-nums;
}
.choices,
.summary {
  display: flex;
  background: var(--surface-gray-2);
  border-radius: 10px;
  padding: 4px;
  margin: 21px 0 24px;
}
.choices button {
  flex: 1;
  font-size: 13px;
  color: var(--dim);
  font-weight: 540;
  border-radius: 7px;
  padding: 8px 0;
}
.choices button[aria-pressed='true'] {
  color: var(--ink-gray-9);
  background: var(--surface-base);
  box-shadow: 0 1px 4px #26355121;
}
h3 {
  font-size: 15px;
  font-weight: 600;
  line-height: 30px;
  margin-right: auto;
}
.summary {
  background: var(--surface-gray-1);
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
  color: var(--ink-green-7);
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
