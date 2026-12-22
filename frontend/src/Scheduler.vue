<script setup>
import { computed, ref, watch } from 'vue'
import { Badge, Button, Select } from 'frappe-ui'
import admission from '../../benchmarks/admission-m4-mps.json'
import sharing from '../../benchmarks/paged-sharing-m4-mps.json'

defineProps({ server: Object, online: { type: Boolean, default: null } })
defineEmits(['refresh'])
const source = 'https://github.com/SohamxP/llm-inference-engine/blob/7ca3c61/'
const policy = ref('continuous')
const trial = ref(1)
const turnIndex = ref(0)
const request = ref(2)
const policies = ['serial', 'fixed', 'continuous', 'chunked']
const trials = [...new Set(admission.samples.map(s => s.trial))].map(value => ({ value, label: String(value) }))
const requests = admission.cases.map(([, prompt, limit], value) => ({
  value, label: 'R' + value + ' · ' + prompt + ' in / ' + limit + ' out max',
}))
const sample = computed(() => admission.samples.find(s => s.policy === policy.value && s.trial === trial.value))
const turns = computed(() => sample.value.turns)
const turn = computed(() => turns.value[turnIndex.value])
const record = computed(() => sample.value.requests.find(r => r.id === request.value))
const track = computed(() => turns.value.map(t => t.work.find(([id]) => id === request.value)?.[1]))
watch(sample, () => { turnIndex.value = 0 }, { flush: 'sync' })
watch(request, () => {
  const first = track.value.findIndex(Boolean)
  turnIndex.value = first >= 0 ? first : Math.max(0, turns.value.findIndex(t => t.ms >= record.value.submitted_ms))
})
const shared = ref(true)
const allocation = computed(() => sharing.samples.find(s => s.trial === 1 && s.shared === shared.value))
const appended = ref(false)
const pool = computed(() => allocation.value[appended.value ? 'after' : 'before'])
const incident = ref('Both healthy')
const routes = {
  'Both healthy': 'Dispatch to B. Its load score is 1, compared with 3 on A.',
  'B drains': 'Dispatch new work to A. B finishes its admitted streams while draining.',
  'B fails before streaming': 'Dispatch to B. On a transport failure before the first token, retry once on healthy A.',
  'B fails after a token': 'Dispatch to B. Once a token reaches the client, terminate the interrupted stream without replaying it on A.',
}
</script>

<template>
  <div class="scheduler">
    <section class="panel replay">
      <div class="row"><h2>Admission and batching</h2><Badge label="Recorded" /></div>
      <p>44 arrivals on DistilGPT2 · Apple M4 MPS. A burst of 20 requests is followed by arrivals spaced 25 ms apart on the offered schedule. The worker reserves KV capacity before admitting each row.</p>
      <div class="controls">
        <Select v-model="policy" label="Policy" :options="policies" />
        <Select v-model="trial" label="Trial" :options="trials" />
        <Select v-model="request" label="Inspect request" :options="requests" />
      </div>
      <small>{{ {serial:'One request runs at a time.', fixed:'The next batch waits for all rows in the current batch to finish.', continuous:'Waiting requests can fill slots as rows finish.', chunked:'Decode runs first. Prefills share the remaining 32-token turn budget.'}[policy] }}</small>
      <div class="turn">
        <div class="row">
          <h3><label for="sched-turn">Turn {{ turnIndex + 1 }} of {{ turns.length }}</label></h3>
          <Button :disabled="turnIndex === 0" @click="turnIndex--">Previous</Button>
          <Button :disabled="turnIndex === turns.length - 1" @click="turnIndex++">Next</Button>
        </div>
        <input id="sched-turn" type="range" min="0" :max="turns.length - 1" v-model.number="turnIndex" />
        <small>{{ turn.ms.toFixed(1) }} ms from replay start · {{ turn.reserved }} / {{ admission.kv_slots }} KV slots reserved · {{ admission.page_size }} slots/page</small>
        <table>
          <caption>Work executed this turn</caption>
          <thead><tr><th>Request</th><th>Stage</th><th>Tokens processed</th></tr></thead>
          <tbody><tr v-for="[id, phase, tokens] in turn.work" :key="id">
            <td>R{{ id }}</td><td>{{ phase }}</td><td>{{ tokens }}</td>
          </tr></tbody>
        </table>
      </div>
      <h3>R{{ request }} across all turns</h3>
      <div class="track" aria-hidden="true"><i v-for="(phase, i) in track" :key="i" :class="[phase, { current: i === turnIndex }]" /></div>
      <small><span class="swatch prefill"></span> Prefill · <span class="swatch decode"></span> Decode · Gray means no work. Underline marks the selected turn.</small>
      <p>Arrived at {{ record.submitted_ms.toFixed(1) }} ms. <template v-if="record.wait_ms != null">Waited {{ record.wait_ms.toFixed(1) }} ms before starting. </template>Selected turn: {{ track[turnIndex] || 'no work' }}. Final outcome: {{ record.outcome }}.</p>
      <a :href="source + 'benchmarks/admission-m4-mps.json'">Raw admission trace ↗</a>
    </section>

    <section class="panel">
      <div class="row"><h2>Engine snapshot</h2><Badge label="Server reported" /></div>
      <template v-if="server && online">
        <dl><div v-for="[label, value] in [['Active',server.active],['Queued',server.queued],['Prefix hits',server.cache.hits],['Tokens reused',server.cache.reused_tokens],['Entries evicted',server.cache.evictions]]" :key="label"><dt>{{ label }}</dt><dd>{{ value }}</dd></div></dl>
      </template>
      <p v-else>{{ online === false ? 'Engine offline. The recorded replay is still available.' : 'Connecting to the engine…' }}</p>
      <Button variant="outline" @click="$emit('refresh')">Refresh snapshot</Button>
    </section>

    <section class="panel">
      <div class="row"><h2>KV page allocation</h2><Badge label="Recorded" /></div>
      <p>Four rows start with the same 63-token prefix. Inspect physical occupancy before and after each row appends one token.</p>
      <div class="controls">
        <Button :variant="shared ? 'solid' : 'outline'" :aria-pressed="shared" @click="shared = true">Shared prefix</Button>
        <Button :variant="!shared ? 'solid' : 'outline'" :aria-pressed="!shared" @click="shared = false">Independent copies</Button>
      </div>
      <label><input type="checkbox" v-model="appended" /> After four appends</label>
      <div class="pages" aria-hidden="true"><i v-for="n in pool.used_blocks + pool.free_blocks" :key="n" :class="{ occupied: n <= pool.used_blocks }" /></div>
      <p>{{ pool.used_blocks }} occupied · {{ pool.free_blocks }} free · {{ pool.references }} references. Each page holds {{ sharing.page_tokens }} tokens.</p>
      <small>Apple M4 MPS allocator trial 1. A retained prefix keeps its references. A write to a shared partial page copies its tail. Cache eviction releases the entry’s references. Active rows retain theirs.</small>
      <a :href="source + 'benchmarks/paged-sharing-m4-mps.json'">Raw allocator snapshots ↗</a>
    </section>

    <section class="panel">
      <div class="row"><h2>Replica routing</h2><Badge label="Simulated" /></div>
      <p>Two replicas use least-load routing with one failover allowed. A has three active requests and B has one. Both queues start empty and in-flight counts match active counts.</p>
      <Select v-model="incident" label="Replica scenario" :options="Object.keys(routes)" />
      <p role="status">{{ routes[incident] }}</p>
      <a :href="source + 'engine/router.py'">Router implementation ↗</a>
    </section>
  </div>
</template>

<style scoped>
.scheduler { display: grid; grid-template-columns: minmax(0, 2fr) minmax(230px, 1fr); gap: 16px; align-items: start; }
.panel { display: grid; gap: 14px; }
p, label, table, dl, a { font-size: 14px; line-height: 1.5; }
p, dt { color: var(--dim); }
a { color: var(--blue); text-decoration: underline; width: fit-content; }
h3, caption { font-weight: 600; font-size: 14px; }
h3 { margin-right: auto; }
.controls { display: flex; align-items: end; flex-wrap: wrap; gap: 12px; }
.turn { background: var(--surface-gray-1); border-radius: 6px; padding: 14px; }
table { width: 100%; text-align: left; margin-top: 12px; font-variant-numeric: tabular-nums; }
caption { text-align: left; margin-bottom: 5px; }
th, td { border-top: 1px solid var(--line); padding: 5px; }
th { color: var(--dim); font-weight: 500; }
.track, .pages { display: flex; gap: 1px; }
.track i, .pages i { flex: 1; min-width: 0; background: var(--surface-gray-3); height: 20px; }
.track .current { border-bottom: 4px solid var(--ink-gray-9); }
.swatch { display: inline-block; width: 8px; height: 8px; }
.track .prefill, .swatch.prefill, .pages .occupied { background: var(--ink-blue-7); }
.track .decode, .swatch.decode { background: var(--ink-green-7); }
dl div { display: flex; justify-content: space-between; border-bottom: 1px solid var(--line); padding: 5px 0; }
@media (max-width: 760px) { .scheduler { grid-template-columns: minmax(0, 1fr); } }
</style>
