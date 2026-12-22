<script setup>
import { computed, ref } from 'vue'
import { Button } from 'frappe-ui'
import { ArrowRight, ArrowUpRight } from '@lucide/vue'

const repository = 'https://github.com/SohamxP/llm-inference-engine'
const files = repository + '/blob/7ca3c61/'
const stages = [
  {
    label: 'Client', title: 'Send a generation request',
    detail: 'The Playground sends a prompt, output limit, temperature and optional seed. Its clock starts before the POST, so browser time to first token includes transit, queueing and prefill.',
    finding: 'For one 16-input, 32-output request on M4 MPS, synchronous Hugging Face generation finished in 115.1 ms versus 161.8 ms for the dense engine (medians, six trials). The engine exposes tokens as they arrive.',
    sources: [['Stream reader', 'frontend/src/engine.js'], ['Reference trials', 'benchmarks/reference-m4-mps.json']],
  },
  {
    label: 'Router', title: 'Choose a healthy replica',
    detail: 'In a cluster, each replica owns its model, queue and cache. Least-load routing scores each eligible replica by the larger of its in-flight count and its active-plus-queued count. A draining replica finishes admitted work and stops accepting new requests.',
    finding: 'On upstream connection failure or eligible HTTP rejection, the router can try another healthy replica within its retry budget. Once relay starts, an interrupted stream ends. In two CPU trials with uneven background load, median trial p95 first-token latency was 43 ms for least-load and 158 ms for round-robin.',
    sources: [['Router', 'engine/router.py'], ['Replica launcher', 'engine/replicas.py'], ['Routing trials', 'benchmarks/routing-m4-cpu.json']],
  },
  {
    label: 'API', title: 'Validate the request and reserve capacity',
    detail: 'FastAPI checks generation settings and the tokenizer determines the prompt length. The request must fit the context window with its output allowance. A full waiting queue returns HTTP 503.',
    finding: 'With a KV slot limit, admission checks the batch reservation before starting a job. Dense batches account for padding and paged batches round to page boundaries. A blocked waiter can be passed by at most two younger admissions.',
    sources: [['Admission logic', 'engine/api.py'], ['Mixed-arrival traces', 'benchmarks/admission-m4-mps.json']],
  },
  {
    label: 'Scheduler', title: 'Refill the batch between tokens',
    detail: 'Continuous batching removes finished or cancelled rows and admits waiting jobs into free slots. Fixed batching waits for the entire cohort to finish. In chunked mode, decoding rows get one token each before prompt processing shares the remaining turn budget.',
    finding: 'A new request can begin prefill while an older one continues decoding. Explore the recorded turn trace to see which rows ran, which phase they entered and how many KV slots the worker reserved.',
    sources: [['Continuous batch', 'engine/continuous.py'], ['Chunked turns', 'engine/chunked.py'], ['Turn traces', 'benchmarks/scheduling-m4-mps.json']],
  },
  {
    label: 'Model + KV', title: 'Prefill once, then decode with cached attention',
    detail: 'Prefill processes the prompt and predicts its first output token. Decode reads cached keys and values and appends the next position. With paged storage, matching prefixes share reference-counted blocks. Appending to a shared partial tail copies it first. Eviction and completion release their respective references.',
    finding: 'Gathering pages for PyTorch attention added time on the M4 turnover workload (442 ms paged, 384 ms dense). On SmolLM2, grouping single-position queries around shared KV heads reduced median paged workload time from 1084.6 to 980.4 ms across six trials per mode.',
    sources: [['Paged pool and prefix cache', 'engine/paged.py'], ['Grouped-query attention', 'engine/smollm.py'], ['Paged turnover trials', 'benchmarks/paged-m4-mps.json'], ['GQA trials', 'benchmarks/paged-gqa-m4-mps.json']],
  },
  {
    label: 'Stream', title: 'Return a token and check the stopping condition',
    detail: 'The API emits newline-delimited JSON. The Playground receives one record per generated token, including cumulative text and the final reason when the model reaches EOS or the request limit. Disconnecting cancels the job and frees its slot on worker turnover.',
    finding: 'Router and replica spans share a trace ID. Server spans capture queue time, first-token time and outcome. The public showcase reads aggregate counters. Prompt contents and private traces stay out of the visualizer.',
    sources: [['Generation stream', 'engine/api.py'], ['Span recording', 'engine/tracing.py']],
  },
]
const routed = ref(false)
const stage = ref(stages[0])
const path = computed(() => stages.filter(s => routed.value || s.label !== 'Router'))
function topology(cluster) {
  routed.value = cluster
  if (!cluster && stage.value.label === 'Router') stage.value = stages[2]
}
</script>

<template>
  <div class="explorer">
    <section class="panel">
      <div class="row topology">
        <h2>Request path</h2>
        <Button :aria-pressed="!routed" :variant="!routed ? 'solid' : 'outline'" @click="topology(false)">Single replica</Button>
        <Button :aria-pressed="routed" :variant="routed ? 'solid' : 'outline'" @click="topology(true)">Routed cluster</Button>
      </div>
      <ol aria-label="Request stages" class="flow">
        <li v-for="(step, i) in path" :key="step.label">
          <Button :aria-pressed="stage.label === step.label" aria-controls="stage-detail"
            :variant="stage.label === step.label ? 'solid' : 'outline'" @click="stage = step">{{ step.label }}</Button>
          <ArrowRight v-if="i < path.length - 1" aria-hidden="true" />
        </li>
      </ol>
      <article id="stage-detail" aria-live="polite">
        <h3>{{ stage.title }}</h3><p>{{ stage.detail }}</p><p>{{ stage.finding }}</p>
        <div class="links"><a v-for="[label, file] in stage.sources" :key="file" :href="files + file">{{ label }} <ArrowUpRight /></a></div>
      </article>
    </section>
    <section class="panel">
      <h2>What limits throughput?</h2>
      <p>At 12 offered requests/s on M4 MPS, 10.90 requests/s met both latency objectives. At 16 offered, goodput fell to 5.60 and p95 time to first token rose from 187 to 746 ms. Decode spacing stayed near 20 ms. Queueing before the first token is the place to investigate.</p>
      <p>Prometheus tracks five-minute p95 first-token latency and the error or rejection ratio. The load benchmark separately counts each offered request against its latency objectives. The sweep used two five-second trials per rate on one passively cooled laptop with a shared client/server event loop. CUDA and specialized paged attention kernels remain unverified.</p>
      <div class="links"><a :href="files + 'monitoring/slo-alerts.yml'">Alert rules <ArrowUpRight /></a><a :href="files + 'benchmarks/load-m4-mps.json'">Raw load sweep <ArrowUpRight /></a><RouterLink :to="{ name: 'performance' }">Performance Lab</RouterLink><RouterLink :to="{ name: 'scheduler' }">Scheduler replay</RouterLink></div>
    </section>
    <nav class="links" aria-label="Engineering references">
      <a :href="files + 'docs/CASE_STUDY.md'">Engineering case study <ArrowUpRight /></a>
      <a :href="files + 'docs/REPRODUCIBILITY.md'">Reproduce the results <ArrowUpRight /></a>
      <a :href="repository">GitHub repository <ArrowUpRight /></a>
    </nav>
  </div>
</template>

<style scoped>
.explorer { display: grid; gap: 16px; }
.topology, .flow, .flow li, .links { display: flex; align-items: center; flex-wrap: wrap; gap: 8px; }
.flow { margin-block: 18px; padding-block: 14px; border-block: 1px solid var(--line); }
.flow svg { color: var(--dim); }
h3 { font-size: 18px; font-weight: 600; }
p { max-width: 84ch; margin-top: 8px; font-size: 14px; line-height: 1.6; color: var(--dim); }
.links { gap: 8px 18px; }
.panel .links { margin-top: 14px; }
.links a { display: inline-flex; align-items: center; gap: 3px; color: var(--blue); font-size: 14px; text-decoration: underline; }
@media (max-width: 540px) {
  .topology h2 { flex-basis: 100%; }
  .flow { flex-direction: column; align-items: stretch; }
  .flow li { flex-direction: column; align-items: start; }
  .flow svg { transform: rotate(90deg); margin-left: 18px; }
}
</style>
