<script setup>
import { ArrowUpRight } from '@lucide/vue'

defineProps({ page: String })
const repo = 'https://github.com/SohamxP/llm-inference-engine/blob/main/'
const resources = [
  ['API reference', 'Browse the request schema and streaming endpoint on this server.', '/docs'],
  ['Engineering case study', 'Read the architecture decisions and measured trade-offs.', repo + 'docs/CASE_STUDY.md'],
  ['Reproduce the benchmarks', 'Check model revisions, device settings, and timing boundaries.', repo + 'docs/REPRODUCIBILITY.md'],
  ['Project README', 'Run the engine locally and explore the source.', repo + 'README.md'],
]
const stages = [
  ['Admission', 'The API validates the prompt and generation settings. The scheduler queues accepted work until capacity is available.'],
  ['Prefill', 'The model processes the prompt to predict the first token. A matching cached prefix can reduce this work.'],
  ['Decode and stream', 'Each decode step reads cached keys and values and emits a token. Continuous batching lets waiting requests take slots as active requests finish.'],
]
</script>
<template>
  <section class="panel guide">
    <template v-if="page === 'architecture'">
      <h2>Request lifecycle</h2>
      <ol>
        <li v-for="[name, detail] in stages" :key="name"><h3>{{ name }}</h3><p>{{ detail }}</p></li>
      </ol>
      <a class="resource" :href="resources[1][2]">Read the engineering case study <ArrowUpRight /></a>
    </template>
    <template v-else>
      <h2>Project references</h2>
      <a v-for="[name, detail, url] in resources" :key="url" class="resource" :href="url">
        <span><strong>{{ name }}</strong><small>{{ detail }}</small></span><ArrowUpRight />
      </a>
    </template>
  </section>
</template>
