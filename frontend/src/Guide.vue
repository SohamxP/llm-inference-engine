<script setup>
import { ArrowUpRight } from '@lucide/vue'

const repo = 'https://github.com/SohamxP/llm-inference-engine/blob/main/'
const resources = [
  ['API reference', 'Browse the request schema and streaming endpoint on this server.', '/docs'],
  ['Engineering case study', 'Read the architecture decisions and measured trade-offs.', repo + 'docs/CASE_STUDY.md'],
  ['Reproduce the benchmarks', 'Check model revisions, device settings, and timing boundaries.', repo + 'docs/REPRODUCIBILITY.md'],
  ['Project README', 'Run the engine locally and explore the source.', repo + 'README.md'],
]
</script>
<template>
  <section class="panel guide">
    <h2>Project references</h2>
    <a v-for="[name, detail, url] in resources" :key="url" class="resource" :href="url">
      <span><strong>{{ name }}</strong><small>{{ detail }}</small></span><ArrowUpRight />
    </a>
  </section>
</template>
