<script setup>
import { computed, defineAsyncComponent, ref, watch, onMounted, onUnmounted } from 'vue'
import { Button, Dropdown, Tooltip, Badge, useColorScheme } from 'frappe-ui'
import { useRoute, useRouter } from 'vue-router'
import Guide from './Guide.vue'
import {
  ChartNoAxesColumn,
  SquareTerminal,
  History,
  Activity,
  ArrowUpRight,
  BookOpen,
  ChevronDown,
  Play,
  Square,
  Copy,
  Check,
  SlidersHorizontal,
  RotateCcw,
  Box,
  CircleHelp,
  Dices,
  Timer,
  Zap,
  Hash,
  Clock3,
  Cpu,
  Trash2,
  TextCursorInput,
  AudioLines,
  Braces,
  Layers,
  Moon,
  Sun,
  ArrowRight,
} from '@lucide/vue'
import Benchmarks from './Benchmarks.vue'
import { complete, useEngine } from './engine'

const Architecture = defineAsyncComponent(() => import('./Architecture.vue'))
const Scheduler = defineAsyncComponent(() => import('./Scheduler.vue'))
const router = useRouter()
const route = useRoute()
const page = computed(() => String(route.name))
const mainContent = ref(/** @type {HTMLElement | null} */ (null))
const { server, online, refresh } = useEngine(page)
const { resolvedColorScheme, toggleColorScheme } = useColorScheme()
/** @type {Array<[string, string, typeof Activity]>} */
const sections = [
  ['playground', 'Playground', SquareTerminal],
  ['performance', 'Performance Lab', ChartNoAxesColumn],
  ['scheduler', 'Scheduler', Activity],
  ['architecture', 'Architecture', Layers],
  ['documentation', 'Documentation', BookOpen],
]
const descriptions = {
  playground: 'A PyTorch engine schedules requests, reuses cached attention, and streams each new token. Send a prompt to measure the wait for its first token.',
  history: 'Reopen one of the last 50 completed runs in this tab. Reloading clears the history.',
  metrics: 'Server-reported request counts and prefix cache usage at the last refresh.',
  performance: 'Compare recorded Apple M4 workloads and inspect their timing boundaries.',
  scheduler: 'Replay a worker turn, inspect its KV reservation, and follow one request through the batch.',
  architecture: 'Follow a generation request from admission to its final token.',
  documentation: 'Find the serving contract, implementation notes, and benchmark protocols.',
}
const title = computed(() => sections.find(([key]) => key === page.value)?.[1]
  ?? (page.value === 'history' ? 'Run history' : 'Engine metrics'))
watch(title, value => { document.title = value + ' · Inference Lab' }, { immediate: true })
const examples = [
  ['Artificial intelligence', 'The future of artificial intelligence is'],
  ['Space exploration', 'The first human colony on Mars was'],
  ['Creative writing', 'At midnight, the old lighthouse began to'],
  ['Technology', 'The invention of the internet changed'],
]
const prompt = ref(examples[0][1])
/** @type {{ max_new_tokens: number, temperature: number, seed: number | '' }} */
const defaults = { max_new_tokens: 32, temperature: 0.8, seed: 42 }
const settings = ref({ ...defaults })
const ranges = [
  {
    key: 'max_new_tokens',
    label: 'Max new tokens',
    min: 1,
    max: 128,
    step: 1,
    tip: 'The maximum number of tokens to generate.',
  },
  {
    key: 'temperature',
    label: 'Temperature',
    min: 0,
    max: 2,
    step: 0.1,
    tip: 'Higher values add variety. Zero selects the most likely token.',
  },
]
const busy = ref(false),
  result = ref(null),
  error = ref(''),
  copied = ref(false)
const runs = ref([])
const status = ref('Ready')
watch(
  prompt,
  () => {
    result.value = null
    status.value = 'Ready'
    error.value = ''
    copied.value = false
  },
  { flush: 'sync' },
)
const menu = examples.map(([label, text]) => ({
  label,
  onClick: () => {
    prompt.value = text
  },
}))
const isMac = /Mac/.test(navigator.platform)
const valid = computed(
  () =>
    Array.from(prompt.value).length <= 4096 &&
    ranges.every(
      (r) =>
        typeof settings.value[r.key] === 'number' &&
        settings.value[r.key] >= r.min &&
        settings.value[r.key] <= r.max,
    ) &&
    Number.isInteger(settings.value.max_new_tokens) &&
    (settings.value.seed === '' ||
      (Number.isInteger(settings.value.seed) &&
        Number(settings.value.seed) >= 0 &&
        Number(settings.value.seed) < 2 ** 32)),
)
const slow = ref(false)
let controller
async function run() {
  if (busy.value || !valid.value || !prompt.value.trim() || online.value !== true) return
  const options = {
    ...settings.value,
    prompt: prompt.value,
    seed: settings.value.seed === '' ? null : settings.value.seed,
  }
  controller = new AbortController()
  busy.value = true
  status.value = 'Waiting for first token'
  const timer = setTimeout(() => (slow.value = true), 3000)
  copied.value = false
  result.value = null
  error.value = ''
  try {
    await complete(options, controller.signal, (value) => {
      result.value = value
      status.value = 'Streaming'
    })
    status.value = result.value.reason === 'length' ? 'Token limit reached' : 'End of sequence'
    runs.value.unshift({ options, output: result.value, time: new Date().toLocaleTimeString() })
    runs.value.length = Math.min(runs.value.length, 50)
  } catch (e) {
    if (controller.signal.aborted) {
      status.value = 'Stopped'
    } else {
      status.value = e.name === 'TimeoutError' ? 'Timed out' : result.value ? 'Interrupted' : 'Request failed'
      error.value = e.name === 'TimeoutError' ? 'The 90-second request limit expired. Try a shorter generation.'
        : e instanceof TypeError ? 'Lost contact with the engine. Check the connection and retry.' : e.message
    }
  } finally {
    clearTimeout(timer)
    slow.value = false
    busy.value = false
    refresh()
  }
}
function restore(item) {
  const { prompt: text, ...params } = item.options
  prompt.value = text
  settings.value = { ...params, seed: params.seed ?? '' }
  result.value = item.output
  status.value = item.output.reason === 'length' ? 'Token limit reached' : 'End of sequence'
  error.value = ''
  router.push({ name: 'playground' })
}
async function copy() {
  try {
    await navigator.clipboard.writeText(result.value.text)
    copied.value = true
    setTimeout(() => (copied.value = false), 1600)
  } catch {
    error.value = 'Clipboard unavailable. Select the text to copy it.'
  }
}
function shortcut(e) {
  if ((e.metaKey || e.ctrlKey) && e.key === 'Enter' && page.value === 'playground') {
    e.preventDefault()
    run()
  }
}
onMounted(() => window.addEventListener('keydown', shortcut))
onUnmounted(() => {
  window.removeEventListener('keydown', shortcut)
  controller?.abort()
})
const stats = computed(() => {
  const r = result.value
  return [
    [Hash, 'Output tokens', r?.count],
    [Timer, 'TTFT', r && Math.round(r.first) + ' ms'],
    [Clock3, 'TPOT', r?.count > 1 ? ((r.elapsed - r.first) / (r.count - 1)).toFixed(1) + ' ms' : null],
    [Clock3, 'End to end', r?.reason ? Math.round(r.elapsed) + ' ms' : null],
    [Zap, 'Output rate', r?.reason && r.elapsed > 0 ? (1000 * r.count / r.elapsed).toFixed(1) + ' tok/s' : null],
  ]
})
const metrics = computed(() => {
  const s = server.value,
    c = s?.cache
  return s
    ? [
        ['Active requests', s.active],
        ['Queued requests', s.queued],
        ['Prefill requests', c.requests],
        ['Prefix hits', c.hits],
        ['Reused tokens', c.reused_tokens],
        ['Evictions', c.evictions],
        ['Cache usage', (c.bytes / 2 ** 20).toFixed(1) + ' MiB'],
        ['Cache budget', c.budget_bytes / 2 ** 20 + ' MiB'],
      ]
    : []
})
</script>

<template>
  <a class="skip" href="#main-content" @click.prevent="mainContent?.focus()">Skip to content</a>
  <header>
    <div class="wrap bar">
      <RouterLink class="brand" :to="{ name: 'playground' }"><img src="/mark.svg" alt="" width="28" height="28">Inference Lab</RouterLink>
      <div class="connection" role="status"><i :class="{ up: online }" />{{ online === null ? 'Connecting' : online ? 'Engine online' : 'Offline' }}</div>
      <Button v-if="online === false" variant="outline" @click="refresh">Reconnect</Button>
      <Button variant="ghost" :aria-label="resolvedColorScheme === 'dark' ? 'Use light theme' : 'Use dark theme'" @click="toggleColorScheme">
        <template #icon><Sun v-if="resolvedColorScheme === 'dark'" /><Moon v-else /></template>
      </Button>
    </div>
    <nav class="wrap primary" aria-label="Main navigation">
      <RouterLink v-for="[key, label, icon] in sections" :key="key" :to="{ name: key }"
        :class="{ selected: key === page || (key === 'playground' && ['history', 'metrics'].includes(page)) }">
        <component :is="icon" />{{ label }}
      </RouterLink>
    </nav>
  </header>
  <main ref="mainContent" id="main-content" tabindex="-1" class="wrap">
    <div class="intro"><h1>{{ title }}</h1><p>{{ descriptions[page] }}</p></div>
    <nav v-if="['playground', 'history', 'metrics'].includes(page)" class="secondary" aria-label="Playground views">
      <RouterLink :to="{ name: 'playground' }">Generate</RouterLink>
      <RouterLink :to="{ name: 'history' }">Run history</RouterLink>
      <RouterLink :to="{ name: 'metrics' }">Engine metrics</RouterLink>
    </nav>
    <p v-if="server?.public_demo && page === 'playground'" class="demo-note">
      Public demo · Shared quota of 24 requests per minute. Avoid sensitive prompts. The first
      request may take a few seconds.
    </p>
    <div v-if="page === 'playground'" class="workspace">
      <section class="panel prompt">
        <div class="row">
          <h2><TextCursorInput />Prompt</h2>
          <Dropdown :options="menu" align="end"
            ><Button variant="outline" :disabled="busy" class="examples"
              ><template #prefix><Braces /></template>Examples<template #suffix
                ><ChevronDown /></template></Button
          ></Dropdown>
          <Button
            variant="ghost"
            aria-label="Clear prompt"
            tooltip="Clear prompt"
            :disabled="busy || !prompt"
            @click="prompt = ''"
            ><template #icon><Trash2 /></template
          ></Button>
        </div>
        <textarea
          aria-label="Prompt"
          v-model="prompt"
          :disabled="busy"
          placeholder="Enter a prompt to continue…"
        />
        <div class="row bottom">
          <small>{{ Array.from(prompt).length }} / 4096 characters</small>
          <Button v-if="busy" variant="solid" theme="gray" class="go" @click="controller.abort()"
            ><template #prefix><Square fill="currentColor" /></template>Stop</Button
          >
          <Button
            v-else
            aria-label="Generate"
            variant="solid"
            theme="gray"
            class="go"
            :disabled="!valid || !prompt.trim() || online !== true"
            @click="run"
          >
            <template #prefix><Play fill="currentColor" /></template>Generate<template #suffix
              ><kbd>{{ isMac ? '⌘' : 'Ctrl' }} ↵</kbd></template
            >
          </Button>
        </div>
      </section>
      <section class="panel output">
        <div class="row">
          <h2><AudioLines />Output</h2>
          <span role="status"><Badge :theme="busy ? 'blue' : 'gray'" :label="status" /></span>
          <Button
            variant="ghost"
            aria-label="Copy output"
            :disabled="!result?.text"
            :tooltip="copied ? 'Copied' : 'Copy output'"
            @click="copy"
            ><template #icon><Check v-if="copied" /><Copy v-else /></template
          ></Button>
        </div>
        <div class="answer" aria-live="polite">
          <p v-if="error" class="error">{{ error }}</p>
          <div v-if="result" class="completion">
            {{ result.text }}<span v-if="busy" class="cursor" />
          </div>
          <div v-else-if="!error" class="empty">
            <SquareTerminal aria-hidden="true" />
            {{
              busy
                ? slow
                  ? 'Still waiting. The server may be starting or busy…'
                  : 'Waiting for first token…'
                : status === 'Stopped' ? 'Generation stopped before the first token.'
                : online === false ? 'Reconnect to the engine to generate text.' : 'Generate a completion to see the streamed output.'
            }}
          </div>
        </div>
        <details class="measurement-note">
          <summary>Browser measurements</summary>
          <small>TTFT runs from sending the request to receiving its first token. TPOT averages the gaps between received tokens. Network buffering can group tokens together. End-to-end latency ends at the final token, and output rate divides the output count by that duration. The API omits input token counts and server timings.</small>
        </details>
        <div class="stats">
          <div v-for="[icon, label, value] in stats" :key="label">
            <small><component :is="icon" />{{ label }}</small
            ><strong>{{ value ?? '—' }}</strong>
          </div>
        </div>
      </section>
      <aside class="panel settings">
        <div class="row">
          <h2><SlidersHorizontal />Parameters</h2>
          <Button variant="ghost" :disabled="busy" class="reset" @click="settings = { ...defaults }"
            ><template #prefix><RotateCcw /></template>Reset</Button
          >
        </div>
        <div class="model">
          <div class="cube"><Box /></div>
          <div>
            <b>{{ server?.model || 'Model unavailable' }}</b><small>{{
              server ? Math.round(server.parameters / 1e6) + 'M parameters' : 'Awaiting engine information'
            }}</small>
          </div>
          <span v-if="server" class="device"><Cpu />{{ server.device }}</span>
        </div>
        <fieldset :disabled="busy">
          <div class="param" v-for="r in ranges" :key="r.key">
            <div class="row">
              <label :for="r.key">{{ r.label }}</label><Tooltip :text="r.tip"
                ><button :aria-label="r.tip"><CircleHelp /></button
              ></Tooltip>
              <input
                type="number"
                :aria-label="r.label + ' value'"
                v-model.number="settings[r.key]"
                :min="r.min"
                :max="r.max"
                :step="r.step"
              />
            </div>
            <input
              type="range"
              :id="r.key"
              v-model.number="settings[r.key]"
              :min="r.min"
              :max="r.max"
              :step="r.step"
              :style="{ '--fill': ((settings[r.key] - r.min) / (r.max - r.min)) * 100 + '%' }"
            />
            <small class="ends"
              >{{ r.min }}<span>{{ r.max }}</span></small
            >
          </div>
          <div class="param">
            <div class="row">
              <label for="seed">Seed</label
              ><Tooltip text="Use the same seed to replay a sampled run."
                ><button aria-label="About seed"><CircleHelp /></button
              ></Tooltip>
            </div>
            <div class="seed">
              <input
                id="seed"
                type="number"
                v-model.number="settings.seed"
                min="0"
                max="4294967295"
                placeholder="Random"
              />
              <Button
                variant="outline"
                aria-label="Randomize seed"
                tooltip="Randomize seed"
                @click="settings.seed = Math.floor(Math.random() * 2 ** 32)"
                ><template #icon><Dices /></template
              ></Button>
            </div>
            <small>Leave blank for a random seed.</small>
          </div>
          <p v-if="!valid" class="error">
            {{
              Array.from(prompt).length > 4096
                ? 'Shorten the prompt to 4096 characters.'
                : 'Use the displayed ranges and a whole seed from 0 to 4294967295.'
            }}
          </p>
        </fieldset>
      </aside>
    </div>
    <section v-else-if="page === 'history'" class="panel overview">
      <div class="row">
        <h2><History />Run history</h2>
        <Button variant="outline" :disabled="!runs.length" @click="runs = []">Clear history</Button>
      </div>
      <div v-if="!runs.length" class="empty">No completed runs yet.</div>
      <button
        v-for="(item, i) in runs"
        :key="i"
        class="run"
        :disabled="busy"
        @click="restore(item)"
      >
        <div>
          <small>{{ item.time }} · {{ item.output.count }} tokens</small
          ><b>{{ item.options.prompt }}</b>
          <p>{{ item.output.text }}</p>
        </div>
        <ArrowRight />
      </button>
    </section>
    <section v-else-if="page === 'metrics'" class="panel overview">
      <div class="row">
        <h2><Activity />Engine metrics</h2>
        <Button v-if="server?.public_demo" variant="outline" @click="refresh">Refresh</Button>
        <a class="docs" href="/metrics" target="_blank" rel="noopener"
          >Prometheus<ArrowUpRight
        /></a>
      </div>
      <div v-if="online" class="gridmetrics">
        <div v-for="[name, val] in metrics" :key="name">
          <small>{{ name }}</small><b>{{ val }}</b>
        </div>
      </div>
      <p v-else class="empty">{{ online === false ? 'Reconnect to load engine metrics.' : 'Loading engine metrics…' }}</p>
    </section>
    <Scheduler v-else-if="page === 'scheduler'" :server="server" :online="online" @refresh="refresh" />
    <Architecture v-else-if="page === 'architecture'" />
    <Guide v-else-if="page === 'documentation'" />
    <Benchmarks
      v-else
      :online="online"
      :public-demo="server?.public_demo"
      :device="server?.device"
    />
  </main>
</template>
