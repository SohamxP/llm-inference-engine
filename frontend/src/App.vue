<script setup>
import { computed, ref, watch, onMounted, onUnmounted } from 'vue'
import { Button, Dropdown, Tooltip, Badge } from 'frappe-ui'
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
  Sparkles,
  ArrowRight,
} from '@lucide/vue'
import Benchmarks from './Benchmarks.vue'
import { complete, useEngine } from './engine'

const page = ref(0)
const { server, online, refresh } = useEngine(page)
const tabs = [
  ['Playground', SquareTerminal],
  ['History', History],
  ['Metrics', Activity],
  ['Benchmarks', ChartNoAxesColumn],
]
const examples = [
  ['Artificial intelligence', 'The future of artificial intelligence is'],
  ['Space exploration', 'The first human colony on Mars was'],
  ['Creative writing', 'At midnight, the old lighthouse began to'],
  ['Technology', 'The invention of the internet changed'],
]
const prompt = ref(examples[0][1])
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
watch(
  prompt,
  () => {
    result.value = null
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
        settings.value.seed >= 0 &&
        settings.value.seed < 2 ** 32)),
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
  const timer = setTimeout(() => (slow.value = true), 3000)
  copied.value = false
  result.value = null
  error.value = ''
  try {
    await complete(options, controller.signal, (value) => {
      result.value = value
    })
    runs.value.unshift({ options, output: result.value, time: new Date().toLocaleTimeString() })
    runs.value.length = Math.min(runs.value.length, 50)
  } catch (e) {
    if (controller.signal.aborted) {
      if (result.value) result.value.reason = 'stopped'
      else error.value = 'Generation stopped.'
    } else error.value = e.message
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
  error.value = ''
  page.value = 0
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
  if ((e.metaKey || e.ctrlKey) && e.key === 'Enter' && !page.value) {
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
    [Hash, 'Tokens', r?.count],
    [Timer, 'First token', r && Math.round(r.first) + ' ms'],
    [Zap, 'Throughput', r && ((1000 * r.count) / r.elapsed).toFixed(1) + ' tok/s'],
    [Clock3, 'Total time', r && (r.elapsed / 1000).toFixed(2) + ' s'],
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
  <header>
    <div class="wrap bar">
      <div class="brand"><img src="/mark.svg" alt="" width="33" height="33" />Inference Lab</div>
      <nav>
        <button
          v-for="([title, icon], i) in tabs"
          :key="title"
          :class="{ selected: page === i }"
          @click="page = i"
        >
          <component :is="icon" />{{ title }}
        </button>
      </nav>
      <Button v-if="online === false" variant="outline" @click="refresh">Reconnect</Button>
      <div class="connection">
        <i :class="{ up: online }" />{{
          online === null ? 'Connecting' : online ? 'Engine online' : 'Offline'
        }}
      </div>
      <a class="docs" href="/docs" target="_blank" rel="noopener"
        ><BookOpen />API docs<ArrowUpRight
      /></a>
    </div>
  </header>
  <main class="wrap">
    <div class="intro">
      <svg class="wave" viewBox="0 0 700 140" preserveAspectRatio="none" aria-hidden="true">
        <path
          v-for="n in 35"
          :key="n"
          :d="
            'M0 85 C135 ' +
            (135 - n * 3) +
            ' 160 ' +
            (n * 4 - 44) +
            ' 298 ' +
            (56 + n * 1.8) +
            ' S470 ' +
            (n * 4 - 52) +
            ' 565 ' +
            (36 + n * 2) +
            ' S680 105 740 28'
          "
        />
      </svg>
      <h1>{{ tabs[page][0] }}</h1>
      <p>
        {{
          [
            'Experiment with prompts and generation parameters.',
            'Your last 50 completed runs in this tab. Reloading clears history.',
            server?.public_demo
              ? 'Engine statistics at last refresh.'
              : 'Live engine statistics, refreshed while this tab is visible.',
            server?.public_demo
              ? 'Compare recorded results from an Apple M4.'
              : 'Compare recorded results or run a live test.',
          ][page]
        }}
      </p>
    </div>
    <p v-if="server?.public_demo && page === 0" class="demo-note">
      Public demo · Shared quota of 24 requests per minute. Avoid sensitive prompts. The first
      request may take a few seconds.
    </p>
    <div v-if="page === 0" class="workspace">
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
          <Button v-if="busy" variant="solid" theme="red" class="go" @click="controller.abort()"
            ><template #prefix><Square fill="currentColor" /></template>Stop</Button
          >
          <Button
            v-else
            aria-label="Generate"
            variant="solid"
            theme="blue"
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
          <Badge v-if="busy" theme="blue" label="Generating" />
          <Badge
            v-else-if="result?.reason"
            :label="
              result.reason === 'length'
                ? 'Token limit'
                : result.reason === 'eos'
                  ? 'End of sequence'
                  : 'Stopped'
            "
          />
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
            <div class="stars"><Sparkles /></div>
            {{
              busy
                ? slow
                  ? 'Still waiting. The server may be starting or busy…'
                  : 'Waiting for first token…'
                : 'Generated text will appear here'
            }}
          </div>
        </div>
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
            <b>{{ server?.model || 'DistilGPT2' }}</b><small>{{
              server ? Math.round(server.parameters / 1e6) + 'M parameters' : 'Local model'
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
    <section v-else-if="page === 1" class="panel overview">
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
    <section v-else-if="page === 2" class="panel overview">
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
      <p v-else class="empty">Waiting for the engine…</p>
    </section>
    <Benchmarks
      v-else
      :online="online"
      :public-demo="server?.public_demo"
      :device="server?.device"
    />
  </main>
</template>
