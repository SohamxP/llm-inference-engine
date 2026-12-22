// A row contains observations with the same unit, workload and timing boundary.
const row = (label, values) => ({ label, values })
const view = (name, unit, detail, rows) => ({ name, unit, detail, rows })
const unique = values => [...new Set(values)]
export function median(values) {
  const sorted = [...values].sort((a, b) => a - b)
  const mid = Math.floor(sorted.length / 2)
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2
}
function groups(samples, label, value) {
  return unique(samples.map(label)).map(key =>
    row(key, samples.filter(s => label(s) === key).flatMap(value)))
}

function cache(d) {
  return unique(d.samples.map(s => s.prompt_tokens)).flatMap(n => [
    ['Generation time', 'total_ms', 'ms'], ['First token', 'ttft_ms', 'ms'],
    ['Decode time per token', 'decode_ms_per_token', 'ms/token'],
    ['Output throughput', 'tokens_per_second', 'tok/s'],
  ].map(([label, key, unit]) => view(n + ' input tokens · ' + label, unit,
    'One prompt, 32 generated tokens. Device-synchronized generation excludes tokenization and HTTP. Decode time averages the 31 intervals after the first token.',
    groups(d.samples.filter(s => s.prompt_tokens === n), s => s.cached ? 'Cached' : 'Uncached', s => s[key]))))
}

function admission(d) {
  const modes = s => s.policy
  return [
    view('Completed requests', 'requests', '44 offered per trial, a 192-slot paged KV pool, disabled prefix cache and two scheduled cancellations. Each bar summarizes four trial counts. Admission and rejection change the completed population.',
      groups(d.samples, modes, s => s.requests.filter(r => r.outcome === 'complete').length)),
    view('Completion latency', 'ms', '44 offered per trial with a 192-slot paged pool. Each observation is one trial’s median over completed requests, from recorded submission to the last synchronized worker turn for that request. Includes waiting. Excludes HTTP. Completion counts vary by policy.',
      groups(d.samples, modes, s => {
        const end = new Map()
        for (const t of s.turns) for (const [id] of t.work) end.set(id, t.ms)
        return median(s.requests.filter(r => r.outcome === 'complete').map(r => end.get(r.id) - r.submitted_ms))
      })),
  ]
}

function storage(d) {
  return [view('Workload duration', 'ms',
    'One long row and twelve short arrivals. Wall time covers the whole turnover workload, excluding model loading and HTTP. One warm-up per mode. Page size: ' + d.block_size + ' tokens.',
    groups(d.samples, s => s.paged ? 'Paged KV' : 'Dense KV', s => s.total_ms))]
}

function gqa(d) {
  return [view('Workload duration', 'ms',
    'One long row and twelve short arrivals. Device-synchronized duration covers the full paged turnover workload with ' + d.kv_slots + ' KV slots. Both modes produce the same token IDs.',
    groups(d.samples, s => s.mode, s => s.total_ms))]
}

function reference(d) {
  return unique(d.samples.map(s => s.workload)).flatMap(shape => {
    const samples = d.samples.filter(s => s.workload === shape)
    const detail = 'Fixed-length greedy generation. ' + (shape === 'mixed_batch4'
      ? 'Input/output lengths: ' + d.workloads.mixed_batch4.map(pair => pair.join('/')).join(', ') + '. HF pads the batch and runs all rows to the longest output limit before trimming. '
      : '') + 'Device-synchronized, excluding loading, tokenization and HTTP.'
    return [
      view(shape + ' · Workload duration', 'ms', detail, groups(samples, s => s.mode, s => s.total_ms)),
      view(shape + ' · Request completion', 'ms', detail + ' Observations are individual request completions pooled across six trials.', groups(samples, s => s.mode, s => s.per_request_ms)),
      view(shape + ' · Output throughput', 'tok/s', detail + ' Requested output tokens divided by workload duration.', groups(samples, s => s.mode, s => 1000 * s.output_tokens / s.total_ms)),
    ]
  })
}

function load(d) {
  const stages = d.stages.map(s => s.summary)
  const label = s => s.target_rps + ' req/s offered'
  const protocol = d.workload.duration_s + '-second Poisson windows, paged continuous batching, prefix cache disabled. Input/output shapes: ' + d.workload.prompt_shapes.map(p => p.join('/')).join(', ') + '. '
  const slo = 'Good requests meet TTFT ≤ ' + d.slo.ttft_ms + ' ms and TPOT ≤ ' + d.slo.tpot_ms + ' ms. Rejections count against attainment. '
  const bound = d.saturation.first_failing_rps
  return [
    view('SLO goodput', 'req/s', protocol + slo + 'Good completions divided by the scheduled window. Passing requires at least 90% attainment and at most 5% rejections. ' + (bound ? 'First failing tested rate under the median-trial criterion: ' + bound + ' req/s.' : 'Only one rate tested.'), groups(stages, label, s => s.goodput_rps)),
    view('Output throughput', 'tok/s', protocol + 'Completed output tokens divided by the scheduled window, including requests that finish during drain.', groups(stages, label, s => s.output_tok_s)),
    view('Rejections', '%', protocol + 'Rejected requests divided by offered requests in each trial.', groups(stages, label, s => 100 * s.rejection_rate)),
    ...stages.map(s => view(label(s) + ' · Trial ' + s.trial + ' latency', 'ms',
      protocol + s.completed + ' completed of ' + s.offered + ' offered. Percentiles summarize completed requests. TTFT ends at the first event, TPOT averages subsequent event gaps, and end-to-end ends at stream close. All include client observation.',
      ['ttft_ms', 'tpot_ms', 'e2e_ms'].flatMap((key, i) => ['p50', 'p95', 'p99'].map(p =>
        row(['TTFT', 'TPOT', 'End to end'][i] + ' ' + p, [s[key][p]]))))),
  ]
}

function routing(d) {
  return ['ttft_ms', 'e2e_ms'].map((key, i) => view(['First-token p95', 'End-to-end p95'][i], 'ms',
    'Two CPU replicas with asymmetric background load. Foreground shapes are 16-in/8-out and 24-in/10-out. Offered rate is 3 req/s for six seconds with three 96-in/48-out background requests on replica 0. Each observation is the foreground HTTP p95 in one trial. Two trials per policy limit precision.',
    groups(d.stages, s => s.policy, s => s.summary[key].p95)))
}

/** @type {Array<[string, string, (report: any) => ReturnType<typeof view>[]]>} */
export const experiments = [
  ['KV caching', 'cache-m4-mps', cache],
  ['Batching and admission', 'admission-m4-mps', admission],
  ['Dense vs paged KV · MPS', 'paged-m4-mps', storage],
  ['Dense vs paged KV · CPU', 'paged-m4-cpu', storage],
  ['Grouped-query attention', 'paged-gqa-m4-mps', gqa],
  ['Hugging Face reference', 'reference-m4-mps', reference],
  ['Open-loop saturation', 'load-m4-mps', load],
  ['Sustained load', 'load-sustained-m4-mps', load],
  ['Replica routing', 'routing-m4-cpu', routing],
]
