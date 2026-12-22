import { ref, onMounted, onUnmounted, watch } from 'vue'

async function get(path) {
  const response = await fetch(path, { signal: AbortSignal.timeout(15000) })
  if (!response.ok) throw Error('Engine unavailable')
  return response.json()
}

export function useEngine(page) {
  const server = ref(null)
  const online = ref(null)
  let timer
  let pending = false
  async function refresh() {
    if (pending || document.hidden) return
    pending = true
    try {
      const [info, health, cache] = await Promise.all(['/engine', '/health', '/cache'].map(get))
      if (info.public_demo) clearInterval(timer)
      server.value = { ...info, ...health, cache }
      online.value = true
    } catch {
      server.value = null
      online.value = false
    } finally {
      pending = false
    }
  }
  function poll() {
    clearInterval(timer)
    if (document.hidden) return
    refresh()
    if (page.value === 'metrics' && !server.value?.public_demo) timer = setInterval(refresh, 4000)
  }
  watch(page, poll)
  onMounted(() => {
    poll()
    document.addEventListener('visibilitychange', poll)
    window.addEventListener('online', refresh)
  })
  onUnmounted(() => {
    clearInterval(timer)
    document.removeEventListener('visibilitychange', poll)
    window.removeEventListener('online', refresh)
  })
  return { server, online, refresh }
}

export async function complete(options, signal, update) {
  const start = performance.now()
  const deadline = AbortSignal.timeout(90000)
  const requestSignal = signal ? AbortSignal.any([signal, deadline]) : deadline
  const response = await fetch('/generate?stream_text=true', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(options),
    signal: requestSignal,
  })
  if (!response.ok) {
    if (response.status === 429) {
      const seconds = Number(response.headers.get('Retry-After')) || 60
      throw Error('Shared demo limit reached. Retry in ' + seconds + ' seconds.')
    }
    if (response.status === 503) throw Error('The engine is busy. Please retry shortly.')
    const detail = (await response.json().catch(() => ({}))).detail
    throw Error(
      typeof detail === 'string'
        ? detail
        : 'Request failed (' + response.status + '). Check the input and retry.',
    )
  }
  if (!response.body) throw Error('The engine returned an empty response.')
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader()
  let buffer = '',
    count = 0,
    first
  try {
    while (true) {
      const { value, done } = await reader.read()
      if (done) throw Error('The stream ended before completion.')
      const lines = (buffer + value).split('\n')
      buffer = lines.pop()
      const elapsed = performance.now() - start
      for (const line of lines) {
        if (!line.trim()) continue
        const event = JSON.parse(line)
        if (event.error) throw Error(event.error)
        if (!Number.isInteger(event.token_id) || typeof event.text !== 'string' ||
            ![null, 'length', 'eos'].includes(event.finish_reason)) {
          throw Error('The engine returned an invalid token event.')
        }
        first ??= elapsed
        count++
        update({ text: event.text, count, first, elapsed, reason: event.finish_reason })
        if (event.finish_reason) return
      }
    }
  } finally {
    await reader.cancel().catch(() => {})
    reader.releaseLock()
  }
}
