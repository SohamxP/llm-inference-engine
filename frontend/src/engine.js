import { ref, onMounted, onUnmounted } from 'vue'

async function get(path) {
  const response = await fetch(path)
  if (!response.ok) throw Error('Engine unavailable')
  return response.json()
}

export function useEngine() {
  const server = ref(null)
  const online = ref(null)
  let timer
  async function refresh() {
    try {
      const [info, health, cache] = await Promise.all(['/engine', '/health', '/cache'].map(get))
      server.value = { ...info, ...health, cache }
      online.value = true
    } catch {
      online.value = false
    }
  }
  onMounted(() => {
    refresh()
    timer = setInterval(refresh, 4000)
  })
  onUnmounted(() => clearInterval(timer))
  return { server, online, refresh }
}

export async function complete(options, signal, update) {
  const start = performance.now()
  const response = await fetch('/generate?stream_text=true', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(options),
    signal,
  })
  if (!response.ok) {
    const detail = (await response.json().catch(() => ({}))).detail
    throw Error(
      typeof detail === 'string'
        ? detail
        : 'Request failed (' + response.status + '). Check the input and retry.',
    )
  }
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
      for (const line of lines) {
        if (!line.trim()) continue
        const event = JSON.parse(line)
        if (event.error) throw Error(event.error)
        const elapsed = performance.now() - start
        first ??= elapsed
        count++
        update({ text: event.text, count, first, elapsed, reason: event.finish_reason })
        if (event.finish_reason) return
      }
    }
  } finally {
    reader.releaseLock()
  }
}
