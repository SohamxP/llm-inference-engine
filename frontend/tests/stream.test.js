import assert from 'node:assert/strict'
import test from 'node:test'
import { complete } from '../src/engine.js'

test('honors the shared quota without retrying', async (t) => {
  const request = t.mock.method(
    globalThis,
    'fetch',
    async () => new Response(null, { status: 429, headers: { 'Retry-After': '14' } }),
  )
  await assert.rejects(
    complete({}, undefined, () => {}),
    /Retry in 14 seconds/,
  )
  assert.equal(request.mock.callCount(), 1)
})

test('distinguishes capacity errors from invalid input', async (t) => {
  t.mock.method(globalThis, 'fetch', async () => new Response(null, { status: 503 }))
  await assert.rejects(
    complete({}, undefined, () => {}),
    /engine is busy/,
  )
})

test('counts complete events across chunk boundaries and keeps first-token time', async (t) => {
  const bytes = new TextEncoder().encode(
    '{"token_id":1,"text":"a","finish_reason":null}\n{"token_id":2,"text":"a🌍","finish_reason":"length"}\n',
  )
  const stream = new ReadableStream({
    start(controller) {
      for (const byte of bytes) controller.enqueue(Uint8Array.of(byte))
      controller.close()
    },
  })
  t.mock.method(globalThis, 'fetch', async () => new Response(stream))
  const events = []
  await complete({}, undefined, (event) => events.push(event))
  assert.deepEqual(
    events.map((event) => event.text),
    ['a', 'a🌍'],
  )
  assert.equal(events[1].count, 2)
  assert.equal(events[0].first, events[1].first)
  assert.ok(events[1].elapsed >= events[0].first)
})

test('keeps partial output and rejects a truncated stream', async (t) => {
  const partial = '{"token_id":1,"text":"a","finish_reason":null}\n'
  t.mock.method(globalThis, 'fetch', async () => new Response(partial))
  const events = []
  await assert.rejects(complete({}, undefined, e => events.push(e)), /ended before completion/)
  assert.equal(events.length, 1)
  assert.equal(events[0].text, 'a')
})

test('rejects a non-token record before updating metrics', async (t) => {
  t.mock.method(globalThis, 'fetch', async () => new Response('{}\n'))
  await assert.rejects(complete({}, undefined, () => assert.fail()), /invalid token event/)
})
