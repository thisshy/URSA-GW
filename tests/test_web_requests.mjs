import { test } from 'node:test';
import assert from 'node:assert/strict';
import { fetchWaveform } from '../docs/generate/request.js';

const params = { source: 'BNS', mass: 2.795 };
const data = { source: 'BNS', full: {}, inspiral: [], merger: [], spectrum: [] };

function scenario(t, responses, download = false) {
  const waits = [], states = [];
  t.mock.method(globalThis, 'fetch', async (_, options) => {
    assert.deepEqual(JSON.parse(options.body), params);
    const result = responses.shift();
    if (result instanceof Error) throw result;
    return result;
  });
  const done = fetchWaveform('/test', params, download, new AbortController().signal,
    (status) => states.push(status), async (delay) => waits.push(delay));
  return { done, waits, states };
}

test('warming, interrupted TLS connection and interrupted body recover', async (t) => {
  const { done, states } = scenario(t, [
    Response.json({ error: 'warming' }, { status: 503 }),
    new TypeError('network'),
    new Response('{"incomplete"'),
    Response.json(data),
  ]);
  assert.deepEqual(await done, { data });
  assert.deepEqual(states, ['warming', 'loading', 'reconnecting', 'loading', 'reconnecting', 'loading']);
});

test('a non-JSON gateway error and busy GPU recover during download', async (t) => {
  const { done, waits } = scenario(t, [
    new Response('unavailable', { status: 502 }),
    Response.json({ error: 'busy' }, { status: 503 }),
    new Response('PK', { headers: { 'Content-Type': 'application/octet-stream' } }),
  ], true);
  assert.equal((await done).blob.size, 2);
  assert.deepEqual(waits, [1500, 5500]);
});

test('a rejected input is not retried', async (t) => {
  const { done, waits } = scenario(t, [new Response(null, { status: 400 })]);
  assert.deepEqual(await done, { error: 'invalid' });
  assert.deepEqual(waits, []);
});

test('transient retries are bounded', async (t) => {
  const { done, waits } = scenario(t, Array(4).fill(new TypeError('disconnected')));
  assert.deepEqual(await done, { error: 'offline' });
  assert.equal(waits.length, 3);
});

test('respect the rolling minute limit', async (t) => {
  const { done, waits } = scenario(t, [new Response(null, { status: 429 }), Response.json(data)]);
  assert.deepEqual(await done, { data });
  assert.deepEqual(waits, [61000]);
});

test('cancelling during a retry delay never starts another request', async (t) => {
  const c = new AbortController();
  const network = t.mock.method(globalThis, 'fetch', async () => { throw new TypeError('network'); });
  const result = fetchWaveform('/test', params, false, c.signal, () => queueMicrotask(() => c.abort()));
  await assert.rejects(result, { name: 'AbortError' });
  assert.equal(network.mock.callCount(), 1);
});
