// The GPU can be warming up, and a browser can lose an otherwise healthy
// response during transfer. Keep retries bounded and cancellation immediate.
function pause(ms, signal) {
  return new Promise((resolve, reject) => {
    signal.throwIfAborted();
    const timer = setTimeout(() => {
      signal.removeEventListener('abort', cancel);
      resolve();
    }, ms);
    function cancel() {
      clearTimeout(timer);
      reject(signal.reason);
    }
    signal.addEventListener('abort', cancel, { once: true });
  });
}

export async function fetchWaveform(url, params, download, signal, notify, sleep = pause) {
  const body = JSON.stringify(params);
  const deadline = performance.now() + 150000;
  let failures = 0;
  let throttled = false;
  while (performance.now() < deadline) {
    signal.throwIfAborted();
    const attempt = new AbortController();
    const abort = () => attempt.abort();
    signal.addEventListener('abort', abort, { once: true });
    const timeout = setTimeout(abort, Math.min(55000, deadline - performance.now()));
    let status, delay;
    try {
      const result = await fetch(url, {
        method: 'POST',
        credentials: 'omit',
        headers: { 'Content-Type': 'application/json' },
        body,
        signal: attempt.signal,
      });
      if (result.ok) {
        if (download) {
          const blob = await result.blob();
          if (blob.size && blob.type.includes('octet-stream')) return { blob };
        } else {
          const data = await result.json();
          if (data.source === params.source && data.full && data.inspiral && data.merger && data.spectrum)
            return { data };
        }
        return { error: 'invalidResponse' };
      }
      if (result.status === 429) {
        if (throttled) return { error: 'limit' };
        throttled = true;
        status = 'cooldown';
        delay = 61000;
      } else if (result.status === 503) {
        const info = await result.json().catch(() => ({}));
        if (info.error === 'busy' || info.error === 'warming') {
          status = info.error;
          delay = 5500;
        }
      } else if (result.status < 500 && result.status !== 408) {
        return { error: result.status === 400 ? 'invalid' : 'offline' };
      }
    } catch (err) {
      signal.throwIfAborted();
      if (!(err instanceof TypeError || err instanceof SyntaxError || attempt.signal.aborted)) throw err;
    } finally {
      clearTimeout(timeout);
      signal.removeEventListener('abort', abort);
    }
    signal.throwIfAborted();
    if (!status) {
      if (failures >= 3) return { error: 'offline' };
      status = 'reconnecting';
      delay = [1500, 3500, 7000][failures++];
    } else if (status !== 'cooldown') {
      failures = 0;
    }
    if (performance.now() + delay >= deadline)
      return { error: status === 'cooldown' ? 'limit' : 'timeout' };
    notify(status);
    await sleep(delay, signal);
    signal.throwIfAborted();
    notify(download ? 'preparing' : 'loading');
  }
  return { error: 'timeout' };
}
