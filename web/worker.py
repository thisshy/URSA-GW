"""Local GPU worker. No HTTP parser, network listener or user-selected paths."""

import asyncio
import gc
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from domain import EXAMPLES, LENGTH, PACKET, REMNANT, decode
from signals import package, windows

from ursa_gw import WaveformGenerator, scale_bbh_modes

MODEL_ROOT = Path(os.getenv("URSA_MODELS", "models"))
SOCKET = Path(os.getenv("URSA_SOCKET", "socket/model.sock"))
IDLE = int(os.getenv("URSA_IDLE_SECONDS", "1800"))
POOL = ThreadPoolExecutor(max_workers=1)
models = {}
loading = {}
failures = {}
last_request = time.monotonic()
busy = False


def predict(model, source, v):
    mass, q, e, *spins, a, b, d, inc, phi, psi, z = v
    p = np.array([q, e, *spins, 60 if source == "BBH" else mass, a, b])
    angles = np.deg2rad([inc, phi, psi])
    start = time.perf_counter()
    if source == "BBH":
        out = scale_bbh_modes(
            model.modes(p),
            model.signed_frequency_hz,
            p,
            source_mass_msun=mass / (1 + z),
            redshift=z,
            inclination=angles[0],
            azimuth=angles[1],
            polarization=angles[2],
            luminosity_distance_mpc=d,
        )
        f, h = out.positive_frequency_hz, out.polarizations
    else:
        h = model.predict(p, *angles, luminosity_distance_mpc=d)
        f = model.frequency_hz
    elapsed = (time.perf_counter() - start) * 1000
    if not np.isfinite(h).all() or not np.any(h):
        raise ValueError("numerical range")
    return p, f, h, elapsed


def load_model(key):
    source, pm = key
    print("Loading", source, pm, flush=True)
    start = time.monotonic()
    if torch.cuda.mem_get_info()[0] < 9 * 1024**3:
        raise RuntimeError("Insufficient free GPU memory")
    model = WaveformGenerator(MODEL_ROOT / source, device="cuda", postmerger=pm)
    sample = REMNANT if pm else EXAMPLES[source]
    for _ in range(2):
        p, f, h, ms = predict(model, source, sample)
    # Build the FFT plan on the same thread and CUDA stream used for requests.
    windows(source, pm, sample, p, f, h, use_cuda=True)
    print(
        "Ready",
        key,
        h.shape,
        round(time.monotonic() - start, 2),
        "s, warm",
        round(ms, 2),
        "ms",
        flush=True,
    )
    return model


def compute(key, row, download):
    return package(*key, row, *predict(models[key], key[0], row), download, use_cuda=True)


def unload():
    models.clear()
    gc.collect()
    torch.cuda.empty_cache()
    print("Released model cache", flush=True)


async def prepare(key):
    try:
        models[key] = await asyncio.get_running_loop().run_in_executor(POOL, load_model, key)
        failures.pop(key, None)
    except Exception:
        logging.getLogger(__name__).exception("Waveform worker error")
        failures[key] = time.monotonic() + 90
    finally:
        loading.pop(key, None)


def start_load(key):
    if key not in loading:
        loading[key] = asyncio.create_task(prepare(key))
    return loading[key]


async def generate(message):
    global busy, last_request
    src, row, pm, download = decode(message)
    key = (src, pm)
    last_request = time.monotonic()
    if key not in models:
        if failures.get(key, 0) > last_request:
            return b"offline"
        # Give short loads a chance to finish without a second HTTP request.
        # Longer loads continue even if this client disconnects.
        task = start_load(key)
        done, _ = await asyncio.wait({task}, timeout=8)
        if not done:
            return b"warming"
        if key not in models:
            return b"offline"
    if busy or loading:
        return b"busy"
    busy = True
    try:
        return await asyncio.get_running_loop().run_in_executor(POOL, compute, key, row, download)
    except (ValueError, FloatingPointError):
        logging.getLogger(__name__).exception("Waveform worker error")
        return b"invalid"
    except Exception:
        logging.getLogger(__name__).exception("Waveform worker error")
        return b"offline"
    finally:
        last_request = time.monotonic()
        busy = False


async def connection(reader, writer):
    try:
        packet = await asyncio.wait_for(reader.readexactly(PACKET.size), 3)
        data = await generate(packet)
        writer.write(LENGTH.pack(len(data)) + data)
        await writer.drain()
    except (ConnectionError, asyncio.IncompleteReadError, TimeoutError, ValueError):
        pass
    finally:
        writer.close()


async def serve():
    SOCKET.parent.mkdir(exist_ok=True)
    if SOCKET.is_socket():
        SOCKET.unlink()
    gate = await asyncio.start_unix_server(connection, SOCKET, limit=1024)
    async with gate:
        if os.getenv("URSA_PREWARM") == "1":
            for key in (("BBH", False), ("BNS", False), ("NSBH", False), ("BNS", True)):
                if key not in models and failures.get(key, 0) <= time.monotonic():
                    await start_load(key)
        while True:
            await asyncio.sleep(15)
            if IDLE > 0 and models and not busy and not loading and time.monotonic() - last_request > IDLE:
                unload()


if __name__ == "__main__":
    os.umask(0o077)
    asyncio.run(serve())
