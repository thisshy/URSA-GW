"""HTTP boundary for the URSA-GW demo. Run behind a dedicated trusted proxy."""

import asyncio
import gzip
import ipaddress
import json
import logging
import os
import time
from collections import OrderedDict, deque
from pathlib import Path

from aiohttp import web
from domain import LENGTH, encode

SOCKET = Path(os.getenv("URSA_SOCKET", "socket/model.sock"))
PUBLIC_HOST = os.getenv("URSA_HOST", "")
ORIGIN = os.getenv("URSA_ORIGIN", "https://thisshy.github.io")
LIMIT = 4096
ROUTES = {"/v1/generate", "/v1/download"}
clients = OrderedDict()
total = deque()
in_flight = False


def admit(address, now):
    ip = ipaddress.ip_address(address)
    key = int(ip) if ip.version == 4 else int(ip) >> 64
    window = clients.setdefault(key, deque())
    clients.move_to_end(key)
    while len(clients) > 4096:
        clients.popitem(last=False)
    for history in (window, total):
        while history and now - history[0] >= 60:
            history.popleft()
    if len(window) >= 12 or len(total) >= 48:
        return False
    window.append(now)
    total.append(now)
    return True


def fail(code, status=400, retry=0):
    headers = {"Retry-After": str(retry)} if retry else {}
    return web.json_response({"error": code}, status=status, headers=headers)


async def send(packet):
    reader, writer = await asyncio.open_unix_connection(SOCKET)
    try:
        writer.write(packet)
        await writer.drain()
        (n,) = LENGTH.unpack(await reader.readexactly(LENGTH.size))
        # Bounded separately from the 4 KiB input. An NPZ includes three
        # unquantized float64 time series of up to ~1.09 million samples.
        download = bool(packet[1] & 2)
        if not 1 <= n <= (28 if download else 6) * 1024 * 1024:
            raise OSError("worker length")
        return await reader.readexactly(n)
    finally:
        writer.close()


def unique(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("request")
    return result


async def handle(req):
    global in_flight
    if req.query_string or req.raw_path != req.path:
        return fail("route", 404)
    if req.method == "GET" and req.path == "/v1/health":
        return web.json_response({"available": SOCKET.is_socket(), "version": "2.3.1"})
    if req.path not in ROUTES:
        return fail("route", 404)
    if req.method == "OPTIONS":
        return web.Response(
            status=204,
            headers={
                "Access-Control-Allow-Methods": "POST",
                "Access-Control-Allow-Headers": "Content-Type",
                "Access-Control-Max-Age": "3600",
            },
        )
    if req.method != "POST":
        return fail("method", 405)
    if req.content_type != "application/json" or "Content-Encoding" in req.headers:
        return fail("format", 415)
    if req.content_length is None or req.content_length > LIMIT:
        return fail("size", 413)
    try:
        addr = req.headers.get("CF-Connecting-IP") if PUBLIC_HOST else req.remote
        if not addr or not admit(addr, time.monotonic()):
            return fail("limit", 429, 10)
        body = json.loads(
            (await asyncio.wait_for(req.read(), 5)).decode(), object_pairs_hook=unique
        )
        packet = encode(body, req.path == "/v1/download")
    except (ValueError, TypeError, OverflowError, RecursionError, TimeoutError):
        return fail("invalid")
    if in_flight:
        return fail("busy", 503, 2)
    in_flight = True
    try:
        data = await asyncio.wait_for(send(packet), 45)
    except (OSError, TimeoutError, asyncio.IncompleteReadError):
        return fail("offline", 503)
    finally:
        in_flight = False
    if data in (b"warming", b"busy"):
        return fail(data.decode(), 503, 12 if data == b"warming" else 2)
    if data == b"invalid":
        return fail("invalid")
    if data.startswith(b"PK") and req.path == "/v1/download":
        return web.Response(
            body=data,
            content_type="application/octet-stream",
            headers={"Content-Disposition": 'attachment; filename="URSA-GW.npz"'},
        )
    if not data.startswith(b"{") or req.path != "/v1/generate":
        return fail("offline", 503)
    if "gzip" in req.headers.get("Accept-Encoding", ""):
        return web.Response(
            body=gzip.compress(data, compresslevel=2),
            content_type="application/json",
            headers={"Content-Encoding": "gzip"},
        )
    return web.Response(body=data, content_type="application/json")


@web.middleware
async def boundary(req, handler):
    origin = req.headers.get("Origin")
    if PUBLIC_HOST and req.host != PUBLIC_HOST:
        return fail("host", 403)
    if origin and origin != ORIGIN:
        return fail("origin", 403)
    try:
        result = await handler(req)
    except web.HTTPException as exc:
        result = fail("request", exc.status)
    except Exception:
        logging.getLogger(__name__).exception("Request failed")
        result = fail("offline", 503)
    result.headers.update(
        {
            "Cache-Control": "no-store",
            "Access-Control-Allow-Origin": ORIGIN,
            "Vary": "Origin, Accept-Encoding",
            "X-Content-Type-Options": "nosniff",
            "Content-Security-Policy": "default-src 'none'; frame-ancestors 'none'",
            "Referrer-Policy": "no-referrer",
            "Server": "URSA-GW",
        }
    )
    return result


def app():
    service = web.Application(
        client_max_size=LIMIT,
        middlewares=[boundary],
        handler_args={"auto_decompress": False, "max_headers": 64},
    )
    service.router.add_route("*", "/{rest:.*}", handle)
    return service


if __name__ == "__main__":
    web.run_app(app(), host="127.0.0.1", port=18741, access_log=None, keepalive_timeout=10)
