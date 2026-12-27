"""Local launcher and same-origin HTTP/WebSocket gateway for Streamlit and tiles."""
import argparse
import asyncio
from contextlib import suppress
import os
from pathlib import Path
from urllib.parse import urlsplit
import socket
import subprocess
import sys

from aiohttp import ClientError, ClientSession, ClientTimeout, WSMsgType, web

from .core import ROOT, STAGE
from .assets import verify_assets
from .tiles import tile

STRIP = {"host", "connection", "upgrade", "transfer-encoding", "keep-alive", "proxy-authenticate",
         "proxy-authorization", "te", "trailer", "content-length"}


def port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def lifecycle(app):
    args = app["settings"]
    env = dict(os.environ, GOLBASI_RUNTIME=str(args.runtime.resolve()),
               GOLBASI_ASSETS=str(args.assets), GOLBASI_MODE="public")
    process = subprocess.Popen([sys.executable, "-m", "streamlit", "run", str(STAGE/"app.py"),
                                "--server.address", "127.0.0.1", "--server.port", str(app["internal"]),
                                "--server.headless", "true", "--browser.gatherUsageStats", "false",
                                "--server.maxUploadSize", "2", "--server.fileWatcherType", "none",
                                "--server.enableCORS", "true", "--server.corsAllowedOrigins", ",".join(app["origins"]), "--server.enableXsrfProtection", "true"],
                               env=env, cwd=STAGE, start_new_session=True)
    async with ClientSession(auto_decompress=False, timeout=ClientTimeout(total=60)) as client:
        app["client"] = client
        try:
            for _ in range(90):
                if process.poll() is not None:
                    raise RuntimeError("Streamlit stopped during startup.")
                try:
                    async with client.get(f"http://127.0.0.1:{app['internal']}/_stcore/health") as response:
                        if response.ok:
                            break
                except ClientError:
                    pass
                await asyncio.sleep(.35)
            else:
                raise RuntimeError("Streamlit never became ready.")
            yield
        finally:
            with suppress(ProcessLookupError):
                process.terminate()
            try:
                await asyncio.to_thread(process.wait, 8)
            except subprocess.TimeoutExpired:
                process.kill()
                await asyncio.to_thread(process.wait)


async def png(request):
    r = request.match_info
    try:
        async with request.app["tile_slots"]:
            data = await asyncio.to_thread(tile, request.app["settings"].runtime,
                                           *(r[k] for k in ("version","scenario","kind","mode","classification")),
                                           *(int(r[k]) for k in ("z","x","y")))
    except (ValueError, OSError):
        raise web.HTTPNotFound()
    return web.Response(body=data, content_type="image/png", headers={"Cache-Control":"private, max-age=86400"})


async def proxy(request):
    if request.path.startswith(("/_stcore/agent","/_stcore/upload_file")):
        raise web.HTTPNotFound()
    origin = f"http://127.0.0.1:{request.app['internal']}"
    target = origin + request.rel_url.raw_path_qs
    client = request.app["client"]
    headers = {k: v for k, v in request.headers.items() if k.lower() not in STRIP}
    headers["Host"] = request.host
    if request.headers.get("Upgrade","").lower() == "websocket":
        protocols = tuple(x.strip() for x in request.headers.get("Sec-WebSocket-Protocol","").split(",") if x.strip())
        clean = {k:v for k,v in headers.items() if not k.lower().startswith("sec-websocket")}
        async with client.ws_connect(target, headers=clean, protocols=protocols, max_msg_size=24*1024*1024) as upstream:
            down = web.WebSocketResponse(protocols=(upstream.protocol,) if upstream.protocol else (),
                                         max_msg_size=24*1024*1024)
            await down.prepare(request)
            async def copy(a,b):
                async for msg in a:
                    if msg.type == WSMsgType.TEXT:
                        await b.send_str(msg.data)
                    elif msg.type == WSMsgType.BINARY:
                        await b.send_bytes(msg.data)
            tasks = [asyncio.create_task(copy(down, upstream)), asyncio.create_task(copy(upstream, down))]
            _, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in pending:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await down.close()
            return down
    async with client.request(request.method, target, headers=headers, data=await request.read(),
                              allow_redirects=False) as response:
        out = web.StreamResponse(status=response.status)
        for k, v in response.headers.items():
            if k.lower() not in STRIP:
                out.headers.add(k, v)
        await out.prepare(request)
        with suppress(ConnectionResetError):
            async for block in response.content.iter_chunked(65536):
                await out.write(block)
            await out.write_eof()
        return out


@web.middleware
async def local_origin(request, handler):
    if request.host not in request.app["hosts"]:
        if request.path != "/healthz":
            raise web.HTTPForbidden(text="Invalid app host.")
    origin = request.headers.get("Origin")
    if origin is not None and origin not in request.app["origins"]:
        raise web.HTTPForbidden(text="Invalid app origin.")
    return await handler(request)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--runtime", type=Path, default=ROOT/"runtime")
    p.add_argument("--assets", type=Path, default=ROOT/"runtime-assets")
    p.add_argument("--bind",choices=("127.0.0.1","0.0.0.0"),default="127.0.0.1")
    p.add_argument("--browser-origin", help="Explicit HTTPS origin for a future authorized reverse proxy.")
    args = p.parse_args()
    args.runtime = args.runtime.resolve()
    if args.runtime == ROOT or args.runtime == args.assets.resolve():
        p.error("Use a separate empty or dedicated runtime path.")
    args.assets=args.assets.resolve()
    pin=os.environ.get("GOLBASI_ASSET_MANIFEST_SHA256")
    if args.bind=="0.0.0.0" and (not args.browser_origin or not pin):
        p.error("Public binding requires exact HTTPS origin and a trusted asset manifest SHA-256.")
    try:
        verify_assets(args.assets,pin)
    except (ValueError,OSError,KeyError,TypeError) as exc:
        p.error(str(exc))
    # Check before starting the internal Streamlit child for clearer local startup errors.
    with socket.socket() as probe:
        try: probe.bind((args.bind,args.port))
        except OSError as exc: p.error(f"Cannot listen on {args.bind}:{args.port}: {exc.strerror}")
    from . import tiles
    tiles.HANDOVER=args.assets
    tiles.STEP6=args.assets/"maps"
    args.runtime.mkdir(mode=0o700, parents=True, exist_ok=True)
    app = web.Application(client_max_size=3*1024*1024,middlewares=[local_origin])
    origins = [f"http://127.0.0.1:{args.port}", f"http://localhost:{args.port}"]
    if args.browser_origin:
        parsed = urlsplit(args.browser_origin)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.path or parsed.query or parsed.fragment:
            p.error("The browser origin must be an exact HTTPS origin.")
        origins.append(args.browser_origin)
    app["origins"], app["hosts"] = origins, {urlsplit(origin).netloc for origin in origins}
    app["settings"], app["internal"], app["tile_slots"] = args, port(), asyncio.Semaphore(4)
    app.cleanup_ctx.append(lifecycle)
    app.router.add_get("/healthz", lambda request: web.Response(text="ok"))
    app.router.add_static("/geo/assets/", STAGE/"webgis/assets")
    app.router.add_get("/geo/tiles/{version}/{scenario}/{kind}/{mode}/{classification}/{z}/{x}/{y}.png", png)
    app.router.add_route("*", "/{tail:.*}", proxy)
    web.run_app(app, host=args.bind, port=args.port, print=lambda msg: print(msg, flush=True))


if __name__ == "__main__":
    main()
