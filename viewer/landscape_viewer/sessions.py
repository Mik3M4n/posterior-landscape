"""Anonymous sessions: ownership, heartbeat expiry, and deletion of temporary files."""
import asyncio, hashlib, json, os, secrets, shutil, time
from urllib.parse import urlsplit
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.exceptions import HTTPException
from .storage import ROOT, OWNER

COOKIE="landscape_session_v2"
TIMEOUT=int(os.environ.get("LANDSCAPE_SESSION_TIMEOUT_SECONDS","120"))
SECURE=os.environ.get("LANDSCAPE_SECURE_COOKIE","0")=="1"
sessions={}
stop_jobs=lambda folders: None


def expired(session):
    now=time.monotonic()
    return (now-session["seen"]>TIMEOUT or
            (session.get("left_at") is not None and now-session["left_at"]>10))


async def close(token):
    session=sessions.pop(token,None)
    if session is None: return
    folders=[p.parent for p in ROOT.glob("*/owner.json") if json.loads(p.read_text()).get("owner")==session["owner"]]
    for folder in folders: (folder/".closing").touch()
    current=asyncio.current_task()
    tasks=[task for task in session["tasks"] if task is not current and not task.done()]
    for task in tasks: task.cancel()
    if tasks:
        await asyncio.gather(*tasks,return_exceptions=True)
    await asyncio.to_thread(stop_jobs,folders)
    for folder in folders:
        await asyncio.to_thread(shutil.rmtree,folder,True)


async def sweep():
    while True:
        await asyncio.sleep(5)
        for token,session in list(sessions.items()):
            if expired(session): await close(token)


async def start(request: Request):
    data=await request.json();tab=str(data.get("tab",""))
    if len(tab)!=32 or any(c not in "0123456789abcdef" for c in tab):
        return JSONResponse({"detail":"Invalid tab identifier."},400)
    token=request.cookies.get(COOKIE);session=sessions.get(token)
    if session and expired(session):
        await close(token);session=None
    if session is None:
        if len(sessions)>=int(os.environ.get("LANDSCAPE_MAX_SESSIONS","30")):
            return JSONResponse({"detail":"All viewer sessions are occupied. Please try again shortly."},503)
        token=secrets.token_urlsafe(32)
        session=dict(owner=hashlib.sha256(token.encode()).hexdigest(),seen=time.monotonic(),tabs={},tasks=set(),left_at=None)
        sessions[token]=session
    session["tabs"][tab]=time.monotonic();session["seen"]=time.monotonic();session["left_at"]=None
    response=JSONResponse({"timeout_seconds":TIMEOUT,"examples_persist":True})
    response.set_cookie(COOKIE,token,httponly=True,samesite="strict",secure=SECURE,path="/")
    return response


async def heartbeat(request: Request):
    session=sessions.get(request.cookies.get(COOKIE))
    if session is None: return JSONResponse({"detail":"Session expired. Start a new session."},410)
    tab=str((await request.json()).get("tab",""))
    if tab not in session["tabs"]: return JSONResponse({"detail":"Reconnect this tab."},410)
    now=time.monotonic();session["tabs"][tab]=now;session["seen"]=now;session["left_at"]=None
    return JSONResponse({"active":True})


async def leave(request: Request):
    session=sessions.get(request.cookies.get(COOKIE))
    if session:
        tab=str((await request.json()).get("tab",""))
        session["tabs"].pop(tab,None)
        now=time.monotonic()
        session["tabs"]={k:v for k,v in session["tabs"].items() if now-v<TIMEOUT}
        if not session["tabs"]: session["left_at"]=now
    return JSONResponse({"disconnected":True})


async def end(request: Request):
    await close(request.cookies.get(COOKIE))
    response=JSONResponse({"deleted":True});response.delete_cookie(COOKIE,path="/")
    return response


class SessionMiddleware:
    def __init__(self,app): self.app=app

    async def __call__(self,scope,receive,send):
        if scope["type"]!="http": return await self.app(scope,receive,send)
        request=Request(scope,receive);path=request.url.path
        async def reply(message,status):
            await JSONResponse({"detail":message},status)(scope,receive,send)
        if request.headers.get("sec-fetch-site")=="cross-site" and path.startswith("/api/"):
            return await reply("Use the viewer from its own page.",403)
        raw_upload=path.startswith("/api/projects/") and path.endswith("/files")
        if not raw_upload and int(request.headers.get("content-length",0))>2*1024**2:
            return await reply("The settings request is too large.",413)
        if request.method not in ("GET","HEAD","OPTIONS"):
            origin=request.headers.get("origin")
            if origin and urlsplit(origin).netloc!=request.headers.get("host"):
                return await reply("Cross-origin requests are not allowed.",403)
            if request.headers.get("x-landscape-request")!="1":
                if path!="/api/session/leave" or not origin:
                    return await reply("Use the viewer controls to make this request.",403)
        public=path in ("/api/session/start","/api/defaults","/api/examples") or not path.startswith("/api/")
        session=sessions.get(request.cookies.get(COOKIE))
        if not public and (session is None or expired(session)):
            if session: await close(request.cookies.get(COOKIE))
            return await reply("Session expired; temporary files have been deleted. Reload to start again.",410)
        context=OWNER.set(session["owner"] if session else None)
        task=asyncio.current_task()
        if session: session["tasks"].add(task)
        received=0
        async def bounded_receive():
            nonlocal received
            message=await receive()
            if message["type"]=="http.request":
                received+=len(message.get("body",b""))
                if not raw_upload and received>2*1024**2: raise HTTPException(413,"The settings request is too large.")
            return message
        async def private_send(message):
            if message["type"]=="http.response.start":
                headers=list(message.get("headers",[]))
                headers.extend([(b"cache-control",b"no-store"),(b"x-content-type-options",b"nosniff"),
                    (b"referrer-policy",b"no-referrer"),(b"x-frame-options",b"DENY")])
                message=dict(message,headers=headers)
            await send(message)
        try: await self.app(scope,bounded_receive,private_send)
        finally:
            OWNER.reset(context)
            if session: session["tasks"].discard(task)
