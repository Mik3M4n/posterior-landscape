"""HTTP controls and a small, serial job queue. Each render has a fresh process."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
import asyncio, contextlib, json, os, shutil, signal, subprocess, sys, threading, time, uuid
from datetime import datetime, timezone
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from .models import JobRequest, View
from .storage import ROOT, MAX_BYTES, EXTENSIONS, project, write_json, inspect_inputs, resolve_input, OWNER, storage_room, disk_bytes, matching_companions
from . import sessions, references

STATIC=Path(__file__).parent/"static"
queue=ThreadPoolExecutor(max_workers=1,thread_name_prefix="landscape")
processes={}
process_lock=threading.Lock()
submission_lock=threading.Lock()


def terminate(proc):
    if proc.poll() is not None: return
    if os.name=="nt": proc.terminate()
    else: os.killpg(proc.pid,signal.SIGTERM)
    try: proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        if os.name=="nt": proc.kill()
        else: os.killpg(proc.pid,signal.SIGKILL)
        proc.wait()


def stop_session_jobs(folders):
    with process_lock:
        for job_id,(proc,job_path_) in list(processes.items()):
            if job_path_.parents[1] in folders: terminate(proc)


sessions.stop_jobs=stop_session_jobs


def run_job(path):
    folder=path.parents[1]
    proc=None;log=None
    try:
        with process_lock:
            if not path.exists() or (path/"cancel").exists() or (folder/".closing").exists(): return
            job=json.loads((path/"request.json").read_text())
            log=(path/"job.log").open("w")
            proc=subprocess.Popen([sys.executable,"-m","landscape_viewer.worker",str(path)],
                stdout=log,stderr=log,start_new_session=(os.name!="nt"))
            processes[job["job_id"]]=(proc,path)
        started=time.monotonic();failure=None
        while proc.poll() is None:
            time.sleep(.5)
            if time.monotonic()-started>int(os.environ.get("LANDSCAPE_JOB_TIMEOUT_SECONDS","3600")):
                failure="Render reached the hosting time limit. Reduce the duration, draw count or export resolution."
            try: storage_room(folder)
            except ValueError: failure="Render reached the temporary storage limit."
            if failure: terminate(proc);break
        log.close()
        if path.exists() and not (folder/".closing").exists():
            state=json.loads((path/"status.json").read_text())
            if failure or state["status"] not in ("complete","error","cancelled"):
                write_json(path/"status.json",dict(status="error",progress=0,message=failure or "The render process stopped.",files=[]))
    except FileNotFoundError: pass  # session ended before this queued job started
    finally:
        if proc is not None and proc.poll() is None: terminate(proc)
        if log is not None: log.close()
        with process_lock: processes.pop(path.name,None)


@asynccontextmanager
async def lifespan(app):
    ROOT.mkdir(parents=True,exist_ok=True)
    if references.EXAMPLES.is_relative_to(ROOT) or ROOT.is_relative_to(references.EXAMPLES):
        raise RuntimeError("Reference catalogues and temporary sessions must have separate directories.")
    # A restarted public service never restores anonymous sessions or their files.
    for owner in ROOT.glob("*/owner.json"):
        if json.loads(owner.read_text()).get("schema")==2: shutil.rmtree(owner.parent)
    cleanup=asyncio.create_task(sessions.sweep())
    yield
    cleanup.cancel()
    with contextlib.suppress(asyncio.CancelledError): await cleanup
    for token in list(sessions.sessions): await sessions.close(token)



app=FastAPI(title="Posterior Landscape Viewer",docs_url=None,redoc_url=None,lifespan=lifespan)
app.add_middleware(sessions.SessionMiddleware)
app.add_middleware(TrustedHostMiddleware,allowed_hosts=os.environ.get("LANDSCAPE_ALLOWED_HOSTS","127.0.0.1,localhost,terminal.local,testserver").split(","))


@app.exception_handler(ValueError)
async def invalid(request,exc): return JSONResponse({"detail":str(exc)},status_code=400)


@app.exception_handler(FileNotFoundError)
async def missing(request,exc): return JSONResponse({"detail":str(exc)},status_code=404)


@app.get("/")
def index(): return FileResponse(STATIC/"index.html")


@app.get("/api/defaults")
def defaults():
    return {"view":View().model_dump(),"movie":JobRequest(kind="movie").movie.model_dump(),
            "datasets":JobRequest(kind="prepare").datasets.model_dump()}


@app.get("/healthz")
def health(): return {"status":"ok"}


app.add_api_route("/api/session/start",sessions.start,methods=["POST"])
app.add_api_route("/api/session/heartbeat",sessions.heartbeat,methods=["POST"])
app.add_api_route("/api/session/leave",sessions.leave,methods=["POST"])
app.add_api_route("/api/session/end",sessions.end,methods=["POST"])


@app.get("/api/examples")
def examples(): return references.catalogue()


@app.post("/api/examples/{reference}/open")
def open_reference(reference:str):
    item=create_project();folder=project(item["id"])
    try:
        record=references.copy_into(reference,folder);storage_room(folder)
    except Exception:
        shutil.rmtree(folder,ignore_errors=True);raise
    return dict(**item,name=record["name"],citation=record["citation"])


@app.post("/api/projects")
def create_project():
    owned=[p for p in ROOT.glob("*/owner.json") if json.loads(p.read_text())["owner"]==OWNER.get()]
    if len(owned)>=5: raise ValueError("Five datasets are already open. End this session to clear them.")
    identifier=uuid.uuid4().hex; folder=ROOT/identifier
    (folder/"inputs").mkdir(parents=True)
    (folder/"views").mkdir()
    write_json(folder/"owner.json",dict(schema=2,owner=OWNER.get()))
    return {"id":identifier}


@app.post("/api/projects/{identifier}/files")
async def upload(identifier:str,request:Request,name:str):
    folder=project(identifier)
    if (folder/"reference.json").exists(): raise ValueError("Reference inputs are read-only. Start a new dataset to upload files.")
    filename=Path(name.replace("\\","/")).name
    if not filename or Path(filename).suffix.lower() not in EXTENSIONS|{".zip"}:
        raise ValueError("Choose a ZIP, HDF5, CSV, NPZ or viewer JSON file.")
    location=folder/"inputs"/uuid.uuid4().hex
    location.mkdir()
    target=location/filename; count=0; checked=0
    storage_room(folder,int(request.headers.get("content-length",0)))
    try:
        with target.open("xb") as out:
            async for chunk in request.stream():
                count+=len(chunk)
                if count>MAX_BYTES: raise ValueError("The upload exceeds the configured file-size limit.")
                out.write(chunk)
                if count-checked>16*1024**2:
                    out.flush();storage_room(folder);checked=count
    except BaseException:
        target.unlink(missing_ok=True)
        raise
    return {"name":filename,"bytes":count}


@app.post("/api/projects/{identifier}/inspect")
def inspect(identifier:str):
    folder=project(identifier)
    storage_room(folder)
    inventory=inspect_inputs(folder)
    write_json(folder/"inventory.json",inventory)
    return inventory


@app.post("/api/projects/{identifier}/configure")
async def configure(identifier:str,request:Request):
    folder=project(identifier); data=await request.json()
    for status_file in (folder/"jobs").glob("*/status.json"):
        if json.loads(status_file.read_text()).get("status") in ("queued","running"):
            raise ValueError("Finish or cancel this project's current renders before changing its input files.")
    inventory=json.loads((folder/"inventory.json").read_text())
    results=data.get("results")
    if results not in inventory["results"]: raise ValueError("Choose one results HDF5 file.")
    density=data.get("density") or None; pool=data.get("pool") or None
    if density and density not in [x["path"] for x in inventory["densities"]]: raise ValueError("Choose an uploaded density file.")
    if pool and pool not in inventory["pools"]: raise ValueError("Choose an uploaded viewer draw pool.")
    supplemental=matching_companions(inventory,results,inventory["supplemental"])
    parameter_files=matching_companions(inventory,results,inventory.get("parameters",[]))
    if len(parameter_files)>1: raise ValueError("Supply only one full-posterior parameter archive.")
    configuration=dict(results=results,density=density,pool=pool,supplemental=supplemental,
                       parameters=parameter_files[0] if parameter_files else None)
    for path in [results,density,pool,*configuration["supplemental"]]:
        if path: resolve_input(folder,path)
    write_json(folder/"configuration.json",configuration)
    (folder/"density_verified.json").unlink(missing_ok=True)
    (folder/"catalogue.json").unlink(missing_ok=True)
    (folder/"initial_view.json").unlink(missing_ok=True)
    # A portable bundle carries plain JSON views; no executable object formats are loaded.
    manifests=[folder/p for p in matching_companions(inventory,results,inventory["files"]) if Path(p).name=="viewer_bundle.json"]
    if len(manifests)==1:
        manifest=json.loads(manifests[0].read_text())
        if manifest.get("format") not in ("posterior-landscape-viewer-v1","posterior-landscape-viewer-v2"): raise ValueError("Unsupported viewer bundle.")
        if manifest.get("settings",{}).get("view"):
            write_json(folder/"initial_view.json",View.model_validate(manifest["settings"]["view"]).model_dump())
        for saved in manifest.get("views",[])[:100]:
            view=View.model_validate(saved["view"]).model_dump()
            write_json(folder/"views"/(uuid.uuid4().hex+".json"),dict(name=str(saved.get("name","Imported view"))[:100],view=view))
    return {"configured":True}


@app.get("/api/projects/{identifier}")
def get_project(identifier:str):
    folder=project(identifier)
    if not (folder/"catalogue.json").exists(): return {"id":identifier,"ready":False}
    data=json.loads((folder/"catalogue.json").read_text())
    data.update(id=identifier,ready=True)
    return data


@app.post("/api/projects/{identifier}/jobs")
def start_job(identifier:str,request:JobRequest):
    with submission_lock: return enqueue(identifier,request)


def enqueue(identifier,request):
    folder=project(identifier)
    config=json.loads((folder/"configuration.json").read_text())
    storage_room(folder)
    pending=0
    for statefile in ROOT.glob("*/jobs/*/status.json"):
        if json.loads(statefile.read_text()).get("status") in ("queued","running"):
            pending+=1
            owner=statefile.parents[2]/"owner.json"
            if owner.exists() and json.loads(owner.read_text())["owner"]==OWNER.get():
                raise ValueError("Finish or cancel your current render first.")
    if pending>=8: raise ValueError("The render queue is full. Please try again shortly.")
    import h5py
    with h5py.File(folder/config["results"],"r") as result:
        shape=result["maps/reference_density"].shape
    count=len(request.movie.indices) if request.movie.indices else request.movie.draws
    if request.kind in ("movie","bundle") and count*shape[0]*shape[1]*8>512*1024**2:
        raise ValueError("The chosen draw pool exceeds the 512 MiB hosting limit. Choose fewer draws; the grid is unchanged.")
    frames=round((request.movie.intro+request.movie.oscillation+request.movie.outro)/request.movie.speed*request.movie.fps)
    if request.kind=="movie" and frames>int(os.environ.get("LANDSCAPE_MAX_FRAMES","1800")):
        raise ValueError("Too many movie frames for this host. Reduce the duration or frame rate.")
    if request.kind in ("movie","movie_preview") and not(config["density"] or config["pool"]):
        raise ValueError("Add the matching posterior-density file to enable movies.")
    job_id=uuid.uuid4().hex
    path=folder/"jobs"/job_id;path.mkdir(parents=True)
    payload=dict(project_id=identifier,job_id=job_id,configuration=config,request=request.model_dump(),
                 created=datetime.now(timezone.utc).isoformat())
    write_json(path/"request.json",payload)
    write_json(path/"status.json",dict(status="queued",progress=0,message="Queued",files=[]))
    queue.submit(run_job,path)
    return {"id":job_id}


def job_path(identifier,job_id):
    folder=project(identifier)
    if len(job_id)!=32 or any(c not in "0123456789abcdef" for c in job_id): raise ValueError("Invalid job identifier.")
    path=folder/"jobs"/job_id
    if not path.is_dir(): raise FileNotFoundError("Render not found.")
    return path


@app.get("/api/projects/{identifier}/jobs/{job_id}")
def job_status(identifier:str,job_id:str):
    return json.loads((job_path(identifier,job_id)/"status.json").read_text())


@app.post("/api/projects/{identifier}/jobs/{job_id}/cancel")
def cancel_job(identifier:str,job_id:str):
    path=job_path(identifier,job_id)
    state=json.loads((path/"status.json").read_text())
    if state["status"] in ("complete","error","cancelled"): return state
    (path/"cancel").touch()
    with process_lock:
        running=processes.get(job_id)
        if running: terminate(running[0])
    state=dict(status="cancelled",progress=state.get("progress",0),message="Cancelled",files=[])
    write_json(path/"status.json",state)
    return state


@app.get("/api/projects/{identifier}/jobs/{job_id}/files/{name}")
def download(identifier:str,job_id:str,name:str,inline:bool=False,download_as:str|None=None):
    path=job_path(identifier,job_id)
    if Path(name).name!=name: raise ValueError("Invalid filename.")
    state=json.loads((path/"status.json").read_text())
    if name not in state.get("files",[]): raise FileNotFoundError("This output is not ready.")
    target=path/name
    if download_as:
        import re
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,110}",download_as) or Path(download_as).suffix!=target.suffix:
            raise ValueError("Invalid download name.")
    return FileResponse(target,filename=None if inline else (download_as or name),content_disposition_type="inline" if inline else "attachment")


@app.get("/api/projects/{identifier}/views")
def views(identifier:str):
    records=[]
    for p in sorted((project(identifier)/"views").glob("*.json")):
        item=json.loads(p.read_text());item["view"]=View.model_validate(item["view"]).model_dump()
        records.append(dict(id=p.stem,**item))
    return records


@app.post("/api/projects/{identifier}/views")
async def save_view(identifier:str,request:Request):
    folder=project(identifier);data=await request.json()
    if len(list((folder/"views").glob("*.json")))>=100: raise ValueError("This dataset already has 100 saved views.")
    view=View.model_validate(data["view"]).model_dump()
    name=str(data.get("name","Untitled view"))[:100].strip() or "Untitled view"
    key=uuid.uuid4().hex
    write_json(folder/"views"/(key+".json"),dict(name=name,view=view))
    return {"id":key,"name":name,"view":view}


app.mount("/static",StaticFiles(directory=STATIC),name="static")
