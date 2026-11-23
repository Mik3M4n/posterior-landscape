"""Disk-backed projects and safe input discovery. Uploaded Python is never run."""
from pathlib import Path, PurePosixPath
import json, os, shutil, stat, uuid, zipfile
import h5py
from contextvars import ContextVar

ROOT = Path(os.environ.get("LANDSCAPE_VIEWER_DATA", "temporary_sessions")).resolve()
MAX_BYTES = int(os.environ.get("LANDSCAPE_MAX_UPLOAD_GB", "1000"))*1024**3
MAX_SESSION_BYTES = int(os.environ.get("LANDSCAPE_MAX_SESSION_GB", "64"))*1024**3
MAX_TOTAL_BYTES = int(os.environ.get("LANDSCAPE_MAX_TOTAL_GB", "1000"))*1024**3
MAX_GRID_CELLS = int(os.environ.get("LANDSCAPE_MAX_GRID_CELLS", "2500000"))
OWNER = ContextVar("visitor", default=None)
EXTENSIONS = {".h5", ".hdf5", ".csv", ".json", ".npz"}


def write_json(path, value):
    path=Path(path)
    if path.is_relative_to(ROOT):
        relative=path.relative_to(ROOT)
        if len(relative.parts)>1 and len(relative.parts[0])==32:
            folder=ROOT/relative.parts[0]
            if not folder.exists() or (folder/".closing").exists(): raise FileNotFoundError("Session ended.")
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+".tmp-"+uuid.uuid4().hex)
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")
    temporary.replace(path)


def project(identifier):
    if len(identifier)!=32 or any(c not in "0123456789abcdef" for c in identifier):
        raise ValueError("Invalid project identifier.")
    path=ROOT/identifier
    if not path.is_dir():
        raise FileNotFoundError("This project is not available. Upload the files again.")
    owner=path/"owner.json"
    if OWNER.get() is None or not owner.exists() or json.loads(owner.read_text())["owner"] != OWNER.get():
        raise FileNotFoundError("This project is not available in your session.")
    return path


def disk_bytes(folder):
    total=0
    for p in folder.rglob("*"):
        try:
            if p.is_file(): total+=p.stat().st_size
        except FileNotFoundError: pass
    return total


def storage_room(folder, additional=0):
    """Count original uploads, extracted files and generated outputs together."""
    owner=json.loads((folder/"owner.json").read_text())["owner"] if (folder/"owner.json").exists() else None
    personal=0
    for p in ROOT.glob("*/owner.json"):
        try:
            if owner and json.loads(p.read_text())["owner"] == owner:
                personal += disk_bytes(p.parent)
        except FileNotFoundError: pass
    if personal+additional > MAX_SESSION_BYTES or disk_bytes(ROOT)+additional > MAX_TOTAL_BYTES:
        raise ValueError("Temporary storage is full. End the session to delete its files, or use a smaller viewer bundle.")


def extract_archive(archive, destination):
    destination.mkdir(parents=True,exist_ok=False)
    with zipfile.ZipFile(archive) as bundle:
        members=bundle.infolist()
        if len(members)>20000 or sum(m.file_size for m in members)>MAX_BYTES:
            raise ValueError("The expanded ZIP exceeds the configured input limit.")
        folder=next((p for p in archive.parents if (p/"inputs").is_dir()),None)
        if folder and folder.is_relative_to(ROOT): storage_room(folder,sum(m.file_size for m in members))
        for member in members:
            name=PurePosixPath(member.filename.replace("\\","/"))
            if name.is_absolute() or ".." in name.parts or (name.parts and ":" in name.parts[0]):
                raise ValueError("ZIP contains an unsafe file path.")
            if stat.S_ISLNK(member.external_attr>>16):
                raise ValueError("ZIP symlinks are not accepted.")
            if member.is_dir() or any(p.startswith(".") or p=="__MACOSX" for p in name.parts):
                continue
            if name.suffix.lower() not in EXTENSIONS:
                continue
            target=destination.joinpath(*name.parts)
            target.parent.mkdir(parents=True,exist_ok=True)
            with bundle.open(member) as source, target.open("xb") as out:
                shutil.copyfileobj(source,out,length=1024*1024)


def check_hdf5(file):
    """Do not let an uploaded HDF5 file access other files on the server."""
    seen=set()
    def visit(group):
        address=h5py.h5o.get_info(group.id).addr
        if address in seen: return
        seen.add(address)
        for name in group:
            link=group.get(name,getlink=True)
            if isinstance(link,(h5py.ExternalLink,h5py.SoftLink)):
                raise ValueError("Please upload self-contained HDF5 files without external or soft links.")
            item=group[name]
            if isinstance(item,h5py.Group): visit(item)
            elif item.is_virtual or item.external:
                raise ValueError("Virtual or externally stored HDF5 datasets are not supported.")
            elif file.get("maps/reference_density") is not None and item.size*item.dtype.itemsize>1024**3:
                raise ValueError("A result array exceeds the 1 GiB hosting limit.")
    visit(file)


def inspect_inputs(folder):
    inputs=folder/"inputs"
    for archive in sorted(inputs.rglob("*.zip")):
        extracted=archive.with_name(archive.name+".contents")
        marker=archive.with_name(archive.name+".unpacked")
        if not marker.exists():
            if extracted.exists(): shutil.rmtree(extracted)
            extract_archive(archive,extracted)
            marker.touch()
    files=[p for p in sorted(inputs.rglob("*")) if p.is_file() and p.suffix.lower() in EXTENSIONS]
    if any(p.suffix.lower()==".json" and p.stat().st_size>2*1024**2 for p in files):
        raise ValueError("A viewer settings JSON exceeds the 2 MiB limit.")
    results=[]; densities=[]; pools=[]; parameters=[]
    for path in files:
        if path.suffix.lower() not in (".h5",".hdf5"): continue
        with h5py.File(path,"r") as f:
            check_hdf5(f)
            relative=str(path.relative_to(folder))
            if "maps/reference_density" in f and "posterior/weights" in f:
                shape=f["maps/reference_density"].shape
                if len(shape)!=2 or shape[0]*shape[1]>MAX_GRID_CELLS:
                    raise ValueError("This grid exceeds the hosting limit. It will not be downsampled.")
                if f["posterior/weights"].size>100000:
                    raise ValueError("This result exceeds the 100,000-draw hosting limit.")
                results.append(relative)
            elif f.attrs.get("viewer_pool_version")==1:
                pools.append(relative)
            elif f.attrs.get("viewer_parameters_version")==1:
                parameters.append(relative)
            else:
                candidates=[]
                f.visititems(lambda name,item: candidates.append(name) if isinstance(item,h5py.Dataset) and item.ndim==3 else None)
                if candidates: densities.append(dict(path=relative,datasets=candidates))
    # Prefer the full profile in a package archive containing both full/ and
    # essential/. Keep the other path selectable and don't merge their CSVs.
    results.sort(key=lambda p: (Path(p).parent.name!="full", p))
    return dict(results=results,densities=densities,pools=pools,parameters=parameters,
                files=[str(p.relative_to(folder)) for p in files],
                supplemental=[str(p.relative_to(folder)) for p in files if p.suffix.lower()==".csv"])


def matching_companions(inventory, result, candidates):
    """Keep sidecars of the selected results profile and separately supplied files.

    In particular, an essential/ profile without a given table must not
    silently inherit full/'s table. A portable bundle keeps CSVs in a subdir.
    """
    root=Path(result).parent
    other_roots={Path(p).parent for p in inventory["results"] if p!=result}
    local=[]; separate=[]
    for path in candidates:
        p=Path(path)
        if p.is_relative_to(root) and not any(p.is_relative_to(other) and other.is_relative_to(root) for other in other_roots):
            local.append(path)
        elif not any(p.is_relative_to(other) for other in other_roots):
            separate.append(path)
    local_names={Path(p).name for p in local}
    return local+[p for p in separate if Path(p).name not in local_names]


def resolve_input(folder, relative):
    path=(folder/relative).resolve()
    if not path.is_relative_to(folder/"inputs") or not path.is_file():
        raise ValueError("Choose a file from this project's uploads.")
    return path
