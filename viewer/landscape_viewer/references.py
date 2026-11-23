"""Curated, persistent examples. Registration is a local administrator command."""
from pathlib import Path
import argparse, json, os, re, shutil, tempfile
from .storage import inspect_inputs, write_json
from .models import View

EXAMPLES=Path(os.environ.get("LANDSCAPE_EXAMPLES", "reference_catalogues")).resolve()


def catalogue():
    rows=[]
    for path in sorted(EXAMPLES.glob("*/reference.json")):
        item=json.loads(path.read_text())
        rows.append({k:item.get(k,"") for k in ("id","name","description","citation","movie_available")})
    return rows


def copy_into(identifier, folder):
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,60}",identifier):
        raise ValueError("Invalid catalogue identifier.")
    source=EXAMPLES/identifier
    if not (source/"reference.json").is_file(): raise ValueError("Reference catalogue not found.")
    record=json.loads((source/"reference.json").read_text())
    def link_or_copy(a,b):
        try: os.link(a,b)
        except OSError: shutil.copyfile(a,b)
    # Hardlinks save disk; neither the HTTP API nor workers modify input files.
    shutil.copytree(source/"inputs",folder/"inputs",dirs_exist_ok=True,copy_function=link_or_copy)
    for name in ("inventory.json","configuration.json","initial_view.json"):
        if (source/name).exists(): shutil.copyfile(source/name,folder/name)
    write_json(folder/"reference.json",record)
    return record


def main():
    parser=argparse.ArgumentParser(description="Install a public reference catalogue from a folder or ZIP.")
    parser.add_argument("source",type=Path);parser.add_argument("--id",required=True)
    parser.add_argument("--name",required=True);parser.add_argument("--description",default="")
    parser.add_argument("--citation",default="");parser.add_argument("--view",type=Path)
    args=parser.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,60}",args.id): parser.error("Use a short lowercase ID with letters, digits, - or _.")
    EXAMPLES.mkdir(parents=True,exist_ok=True)
    target=EXAMPLES/args.id
    if target.exists(): parser.error("That ID is already installed; choose a new ID for a replacement release.")
    with tempfile.TemporaryDirectory(dir=EXAMPLES,prefix=".import-") as temporary:
        folder=Path(temporary);inputs=folder/"inputs";inputs.mkdir()
        if args.source.is_dir():
            shutil.copytree(args.source,inputs,dirs_exist_ok=True,ignore=shutil.ignore_patterns(".*","__pycache__"))
        else: shutil.copyfile(args.source,inputs/args.source.name)
        inventory=inspect_inputs(folder)
        if len(inventory["results"])!=1 or len(inventory["densities"])+len(inventory["pools"])>1 or len(inventory["parameters"])>1:
            parser.error("Supply one results file and at most one matching density file or pool, and one parameter archive.")
        configuration=dict(results=inventory["results"][0],density=inventory["densities"][0]["path"] if inventory["densities"] else None,
            pool=inventory["pools"][0] if inventory["pools"] else None,supplemental=inventory["supplemental"],
            parameters=inventory["parameters"][0] if inventory["parameters"] else None)
        if args.view:
            write_json(folder/"initial_view.json",View.model_validate_json(args.view.read_text()).model_dump())
        else:
            manifests=[folder/p for p in inventory["files"] if Path(p).name=="viewer_bundle.json"]
            if len(manifests)==1:
                view=json.loads(manifests[0].read_text()).get("settings",{}).get("view")
                if view: write_json(folder/"initial_view.json",View.model_validate(view).model_dump())
        write_json(folder/"configuration.json",configuration);write_json(folder/"inventory.json",inventory)
        write_json(folder/"reference.json",dict(id=args.id,name=args.name,description=args.description,citation=args.citation,
            movie_available=bool(configuration["density"] or configuration["pool"])))
        # Exclude ZIP duplicates and unrelated input files from the published example.
        keep=set(inventory["files"])
        for path in inputs.rglob("*"):
            if path.is_file() and str(path.relative_to(folder)) not in keep: path.unlink()
        shutil.copytree(folder,target)
    print(f"Installed {args.id}. It is now listed in the viewer's reference catalogue menu.")


if __name__=="__main__": main()
