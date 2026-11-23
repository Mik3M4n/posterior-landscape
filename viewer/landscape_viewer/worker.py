"""One process per task: read inputs, render, and write a fresh output directory."""
from pathlib import Path
import json, os, shutil, subprocess, sys, traceback, zipfile
import numpy as np
import h5py
from PIL import Image
from . import engine as e
from . import __version__
from .models import engine_settings, View
from .labels import display_name, display_label
from .catalogue import summarize, export_table, DEFINITIONS
from .storage import write_json
from .parameters import load_parameters, save_parameters, ParameterPanel, marker_values


def tracks_from_results(indices, selection):
    """Draw geometry uses the identical front/curve recipes as the movie notebook."""
    sorted_indices,inverse=np.unique(indices,return_inverse=True)
    tracks={}
    with h5py.File(e.SURFACE_RESULTS_H5,"r") as result:
        def selected(data): return np.asarray(data[sorted_indices])[inverse]
        for key in selection:
            group=result[key]; feature=e.features[key]
            present=selected(group["present"]).astype(bool)
            valid=present.copy();points=curves=None
            if feature["group"]=="events": valid[:]=False
            elif feature["kind"]=="shoulder":
                c=selected(group["curves_geometry"])
                valid &= selected(group["curve_available"]).astype(bool)&np.isfinite(c).all(axis=(1,2))
                points=np.exp(e.front_log_points(c))
            elif feature["kind"] in ("valley","ridge") and "curves_geometry" in group:
                c=selected(group["curves_geometry"]);ends=selected(group["topology_endpoints_geometry"]).reshape(-1,2,2)
                valid &= selected(group["curve_available"]).astype(bool)&np.isfinite(c).all(axis=(1,2))&np.isfinite(ends).all(axis=(1,2))
                c[:,0]=ends[:,0];c[:,-1]=ends[:,1];curves=e.to_mass(c)
            elif "location_geometry" in group:
                points=e.to_mass(selected(group["location_geometry"]))
                valid &= np.isfinite(points).all(axis=1)
            else: valid[:]=False
            if points is not None:
                valid &= (np.isfinite(points).all(axis=1)&(points[:,1]<=points[:,0])&(points[:,1]>0))
            tracks[key]=dict(present=present,valid=valid,points=points,curves=curves)
    return tracks


def pool_data(path, selection):
    """The draw pool is a subset; all catalogue probabilities still use results.h5."""
    with h5py.File(path,"r") as pool, h5py.File(e.SURFACE_RESULTS_H5,"r") as result:
        if pool.attrs.get("viewer_pool_version")!=1 or pool.attrs.get("results_fingerprint")!=e.surface_fingerprint:
            raise ValueError("The viewer draw pool does not match these results.")
        for name,expected in (("m1",e.surface_m1),("m2",e.surface_m2)):
            if not np.array_equal(pool[name][:],expected): raise ValueError("Viewer pool grid mismatch.")
        available=np.asarray(pool["source_draw_indices"],int)
        if len(np.unique(available))!=len(available) or np.any(available<0) or np.any(available>=len(e.posterior_weights)):
            raise ValueError("Invalid original draw indices in the viewer pool.")
        if e.DRAW_INDICES is None:
            positive=e.posterior_weights[available]>0
            eligible=np.flatnonzero(positive)
            if e.N_DRAWS>len(eligible): raise ValueError(f"This viewer bundle contains only {len(eligible)} usable draws. Reduce the draw count.")
            weights=e.posterior_weights[available[eligible]];weights/=weights.sum()
            chosen=np.random.default_rng(e.RANDOM_SEED).choice(eligible,size=e.N_DRAWS,replace=False,p=weights)
        else:
            lookup={int(index):i for i,index in enumerate(available)}
            try: chosen=np.array([lookup[index] for index in e.DRAW_INDICES],int)
            except KeyError as exc: raise ValueError("An explicitly chosen draw is not in this viewer bundle.") from exc
        indices=available[chosen]
        order,inverse=np.unique(chosen,return_inverse=True)
        fields=np.asarray(pool["normalized_density"][order],float)[inverse]
        if fields.shape!=(len(indices),*e.surface_density.shape) or not np.isfinite(fields).all() or np.any(fields<0):
            raise ValueError("Invalid density fields in the viewer pool.")
        area=np.outer(result["coordinates/quadrature_m1"][:],result["coordinates/quadrature_m2"][:])
        if not np.allclose(np.sum(fields*area,axis=(1,2)),1,rtol=1e-7,atol=1e-9):
            raise ValueError("Viewer pool fields are not normalized in the saved feature measure.")
        signature=str(pool.attrs.get("source_signature",""))
        metadata={name:np.asarray(result["posterior/"+name])[indices] for name in ("chain_id",) if "posterior/"+name in result}
    tracks=tracks_from_results(indices,selection)
    ceiling=max(float(e.surface_density.max()),float(fields.max()))
    if e.DENSITY_CEILING is not None:
        if e.DENSITY_CEILING<ceiling: raise ValueError("The density ceiling would clip a selected surface.")
        ceiling=e.DENSITY_CEILING
    domain=(e.surface_M2<=e.surface_M1)&e.feature_mask&((e.surface_density>0)|np.any(fields>0,axis=0))
    draws=e.pd.DataFrame(dict(movie_draw=np.arange(1,len(indices)+1),source_draw_index=indices,
                              posterior_weight=e.posterior_weights[indices],**metadata))
    presence=e.pd.DataFrame([dict(movie_draw=i+1,source_draw_index=int(index),feature=key,
        present=bool(t["present"][i]),geometry_available=bool(t["valid"][i]))
        for i,index in enumerate(indices) for key,t in tracks.items()])
    return dict(indices=indices,fields=fields,tracks=tracks,ceiling=ceiling,domain=domain,
                draws=draws,presence=presence,source_signature=signature)


def configure_movie(request, configuration, folder):
    settings=request["movie"];names=request["datasets"]
    mapping=dict(intro="INTRO_SECONDS",oscillation="OSCILLATION_SECONDS",outro="OUTRO_SECONDS",
                 speed="PLAYBACK_SPEED",draws="N_DRAWS",seed="RANDOM_SEED",indices="DRAW_INDICES",
                 smoothness="SMOOTHNESS",interpolation="INTERPOLATION_CURVE",width="MOVIE_WIDTH",
                 fps="MOVIE_FPS",quality="VIDEO_CRF",preset="VIDEO_PRESET",status="SHOW_MOVIE_STATUS",
                 extra_web_width="EXTRA_WEB_WIDTH",density_ceiling="DENSITY_CEILING")
    for key,name in mapping.items(): setattr(e,name,settings[key])
    for key,name in dict(density="DENSITY_DATASET",m1="INPUT_M1_DATASET",m2="INPUT_M2_DATASET",
                         mask="INPUT_MASK_DATASET",weights="INPUT_WEIGHTS_DATASET",chain="INPUT_CHAIN_DATASET",parameter="INPUT_PARAMETER_DATASET").items():
        setattr(e,name,names[key])
    e.DENSITY_H5=folder/configuration["density"] if configuration["density"] else Path("missing_density.h5")


def export_movie(data, selection, output, request, progress, parameters):
    import imageio_ffmpeg
    encoder=shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()
    frames=e.movie_timeline(len(data["indices"]))
    width=e.MOVIE_WIDTH;height=width*9//16
    partial=output/"landscape.partial.mp4"
    command=[encoder,"-hide_banner","-loglevel","warning","-y","-f","rawvideo","-pix_fmt","rgba",
             "-s:v",f"{width}x{height}","-r",str(e.MOVIE_FPS),"-i","pipe:0","-an","-c:v","libx264",
             "-preset",e.VIDEO_PRESET,"-crf",str(e.VIDEO_CRF),"-pix_fmt","yuv420p","-movflags","+faststart",str(partial)]
    for key, record in parameters.items():
        data["draws"][key] = record["values"][data["indices"]]
    data["draws"].to_csv(output/"draw_selection.csv",index=False)
    data["presence"].to_csv(output/"feature_presence.csv",index=False)
    def source(k): return "median" if k==-1 else int(data["indices"][k])
    e.pd.DataFrame([dict(frame=i,time_seconds=i/e.MOVIE_FPS,phase=f.phase,left_source_draw=source(f.left),
        right_source_draw=source(f.right),weight=f.weight,interpolated=f.left!=f.right and 0<f.weight<1)
        for i,f in enumerate(frames)]).to_csv(output/"frame_timeline.csv",index=False)
    def information(renderer,frame):
        anchor=frame.left if frame.left==frame.right or frame.weight==0 else frame.right if frame.weight==1 else None
        if anchor==-1: renderer.status.set_text("Posterior median")
        elif anchor is not None: renderer.status.set_text(f"Posterior draw {int(data['indices'][anchor])} · {anchor+1}/{len(data['indices'])}")
        else: renderer.status.set_text("Interpolated transition · not an additional posterior draw")
        if hasattr(renderer,"parameter_panel"):
            renderer.parameter_panel.update(frame,data["indices"])
        if not request["movie"]["information"]: return
        if not hasattr(renderer,"information_artist"):
            renderer.information_artist=renderer.fig.text(.035,.955,"",va="top",ha="left",fontsize=8,
                color="#dcd9e7",bbox=dict(facecolor=e.SURFACE_BACKGROUND,alpha=.72,edgecolor="none",pad=8))
        rows=["FULL-POSTERIOR RECOVERY  /  CURRENT DRAW"]
        for key in selection:
            feature=e.features[key];track=data["tracks"][key]
            name=display_label(e.FEATURE_OPTIONS.get(key,{}),feature["ID"],e.paper_names.get(key,feature["ID"]))
            def status(k):
                if k==-1:return "median"
                if not track["present"][k]:return "not recovered"
                return "recovered" if track["valid"][k] else "recovered; geometry unavailable"
            state=status(anchor) if anchor is not None else status(frame.left)+" → "+status(frame.right)
            rows.append(f"{name}  {100*feature['P_morph']:.1f}%  ·  {state}")
        renderer.information_artist.set_text("\n".join(rows))
    e.MOVIE_INFORMATION_CALLBACK=information
    renderer=e.LandscapeMovie(data,selection,width=width)
    if request["view"]["parameter_panel"]:
        renderer.parameter_panel=ParameterPanel(renderer.fig,parameters,request["view"]["parameters"],e.posterior_weights,request["view"]["parameter_options"])
        rows=[]
        for i,frame in enumerate(frames):
            values,alpha=marker_values(frame,data["indices"],renderer.parameter_panel.values)
            rows.append(dict(frame=i,marker_alpha=alpha,**{
                key: (None if values is None else values[j]) for j,key in enumerate(request["view"]["parameters"])}))
        e.pd.DataFrame(rows).to_csv(output/"parameter_markers.csv",index=False)
    process=None
    try:
        poster=renderer.render(e.MovieFrame("opening",-1,-1,0))
        Image.frombytes("RGBA",(width,height),poster).convert("RGB").save(output/"poster.png")
        with (output/"encoder.log").open("w") as log:
            process=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=log)
            for i,frame in enumerate(e.tqdm(frames,desc="Rendering movie",unit="frame")):
                process.stdin.write(renderer.render(frame))
                progress(35+60*(i+1)/len(frames),f"Rendering frame {i+1} of {len(frames)}")
            process.stdin.close()
            if process.wait(): raise RuntimeError("Video encoding failed. See encoder.log.")
        partial.replace(output/"landscape.mp4")
    finally:
        if process is not None and process.poll() is None: process.kill();process.wait()
        renderer.close()
    if e.EXTRA_WEB_WIDTH is not None:
        if e.EXTRA_WEB_WIDTH>=width: raise ValueError("The extra web movie must be smaller than the main movie.")
        progress(96,"Writing smaller web movie")
        subprocess.run([encoder,"-v","error","-y","-i",str(output/"landscape.mp4"),"-vf",f"scale={e.EXTRA_WEB_WIDTH}:-2:flags=lanczos",
            "-c:v","libx264","-crf",str(e.VIDEO_CRF),"-preset",e.VIDEO_PRESET,"-pix_fmt","yuv420p","-movflags","+faststart",str(output/"landscape_web.mp4")],check=True)
    write_json(output/"movie_timing.json",dict(frame_count=len(frames),fps=e.MOVIE_FPS,
        seconds=len(frames)/e.MOVIE_FPS,selected_draw_indices=data["indices"].tolist(),
        fixed_density_ceiling=data["ceiling"],interpolation_space="normalized density; native grid unchanged",
        section_seconds={phase:sum(f.phase==phase for f in frames)/e.MOVIE_FPS for phase in ("opening","draws","closing")}))
    (output/"movie_player.html").write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Posterior mass landscape</title><body style="margin:0;background:#080b16"><video controls muted loop playsinline poster="poster.png" style="width:100%"><source src="landscape.mp4" type="video/mp4"></video></body></html>')


def bundle(data, folder, configuration, output, request, progress, parameters):
    poolfile=output/"viewer_pool.h5"
    if data is not None:
        with h5py.File(poolfile,"w") as f:
            f.attrs.update(viewer_pool_version=1,results_fingerprint=e.surface_fingerprint,
                source_signature=data["source_signature"],measure="normalized saved feature measure")
            for name,value in dict(m1=e.surface_m1,m2=e.surface_m2,source_draw_indices=data["indices"],normalized_density=data["fields"]).items():
                f.create_dataset(name,data=value,compression="gzip",compression_opts=1)
    views=[json.loads(p.read_text()) for p in sorted((folder/"views").glob("*.json"))]
    views.append(dict(name="Bundle view",view=request["view"]))
    manifest=dict(format="posterior-landscape-viewer-v2",viewer_version=__version__,results_fingerprint=e.surface_fingerprint,
                  posterior_summaries="full posterior, unchanged",movie_pool_count=0 if data is None else len(data["indices"]),
                  views=views,definitions=DEFINITIONS,settings=request)
    write_json(output/"viewer_bundle.json",manifest)
    paths=[(folder/configuration["results"],"results.h5"),(output/"viewer_bundle.json","viewer_bundle.json")]
    if data is not None: paths.append((poolfile,"viewer_pool.h5"))
    if parameters:
        save_parameters(output/"viewer_parameters.h5",parameters,e.surface_fingerprint,len(e.posterior_weights))
        paths.append((output/"viewer_parameters.h5","viewer_parameters.h5"))
    paths += [(folder/p,"one_dimensional/"+Path(p).name) for p in configuration["supplemental"]]
    with zipfile.ZipFile(output/"viewer_bundle.zip","w",compression=zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as archive:
        for i,(path,name) in enumerate(paths):
            progress(40+55*i/len(paths),f"Packaging {Path(name).name}")
            archive.write(path,name)
    poolfile.unlink(missing_ok=True)


def run(output):
    job=json.loads((output/"request.json").read_text());request=job["request"]
    folder=output.parents[1];configuration=job["configuration"]
    imported_view=folder/"initial_view.json"
    if request["kind"]=="prepare" and imported_view.exists():
        request["view"]=json.loads(imported_view.read_text())
    request["view"]=View.model_validate(request["view"]).model_dump()
    def progress(value,message):
        if (output/"cancel").exists(): raise InterruptedError("Cancelled")
        write_json(output/"status.json",dict(status="running",progress=round(value,1),message=message,files=[]))
    progress(2,"Reading the posterior landscape")
    result_path=folder/configuration["results"]
    supplemental=[folder/p for p in configuration["supplemental"]]
    paper_job=request["kind"] in ("paper","paper_preview")
    e.initialize(result_path,engine_settings(request["view"]),mesh=not paper_job)
    configure_movie(request,configuration,folder)
    verification=folder/"density_verified.json"
    if not paper_job and configuration["density"] and (not verification.exists() or json.loads(verification.read_text())!=request["datasets"]):
        progress(8,"Checking original draw alignment")
        count,indices=e.N_DRAWS,e.DRAW_INDICES
        try:
            e.N_DRAWS=1;e.DRAW_INDICES=None
            e.read_movie_data([])
        finally: e.N_DRAWS=count;e.DRAW_INDICES=indices
        write_json(verification,request["datasets"])
    parameters={} if paper_job else load_parameters(result_path,
        folder/configuration["density"] if configuration["density"] else None,
        folder/configuration["parameters"] if configuration.get("parameters") else None,request["datasets"])
    if request["kind"]=="prepare" and not imported_view.exists() and not request["view"]["parameters"] and parameters:
        request["view"]["parameters"]=[next(iter(parameters))]
    progress(12,"Reading feature summaries")
    rows=summarize(e,supplemental)
    selection=request["view"]["selected"]
    if any(k not in e.features for k in selection): raise ValueError("A selected feature does not exist in these results.")
    if len(selection)!=len(set(selection)): raise ValueError("Feature selection contains duplicates.")
    pool_count=None
    if configuration["pool"]:
        with h5py.File(folder/configuration["pool"],"r") as f: pool_count=len(f["source_draw_indices"])
    metadata=dict(viewer_version=__version__,fingerprint=e.surface_fingerprint,package_version=e.feature_package_version,
        grid=list(e.surface_density.shape),posterior_draws=len(e.posterior_weights),
        outer_level=e.feature_credible_mass,uniform_weights=bool(np.allclose(e.posterior_weights,e.posterior_weights[0])),
        movie_available=bool(configuration["density"] or configuration["pool"]),movie_pool_count=pool_count,
        rows=rows,definitions=DEFINITIONS,
        parameters=[dict(key=key,name=r["name"],label=r["label"],source=r["source"],
            display_name=display_name(request["view"]["parameter_options"].get(key,{}),r["name"]),
            display_label=display_label(request["view"]["parameter_options"].get(key,{}),r["name"],r["label"]),
            finite_draws=int(np.isfinite(r["values"]).sum())) for key,r in parameters.items()])
    if request["kind"]=="prepare":
        from .paper_data import inventory
        metadata["paper"]=inventory(result_path,supplemental)
        if not imported_view.exists():
            selection=[r["key"] for r in rows if r["default_selected"]]
        request["view"]["selected"]=selection
        metadata["initial_view"]=request["view"]
        write_json(folder/"catalogue.json",metadata)
    write_json(output/"settings.json",dict(source={k:v for k,v in metadata.items() if k not in ("rows","definitions","paper")},request=request))
    if paper_job:
        from .paper_data import read_plot_data
        from .paper_plot import draw_paper_figure
        paper=request["view"]["paper"]
        axes=tuple(axis for axis in ("m1","m2") if paper[axis])
        keys=selection if paper["projection_features"] is None else [k for k in selection if k in paper["projection_features"]]
        progress(30,"Reading the saved marginal profiles and correspondence measures")
        data=read_plot_data(result_path,supplemental,
                            projection_keys=keys if paper["projections"] and axes else (),axes=axes)
        progress(65,"Drawing the joint density and marginal panels")
        fig,report=draw_paper_figure(data,e,request["view"],paper)
        try:
            width=1280 if request["kind"]=="paper_preview" else request["view"]["width"]
            dpi=width/fig.get_figwidth()
            fig.savefig(output/"paper.png",dpi=dpi,facecolor="white")
            if request["kind"]=="paper":
                progress(85,"Writing paper PDF")
                fig.savefig(output/"paper.pdf",dpi=dpi,facecolor="white")
            write_json(output/"paper_report.json",report)
        finally: e.plt.close(fig)
    elif request["kind"] in ("prepare","preview","figure"):
        progress(45,"Drawing the native surface and selected features")
        fig=e.draw_mass_surface(elevation=e.SURFACE_ELEVATION,azimuth=e.SURFACE_AZIMUTH,height=e.SURFACE_HEIGHT,
             zoom=e.SURFACE_ZOOM,labels=e.SURFACE_SHOW_LABELS,caption=e.SURFACE_SHOW_CAPTION)
        try:
            e.add_feature_overlays(fig,selection)
            if request["view"]["parameter_panel"]:
                ParameterPanel(fig,parameters,request["view"]["parameters"],e.posterior_weights,request["view"]["parameter_options"])
            width=1280 if request["kind"] in ("prepare","preview") else request["view"]["width"]
            fig.savefig(output/"landscape.png",dpi=width/16,facecolor=e.SURFACE_BACKGROUND)
            fig.canvas.draw()
            points=[]; ax=next(a for a in fig.axes if a.name=="3d")
            for key in selection:
                feature=e.features[key]
                if feature["curve"] is not None:
                    curve=e.surface_xyz(feature["curve"])
                    valid=np.flatnonzero(np.isfinite(curve).all(axis=1))
                    anchor=curve[valid[len(valid)//2]] if len(valid) else None
                elif feature["center"] is not None:
                    anchor=e.surface_xyz(np.asarray(feature["center"])[None])[0]
                else: anchor=None
                if anchor is not None and np.isfinite(anchor).all():
                    x,y,_=e.proj3d.proj_transform(*anchor,ax.get_proj())
                    x,y=ax.transData.transform((x,y))
                    points.append(dict(key=key,label=display_name(request["view"]["features"].get(key,{}),e.paper_display_names.get(key,feature["ID"])),
                        x=float(x/fig.bbox.width),y=float(1-y/fig.bbox.height)))
            write_json(output/"pick_points.json",points)
            if request["kind"]=="figure":
                progress(80,"Writing the PDF")
                # Rasterize only the dense surface. Labels/contours remain vector objects.
                ax.collections[0].set_rasterized(True)
                fig.savefig(output/"landscape.pdf",dpi=width/16,facecolor=e.SURFACE_BACKGROUND)
        finally: e.plt.close(fig)
    elif request["kind"]=="table":
        progress(50,"Writing the feature census")
        export_table(rows,request,output,{k:v for k,v in metadata.items() if k not in ("rows","definitions")})
    elif request["kind"] in ("movie","movie_preview","bundle"):
        configure_movie(request,configuration,folder)
        if request["kind"]=="movie_preview":
            e.MOVIE_WIDTH=640;e.MOVIE_FPS=8;e.INTRO_SECONDS=.5;e.OSCILLATION_SECONDS=4;e.OUTRO_SECONDS=.5;e.PLAYBACK_SPEED=1
            e.EXTRA_WEB_WIDTH=None
            e.N_DRAWS=min(e.N_DRAWS,3)
            if e.DRAW_INDICES is not None: e.DRAW_INDICES=e.DRAW_INDICES[:3]
        progress(20,"Loading aligned posterior draws")
        data=None
        if (configuration["density"] or configuration["pool"]) and (request["kind"]!="bundle" or request["bundle_include_draws"]):
            data=(e.read_movie_data(selection) if configuration["density"] else pool_data(folder/configuration["pool"],selection))
        if request["kind"]=="bundle": bundle(data,folder,configuration,output,request,progress,parameters)
        else: export_movie(data,selection,output,request,progress,parameters)
    files=sorted(p.name for p in output.iterdir() if p.is_file() and p.name not in ("status.json","request.json","job.log") and ".partial." not in p.name)
    if request["kind"] in ("figure","paper","movie","movie_preview","table"):
        progress(98,"Packaging output files")
        with zipfile.ZipFile(output/"export.zip","w",compression=zipfile.ZIP_DEFLATED,compresslevel=1) as archive:
            for name in files: archive.write(output/name,name)
        files.append("export.zip")
    write_json(output/"status.json",dict(status="complete",progress=100,message="Ready",files=files))


if __name__=="__main__":
    output=Path(sys.argv[1]).resolve()
    try: run(output)
    except InterruptedError:
        write_json(output/"status.json",dict(status="cancelled",progress=0,message="Cancelled",files=[]))
    except Exception as exc:
        traceback.print_exc()
        write_json(output/"status.json",dict(status="error",progress=0,message=str(exc),files=["job.log"]))
        sys.exit(1)
