"""Publication layout. All measurements and profiles are supplied by the readers;
only the marker's height on a marginal curve is obtained by interpolation."""
from collections import OrderedDict

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patheffects as effects
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon
from matplotlib.ticker import LogLocator, FuncFormatter, NullFormatter

from .labels import display_label

_STYLE = {'font.family':'serif', 'mathtext.fontset':'stix', 'font.size':10,
          'axes.labelsize':12, 'axes.linewidth':.75, 'axes.edgecolor':'#48484c',
          'xtick.labelsize':9, 'ytick.labelsize':9, 'legend.fontsize':8,
          'xtick.direction':'out', 'ytick.direction':'out', 'figure.facecolor':'white',
          'figure.autolayout':False, 'figure.constrained_layout.use':False,
          'axes.facecolor':'white', 'pdf.fonttype':42, 'ps.fonttype':42}
_INK = '#272435'
_LIGHT = '#8a99a7'
_TRACE = '#56606e'
# Stable within each input catalogue. On a white page the surface viewer's
# pale colours lose contrast. A user-specified colour always takes precedence.
_PRINT_COLORS = {
    'peak': ('#b05212','#e08723','#995136','#ce6930'),
    'pit': ('#56579b','#836bb0','#354d8a'),
    'valley': ('#356fa9','#548bc0','#384f93'),
    'ridge': ('#92713b','#937c1a','#796746','#a76538'),
    'shoulder': ('#0a8377','#269c90','#146e81','#258765'),
    'plateau': ('#925c97','#a277af')}


def _label_1d(paper,axis,k):
    return paper.get('family_labels',{}).get(axis+':'+k) or k


def _feature_name(engine,view,k):
    return display_label(view['features'].get(k,{}),engine.features[k]['ID'],
                         engine.LABEL_OVERRIDES.get(k,engine.features[k]['ID']))


def _feature_color(engine,view,k):
    override=view['features'].get(k,{}).get('color')
    if override:return override
    kind=engine.features[k]['kind']
    palette=_PRINT_COLORS.get(kind,('#89568b','#52798a','#6b7048'))
    related=sorted(key for key,f in engine.features.items() if f['kind']==kind)
    return palette[related.index(k)%len(palette)]


def _mass_ticks(axis, lim):
    span=np.log10(lim[1]/lim[0])
    subs=(1.,) if span>4 else (1.,2.,5.) if span>.55 else (1.,2.,3.,4.,5.,6.,7.,8.,9.)
    axis.set_major_locator(LogLocator(base=10,subs=subs,numticks=18))
    axis.set_major_formatter(FuncFormatter(lambda value,_: f'{value:g}' if value>0 else ''))
    axis.set_minor_locator(LogLocator(base=10,subs=np.arange(2,10)*.1,numticks=80))
    axis.set_minor_formatter(NullFormatter())


def _mask_outline(ax,data,arr,**kw):
    """Outline selected native nodes via a display contour; never re-estimate an HPD."""
    arr=np.asarray(arr,bool)
    if arr.shape==data['density'].shape and np.any(arr) and not np.all(arr):
        return ax.contour(data['m1'],data['m2'],arr.T.astype(float),levels=[.5],**kw)


def _label_plan(ax,text,point,offset,color,size,where):
    if not text or not np.all(np.isfinite(point)) or np.any(np.asarray(point)<=0): return None
    opts=dict(ha='left', va='center', fontsize=size, zorder=18, color=color,
              annotation_clip=True, textcoords='offset points')
    if where=='joint':
        opts['path_effects']=[effects.withStroke(linewidth=2.8, foreground='white',alpha=.92)]
    else:
        opts['bbox']=dict(facecolor='white',alpha=.78,boxstyle='round,pad=.12',edgecolor='none')
    return ax.annotate(text,point,xytext=(0,0),**opts),offset,where


def _place_labels(fig,plans):
    # Nudge only automatic labels. Saved manual offsets stay exact and independent of the 3D view.
    # Use the Agg renderer for text metrics alone; no extra density draw is necessary.
    renderer=fig.canvas.get_renderer()
    occupied={}
    for entry in plans:
        if entry is None: continue
        label, offset, where = entry
        ax=label.axes; seen=occupied.setdefault(ax,[])
        choices = [offset] if offset is not None else {
            'joint':[(7,8),(8,-8),(-7,7),(-7,-8),(8,18),(-8,-18),(15,-17)],
            'm1':[(0,11),(0,-11),(9,15),(-9,15),(0,23),(0,-22)],
            'm2':[(8,7),(-8,7),(8,-8),(-8,-8),(9,18),(-9,18)]}[where]
        best=None
        for dx,dy in choices:
            label.set_ha('center' if dx==0 else 'right' if dx<0 else 'left')
            label.set_position((dx,dy))
            box=label.get_window_extent(renderer).expanded(1.03,1.08)
            if box.width<=1 and box.height<=1: break
            area = 0.
            for other in seen:
                overlap=mpl.transforms.Bbox.intersection(box,other)
                if overlap is not None: area+=overlap.width*overlap.height
            clip=mpl.transforms.Bbox.intersection(box,ax.bbox)
            outside=box.width*box.height-(clip.width*clip.height if clip is not None else 0)
            score=area+2*outside
            if best is None or score<best[0]: best=score,dx,dy,box,label.get_ha()
            if score<=.01:break
        if best is not None:
            _,dx,dy,box,align=best;label.set_ha(align);label.set_position((dx,dy));seen.append(box)


def _positive(x):
    x=np.asarray(x,float)
    return np.ma.masked_where(~np.isfinite(x)|(x<=0),x)


def _height(nodes,median,m):
    # Only interpolate between adjacent valid nodes in the displayed log/log coordinates.
    if m<nodes[0] or m>nodes[-1] or not np.isfinite(m) or m<=0:return None
    i=int(np.searchsorted(nodes,m))
    if i<len(nodes) and nodes[i]==m:
        v=median[i];return float(v) if np.isfinite(v) and v>0 else None
    if not (0<i<len(nodes)):return None
    v=median[i-1:i+1]
    if np.any(~np.isfinite(v)) or np.any(v<=0):return None
    return float(np.exp(np.interp(np.log(m),np.log(nodes[i-1:i+1]),np.log(v))))


def _selected_pairs(data,view,paper,axes):
    selection=set(view['selected']);families=paper.get('families');pairs=paper.get('pairs')
    return {axis:[r for r in data['pairs'].get(axis,[]) if r['feature_key'] in selection
                  and (families is None or axis+':'+r['one_id'] in families)
                  and (r['primary'] if pairs is None else r['id'] in pairs)] for axis in axes}


def _extent_records(pairs):
    # The projected endpoints are the same for a 2D configuration matched to several 1D families.
    by_feature=OrderedDict()
    for r in pairs:
        extent=r.get('extent')
        if extent is not None and len(extent)==2 and all(x is not None and np.isfinite(x) and x>0 for x in extent):
            by_feature[(r['feature_key'],r.get('configuration',''),tuple(extent))]=r
    return list(by_feature.values())


def _geometry(joint,data,engine,view,paper,plans,legend,report,clip):
    for key in view['selected']:
        f=engine.features[key];opt=view['features'].get(key,{})
        ref=data['reference'].get(key,{})
        color=_feature_color(engine,view,key)
        contour_color=opt.get('contour_color')
        if contour_color is None:contour_color=view.get('contour_color','')
        contour_color=contour_color or color
        draw=view['geometry'] and opt.get('geometry',True)
        uncertainty=view['uncertainty'] and opt.get('uncertainty',True)
        post=paper.get('posterior_geometry',True)
        reference=paper['reference_geometry']
        anchor=None
        if uncertainty:
            for field in ('regions','bands'):
                for level,shape in sorted(f[field].items(),reverse=True):
                    layer='level50' if np.isclose(level,.5) else 'levelouter'
                    if not view[layer] or not opt.get(layer,True):continue
                    ls='-' if layer=='level50' else '--'
                    if field=='regions':
                        cs=_mask_outline(joint,data,shape,colors=[contour_color],linewidths=1.05,
                                         linestyles=ls,zorder=5)
                        if cs is None:continue
                        _clip_artist(cs,clip)
                        meaning='location HPD'
                    else:
                        p=np.asarray(shape);artist,=joint.plot(*p.T,ls=ls,lw=.95,color=contour_color,zorder=5)
                        artist.set_clip_path(clip)
                        if opt.get('shade',True) and (view['valley_shading'] if f['kind']=='valley' else view['other_shading']):
                            fill,=joint.fill(*p.T,color=color,alpha=.13 if layer=='level50' else .075,linewidth=0,zorder=2.2)
                            fill.set_clip_path(clip)
                        meaning='trajectory corridor'
                    _legend_line(legend,f'{100*level:g}% {meaning}',ls)
            if f.get('reference_region') is not None:
                cs=_mask_outline(joint,data,f['reference_region'],colors=[contour_color],
                                 linewidths=.9,linestyles=':',zorder=4)
                if cs is not None:
                    _clip_artist(cs,clip);_legend_line(legend,'Reference boundary',':')
        lw=float(view.get('line_width',1.25))
        if reference:
            if ref.get('note'):
                report['notes'].append(ref['note'])
            curve=ref.get('curve')
            if curve is None and f.get('reference_only'):curve=f['curve']
            if curve is not None:
                c=np.asarray(curve)
                if draw:
                    joint.plot(*c.T,color=color,ls='-',lw=lw+0.25,zorder=6)
                    _legend_line(legend,'Reference trajectory','-')
                anchor=c[len(c)//2]
            if ref.get('center') is not None:
                xy=np.asarray(ref['center'])
                if draw:
                    joint.scatter(*xy,marker='*',s=100,color=color,edgecolors='white',linewidth=.8,zorder=9)
                    _legend_marker(legend,'Reference extremum','*')
                anchor=xy
            if ref.get('saddle') is not None and draw:
                xy=np.asarray(ref['saddle'])
                token=tuple(xy)
                if token not in report['reference_saddles']:
                    joint.scatter(*xy,marker='D',s=18,color='white',edgecolors=_INK,linewidth=.75,zorder=8)
                    _legend_marker(legend,'Reference saddle','D');report['reference_saddles'].append(token)
        if post and not f.get('reference_only'):
            if f.get('curve') is not None:
                c=np.asarray(f['curve'])
                if draw:
                    artist,=joint.plot(*c.T,color=color,ls='--',lw=lw+.15,zorder=7)
                    artist.set_clip_path(clip);_legend_line(legend,'Posterior trajectory','--')
                anchor=c[len(c)//2]
            elif f.get('center') is not None:
                xy=np.asarray(f['center']);marker={'peak':'^','pit':'v','shoulder':'s','plateau':'D'}.get(f['kind'],'o')
                if draw:
                    joint.scatter(*xy,marker=marker,s=42,facecolors=color,
                                  edgecolors='white',linewidths=.95,zorder=9)
                    name='Shoulder front point' if f['kind']=='shoulder' else 'Posterior '+f['kind']+' position'
                    _legend_marker(legend,name,marker)
                anchor=xy
        # Posterior-only mode can still display an explicitly selected reference-only event.
        if not reference and post and f.get('reference_only') and f['curve'] is not None:
            c=np.asarray(f['curve'])
            if draw:
                joint.plot(*c.T,lw=lw+0.25,ls=':',color=color,zorder=6);_legend_line(legend,'Reference connector',':')
            anchor=c[len(c)//2]
        if anchor is not None and view['labels']:
            text=engine.feature_label(key,f,opt)
            # In reference-only mode positions printed with a reference marker
            # still describe the posterior: identify them explicitly.
            if reference and not post and r'M_\odot' in text:
                text=text.replace(r'$(',r'posterior $(',1)
            plans.append(_label_plan(joint,text,anchor,paper.get('offsets',{}).get(key),
                                     _INK, max(6,min(16,view['label_size']*.70)), 'joint'))


def _clip_artist(contour,clip):
    if hasattr(contour,'set_clip_path'):contour.set_clip_path(clip)
    else:
        for collection in contour.collections:collection.set_clip_path(clip)


def _legend_line(legend,label,style):
    legend.setdefault(label,Line2D([],[],ls=style,lw=1.1,color=_TRACE))


def _legend_marker(legend,label,marker):
    legend.setdefault(label,Line2D([],[],ls='none',marker=marker,ms=6,
                                   markeredgecolor=_TRACE,markerfacecolor='white'))


def _marginal(ax,axis,data,engine,view,paper,plans,report,legend,marginal_key):
    side=axis=='m2'; nodes=np.asarray(data[axis]);qs=np.asarray(data['marginal_q'][axis])
    def line(v,**kw):
        return ax.plot(*((v,nodes) if side else (nodes,v)),**kw)
    def band(lo,hi,**kw):
        fn=ax.fill_betweenx if side else ax.fill_between
        return fn(nodes,_positive(lo),_positive(hi),**kw)
    if side:ax.set_xscale('log');ax.set_xlabel(r'$dP/d\ln m_2$')
    else:ax.set_yscale('log');ax.set_ylabel(r'$dP/d\ln m_1$')
    if paper['marginal_band']:
        band(qs[0],qs[2],color=_LIGHT,alpha=.30,lw=0,zorder=1)
        marginal_key.setdefault('Marginal credible band',Patch(color=_LIGHT,alpha=.30,lw=0))
    median=qs[1];line(_positive(median),color='#222227',lw=1.6,zorder=2)
    marginal_key.setdefault('Marginal median',Line2D([],[],color='#222227',lw=1.6))
    guide=False
    if paper['projections']:
        allowed=paper.get('projection_features')
        for key in view['selected']:
            if allowed is not None and key not in allowed:continue
            q=data.get('profiles',{}).get(key,{}).get(axis)
            if q is None:continue
            color=_feature_color(engine,view,key);q=np.asarray(q)
            weight=str(data['projections'][key][axis]);front=weight=='scaled front location'
            if not np.isfinite(q[1]).any() or not np.any(q[1]>0):continue
            dashed='deficit' in weight.lower();ls='-.' if front else '--' if dashed else '-'
            if paper['projection_band'] and not front and np.any(np.isfinite(q[0])&np.isfinite(q[2])&(q[2]>0)):
                band(q[0],q[2],color=color,alpha=.18,zorder=1.3,lw=0)
            artist=line(_positive(q[1]),lw=1.45,color=color,ls=ls,zorder=3)[0]
            name=_feature_name(engine,view,key)
            desc='front position (scaled)' if front else 'projected '+weight.replace('_',' ')
            legend.setdefault(f'{name} · {desc}',artist)
            report['profile_keys'][axis].append(key)
            guide|=front
    if paper['markers']:
        family_list=paper.get('families')
        for r in data['marginals'].get(axis,[]):
            fk=axis+':'+r['id'];m=r.get('center')
            if family_list is not None and fk not in family_list or not m:continue
            height=_height(nodes,median,m)
            if height is None:continue
            kind=r['kind'].lower().replace('_',' ');is_dip=kind in ('valley','dip','pit','depletion')
            is_shoulder=kind in ('slope change','shoulder');is_peak=kind in ('peak','maximum','concentration')
            marker='v' if is_dip else 's' if is_shoulder else 'o' if is_peak else 'D'
            color='#665a92' if is_dip else '#147f79' if is_shoulder else '#bc641c' if is_peak else '#595964'
            marginal_key.setdefault('1D '+kind,Line2D([],[],ls='none',marker=marker,ms=5,
                                                     color=color,mec='white',mew=.5))
            errors=None
            if paper['marker_intervals'] and r.get('low') is not None and r.get('high') is not None and 0<r['low']<=m<=r['high']:
                errors=np.array([[m-r['low']],[r['high']-m]])
            p=(height,m) if side else (m,height)
            ax.errorbar(*p,fmt=marker,color=color,ms=4.6,mec='white',mew=.55,elinewidth=.9,capsize=2,
                        xerr=None if side else errors,yerr=errors if side else None,zorder=6)
            if view['labels']:
                plans.append(_label_plan(ax,_label_1d(paper,axis,r['id']),p,
                             paper.get('offsets',{}).get(fk),color,8.5,axis))
            report['families'][axis].append(r['id'])
    # Keep the log axis legible even when an outer tail reaches numerical zero.
    # Changing display limits does not change the stored curves or integrals.
    peak=np.max(np.where(np.isfinite(qs),qs,0))
    if peak>0:
        (lower,upper)=ax.get_xlim() if side else ax.get_ylim()
        floor=max(lower,peak*1e-5)
        cap=min(upper,max(peak,ax.dataLim.xmax if side else ax.dataLim.ymax)*1.35)
        if cap>floor:(ax.set_xlim if side else ax.set_ylim)(floor,cap)
    ax.tick_params(which='both',**({'labelleft':False} if side else {'labelbottom':False}))
    ax.grid(axis='x' if side else 'y',color='.9',lw=.5);ax.set_axisbelow(True)
    ax.spines[['top','right']].set_visible(False)
    return guide


def _rails(ext_ax,axis,items,engine,view,paper):
    """An axis-aligned strip outside the marginal density axis; no arbitrary PDF amplitude."""
    if not items:return
    side=axis=='m2';extent_y=np.arange(len(items))+.5
    # Fix track centres before drawing; set_*bound leaves autoscale enabled
    # and the first/last half-label can otherwise be cut by the axes clip.
    if side:ext_ax.set_xlim(0,len(items))
    else:ext_ax.set_ylim(0,len(items))
    for row,pos in zip(items,extent_y):
        lo,hi=row['extent'];k=row['feature_key'];color=_feature_color(engine,view,k)
        name=_feature_name(engine,view,k)
        if row.get('configuration'):name+=' ('+row['configuration']+')'
        # Put the label beyond the cap with more available room on the log axis.
        # It lies in the same track as its extent and carries no PDF amplitude.
        bounds=ext_ax.get_ylim() if side else ext_ax.get_xlim()
        above=np.log(bounds[1]/hi)>=np.log(lo/bounds[0])
        at=hi if above else lo
        if side:
            ext_ax.vlines(pos,lo,hi,colors=color,lw=1.55)
            ext_ax.plot([pos,pos],[lo,hi],ls='none',marker='_',ms=5,color=color)
            if view['labels']:ext_ax.annotate(name,(pos,at),xytext=(0,3 if above else -3),
                textcoords='offset points',rotation=90,ha='center',va='bottom' if above else 'top',
                fontsize=6.5,color=color,clip_on=True)
        else:
            ext_ax.hlines(pos,lo,hi,colors=color,lw=1.55)
            ext_ax.plot([lo,hi],[pos,pos],ls='none',marker='|',ms=5,color=color)
            if view['labels']:ext_ax.annotate(name,(at,pos),xytext=(3 if above else -3,0),
                textcoords='offset points',ha='left' if above else 'right',va='center',
                fontsize=6.5,color=color,clip_on=True)
    ext_ax.axis('off')


def _metric_number(r,key,with_interval):
    v=r.get(key)
    if v is None or not np.isfinite(v):return '—'
    s=f'{v:.2f}';q=r.get(key+'90')
    if with_interval and q is not None and len(q)>=2 and q[0] is not None and q[-1] is not None:
        s+=f' [{q[0]:.2f},{q[-1]:.2f}]'
    return s


def _draw_metric_table(ax,rows,axis,engine,view,paper,slots):
    ax.set_axis_off()
    ax.set_xlim(0,1);ax.set_ylim(slots+1.8,0)
    ax.text(0,.3,fr'$m_{axis[1]}$ correspondence',va='center',fontweight='semibold',fontsize=10)
    for x,t in [(0,'Joint feature'),(.32,'1D family'),(.60,'Overlap $J$'),(.87,'Capture $C$')]:
        ax.text(x,1.15,t,color=_TRACE,fontsize=8.1,ha='left' if x<.5 else 'center')
    ax.axhline(1.48,color='#9aa3ab',lw=.65)
    for i,r in enumerate(rows):
        y=2.12+i;k=r['feature_key'];name=_feature_name(engine,view,k)
        cfg=r.get('configuration')
        if cfg:name+=f' ({cfg})'
        cols=((0,name,'left'),(.32,_label_1d(paper,axis,r['one_id']),'left'),
              (.60,_metric_number(r,'J',paper.get('metric_intervals')),'center'),
              (.87,_metric_number(r,'C',paper.get('metric_intervals')),'center'))
        for x,t,ha in cols:ax.text(x,y,t,ha=ha,va='center',fontsize=6.5 if paper.get('metric_intervals') else 8.1)
        if i%2==1 and i<len(rows)-1:ax.axhline(y+.48,color='#e8e8e8',lw=.45)


def draw_paper_figure(data,engine,view,paper):
    """Make a flat figure and JSON-ready description of the actually displayed layers.

    `engine` supplies the catalogue already initialized for this request. Global
    display settings passed to it are the same ones used by the surface viewer.
    """
    axes=[axis for axis in ('m1','m2') if paper[axis]]
    pairs=_selected_pairs(data,view,paper,axes)
    rails={a:_extent_records(rs) if paper['extents'] else [] for a,rs in pairs.items()}
    pair_count=max([len(rs) for rs in pairs.values()]+[0]) if paper['metrics'] else 0
    if pair_count>90:
        raise ValueError('Choose at most 90 correspondence rows per visible marginal for one paper figure.')
    joint_in=5.7
    left,bottom,right,top=.82,.72,.21,.23
    gap=.21
    rail_width={a:(.12+.16*len(rs)) if rs else 0 for a,rs in rails.items()}
    if max(rail_width.values(),default=0)>4.5:
        raise ValueError('Choose fewer than 28 distinct projected extents per marginal to keep their labels readable.')
    side=1.75; upper=1.65
    fw=left+joint_in+(gap+side+rail_width['m2'] if 'm2' in axes else 0)+right
    table_h=.24*(pair_count+2.1)+.20 if pair_count else 0.
    # For crowded profile legends reserve a few lines below the data instead of
    # overprinting the joint field or independent features.
    nprof=0
    if paper['projections']:
        nprof=sum(any(k in data.get('profiles',{}) and a in data['profiles'][k] for a in axes)
                  for k in view['selected'] if paper['projection_features'] is None or k in paper['projection_features'])
    profile_footer=(.22*(int(np.ceil(nprof/3)))+.12 if nprof and view['legend'] else 0)
    fh=bottom+table_h+profile_footer+joint_in+(gap+upper+rail_width['m1'] if 'm1' in axes else 0)+top
    xpos,ypos=left,bottom+table_h+profile_footer
    legend,profiles,marginal_key,plans=OrderedDict(),OrderedDict(),OrderedDict(),[]
    report={'density_hpd':{},'color_limits':[],'profile_keys':{a:[] for a in axes},
            'families':{a:[] for a in axes},'pair_ids':{},'metrics':{},'extents':{},
            'reference_saddles':[],'notes':list(data.get('notes',[])),'mass_limits':{}}
    def add_axes(x,y,w,h,**kw):return fig.add_axes((x/fw,y/fh,w/fw,h/fh),**kw)
    with mpl.rc_context(_STYLE):
        fig=plt.figure(figsize=(fw,fh),dpi=120)
        try:
            joint=add_axes(xpos,ypos,joint_in,joint_in)
            joint.set(xscale='log',yscale='log',xlabel=r'$m_1\;[M_\odot]$',ylabel=r'$m_2\;[M_\odot]$')
            limits={}
            for i,a in enumerate(('m1','m2'),1):
                full=np.asarray(data[f'edges{i}'])
                limits[a]=tuple(float(v) for v in (paper.get(a+'_limits') or [full[0],full[-1]]))
                report['mass_limits'][a]=list(limits[a])
            joint.set_xlim(limits['m1']);joint.set_ylim(limits['m2'])
            _mass_ticks(joint.xaxis,limits['m1']);_mass_ticks(joint.yaxis,limits['m2'])
            m1,m2=np.asarray(data['m1']),np.asarray(data['m2'])
            density=np.asarray(data['density']);valid=np.asarray(data['mask'],bool)&np.isfinite(density)
            positive=density[valid & (density>0)]
            if not len(positive):raise ValueError('No positive population density is available for the paper figure.')
            highest=float(positive.max());floor=float(data.get('color_floor',highest*1e-5))
            lowest=max(min(floor,highest*(1.-1e-6)),highest*1e-7,np.finfo(float).tiny)
            report['color_limits']=[lowest,highest]
            cmap=mpl.colormaps[view['cmap']].copy();cmap.set_under('#17151c');cmap.set_bad('white')
            z=np.ma.array(np.maximum(density,np.finfo(float).tiny),mask=~valid)
            mesh=joint.pcolormesh(data['edges1'],data['edges2'],z.T,norm=LogNorm(lowest,highest),cmap=cmap,
                                  shading='flat',rasterized=True,lw=0,edgecolors='none',snap=False,zorder=0)
            bounds=[min(data['edges1'][0],data['edges2'][0],limits['m1'][0],limits['m2'][0])*.99,
                    max(data['edges1'][-1],data['edges2'][-1],limits['m1'][1],limits['m2'][1])*1.01]
            clip=Polygon([(bounds[0],bounds[0]),(bounds[1],bounds[0]),(bounds[1],bounds[1])],
                         closed=True,transform=joint.transData)
            mesh.set_clip_path(clip)
            joint.plot(bounds,bounds,color='#6f6b73',ls=':',lw=.70,zorder=1.8)
            if paper['density_hpd']:
                for lev,threshold in sorted(data['hpd'].items()):
                    lev=float(lev)
                    if lev>.99 and not np.isclose(lev,data['outer_level']):continue
                    if not np.isfinite(threshold):continue
                    if positive.min()<threshold<highest:
                        cs=joint.contour(m1,m2,z.T,levels=[threshold],colors=['#f4f3f2'],alpha=.88,
                                         linewidths=.8,linestyles='-' if np.isclose(lev,.5) else '--',
                                         corner_mask=False,zorder=2)
                        _clip_artist(cs,clip)
                    report['density_hpd'][str(lev)]=float(threshold)
                if report['density_hpd']:
                    levels=', '.join(f'{float(x)*100:g}%' for x in report['density_hpd'])
                    _legend_line(legend,f'Population HPD: {levels}','-')
            _geometry(joint,data,engine,view,paper,plans,legend,report,clip)
            has_guide=False
            for a in axes:
                rwidth=rail_width[a]
                if a=='m1':
                    ax=add_axes(xpos,ypos+joint_in+gap+rwidth,joint_in,upper,sharex=joint)
                    if rwidth:r_ax=add_axes(xpos,ypos+joint_in+.06,joint_in,rwidth,sharex=joint)
                else:
                    ax=add_axes(xpos+joint_in+gap+rwidth,ypos,side,joint_in,sharey=joint)
                    if rwidth:r_ax=add_axes(xpos+joint_in+.06,ypos,rwidth,joint_in,sharey=joint)
                if data['marginal_q'].get(a) is None:
                    ax.set_axis_off();report['notes'].append(f'{a}: marginal quantiles unavailable.')
                else:has_guide |= _marginal(ax,a,data,engine,view,paper,plans,report,profiles,marginal_key)
                if rwidth:_rails(r_ax,a,rails[a],engine,view,paper)
                report['pair_ids'][a]=[p['id'] for p in pairs[a]] if paper['metrics'] or paper['extents'] else []
                report['metrics'][a]=[{k:r.get(k) for k in ('id','feature_key','two_id','configuration','one_id',
                                                 'J','C','J90','C90','common_draws')} for r in pairs[a]] if paper['metrics'] else []
                report['extents'][a]=[{'feature_key':r['feature_key'],'two_id':r.get('two_id'),'extent':r['extent']} for r in rails[a]]
                if (paper['metrics'] or paper['extents']) and not pairs[a]:
                    report['notes'].append(f'{a}: no selected pair with a saved correspondence row.')
            if has_guide:
                report['notes'].append('Shoulder curves on the marginals are scaled front-position guides. Shoulder J and C refer to finite-region projections, not these guides.')
            if paper['extents'] and any(rails.values()):
                report['notes'].append('Coloured rails mark the median left and right endpoints of each selected 2D projected measurement region, not location intervals.')
            if paper['metrics'] and any(pairs.values()):
                report['notes'].append('J and C are saved draw-level posterior medians for the labelled joint–marginal pair; bracketed bounds, if shown, are the saved 5th and 95th percentiles.')
            if any(rails.values()):
                marginal_key['Projected extent']=Line2D([],[],color=_TRACE,marker='|',ms=5,lw=1)
            if marginal_key and view['legend']:
                if len(axes)==2:
                    key_ax=add_axes(xpos+joint_in+gap+rail_width['m2'],ypos+joint_in+gap+rail_width['m1'],side,upper)
                    key_ax.axis('off')
                    key_ax.legend(marginal_key.values(),marginal_key.keys(),loc='center left',
                                  frameon=False,fontsize=8,borderaxespad=0,handlelength=1.6)
                else:legend.update(marginal_key)
            # Use the empty upper triangle as in the template wherever the zoom permits.
            joint_coords=np.asarray([limits['m1'],limits['m2']])
            corner_x=joint_coords[0,0]*(joint_coords[0,1]/joint_coords[0,0])**.44
            corner_y=joint_coords[1,0]*(joint_coords[1,1]/joint_coords[1,0])**.58
            nleg=len(legend) if view['legend'] else 0
            if corner_x<corner_y and nleg<15:
                if nleg:joint.legend(legend.values(),legend.keys(),loc='upper left',
                                     bbox_to_anchor=(.018,.984),frameon=False,borderaxespad=0.,
                                     fontsize=8,labelspacing=.28,handlelength=1.8,handletextpad=.45)
                # Position relative to the actual number of entries, not fixed across all catalogues.
                c_y=max(.48,.915-nleg*.033)
                cax=joint.inset_axes([.038,c_y,.33,.022])
            else:
                # Outside the data when the selected crop is entirely in the physical triangle.
                # Extend the page; preserve *physical* sizes of existing axes and labels.
                old_h=fh;extra=.36+.18*int(np.ceil(nleg/3)) if nleg else .28;fh+=extra
                prior=[(ax,ax.get_position().bounds) for ax in fig.axes]
                fig.set_size_inches(fw,fh)
                for ax,(x,y,w,h) in prior:
                    ax.set_position([x,y*old_h/fh,w,h*old_h/fh])
                if nleg:
                    fig.legend(legend.values(),legend.keys(),loc='upper left',bbox_to_anchor=(left/fw,.996),
                               frameon=False,borderaxespad=0,fontsize=7.7,ncols=3,labelspacing=.20)
                cax=add_axes(fw-2.08,old_h+.04,1.76,.10)
            cb=fig.colorbar(mesh,cax=cax,orientation='horizontal')
            cb.ax.tick_params(which='both',labelsize=7,length=2,pad=1)
            cb.set_label(r'$dP/(d\ln m_1\,d\ln m_2)$',fontsize=9,labelpad=2)
            if profiles and view['legend']:
                fig.legend(profiles.values(),profiles.keys(),loc='center',bbox_to_anchor=(.5,(table_h+profile_footer*.5+.08)/fh),
                           frameon=False,fontsize=8,ncols=min(3,len(profiles)),labelspacing=.26,columnspacing=.95,handlelength=1.4)
            if pair_count:
                metric_axes=[a for a in axes if pairs[a]]
                for i,a in enumerate(metric_axes):
                    w=(fw-left-.2)/len(metric_axes)
                    panel=add_axes(left+i*w,.075,w-.15,table_h-.13)
                    _draw_metric_table(panel,pairs[a],a,engine,view,paper,pair_count)
            _place_labels(fig,plans)
            return fig,report
        except Exception:
            plt.close(fig)
            raise
