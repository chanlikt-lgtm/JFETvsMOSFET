"""Render Figure 8 maps, audit the hot spots and digitize selected paper cuts."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial.distance import cdist

STYLE = {
    'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.labelsize': 9,
    'axes.titlesize': 11, 'axes.titleweight': 'bold', 'axes.spines.top': False,
    'axes.spines.right': False, 'pdf.fonttype': 42, 'savefig.facecolor': 'white',
    'text.color': '#1f2a38', 'axes.labelcolor': '#1f2a38',
    'xtick.color': '#35465a', 'ytick.color': '#35465a',
}
mpl.rcParams.update(STYLE)
BLUE, RED, OCHRE = '#09678d', '#a23c55', '#906929'
DISPLAY = {'mos': ('(a) SiC MOSFET', 6.0), 'jfet': ('(b) High-voltage SiC JFET', 15.8),
           'lv': ('(b inset) LV Si MOSFET', 7.6)}
CUTS = [
    ('mos_vertical', 'mos', np.full(75,4.45), np.linspace(.18,5.75,75),
     'MOSFET drain-side cut', 'Depth (µm)', r'$x=4.45\ \mathrm{\mu m}$'),
    ('jfet_lateral', 'jfet', np.linspace(.14,3.06,91), np.full(91,4.18),
     'JFET neck cut', 'Lateral position (µm)', r'$y=4.18\ \mathrm{\mu m}$'),
    ('lv_vertical', 'lv', np.full(61,1.49), np.linspace(2.15,6.55,61),
     'Low-voltage Si drain-side cut', 'Depth (µm)', r'$x=1.49\ \mathrm{\mu m}$'),
]


def read_run(directory):
    return {key: dict(np.load(directory / f'{key}_fields.npz')) for key in DISPLAY}


def regions(run):
    """Return reproducible diagnostic regions and paper-scale peak averages."""
    out = {}
    for kind, d in run.items():
        x,y = np.meshgrid(d['x'],d['y'])
        j = d['Jabs']
        peak = np.unravel_index(np.argmax(j),j.shape)
        v = j[peak]
        depth = DISPLAY[kind][1]
        shown = y < depth
        if kind == 'mos':
            # 100 nm x 20 nm windows in the transition around the channel exit.
            b = (.10,.02)
            region = (2.75,3.40,0.,.16)
        elif kind == 'jfet':
            b = (.10,.10)
            region = (1.1,2.1,2.5,5.2)
        else:
            b = (.10,.04)
            region = (.76,1.30,0.,.28)
        average, xy = box_peak(d, region, b)
        maxima = {'raw_peak_Acm2': float(v), 'raw_peak_x_um':float(x[peak]),'raw_peak_y_um':float(y[peak]),
             'window_peak_Acm2':average,'window_x_um':xy[0],'window_y_um':xy[1],
             'window_width_um':b[0],'window_depth_um':b[1],
             'jdrain_Acm2':float(d['jdrain']),'max_temperature_C':float(np.max(d['temperature_K'])-273.15),
             'max_E_in_display_Vcm':float(np.max(d['Eabs'][shown]))}
        it = np.unravel_index(np.argmax(d['temperature_K']),d['temperature_K'].shape)
        maxima['temperature_peak_x_um'] = float(d['x'][it[1]])
        maxima['temperature_peak_y_um'] = float(d['thermal_y'][it[0]])
        if kind=='mos':
            i = np.argmin(abs(d['x']-2.9))
            thickness = np.clip(np.minimum(d['ye'][1:],.10)-d['ye'][:-1],0,None)
            maxima['channel_sheet_Jx_Acm'] = float(-np.dot(d['Jx'][:,i],thickness)*1e-4)
            maxima['channel_sheet_cut_x_um'] = float(d['x'][i])
        if kind=='jfet':
            max_midgate = np.max(j[(x>1.4)&(x<1.8)&(y>2.8)&(y<4.3)])
            maxima['midgate_to_average_drain'] = float(max_midgate/d['jdrain'])
            maxima['symmetry_max_relative'] = float(np.max(abs(j-j[:,::-1]))/max_midgate)
        out[kind] = maxima
    out['cascode_Vx_V'] = float(run['lv']['contact_bias_V'][2])
    return out


def box_peak(d, region, size):
    """Maximise the area-mean |J| over physical boxes of fixed size."""
    xmin,xmax,ymin,ymax = region
    w,h = size
    x = np.arange(xmin+w/2,xmax-w/2+1e-10,.01)
    y = np.arange(ymin+h/2,ymax-h/2+1e-10,min(h/4,.025))
    def integrate_overlaps(bounds,ct,span):
        return np.maximum(0,np.minimum(bounds[1:][None,:],ct[:,None]+span/2)-
                              np.maximum(bounds[:-1][None,:],ct[:,None]-span/2))
    u = integrate_overlaps(d['xe'],x,w)
    v = integrate_overlaps(d['ye'],y,h)
    mean = (v @ d['Jabs'] @ u.T)/(w*h)
    iy,ix = np.unravel_index(np.argmax(mean),mean.shape)
    return float(mean[iy,ix]),(float(x[ix]),float(y[iy]))


def draw_edges(ax,d,kind):
    if kind == 'mos':
        ax.plot([0,3,3],[1,1,0],color='white',alpha=.76,lw=.85)
        ax.plot([.3,.3,2.58,2.58,2.8,2.8],[0,.37,.37,.10,.10,0],
                color='white',alpha=.76,lw=.85)
        top = [(0,1.45,'Source'),(1.45,5,'Gate oxide')]
    elif kind=='jfet':
        ax.plot([0,.99,.99],[3.8,3.8,0],color='white',alpha=.76,lw=.85)
        ax.plot([3.2,2.21,2.21],[3.8,3.8,0],color='white',alpha=.76,lw=.85)
        ax.axhline(13.8,color='white',alpha=.45,lw=.7)
        top = [(0,.40,'Gate'),(.99,2.21,'Source'),(2.80,3.2,'Gate')]
    else:
        ax.plot([0,1.12,1.12],[.80,.80,0],color='white',alpha=.76,lw=.85)
        ax.plot([.22,.22,.80,.80],[0,.19,.19,0],
                color='white',alpha=.76,lw=.85)
        ax.axhline(6.8,color='white',alpha=.45,lw=.7)
        top = [(0,.70,'Source'),(.70,1.72,'Gate oxide')]
    for a,b,label in top:
        trans=ax.get_xaxis_transform()
        ax.plot([a,b],[1.007,1.007],color=BLUE if label=='Source' else '#74583b',
                lw=1.9,solid_capstyle='butt',transform=trans,clip_on=False)
        ax.text((a+b)/2,1.025,label,transform=trans,ha='center',va='bottom',
                fontsize=7,color=BLUE if label=='Source' else '#74583b')


def field_map(runs, metrics, folder):
    fig = plt.figure(figsize=(10.0,5.0),layout='constrained')
    gs = fig.add_gridspec(2,3,height_ratios=(1.,.085))
    norm = mpl.colors.LogNorm(1,3e5)
    for i,(kind,(title,depth)) in enumerate(DISPLAY.items()):
        d = runs[kind]
        ax = fig.add_subplot(gs[0,i])
        z = d['Jabs']
        mesh = ax.pcolormesh(d['xe'],d['ye'],np.maximum(z,1),
                             cmap='magma',norm=norm,rasterized=True,shading='flat')
        draw_edges(ax,d,kind)
        dmt=metrics[kind]
        ax.plot(dmt['window_x_um'],dmt['window_y_um'],marker='o',ms=5.7,
                mfc='none',mec='#66ebdf',mew=1.25)
        if kind=='mos':
            ax.plot([4.45,4.45],[.18,5.75],lw=.95,ls='--',color='white',alpha=.78)
            iax=ax.inset_axes([.105,.055,.53,.21])
            iax.pcolormesh(d['xe'],d['ye'],np.maximum(z,1),cmap='magma',
                           norm=norm,rasterized=True,shading='flat')
            iax.axvline(2.8,color='white',ls='--',lw=.7)
            iax.axvline(3.0,color='white',ls='--',lw=.7)
            iax.plot(dmt['window_x_um'],dmt['window_y_um'],marker='o',ms=4.5,
                     mfc='none',mec='#66ebdf',mew=1.1)
            iax.set(xlim=(2.67,3.24),ylim=(.05,0),xticks=[2.8,3.,3.2],yticks=[0,.05],
                    title='Gate interface zoom')
            iax.title.set_fontsize(7)
            iax.title.set_color('white')
            iax.tick_params(axis='both',labelsize=6,pad=1,colors='white',length=2)
            for spine in iax.spines.values():
                spine.set_visible(True)
                spine.set_color('white')
            iax.tick_params(axis='both',direction='inout')
        elif kind=='jfet':
            ax.plot([.14,3.06],[4.18,4.18],lw=.95,ls='--',color='white',alpha=.65)
        else:
            ax.plot([1.49,1.49],[2.15,6.55],lw=.95,ls='--',color='white',alpha=.70)
        ax.set(xlim=(0,d['xe'][-1]),ylim=(depth,0),xlabel='Lateral position (µm)',
               ylabel='Depth (µm)' if i==0 else '')
        ax.set_title(title,loc='left',pad=22)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color('#52576a')
        ax.tick_params(labelsize=8)
    cax = fig.add_subplot(gs[1,:])
    fig.colorbar(mesh,cax=cax,orientation='horizontal',extend='max',
                 ticks=[1,10,100,1e3,1e4,1e5,3e5],
                 format=mpl.ticker.FixedFormatter(
                     [r'$10^0$',r'$10^1$',r'$10^2$',r'$10^3$',
                      r'$10^4$',r'$10^5$',r'$3\times10^5$']))
    cax.set_xlabel(r'Total conventional current density $|\mathbf{J}_n+\mathbf{J}_p|$ (A/cm$^2$)')
    fig.suptitle('Short-circuit current density at 4 µs',ha='left',x=.032,
                 fontsize=15,fontweight='bold')
    save(fig,folder,'Figure8_Current_Density')
    return


def save(fig,folder,name):
    for suffix in ['png','pdf']:
        fig.savefig(folder/f'{name}.{suffix}',dpi=230)
    plt.close(fig)


def pdf_images(pdf):
    import fitz
    with fitz.open(pdf) as doc:
        page = next((p for p in doc if 'Fig. 8 2D log current density plots' in
                     ' '.join(p.get_text().split())), None)
        if page is None:
            raise ValueError('Figure 8 page was not found in the source PDF')
        target_names = {(613,644):'mos',(613,594):'jfet'}
        out = {}
        for entry in page.get_images():
            shape = entry[2],entry[3]
            if shape in target_names:
                pm = fitz.Pixmap(doc,entry[0])
                arr = np.frombuffer(pm.samples,np.uint8).reshape(pm.height,pm.width,pm.n)[...,:3]
                out[target_names[shape]] = arr
        return out


def palette(img, panel):
    if panel == 'mos':
        lo,hi,start,step,x1,x2 = 363,596,373.0,41.14,75,116
    else:
        lo,hi,start,step,x1,x2 = 342,568,352.30,39.25,397,438
    y = np.arange(lo,hi)
    rgb = np.median(img[y,x1:x2,:],axis=1)
    saturation = (rgb.max(axis=1)-rgb.min(axis=1))/np.maximum(rgb.max(axis=1),1)
    # Select the strongly saturated centres of the printed swatches.
    selected = (saturation>.8) & (rgb.max(axis=1)>209)
    return rgb[selected],5-(y[selected]-start)/step


def sample_paper(img,kind,x,y):
    panel = 'mos' if kind=='mos' else 'jfet'
    colors, logj = palette(img,panel)
    if kind=='mos':
        col,row = 40.3 + x*112.05,60.5 + y*89.8
    else:
        col=41.0+x*175.0
        row_origin=30.6 if kind=='jfet' else 386.5
        row=row_origin + y*21.74
    col,row = np.rint(col).astype(int),np.rint(row).astype(int)
    pixel = np.array([np.median(img[b-1:b+2,a-1:a+2,:].reshape(-1,3),axis=0)
                      for a,b in zip(col,row)])
    dist = cdist(pixel,colors)
    match = np.argmin(dist,axis=1)
    values = logj[match]
    confidence = (dist[np.arange(len(match)),match] < 54)
    confidence &= (pixel.max(axis=1)-pixel.min(axis=1)) > 110
    valid = confidence & (values>.12) & (values<5.1)
    floor = confidence & (values<=.12)
    return np.where(valid,values,np.nan), np.where(floor,1,np.where(valid,0,2))


def comparison(runs, folder, pdf):
    rows=[]
    model_color=BLUE
    ref_color=RED
    images = pdf_images(pdf) if pdf else {}
    fig,axes = plt.subplots(1,3,figsize=(10.4,3.55),layout='constrained')
    for ax,(cut,kind,x,y,title,axis,constant) in zip(axes,CUTS):
        d=runs[kind]
        log_interp = RegularGridInterpolator((d['y'],d['x']),
                            np.log10(np.maximum(d['Jabs'],1e-90)),bounds_error=False)
        # Digitization references point samples away from labels; the model
        # line uses log-space interpolation on the nonuniform mesh.
        calculated=log_interp(np.column_stack([y,x]))
        reference,status=sample_paper(images['mos' if kind=='mos' else 'jfet'],kind,x,y) if images else (
            np.full_like(x,np.nan),np.full(len(x),2))
        xpos=x if kind=='jfet' else y
        ax.plot(xpos,10**np.maximum(calculated,0),label='Coupled PDE',color=model_color,lw=1.8)
        good = status==0
        ax.scatter(xpos[good][::3],10**reference[good][::3],s=13,facecolor='white',
                   edgecolor=ref_color,linewidth=.85,label='Paper Fig. 8 colors')
        low = status==1
        if low.any():
            ax.scatter(xpos[low][::3],np.full(len(xpos[low][::3]),1.1),marker='v',
                       color=ref_color,s=10,alpha=.6,label='Paper display floor')
        ax.text(.03,.07,constant,transform=ax.transAxes,fontsize=7.5)
        ax.set(yscale='log',ylim=(1,3e5),xlabel=axis,title=title)
        ax.grid(True,which='major',alpha=.24,lw=.55)
        ax.tick_params(labelsize=8)
        if ax is axes[0]:
            ax.set_ylabel(r'$|\mathbf{J}|$ (A/cm$^2$)')
            if images:
                ax.legend(loc='upper right',frameon=False,fontsize=7)
        for px,py,lc,lr,st in zip(x,y,calculated,reference,status):
            rows.append([cut,kind,px,py,10**lc,10**lr if np.isfinite(lr) else '',
                         {0:'within_palette',1:'display_floor',2:'unavailable'}[int(st)]])
    fig.suptitle('Current-density cuts through the simulated and published maps',
                 fontsize=13,fontweight='bold',ha='left',x=.02)
    save(fig,folder,'Figure8_Current_Cuts')
    with (folder/'Figure8_Current_Cuts.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['cut','device','x_um','depth_um','sim_J_Acm2','paper_J_Acm2_est','paper_status'])
        writer.writerows(rows)
    return rows


def thermal_plot(runs, basedir, folder):
    series = np.genfromtxt(basedir/'transient.csv',delimiter=',',names=True)
    fig, axes = plt.subplots(1,2,figsize=(8.5,3.15),layout='constrained')
    for kind,label,col in [('mos','SiC MOSFET',BLUE),('jfet','High-voltage SiC JFET',RED),
                           ('lv','Low-voltage Si MOSFET',OCHRE)]:
        if kind != 'lv':
            axes[0].plot(series['t_us'],series[kind+'_jdrain'],lw=1.8,color=col,
                         label='Cascode pair' if kind=='jfet' else label)
        axes[1].plot(series['t_us'],series[kind+'_thermal_peak_K']-273.15,
                     lw=1.8,color=col,label=label)
    axes[0].set(xlabel='Short-circuit time (µs)',ylabel=r'Drain current / active area (A/cm$^2$)',
                xlim=(0,4),title='Cell-averaged drain current')
    axes[1].set(xlabel='Short-circuit time (µs)',ylabel='Peak lattice temperature (°C)',
                xlim=(0,4),title='Electrothermal feedback')
    axes[0].legend(loc='upper right',fontsize=7,frameon=False)
    axes[1].legend(loc='upper left',fontsize=7,frameon=False)
    for ax in axes:
        ax.grid(True,alpha=.25,lw=.6)
    save(fig,folder,'Figure8_Pulse')


def summarize_cuts(rows):
    out={}
    for cut in ('mos_vertical','jfet_lateral','lv_vertical'):
        b=np.array([[float(r[4]),float(r[5])] for r in rows if r[0]==cut and r[6]=='within_palette'])
        if not len(b):
            continue
        good=(b[:,0]>1) & (b[:,1]>1)
        use=b[good]
        if len(use):
            error=np.log10(use[:,0]/use[:,1])
            out[cut]={'pixels_used':len(b),'both_above_floor':len(use),
                      'median_log10_model_over_paper':float(np.median(error)),
                      'median_absolute_log10_difference':float(np.median(abs(error)))}
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--pdf',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--extra-check',type=Path,action='append',default=[])
    arg=p.parse_args()
    arg.output.mkdir(parents=True,exist_ok=True)
    data=read_run(arg.run)
    summary=regions(data)
    field_map(data,summary,arg.output)
    rows=comparison(data,arg.output,arg.pdf)
    thermal_plot(data,arg.run,arg.output)
    summary['paper_cut_comparison']=summarize_cuts(rows)
    summary['extra_runs']={d.name:regions(read_run(d)) for d in arg.extra_check}
    (arg.output/'Figure8_Summary.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__ == '__main__':
    main()
