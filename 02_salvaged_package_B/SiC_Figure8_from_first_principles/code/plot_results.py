#!/usr/bin/env python3
"""Plot solved triangle fields without fitting or painting a target image."""
from pathlib import Path
import argparse,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.colors import LogNorm,LinearSegmentedColormap
from matplotlib.patches import Rectangle

TCAD=LinearSegmentedColormap.from_list('tcad_current',['#e300ee','#9200e9','#002afa','#00b7f1','#00ebc4','#3de200','#edeb00','#ffac00','#ff2500'])
plt.rcParams.update({'font.size':10,'axes.titlesize':12,'figure.facecolor':'white',
                     'axes.spines.top':False,'axes.spines.right':False,
                     'pdf.fonttype':42,'savefig.facecolor':'white'})


def load(path):
    with np.load(path) as z:return {k:z[k] for k in z.files}


def geometry(ax,kind):
    if kind=='MOSFET':
        ax.plot([0,3,3],[1,1,0],color='#15243a',lw=.9)
        ax.plot([.3,2.8,2.8],[.2,.2,0],color='#15243a',lw=.9)
        ax.add_patch(Rectangle((2.7,-.05),2.3,.05,facecolor='#dddddd',edgecolor='#15243a',lw=.8))
        ax.plot([.3,2.65],[-.13,-.13],color='#172b3a',lw=3)
        ax.plot([2.7,5],[-.13,-.13],color='#172b3a',lw=3)
        ax.text(1.25,-.22,'Source / body',ha='center',va='bottom',fontsize=9)
        ax.text(3.9,-.22,'Gate: 20 V',ha='center',va='bottom',fontsize=9)
        ax.set_xlim(0,5);ax.set_ylim(6,-.5)
    else:
        ax.plot([0,1,1],[4,4,2.8],color='#15243a',lw=.9)
        ax.plot([2.2,2.2,3.2],[2.8,4,4],color='#15243a',lw=.9)
        ax.plot([1,2.2],[2.8,2.8],color='#15243a',lw=.65,ls='--')
        ax.plot([1,2.2],[-.13,-.13],color='#172b3a',lw=3)
        ax.text(1.6,-.35,'Internal source',ha='center',va='bottom',fontsize=9)
        ax.text(.43,1.3,'p+ gate',ha='center',color='white',fontsize=9,weight='bold')
        ax.text(2.77,1.3,'p+ gate',ha='center',color='white',fontsize=9,weight='bold')
        ax.set_xlim(0,3.2);ax.set_ylim(14.3,-.8)
    ax.set_xlabel('Lateral position x (µm)');ax.set_ylabel('Depth y (µm)')


def plot_current(mos,jfet,out,title):
    fig,axes=plt.subplots(1,2,figsize=(11,6),layout='constrained')
    for ax,data,kind,label in zip(axes,[mos,jfet],['MOSFET','JFET'],['(a) SiC MOSFET','(b) SiC JFET in reduced cascode']):
        mesh=mtri.Triangulation(data['x_cm']*1e4,data['y_cm']*1e4,data['triangles'])
        current=np.maximum(data['J_A_cm2'],1e-30)
        im=ax.tripcolor(mesh,facecolors=current,norm=LogNorm(1,1e5),cmap=TCAD,shading='flat',rasterized=True)
        geometry(ax,kind);ax.set_title(label,loc='left',pad=16,weight='bold')
    cb=fig.colorbar(im,ax=axes,shrink=.85,pad=.03,extend='both')
    cb.set_label(r'Total conduction current density $|\mathbf{J}_n+\mathbf{J}_p|$ (A/cm²)')
    cb.set_ticks([1,10,100,1000,10000,100000])
    fig.suptitle(title,fontsize=15,weight='bold')
    fig.supxlabel('Common published color limits; values outside them saturate. The LV silicon die is represented by a circuit resistor.',fontsize=9)
    for ext in ['png','pdf']:fig.savefig(out/f'figure8_current_density.{ext}',dpi=220)
    plt.close(fig)


def plot_detail(mos,jfet,out):
    """Show the computed peaks without the published color-scale ceiling."""
    fig,axes=plt.subplots(1,2,figsize=(11,4.7),layout='constrained')
    for ax,data,label in zip(axes,[mos,jfet],['MOSFET: surface-channel exit','JFET: gate-controlled opening']):
        x=data['x_cm']*1e4;y=data['y_cm']*1e4;tri=data['triangles']
        mesh=mtri.Triangulation(x,y,tri)
        current=np.maximum(data['J_A_cm2'],1e-30)
        im=ax.tripcolor(mesh,facecolors=current,norm=LogNorm(1e2,1e7),cmap=TCAD,shading='flat',rasterized=True)
        k=int(np.argmax(current));xc=float(x[tri[k]].mean());yc=float(y[tri[k]].mean())
        ax.plot(xc,yc,'+',color='black',ms=9,mew=1.3)
        ax.set_title(label,loc='left',weight='bold')
        ax.set_xlabel('Lateral position x (µm)');ax.set_ylabel('Depth y (µm)')
        ax.text(.03,.05,f'Element peak: {current.max():.3g} A/cm²',transform=ax.transAxes,fontsize=10,
                bbox=dict(facecolor='white',alpha=.9,edgecolor='none',pad=4))
    axes[0].set_xlim(2.7,3.25);axes[0].set_ylim(.20,-.003)
    axes[0].plot([2.8,2.8],[0,.2],color='#15243a',lw=.7)
    axes[0].plot([3,3],[0,.2],color='#15243a',lw=.7)
    axes[1].set_xlim(.7,2.5);axes[1].set_ylim(4.8,2.6)
    axes[1].plot([.7,1,1],[4,4,2.6],color='#15243a',lw=.7)
    axes[1].plot([2.2,2.2,2.5],[2.6,4,4],color='#15243a',lw=.7)
    fig.colorbar(im,ax=axes,label='Total conduction current density (A/cm²)',extend='both',shrink=.85)
    fig.suptitle('Resolved current constrictions at 4 µs',fontsize=15,weight='bold')
    fig.supxlabel('Peak locations are triangle centroids. The classical MOS surface peak is mesh sensitive; it is not a validated physical maximum.',fontsize=9)
    for ext in ['png','pdf']:fig.savefig(out/f'current_density_details.{ext}',dpi=220)
    plt.close(fig)


def plot_temperature(mos,jfet,out):
    fig,axes=plt.subplots(1,2,figsize=(10.5,5.8),layout='constrained')
    vmin=300;vmax=max(np.max(mos['temperature_K']),np.max(jfet['temperature_K']))
    for ax,data,label in zip(axes,[mos,jfet],['SiC MOSFET','SiC JFET']):
        mesh=mtri.Triangulation(data['x_cm']*1e4,data['y_cm']*1e4,data['triangles'])
        im=ax.tripcolor(mesh,data['temperature_K'],vmin=vmin,vmax=vmax,cmap='inferno',shading='gouraud',rasterized=True)
        ax.set_ylim(min(30,float(np.max(data['y_cm'])*1e4)),0)
        ax.set_xlabel('Lateral position x (µm)');ax.set_ylabel('Depth y (µm)')
        ax.set_title(label,loc='left',weight='bold')
        ind=int(np.argmax(data['temperature_K']))
        ax.plot(data['x_cm'][ind]*1e4,data['y_cm'][ind]*1e4,'+',color='#00d7ff',ms=9,mew=1.5)
        ax.text(.03,.04,f"Peak {np.max(data['temperature_K']):.1f} K\n({np.max(data['temperature_K'])-273.15:.1f} °C)",transform=ax.transAxes,color='white',fontsize=10,
                bbox=dict(facecolor='black',alpha=.55,edgecolor='none',pad=5))
    fig.colorbar(im,ax=axes,label='Lattice temperature (K)',shrink=.85)
    fig.suptitle('Computed lattice temperature after 4 µs',fontsize=15,weight='bold')
    fig.supxlabel('Thermal substrate extends to 80 µm; displayed window is cropped. Chosen thermal properties are stated in the report.',fontsize=9)
    for ext in ['png','pdf']:fig.savefig(out/f'temperature_4us.{ext}',dpi=220)
    plt.close(fig)


def plot_jfet_components(data,out):
    fig,axes=plt.subplots(1,3,figsize=(12,5.6),layout='constrained')
    mesh=mtri.Triangulation(data['x_cm']*1e4,data['y_cm']*1e4,data['triangles'])
    values=[data['J_A_cm2'],np.hypot(data['Jnx'],data['Jny']),np.hypot(data['Jpx'],data['Jpy'])]
    titles=[r'Total $|\mathbf{J}_n+\mathbf{J}_p|$',r'Electrons $|\mathbf{J}_n|$',r'Holes $|\mathbf{J}_p|$']
    for ax,value,title in zip(axes,values,titles):
        im=ax.tripcolor(mesh,facecolors=np.maximum(value,1e-30),norm=LogNorm(1,1e5),cmap=TCAD,shading='flat',rasterized=True)
        geometry(ax,'JFET');ax.set_title(title,loc='left',weight='bold',pad=16)
    fig.colorbar(im,ax=axes,label='Conduction current density magnitude (A/cm²)',extend='both',shrink=.85)
    fig.suptitle('JFET carrier components at 4 µs',fontsize=15,weight='bold')
    fig.supxlabel('Local hole currents occur in hot p+ gates in this reduced thermal-transport model; they are not a validated prediction of the source figure.',fontsize=8.5)
    for ext in ['png','pdf']:fig.savefig(out/f'jfet_current_components.{ext}',dpi=220)
    plt.close(fig)


def plot_history(mos_dir,jfet_dir,out):
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.1),layout='constrained')
    for directory,label,color in [(mos_dir,'SiC MOSFET','#c55521'),(jfet_dir,'SiC JFET + assumed LV resistance','#007a87')]:
        records=json.loads((directory/'history.json').read_text())
        first=load(directory/'initial_fields.npz');width=float(np.ptp(first['x_cm']))
        if 'contact_current_A_per_cm' in first:
            initial_current=float(first['contact_current_A_per_cm'][-1])
        else:
            settings=json.loads((directory/'summary.json').read_text())
            source=(first['y_cm']<1e-10)&(first['x_cm']>1.1e-4)&(first['x_cm']<2.1e-4)
            initial_current=float(first['Un_V'][source].mean())/(settings['cascode_LV_resistance_area_ohm_cm2']/width)
        t=np.r_[0.,np.array([r['time_s'] for r in records])*1e6]
        axes[0].plot(t,[initial_current/width]+[r['average_current_density_A_cm2'] for r in records],color=color,lw=2,label=label)
        axes[1].plot(t,[float(first['temperature_K'].max())]+[r['Tmax_K'] for r in records],color=color,lw=2,label=label)
    axes[0].set_ylabel('Mean cell current density (A/cm²)');axes[1].set_ylabel('Peak lattice temperature (K)')
    for ax in axes:ax.set_xlabel('Heating time (µs)');ax.grid(alpha=.2);ax.set_xlim(0,4)
    axes[0].legend(frameon=False,fontsize=9)
    fig.suptitle('Quasi-static electrical response during the heat pulse',fontsize=14,weight='bold')
    fig.supxlabel('Cold, fully on initial state. The gate rise, switching displacement current, and turn-off are outside this model.',fontsize=9)
    for ext in ['png','pdf']:fig.savefig(out/f'electrothermal_history.{ext}',dpi=220)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mos',type=Path,required=True);p.add_argument('--jfet',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    plot_current(load(a.mos/'fields_4us.npz'),load(a.jfet/'fields_4us.npz'),a.out,'Figure 8 reconstruction: current density at 4 µs')
    plot_detail(load(a.mos/'fields_4us.npz'),load(a.jfet/'fields_4us.npz'),a.out)
    plot_temperature(load(a.mos/'thermal_domain_4us.npz'),load(a.jfet/'thermal_domain_4us.npz'),a.out)
    plot_jfet_components(load(a.jfet/'fields_4us.npz'),a.out)
    plot_history(a.mos,a.jfet,a.out)
