"""Repeat the 4 µs electrical solve on a refined mesh at the base temperature field."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from fig8_plot import read_run
from fig8_run import HeatGrid, cascode, save_grid
from fig8_solver import Device, bias


def interpolate(old_y, old_x, values, new_y, new_x):
    x, y = np.meshgrid(np.clip(new_x, old_x[0], old_x[-1]),
                       np.clip(new_y, old_y[0], old_y[-1]))
    interpolation = RegularGridInterpolator((old_y, old_x), values)
    return interpolation(np.stack([y, x], axis=-1))


def rerun(base_path, destination, refinement, area_ratio, doping, mobility_scale):
    base = read_run(base_path)
    destination.mkdir(parents=True, exist_ok=True)
    devices = {kind: Device(kind,refinement,doping,mobility_scale) for kind in base}
    heat = {kind: HeatGrid(d) for kind,d in devices.items()}
    guess, temperature, thermal_fields = {}, {}, {}
    for kind,d in devices.items():
        old = base[kind]
        shape = (len(old['y']),len(old['x']))
        guess[kind] = np.concatenate([
            interpolate(old['y'],old['x'],part.reshape(shape),d.y,d.x).ravel()
            for part in np.split(old['state'],3)])
        thermal_fields[kind] = interpolate(old['thermal_y'],old['x'],
            old['temperature_K'],heat[kind].y,d.x).ravel()
        temperature[kind] = thermal_fields[kind][:d.count]
    bm = base['mos']['contact_bias_V']
    m = devices['mos'].result(bm,temperature['mos'],guess['mos'])
    vx0 = float(base['lv']['contact_bias_V'][2])
    vx,h,l,_ = cascode(devices['jfet'],devices['lv'],
        (temperature['jfet'],temperature['lv']),vx0,(guess['jfet'],guess['lv'],area_ratio))
    for kind,result,b in [('mos',m,bm),('jfet',h,bias(vs=vx,vd=400)),('lv',l,bias(vd=vx,vg=20))]:
        save_grid(destination,devices[kind],heat[kind],result,thermal_fields[kind],b)
        print(kind,devices[kind].nx,devices[kind].ny,f"{result['jdrain']:.4f} A/cm2")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--refine',type=float,default=1.30)
    p.add_argument('--area-ratio',type=float,default=1.)
    p.add_argument('--channel-doping',type=float,default=3.5e16)
    p.add_argument('--surface-mobility-scale',type=float,default=1.)
    a = p.parse_args()
    if min(a.refine,a.area_ratio,a.channel_doping,a.surface_mobility_scale)<=0:
        p.error('Model parameters must be positive.')
    rerun(a.base,a.output,a.refine,a.area_ratio,a.channel_doping,a.surface_mobility_scale)


if __name__ == '__main__':
    main()
