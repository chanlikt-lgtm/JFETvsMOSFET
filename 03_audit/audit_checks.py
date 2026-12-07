"""Additional checks for the Figure 8 audit, using the released Python solver."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parent / 'solver_release'))
from fig8_plot import CUTS, box_peak, palette, pdf_images, read_run, regions
from fig8_run import cascode
from fig8_solver import Device, DRAIN, EPS0, GATE, NREF, Q, SOURCE, bias


WINDOWS = {'mos': ((2.75, 3.40, 0., .16), (.10, .02)),
           'jfet': ((1.1, 2.1, 2.5, 5.2), (.10, .10)),
           'lv': ((.76, 1.30, 0., .28), (.10, .04))}


def exact_window(field, kind):
    """Maximize the overlap integral of a piecewise-constant field."""
    (xlo, xhi, ylo, yhi), (width, height) = WINDOWS[kind]

    def weights(edges, lo, hi, size):
        lo, hi = lo + size / 2, hi - size / 2
        knots = np.r_[edges - size / 2, edges + size / 2, lo, hi]
        centers = np.unique(knots[(knots >= lo) & (knots <= hi)])
        upper = np.minimum(centers[:, None] + size / 2, edges[1:])
        lower = np.maximum(centers[:, None] - size / 2, edges[:-1])
        return centers, np.maximum(0, upper - lower)

    x, wx = weights(field['xe'], xlo, xhi, width)
    y, wy = weights(field['ye'], ylo, yhi, height)
    mean = wy @ field['Jabs'] @ wx.T / (width * height)
    iy, ix = np.unravel_index(np.argmax(mean), mean.shape)
    return float(mean[iy, ix]), float(x[ix]), float(y[iy])


def read_series(directory):
    return np.genfromtxt(directory / 'transient.csv', delimiter=',', names=True)


def endpoint_diagnostics(kind, d, series):
    dev = Device(kind)
    temperature = d['temperature_K'][:dev.ny].ravel()
    psi, ln, lp = np.split(d['state'], 3)
    _, _, nc, nv = dev.mat.bands(temperature)
    n, p = NREF * np.exp(ln), NREF * np.exp(lp)
    data = dev.setup(d['contact_bias_V'], temperature)
    face_j = d['Jn_faces'] + d['Jp_faces']
    terminal = face_j[dev.terminal] * dev.area[dev.terminal] / dev.xe[-1]
    term = np.bincount(dev.term_type, weights=terminal, minlength=4)
    jy = face_j[dev.edge_axis_counts[0]:dev.internal_count].reshape(dev.ny - 1, dev.nx)
    drain = float(-term[DRAIN])
    row_err = np.max(np.abs(-jy @ dev.dx / dev.xe[-1] - drain)) / drain
    phi_b = data['phib']
    ohmic_disp = (psi[dev.ohmic_cell] - phi_b) * dev.area[dev.terminal] / dev.d[dev.terminal]
    gate = d['contact_bias_V'][GATE] + getattr(dev, 'gate_offset', 0.)
    oxide_disp = dev.gate_cap * (psi[dev.osc_gate] - gate)
    charge = Q * (p - n + dev.doping) * dev.cellarea * 1e-8
    displacement = EPS0 * dev.mat.epsr * (sum(ohmic_disp) + sum(oxide_disp))
    gauss_scale = max(abs(displacement), abs(sum(charge)))
    gauss_error = abs(displacement - sum(charge)) / gauss_scale
    port_power = -np.dot(d['contact_bias_V'], term)
    volume = dev.cellarea * 1e-4 / dev.xe[-1]
    heat = d['heat'].ravel()
    internal_power = np.dot(heat, volume)
    work_from_boundary = -np.dot(phi_b, terminal)
    negative_fraction = -np.dot(np.minimum(0, heat), volume) / np.dot(np.maximum(0, heat), volume)
    rng = np.random.default_rng(524)
    direction = rng.standard_normal(d['state'].size)
    _, jacobian = dev.assemble(d['state'], data, True)
    slope = jacobian @ direction
    jac_errors = {}
    for h in (3e-7, 1e-7, 3e-8, 1e-8, 3e-9):
        fd = (dev.assemble(d['state'] + h * direction, data) -
              dev.assemble(d['state'] - h * direction, data)) / (2*h)
        jac_errors[str(h)] = float(np.linalg.norm(fd - slope, np.inf) / np.linalg.norm(slope, np.inf))
    state_maximum = np.argmax(d['Jabs'])
    dt = np.diff(series['t_us']) * 1e-6
    if kind == 'mos':
        applied_power = 400 * series['mos_jdrain']
    elif kind == 'jfet':
        applied_power = 400 * series['jfet_jdrain'] - series['Vx_V'] * (
            series['lv_jdrain'] - series['cascode_node_balance_Acm2'])
    else:
        applied_power = series['Vx_V'] * series['lv_jdrain']
    end = series[-1]
    stored = end[f'{kind}_stored_energy_Jcm2']
    removed = end[f'{kind}_removed_energy_Jcm2']
    supplied = end[f'{kind}_input_energy_Jcm2']
    heat_position = np.unravel_index(np.argmax(d['temperature_K']), d['temperature_K'].shape)
    return {
        'worst_terminal_residual': float(np.max(series[f'{kind}_current_balance'])),
        'largest_interior_row_relative_current_error': float(row_err),
        'gauss_relative_error': float(gauss_error),
        'hot_jacobian_relative_errors': jac_errors,
        'max_n_over_Nc': float(np.max(n / nc)),
        'max_p_over_Nv': float(np.max(p / nv)),
        'point_peak_n_over_Nc': float(n[state_maximum] / nc[state_maximum]),
        'point_peak_p_over_Nv': float(p[state_maximum] / nv[state_maximum]),
        'point_peak_T_K': float(temperature[state_maximum]),
        'point_peak_xy_um': [float(dev.X.ravel()[state_maximum]), float(dev.Y.ravel()[state_maximum])],
        'heat_peak_xy_um': [float(d['x'][heat_position[1]]), float(d['thermal_y'][heat_position[0]])],
        'field_work_Wcm2': float(internal_power),
        'field_work_relative_error': float(abs(internal_power - work_from_boundary) / abs(work_from_boundary)),
        'port_work_Wcm2': float(port_power),
        'negative_to_positive_field_work': float(negative_fraction),
        'source_energy_Jcm2': float(supplied),
        'port_energy_Jcm2': float(np.dot(dt, applied_power[:-1])),
        'stored_energy_Jcm2': float(stored),
        'back_energy_Jcm2': float(removed),
        'energy_balance_relative': float(abs(stored + removed - supplied) / supplied),
        'source_out_Acm2': float(term[SOURCE]),
        'gate_out_Acm2': float(term[GATE]),
    }


def compare_cuts(run, reference):
    images = pdf_images(reference)
    for key, kind, x, y, _, _, _ in CUTS:
        d = run[kind]
        f = RegularGridInterpolator((d['y'], d['x']), np.log10(d['Jabs']), bounds_error=False)
        sim = f(np.column_stack([y, x]))
        colors = images['mos' if kind == 'mos' else 'jfet']
        palette_rgb, palette_log = palette(colors, kind)
        col_scale, row_scale = (112.05, 89.8) if kind == 'mos' else (175., 21.74)
        x0, y0 = {'mos': (40.3, 60.5), 'jfet': (41., 30.6), 'lv': (41., 386.5)}[kind]
        for origin_label, origin in [('release', y0)] + ([('surface', 414.)] if kind == 'lv' else []):
            for di in range(-2, 3):
                for dj in range(-2, 3):
                    col = np.rint(x0 + x * col_scale).astype(int) + di
                    row = np.rint(origin + y * row_scale).astype(int) + dj
                    pix = np.array([np.median(colors[r-1:r+2, c-1:c+2].reshape(-1, 3), axis=0)
                                    for c, r in zip(col, row)])
                    distance = cdist(pix, palette_rgb)
                    nearest = np.argmin(distance, axis=1)
                    logref = palette_log[nearest]
                    confident = (np.min(distance, axis=1) < 54.) & (np.ptp(pix, axis=1) > 110.)
                    above_floor = confident & (logref > .12) & (logref < 5.1)
                    valid = above_floor & (sim > 0.)
                    error = sim[valid] - logref[valid]
                    yield dict(device=kind, cut=key, registration=origin_label, row_origin_px=origin,
                               horizontal_px=di, vertical_px=dj, N=len(x),
                               finite_reference=int(np.sum(above_floor)), pairs=int(np.sum(valid)),
                               floor=int(np.sum(confident & (logref <= .12))),
                               unavailable=int(np.sum(~(above_floor | (confident & (logref <= .12))))),
                               median_ratio=float(10**np.median(error)),
                               median_abs_log10=float(np.median(np.abs(error))),
                               rmse_log10=float(np.sqrt(np.mean(error**2))))


def frozen_sensitivities(run):
    mos, jfet, low = (Device(kind) for kind in ('mos','jfet','lv'))
    md, hd, ld = (run[k] for k in ('mos','jfet','lv'))
    mt = md['temperature_K'][:mos.ny].ravel()
    ht = hd['temperature_K'][:jfet.ny].ravel()
    lt = ld['temperature_K'][:low.ny].ravel()
    vx = float(ld['contact_bias_V'][DRAIN])
    for ratio in (.5, 1., 2.):
        v, h, l, error = cascode(jfet, low, (ht, lt), vx, (hd['state'], ld['state'], ratio))
        yield sensitivity_row('area_ratio', ratio, 'jfet', h, hd, v, float(l['jdrain']), error)
    for scale in (.8, 1., 1.2):
        w = hd['state']
        for s in np.linspace(1., scale, 6)[1:]:
            altered = Device('jfet', channel_doping=3.5e16*s)
            w = altered.result(hd['contact_bias_V'], ht, w)['state']
        v, h, l, error = cascode(altered, low, (ht, lt), vx, (w, ld['state'], 1.))
        yield sensitivity_row('neck_doping_multiplier', scale, 'jfet', h, hd, v, float(l['jdrain']), error)
    for scale in (.7, 1., 1.3):
        w = md['state']
        for s in np.linspace(1., scale, 6)[1:]:
            altered = Device('mos', surface_scale=s)
            m = altered.result(md['contact_bias_V'], mt, w)
            w = m['state']
        yield sensitivity_row('surface_mobility_multiplier', scale, 'mos', m, md, None, None, None)


def sensitivity_row(parameter, value, kind, result, base, vx, lv, error):
    field = {**result, 'xe': base['xe'], 'ye': base['ye']}
    window, wx, wy = exact_window(field, kind)
    return dict(parameter=parameter, factor=value, device=kind, jdrain_Acm2=float(result['jdrain']),
                exact_window_Acm2=window, window_x_um=wx, window_y_um=wy,
                Vx_V=vx, lv_jdrain_Acm2=lv, cascode_balance_Acm2=error)


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        fields = list(dict.fromkeys(field for row in rows for field in row))
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--archived', type=Path, required=True)
    parser.add_argument('--mesh', type=Path, required=True)
    parser.add_argument('--step', type=Path, required=True)
    parser.add_argument('--frozen-mesh', type=Path, required=True)
    parser.add_argument('--frozen-extra', type=Path)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    runs = {name: read_run(folder) for name, folder in
            [('base', args.base), ('archived', args.archived), ('mesh', args.mesh),
             ('step', args.step), ('frozen_mesh', args.frozen_mesh)]}
    if args.frozen_extra is not None:
        runs['frozen_mesh_160'] = read_run(args.frozen_extra)
    series = read_series(args.base)
    audited = {kind: endpoint_diagnostics(kind, field, series) for kind, field in runs['base'].items()}
    prior = read_series(args.archived)
    comparisons = {field: float(np.max(np.abs(series[field] - prior[field])))
                   for field in series.dtype.names}
    field_keys = ['state', 'Jabs', 'temperature_K', 'Jn_faces', 'Jp_faces', 'contact_bias_V']
    max_value_difference = {kind: {key: float(np.max(np.abs(field[key] - runs['archived'][kind][key])))
                                  for key in field_keys} for kind, field in runs['base'].items()}
    eps = EPS0 * Device('jfet').mat.epsr
    width_cm = 0.61e-4
    depletion = {'drift_one_side_at_3_V_um': np.sqrt(2*eps*3/(Q*1.5e15))*1e4,
                 'neck_one_side_at_3_V_um': np.sqrt(2*eps*3/(Q*3.5e16))*1e4,
                 'neck_full_depletion_drop_V': Q*3.5e16*width_cm**2/(2*eps),
                 'finite_gate_width_factor': np.sqrt(1e19/(1e19+3.5e16))}
    summary = {'transient_max_abs_diff': comparisons, 'archive_field_max_abs_diff': max_value_difference,
               'endpoints': audited, 'depletion_check': depletion,
               'max_normalized_cascode_residual': float(np.max(abs(series['cascode_node_balance_Acm2']) /
                                                                  series['jfet_jdrain']))}
    (args.out / 'diagnostics.json').write_text(json.dumps(summary, indent=2) + '\n')
    window_rows = []
    for case, run in runs.items():
        vals = regions(run)
        for kind, field in run.items():
            approx, _ = box_peak(field, *WINDOWS[kind])
            exact, x, y = exact_window(field, kind)
            window_rows.append(dict(case=case, device=kind, nx=len(field['x']), ny=len(field['y']),
                                    **vals[kind], exact_window_Acm2=exact, exact_x_um=x, exact_y_um=y,
                                    window_scan_bias_percent=100*(approx/exact-1)))
    write_csv(args.out / 'mesh_and_time.csv', window_rows)
    write_csv(args.out / 'raster_registration.csv', list(compare_cuts(runs['base'], args.reference)))
    rows = []
    for row in frozen_sensitivities(runs['base']):
        rows.append(row)
        write_csv(args.out / 'frozen_temperature_sensitivity.csv', rows)
        print(row, flush=True)


if __name__ == '__main__':
    main()
