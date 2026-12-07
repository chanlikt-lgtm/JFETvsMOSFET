#!/usr/bin/env python3
"""Summarize actual saved fields and check integral balances (no curve fitting)."""
from pathlib import Path
import argparse, csv, json, math
import numpy as np


def read_npz(path):
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def coordinates_and_areas(a):
    nodes = np.column_stack([a['x_cm'], a['y_cm']])
    triangles = a['triangles']
    v = nodes[triangles]
    area = .5*np.abs((v[:,1,0]-v[:,0,0])*(v[:,2,1]-v[:,0,1])
                       -(v[:,2,0]-v[:,0,0])*(v[:,1,1]-v[:,0,1]))
    return nodes, v.mean(axis=1), area


def case(directory):
    settings = json.loads((directory/'summary.json').read_text())
    h = json.loads((directory/'history.json').read_text())
    a = read_npz(directory/'fields_4us.npz')
    initial = read_npz(directory/'initial_fields.npz')
    th = read_npz(directory/'thermal_domain_4us.npz')
    nodes, centers, area = coordinates_and_areas(a)
    _, _, thermal_area = coordinates_and_areas(th)
    tp = settings['thermal_parameters']
    delta = th['temperature_K'] - tp['ambient_K']
    cp0, dcp, scale = tp['cp300_J_kgK'], tp['cp_increment_J_kgK'], tp['cp_scale_K']
    enthalpy = tp['density_kg_cm3']*(cp0*delta+dcp*(delta+scale*np.expm1(-delta/scale)))
    stored_direct = float(thermal_area @ enthalpy[th['triangles']].mean(axis=1))
    stored = math.fsum(row['stored_J_cm'] for row in h)
    bottom_loss = math.fsum(row['bottom_outflow_W_cm']*row['dt_s'] for row in h)
    input_energy = h[-1]['heat_input_integral_J_cm']
    electrical_power = float(area @ a['heat_W_cm3'])
    device = settings['device']
    drain_current = h[-1]['current_A_cm']
    lv_power = h[-1].get('LV_power_W_cm', 0.)
    terminal_power_hv = 400*drain_current - lv_power
    cold_n = initial.get('electrons_cm3', initial.get('n_cm3'))
    hot_n = a.get('electrons_cm3', a.get('n_cm3'))
    cold_ratio = cold_n/(1.8e19*(initial['temperature_K']/300)**1.5)
    hot_ratio = hot_n/(1.8e19*(a['temperature_K']/300)**1.5)
    jm = int(a['J_A_cm2'].argmax())
    tm = int(th['temperature_K'].argmax())
    qm = int(a['heat_W_cm3'].argmax())
    ex = a.get('ElectricField_x', a.get('Ex'))
    ey = a.get('ElectricField_y', a.get('Ey'))
    emag = np.hypot(ex,ey)
    em = int(emag.argmax())
    width = float(np.ptp(a['x_cm']))
    initial_source_voltage = 0.
    if device == 'mos':
        cold_current = float(initial['contact_current_A_per_cm'][-1])
        initial_current_method = 'Saved drain contact current'
    else:
        # At the cold ohmic source the electron quasi-Fermi voltage is VX.
        source_mask = (initial['y_cm'] < 1e-10) & (initial['x_cm'] > 1.1e-4) & (initial['x_cm'] < 2.1e-4)
        initial_source_voltage = float(initial['Un_V'][source_mask].mean())
        rprime = settings['cascode_LV_resistance_area_ohm_cm2']/width
        cold_current = initial_source_voltage/rprime
        initial_current_method = 'Cold source quasi-Fermi voltage divided by the stated LV resistance per width; negligible cold gate current'
    result = {
        'device': device,
        'maximum_dt_us': settings['maximum_time_step_us'],
        'accepted_steps': len(h),
        'electrical_nodes': len(nodes),
        'electrical_triangles': len(area),
        'thermal_nodes': len(th['x_cm']),
        'thermal_triangles': len(thermal_area),
        'cell_width_um': width*1e4,
        'cold_initial_current_A_per_cm': cold_current,
        'cold_initial_current_method': initial_current_method,
        'cold_initial_mean_J_A_cm2': cold_current/width,
        'cold_initial_VX_V': initial_source_voltage,
        'final_current_A_per_cm': drain_current,
        'final_mean_J_A_cm2': drain_current/width,
        'final_peak_J_A_cm2': float(a['J_A_cm2'][jm]),
        'peak_J_centroid_um': (centers[jm]*1e4).tolist(),
        'peak_J_triangle_vertices_um': (nodes[a['triangles'][jm]]*1e4).tolist(),
        'Tmax_K': float(th['temperature_K'][tm]),
        'Tmax_C': float(th['temperature_K'][tm])-273.15,
        'Tmax_node_um': [float(th['x_cm'][tm]*1e4), float(th['y_cm'][tm]*1e4)],
        'max_heat_source_W_cm3': float(a['heat_W_cm3'][qm]),
        'max_heat_source_centroid_um': (centers[qm]*1e4).tolist(),
        'maximum_E_V_cm': float(emag[em]),
        'maximum_E_centroid_um': (centers[em]*1e4).tolist(),
        'current_at_Emax_A_cm2': float(a['J_A_cm2'][em]),
        'maximum_cold_n_over_Nc': float(cold_ratio.max()),
        'maximum_hot_n_over_Nc': float(hot_ratio.max()),
        'endpoint_electrical_heat_W_per_cm': electrical_power,
        'endpoint_terminal_HV_power_W_per_cm': terminal_power_hv,
        'endpoint_relative_heat_terminal_difference': electrical_power/terminal_power_hv-1,
        'integrated_negative_local_heat_W_per_cm': float(area @ np.minimum(a['heat_W_cm3'],0)),
        'cumulative_heat_input_J_per_cm': input_energy,
        'cumulative_stored_heat_J_per_cm': stored,
        'direct_final_enthalpy_J_per_cm': stored_direct,
        'cumulative_bottom_loss_J_per_cm': bottom_loss,
        'cumulative_thermal_balance_residual_J_per_cm': stored+bottom_loss-input_energy,
        'cumulative_thermal_balance_relative': (stored+bottom_loss-input_energy)/input_energy,
        'max_step_thermal_balance_relative': max(abs(row['energy_residual_W_cm'])/abs(row['power_W_cm']) for row in h),
        'maximum_KCL_residual_A_per_cm': max(abs(row['current_KCL_residual_A_cm']) for row in h),
        'maximum_KCL_relative': max(abs(row['current_KCL_residual_A_cm'])/abs(row['current_A_cm']) for row in h),
        'final_VX_V': h[-1].get('VX_V'),
        'final_LV_power_W_per_cm': lv_power,
        'max_cascode_voltage_residual_V': max(abs(row.get('circuit_residual_V',0)) for row in h),
        'max_potential_Newton_update_V': max(row['max_potential_newton_update_V'] for row in h),
        'max_carrier_Newton_update_cm3': max(row['max_carrier_newton_update_cm3'] for row in h),
    }
    if device == 'jfet':
        gate_elements=np.all(a['net_doping_cm3'][a['triangles']] < -1e18,axis=1)
        electron=np.hypot(a['Jnx'],a['Jny']);hole=np.hypot(a['Jpx'],a['Jpy'])
        result['gate_component_diagnostics']={
            'region':'Triangles whose three vertices are in the p+ gate implant',
            'maximum_electron_current_A_cm2':float(electron[gate_elements].max()),
            'maximum_hole_current_A_cm2':float(hole[gate_elements].max()),
            'median_total_current_A_cm2':float(np.median(a['J_A_cm2'][gate_elements])),
            'signed_heat_W_per_cm':float(area[gate_elements] @ a['heat_W_cm3'][gate_elements]),
            'absolute_heat_W_per_cm':float(area[gate_elements] @ np.abs(a['heat_W_cm3'][gate_elements])),
        }
    return result


def main(root):
    cases = {name:case(root/'data'/name) for name in ['mos_dt020','mos_dt010','jfet_dt020','jfet_dt010']}
    sensitivity = {}
    for device in ['mos','jfet']:
        coarse, fine = cases[device+'_dt020'], cases[device+'_dt010']
        sensitivity[device] = {
            'comparison':'Fine dt_max 0.1 us minus coarse dt_max 0.2 us; adaptive smaller initial steps in both',
            'Tmax_change_K':fine['Tmax_K']-coarse['Tmax_K'],
            'Tmax_relative_change':fine['Tmax_K']/coarse['Tmax_K']-1,
            'temperature_rise_relative_change':(fine['Tmax_K']-300)/(coarse['Tmax_K']-300)-1,
            'current_relative_change':fine['final_current_A_per_cm']/coarse['final_current_A_per_cm']-1,
            'peak_J_relative_change':fine['final_peak_J_A_cm2']/coarse['final_peak_J_A_cm2']-1,
            'integrated_heat_input_relative_change':fine['cumulative_heat_input_J_per_cm']/coarse['cumulative_heat_input_J_per_cm']-1,
            'temperature_peak_position_change_um':(np.array(fine['Tmax_node_um'])-np.array(coarse['Tmax_node_um'])).tolist(),
        }
    output = {'primary_cases':['mos_dt010','jfet_dt010'], 'cases':cases, 'time_step_sensitivity':sensitivity,
              'limits':'Independent assumed model; cold electrical mesh and two pulse time steps checked. No hot electrical mesh study, substrate-depth study, or physical parameter calibration is claimed. Current peaks are reconstructed triangle vectors.'}
    (root/'verification/electrothermal_results.json').write_text(json.dumps(output,indent=2)+'\n')
    keys = ['device','final_current_A_per_cm','final_mean_J_A_cm2','final_peak_J_A_cm2','Tmax_K','Tmax_C','endpoint_electrical_heat_W_per_cm','final_VX_V','cumulative_heat_input_J_per_cm','cumulative_stored_heat_J_per_cm','cumulative_bottom_loss_J_per_cm','maximum_KCL_relative','cumulative_thermal_balance_relative']
    with (root/'verification/results_4us.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        for name in output['primary_cases']:w.writerow({k:cases[name][k] for k in keys})
    print(json.dumps(output,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    main(parser.parse_args().root)
