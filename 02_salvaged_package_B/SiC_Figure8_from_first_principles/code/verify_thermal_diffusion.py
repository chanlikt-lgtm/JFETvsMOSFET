#!/usr/bin/env python3
"""Independent analytic-mode verification of the spatial thermal solver.

This checks diffusion, the insulated top/sides, the isothermal bottom, and
the time axis. It complements the uniform nonlinear-enthalpy check already
provided by thermal_fem.verification(). The exact benchmark is a decaying
cosine on a rectangle with constant thermal properties and zero heat source.

Run: python verify_thermal_diffusion.py [--output results.json]
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from thermal_fem import ThermalFEM, ThermalParameters


def rectangular_mesh(nx: int, ny: int, width_cm: float, depth_cm: float):
    xx = np.linspace(0.0, width_cm, nx + 1)
    yy = np.linspace(0.0, depth_cm, ny + 1)
    x, y = np.meshgrid(xx, yy)
    triangles = []
    for j in range(ny):
        for i in range(nx):
            a = j * (nx + 1) + i
            b, c, d = a + 1, a + nx + 1, a + nx + 2
            triangles.extend([[a, b, d], [a, d, c]])
    return x.ravel(), y.ravel(), np.asarray(triangles, dtype=int)


def run_case(nx: int, ny: int, dt_s: float) -> dict:
    depth_cm = 20.0e-4
    width_cm = 1.0e-4
    final_time_s = 0.5e-6
    amplitude_K = 10.0
    parameters = ThermalParameters(
        substrate_depth_um=20.0,
        kappa_exponent=0.0,
        cp_increment_J_kgK=0.0,
    )
    x, y, triangles = rectangular_mesh(nx, ny, width_cm, depth_cm)
    model = ThermalFEM(x, y, triangles, parameters)
    wave_number_cm_inv = np.pi / (2.0 * depth_cm)
    alpha_cm2_s = parameters.kappa300_W_cmK / (
        parameters.density_kg_cm3 * parameters.cp300_J_kgK
    )
    model.T = parameters.ambient_K + amplitude_K * np.cos(
        wave_number_cm_inv * model.y
    )
    model.T[model.fixed] = parameters.ambient_K
    initial_enthalpy_J_cm = float(
        np.dot(model.volume, model.enthalpy_density(model.T))
    )
    steps = round(final_time_s / dt_s)
    if abs(steps * dt_s - final_time_s) > 1e-18:
        raise ValueError("The benchmark time must be an exact number of steps")
    max_energy_residual_W_cm = 0.0
    bottom_energy_J_cm = 0.0
    for _ in range(steps):
        stats = model.step(dt_s, np.zeros(len(triangles)))
        max_energy_residual_W_cm = max(
            max_energy_residual_W_cm, abs(stats["energy_residual_W_cm"])
        )
        bottom_energy_J_cm += stats["bottom_outflow_W_cm"] * dt_s

    exact_amplitude_K = amplitude_K * np.exp(
        -alpha_cm2_s * wave_number_cm_inv**2 * final_time_s
    )
    exact = parameters.ambient_K + exact_amplitude_K * np.cos(
        wave_number_cm_inv * model.y
    )
    error_K = float(np.max(np.abs(model.T - exact)))
    final_enthalpy_J_cm = float(
        np.dot(model.volume, model.enthalpy_density(model.T))
    )
    integral_balance_J_cm = (
        final_enthalpy_J_cm - initial_enthalpy_J_cm + bottom_energy_J_cm
    )
    result = {
        "nx": nx,
        "ny": ny,
        "nodes": len(x),
        "triangles": len(triangles),
        "dt_s": dt_s,
        "accepted_steps": steps,
        "final_time_s": float(model.time_s),
        "thermal_parameters": asdict(parameters),
        "alpha_cm2_s": alpha_cm2_s,
        "exact_final_amplitude_K": float(exact_amplitude_K),
        "maximum_absolute_temperature_error_K": error_K,
        "relative_mode_amplitude_error": error_K / exact_amplitude_K,
        "top_lateral_temperature_spread_K": float(
            np.ptp(model.T[model.y == 0.0])
        ),
        "maximum_step_energy_residual_W_cm": max_energy_residual_W_cm,
        "initial_enthalpy_J_cm": initial_enthalpy_J_cm,
        "final_enthalpy_J_cm": final_enthalpy_J_cm,
        "integrated_bottom_heat_outflow_J_cm": bottom_energy_J_cm,
        "integrated_energy_balance_residual_J_cm": integral_balance_J_cm,
    }
    if error_K / exact_amplitude_K > 0.003:
        raise AssertionError(f"Thermal diffusion error too large: {result}")
    if abs(integral_balance_J_cm) > 1e-7 * initial_enthalpy_J_cm:
        raise AssertionError(f"Thermal energy balance failed: {result}")
    return result


def verify() -> dict:
    cases = [run_case(2, 20, 5.0e-9), run_case(4, 40, 1.25e-9)]
    ratio = (
        cases[0]["maximum_absolute_temperature_error_K"]
        / cases[1]["maximum_absolute_temperature_error_K"]
    )
    if ratio < 2.0:
        raise AssertionError("Joint mesh/time refinement did not reduce error")
    return {
        "status": "passed",
        "benchmark": "Exact decaying cosine with constant thermal properties",
        "exact_solution": (
            "T(y,t)=300+10*cos(pi*y/(2*L))*"
            "exp(-alpha*(pi/(2*L))^2*t), L=20 micrometers"
        ),
        "boundary_conditions": {
            "top": "zero normal heat flux",
            "sides": "zero normal heat flux",
            "bottom": "T=300 K",
            "volumetric_source": "zero",
        },
        "what_this_verifies": (
            "Spatial conduction, boundary signs, thermal clock, and discrete "
            "energy balance; does not validate material laws or the coupled "
            "semiconductor electrical heat source."
        ),
        "coarse_to_fine_error_reduction": ratio,
        "cases": cases,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path,
        default=Path(__file__).with_name("thermal_diffusion_verification.json"),
    )
    args = parser.parse_args()
    output = verify()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))
