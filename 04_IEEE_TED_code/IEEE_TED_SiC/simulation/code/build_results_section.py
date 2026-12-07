#!/usr/bin/env python3
"""Fill the report's results section from the analyzed, completed simulations."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
data = json.loads((ROOT/'verification/electrothermal_results.json').read_text())
mos = data['cases']['mos_dt010']; jf = data['cases']['jfet_dt010']


def sci(value, digits=3):
    mantissa, exponent = f'{value:.{digits}e}'.split('e')
    return rf'{mantissa}\times10^{{{int(exponent)}}}'


def coord(values):
    return '('+r',\ '.join(f'{v:.5g}' for v in values)+')'


table_rows = [
    ('Cell width ($\\um$)', f"{mos['cell_width_um']:.1f}", f"{jf['cell_width_um']:.1f}"),
    ('Electrical nodes / triangles', f"{mos['electrical_nodes']} / {mos['electrical_triangles']}", f"{jf['electrical_nodes']} / {jf['electrical_triangles']}"),
    ('Accepted heat steps', str(mos['accepted_steps']), str(jf['accepted_steps'])),
    ('Cold initial current ($\\mathrm{A/\\cm}$)', f"{mos['cold_initial_current_A_per_cm']:.5f}", f"{jf['cold_initial_current_A_per_cm']:.5f}"),
    ('Final current ($\\mathrm{A/\\cm}$)', f"{mos['final_current_A_per_cm']:.6f}", f"{jf['final_current_A_per_cm']:.6f}"),
    ('Final mean current density ($\\mathrm{A/\\cm^2}$)', f"{mos['final_mean_J_A_cm2']:.1f}", f"{jf['final_mean_J_A_cm2']:.1f}"),
    ('Element peak $|\\mathbf J|$ ($\\mathrm{A/\\cm^2}$)', '$'+sci(mos['final_peak_J_A_cm2'])+'$', '$'+sci(jf['final_peak_J_A_cm2'])+'$'),
    ('Maximum temperature (K)', f"{mos['Tmax_K']:.2f}", f"{jf['Tmax_K']:.2f}"),
    ('Maximum temperature (${}^\\circ\\mathrm C$)', f"{mos['Tmax_C']:.2f}", f"{jf['Tmax_C']:.2f}"),
    ('Instantaneous SiC heat ($\\mathrm{W/\\cm}$)', f"{mos['endpoint_electrical_heat_W_per_cm']:.4f}", f"{jf['endpoint_electrical_heat_W_per_cm']:.4f}"),
    ('Final cascode internal voltage $V_X$ (V)', '---', f"{jf['final_VX_V']:.6f}"),
]
rows = '\n'.join(a+' & '+b+' & '+c+r'\\' for a,b,c in table_rows)
time_rows=[]
for device,label in [('mos','MOSFET'),('jfet','JFET')]:
    coarse=data['cases'][device+'_dt020']; fine=data['cases'][device+'_dt010']; difference=data['time_step_sensitivity'][device]
    time_rows.append(f"{label} & {coarse['Tmax_K']:.2f} & {fine['Tmax_K']:.2f} & {difference['Tmax_change_K']:+.2f} & {100*difference['current_relative_change']:+.3f}\\\\")

text = r'''
\subsubsection{Implemented geometry and transport inputs}

All coordinates in Table~\ref{tab:geometry_impl} are in micrometers. Abrupt rectangular implants are used, so implant tails and rounded junction corners are additional unmodeled geometry. In the MOSFET, the nominal $8\,\um$ background region is interrupted by the body and source implants; this explicit construction should not be confused with a uniquely recovered process cross-section.

\begin{table}[htbp]
\centering\small
\caption{Additional geometry choices used to make the PDE problem definite.}
\label{tab:geometry_impl}
\begin{tabular}{@{}p{.22\linewidth}p{.71\linewidth}@{}}
\toprule
Region & Implemented dimensions and boundary choices\\
\midrule
MOS SiC domain & $0\le x\le5$, $0\le y\le8.2$; background doping is the paper's drift doping.\\
MOS body & $0\le x\le3$, $0\le y\le1$, with the tabulated body doping.\\
MOS source & $0.3\le x\le2.8$, $0\le y\le0.2$; the surface gap from $x=2.8$ to $3.0$ is the $0.2\,\um$ channel.\\
MOS drain & $8.0\le y\le8.2$; bottom ohmic terminal at $400$ V.\\
MOS oxide and gate & $2.7\le x\le5$, $-0.05\le y\le0$; ideal gate at $20$ V. Assumed gate work function $4.1$ eV and electron affinity $3.7$ eV; no fixed/trapped oxide sheet charge.\\
MOS source/body ties & Top source segment $x=0.3$--$2.65$ and body segment $x=0$--$0.25$ are both at $0$ V.\\
JFET domain & $0\le x\le3.2$, $0\le y\le14.3$.\\
JFET gates & $p^+$ blocks $x=0$--$1.0$ and $2.2$--$3.2$, down to $y=4.0$; outside gate contacts at $0$ V end $10$ nm above the lower implant edge.\\
JFET neck/source & The central opening is $1.2\,\um$ wide. An $n^+$ source extends to $y=2.8$, leaving a $1.2\,\um$ vertical gate-controlled neck. Its assumed doping is $10^{17}\,\cm^{-3}$.\\
JFET drift/drain & The $10\,\um$ drift layer occupies $y=4$--$14$; an $n^+$ drain occupies $y=14$--$14.3$.\\
\bottomrule
\end{tabular}
\end{table}

The bulk SiC transport inputs are deliberately the same in the two devices. With $\theta=T/300$ and $N=|N_D-N_A|$ in $\cm^{-3}$,
\begin{align}
 \mu_{n,0}&=\frac{1141\,\theta^{-2.8}}
 {1+(N/(1.94\times10^{17}))^{0.61}}
 \quad\mathrm{cm^2/(V\,s)},\\
 \mu_{p,0}&=100\,\theta^{-2.2}\quad\mathrm{cm^2/(V\,s)},\\
 v_{\mathrm{sat},n}&=1.2\times10^7\theta^{-0.44}\quad\mathrm{cm/s},\\
 v_{\mathrm{sat},p}&=1.0\times10^7\theta^{-0.44}\quad\mathrm{cm/s},\\
 \mu_{\mathrm{eff}}&=\frac{\mu_0}{\sqrt{1+(\mu_0E_{\mathrm{edge}}/v_{\mathrm{sat}})^2}}.
\end{align}
In the selected MOS surface strip $2.75\le x\le3.05$ and $0\le y<0.05\,\um$, the low-field electron mobility is instead $50\theta^{-1.5}\,\mathrm{cm^2/(V\,s)}$. These numbers are explicit model choices rather than scattering coefficients recovered from the paper. Edge material coefficients use geometric averaging. The assumed relative permittivities are $9.7$ for SiC and $3.9$ for oxide. The MOS gate-work-function offset uses one temperature equal to the arithmetic mean of the SiC surface-node temperatures; it is a reproducible reduced contact convention, not a complete thermoelectric metal/semiconductor model.

\subsubsection{Completed pulse results}

Table~\ref{tab:pulse_results} gives the finer runs, whose maximum heat step is $0.1\,\us$. Early steps are adaptively reduced if their largest temperature change exceeds $80$ K. This is step-size control, not clipping of temperatures. Current is per centimeter of out-of-plane stripe width. The mean current density is that current divided by the modeled cell width; it is different from the local peak inside the inversion layer or neck.

\begin{table}[htbp]
\centering\small
\caption{Actual independent calculation at $400$ V and $t=4\,\us$.}
\label{tab:pulse_results}
\begin{tabular}{@{}p{.48\linewidth}p{.19\linewidth}p{.25\linewidth}@{}}
\toprule
Quantity & SiC MOSFET & SiC JFET / reduced cascode\\
\midrule
@@RESULT_ROWS@@
\bottomrule
\end{tabular}
\end{table}

The cold cascode internal voltage is $@@VX_COLD@@$ V. The final voltage is $@@VX_HOT@@$ V, so its JFET gate-source bias is $-@@VX_HOT@@$ V and its drain-source bias is approximately $@@VDS_HOT@@$ V. The reduced silicon element dissipates $@@LV_POWER@@\,\mathrm{W/\cm}$ at the final instant. It remains at the assumed $300$ K because no silicon thermal domain was supplied or invented.

Figure~\ref{fig:reconstructed_current} uses the published $1$--$10^5\,\mathrm{A/\cm^2}$ color limits. The calculated MOS peak exceeds the upper limit by a large factor, so the separate detail view shows a wider scale. A similar displayed color does not establish equality of numerical current density.

\begin{figure}[htbp]
\centering
\includegraphics[width=\linewidth]{figure8_current_density.pdf}
\caption{Solved total conduction current density at $4\,\us$. The MOS view is cropped to the upper $6\,\um$, as in the source; the JFET view shows its SiC region. Values outside the common logarithmic range saturate. The low-voltage silicon MOSFET is a circuit element in this reconstruction, not a fabricated spatial current map.}
\label{fig:reconstructed_current}
\end{figure}

The MOS current maximum has triangle centroid $@@MOS_J_POS@@\,\um$, in the first $1$ nm of SiC below the oxide. Neighboring triangles also carry large current, so this is a continuous surface-channel concentration rather than one isolated defective element. Its exact magnitude remains sensitive to the interface mesh and classical statistics. The JFET maximum is near $@@JFET_J_POS@@\,\um$, adjacent to the gate-controlled opening.

\begin{figure}[htbp]
\centering
\includegraphics[width=\linewidth]{current_density_details.pdf}
\caption{Magnified conducting paths with an extended logarithmic range. The crosses mark triangle-centroid peak locations, not a separately resolved microscopic location. The sharp, nanometer-scale MOS maximum should not be treated as a converged physical point value.}
\label{fig:current_detail}
\end{figure}

The maximum MOS temperature is at $@@MOS_T_POS@@\,\um$, on the chosen lateral insulating boundary. The JFET temperature maximum is at $@@JFET_T_POS@@\,\um$, deeper in its drift region than the current constriction. These are computed positions for the specified domain and thermal boundaries. They are not inferred positions in the commercial dies.

The computed maxima, $@@MOS_TC@@\degreeC$ and $@@JFET_TC@@\degreeC$, do not reproduce the source Figure 9 upper colorbar labels of $1087\degreeC$ and $710\degreeC$. In particular, the temperature separation in this independently specified model is much smaller. Neither the thermal laws nor an effective device area was tuned to make those values agree. This is a mechanism-level reconstruction with a quantified mismatch, not quantitative validation of the source simulation.

\begin{figure}[htbp]
\centering
\includegraphics[width=\linewidth]{temperature_4us.pdf}
\caption{Solution of the nonlinear lattice heat equation. Both thermal meshes extend to total depth $80\,\um$; only their upper $30\,\um$ is displayed. A temperature peak depends on field, current, conductivity, accumulated heating, and boundaries; it need not coincide with the maximum current density.}
\label{fig:reconstructed_temperature}
\end{figure}

\begin{figure}[htbp]
\centering
\includegraphics[width=\linewidth]{electrothermal_history.pdf}
\caption{Computed mean cell current density and maximum lattice temperature through the pulse. Time zero is a cold, already-on electrical state. These curves exclude the switching edge and are not claimed to reproduce the measured whole-die current transient.}
\label{fig:pulse_history}
\end{figure}

\subsubsection{Carrier components and local-model limitations}

The plotted primary quantity is $|\Jn+\Jp|$, not $|\Jn|+|\Jp|$. Separate component plots are provided because the hot $p^+$ JFET gate blocks carry local hole currents in this reduced temperature-dependent drift--diffusion model. Those currents depend on the contact built-in potentials and omitted thermoelectric/band-edge-gradient terms. Small net terminal-current error does not validate every local gate-block color. The electron component isolates the principal source-to-drain channel without silently changing the definition of the main figure.

For elements entirely within those gate blocks, the final maximum hole-current magnitude is approximately $2442\,\mathrm{A/\cm^2}$, but their integrated conservative heat is only $0.002468\,\mathrm{W/\cm}$, or $0.000827\%$ of the total. This local color feature does not account for the principal temperature rise.

\begin{figure}[htbp]
\centering
\includegraphics[width=\linewidth]{jfet_current_components.pdf}
\caption{Total, electron, and hole current magnitudes in the final JFET state. Local hole circulation in the gate blocks is an explicitly exposed limitation of the reduced nonisothermal model, not evidence of quantitative agreement with the original contour map.}
\label{fig:current_components}
\end{figure}

The maximum classical degeneracy indicator $n/N_C$ is $@@MOS_COLD_RATIO@@$ in the initial MOS state and $@@MOS_HOT_RATIO@@$ in its final state. The former exceeds unity; the latter is not much less than unity. Fermi--Dirac statistics, surface confinement, incomplete dopant ionization, interface traps, and a calibrated channel mobility would be required for a quantitatively stronger prediction. The corresponding JFET indicators are $@@JFET_COLD_RATIO@@$ initially and $@@JFET_HOT_RATIO@@$ finally. These diagnostics limit the classical closure, not the validity of the Boltzmann transport equation as a framework.

\subsubsection{Electrical mesh and pulse time-step checks}

For the cold MOS case, increasing the electrical mesh from $3658$ nodes/$7076$ triangles to $5396$ nodes/$10500$ triangles changes current from $3.53115$ to $3.57784\,\mathrm{A/\cm}$, or $+1.322\%$. Its maximum reconstructed current density changes by $+20.858\%$. The terminal current is appreciably more stable than the nanometer-scale local maximum.

For the cold stand-alone JFET at $V_S=V_G=0$ and $V_D=400$ V, increasing from $6380$ nodes/$12420$ triangles to $13509$ nodes/$26520$ triangles changes current from $2.77245$ to $2.76663\,\mathrm{A/\cm}$, or $-0.210\%$, and the maximum current density by $+1.508\%$. This mesh test is stated at zero source bias; the heated cascode cases also solve the LV resistor relation.

\begin{table}[htbp]
\centering\small
\caption{Sensitivity to the maximum heat time step; changes are finer minus coarser.}
\label{tab:time_step}
\begin{tabular}{@{}lrrrr@{}}
\toprule
Device & $0.2\,\us$: $T_{\max}$ (K) & $0.1\,\us$: $T_{\max}$ (K) & $\Delta T$ (K) & $\Delta I$ (\%)\\
\midrule
@@TIME_ROWS@@
\bottomrule
\end{tabular}
\end{table}

These two time-step sizes check finite-step sensitivity of the lagged electrical/thermal update. They are not a formal extrapolation to zero step. No hot electrical-mesh study or thermal-bottom-depth study is claimed. The cold mesh comparison and pulse time-step comparison address separate numerical uncertainties; neither establishes the accuracy of unreported device parameters.

The JFET temperature-maximum depth changes from $7.6953$ to $7.3476\,\um$ between those two steps. Its broad thermal maximum therefore has a more sensitive reported location than its peak temperature. A single mesh node should not be assigned unjustified physical precision.

The pulse driver requires converged extended-precision Newton solves with relative update criterion $10^{-4}$ and absolute carrier-update criterion $10^6\,\cm^{-3}$, and checks that the maximum potential update is below $10^{-7}$ V. These are iteration-update diagnostics, not direct PDE-residual norms. The independently measured current and energy balances below provide additional checks.

\subsubsection{Energy and current accounting}

In each saved history row, \texttt{stored\_J\_cm} is the enthalpy \emph{increment in that step}. Its sum is accumulated stored heat. \texttt{power\_W\_cm} is the beginning-of-step heat used by the lagged thermal update. The final-instant heat to compare with terminal power is \texttt{electrical\_power\_end\_W\_cm}. Confusing these quantities produces an apparent energy discrepancy.

The cumulative heat-input identities for the finer cases are, in $\mathrm{J/\cm}$,
\begin{align}
 \text{MOS: }\quad @@MOS_STORED@@+@@MOS_LOSS@@&=@@MOS_INPUT@@,\\
 \text{JFET: }\quad @@JFET_STORED@@+@@JFET_LOSS@@&=@@JFET_INPUT@@.
\end{align}
The first term is increased lattice enthalpy; the second is heat lost through the bottom boundary. Direct reintegration of the final thermal fields agrees with the sums of step increments. The relative integrated residual magnitudes are $@@MOS_ENERGY_RES@@$ and $@@JFET_ENERGY_RES@@$. The largest normalized terminal-current imbalances during the finer pulses are $@@MOS_KCL@@$ and $@@JFET_KCL@@$. The largest recorded cascode internal-node voltage residual is approximately $@@CIRCUIT_RES@@$ V, below the $10^{-5}$ V criterion.

At $4\,\us$, the conservative electrostatic-work heat differs from the applied-terminal SiC power by $@@MOS_POWER_DIFF@@\%$ in the MOS and $@@JFET_POWER_DIFF@@\%$ in the JFET. For the cascode, the latter reference is $400I_D-P_{\mathrm{LV}}$. The heat source is neither clipped nor renormalized: its integrated negative local contributions are $@@MOS_NEGATIVE@@$ and $@@JFET_NEGATIVE@@\,\mathrm{W/\cm}$. These small terminal-power differences are disclosed because a nonuniform-temperature electrostatic-work model omits chemical/thermoelectric carrier-energy terms. A highly accurate balance of the chosen heat PDE does not make that energy closure exact.

Two independent heat-solver checks complement the coupled calculations. Uniform insulated heating by $10^9\,\mathrm{W/\cm^3}$ for $1\,\us$ gives the exact enthalpy increase $1000\,\mathrm{J/\cm^3}$ and $T=672.04637$ K. A source-free cosine mode with constant properties,
\begin{equation}
 T(y,t)=300+10\cos\!\left(\frac{\pi y}{2L}\right)
 \exp\!\left[-\alpha\left(\frac{\pi}{2L}\right)^2t\right],
 \quad L=20\,\um,
\end{equation}
checks spatial conduction and boundary signs. Joint mesh/time refinement reduces the maximum temperature error from $0.010736$ K to $0.002873$ K, a factor of $3.74$. This is a joint refinement result, not a separately measured spatial or temporal order.

The machine-readable files \path{verification/electrothermal_results.json} and \path{verification/results_4us.csv} record the values, locations, and checks. The supplied scripts regenerate the cold states, pulse fields, plots, and this results section. No experimental curve or raster contour was fitted to create the numerical fields.
'''

values={
    'RESULT_ROWS':rows,'TIME_ROWS':'\n'.join(time_rows),
    'VX_COLD':f"{jf['cold_initial_VX_V']:.6f}", 'VX_HOT':f"{jf['final_VX_V']:.6f}",
    'VDS_HOT':f"{400-jf['final_VX_V']:.6f}", 'LV_POWER':f"{jf['final_LV_power_W_per_cm']:.6f}",
    'MOS_J_POS':coord(mos['peak_J_centroid_um']),'JFET_J_POS':coord(jf['peak_J_centroid_um']),
    'MOS_T_POS':coord(mos['Tmax_node_um']),'JFET_T_POS':coord(jf['Tmax_node_um']),
    'CIRCUIT_RES':sci(jf['max_cascode_voltage_residual_V']),
}
for prefix,result in [('MOS',mos),('JFET',jf)]:
    values.update({prefix+'_TC':f"{result['Tmax_C']:.2f}",
                   prefix+'_COLD_RATIO':f"{result['maximum_cold_n_over_Nc']:.4f}",
                   prefix+'_HOT_RATIO':f"{result['maximum_hot_n_over_Nc']:.4f}",
                   prefix+'_STORED':sci(result['cumulative_stored_heat_J_per_cm'],7),
                   prefix+'_LOSS':sci(result['cumulative_bottom_loss_J_per_cm'],7),
                   prefix+'_INPUT':sci(result['cumulative_heat_input_J_per_cm'],7),
                   prefix+'_ENERGY_RES':sci(abs(result['cumulative_thermal_balance_relative'])),
                   prefix+'_KCL':sci(result['maximum_KCL_relative']),
                   prefix+'_POWER_DIFF':f"{100*result['endpoint_relative_heat_terminal_difference']:+.5f}",
                   prefix+'_NEGATIVE':f"{result['integrated_negative_local_heat_W_per_cm']:.6f}"})
for key,value in values.items(): text=text.replace('@@'+key+'@@',value)
if '@@' in text: raise RuntimeError('An unfilled report placeholder remains')
(ROOT/'report/numerical_results.tex').write_text(text)
print('Wrote report/numerical_results.tex from completed simulations.')
