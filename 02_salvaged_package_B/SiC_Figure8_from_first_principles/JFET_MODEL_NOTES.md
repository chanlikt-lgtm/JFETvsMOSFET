# JFET calculation for the actual short-circuit Figure 8

## Status and scope

This implementation solves nonlinear two-dimensional Poisson, electron continuity,
and hole continuity equations, using DEVSIM's control-volume discretization and
Scharfetter-Gummel edge fluxes. It is a new reconstruction with explicitly assumed
geometry and transport parameters. It does not recover the authors' unpublished
Silvaco deck, and it does not solve the full kinetic Boltzmann equation.

The paper's Figure 8(b) includes a high-voltage SiC JFET and a low-voltage silicon
MOSFET. This solver covers the SiC JFET. Its source-contact voltage can be set to
the cascode intermediate voltage. The low-voltage MOSFET can be represented in an
external circuit relation; its silicon current-density image is not computed by
this SiC mesh.

## Geometry and inputs

All lengths in the program are in centimeters; displayed lengths below are in micrometers (µm).

| Quantity | Value | Status |
|---|---:|---|
| Drift doping | 1.5 × 10¹⁵ cm⁻³ | Paper Table 1 |
| Source and drain doping | 10¹⁹ cm⁻³ | Paper Table 1 |
| Gate acceptor doping | 10¹⁹ cm⁻³ | Paper Table 1 |
| Gate-controlled channel length | 1.2 µm | Paper Table 1 |
| Drift length | 10 µm | Paper Table 1 |
| Cell width | 3.2 µm | Assumed from qualitative figure dimensions |
| Opening between gate blocks | 1.2 µm | Assumed |
| Gate depth | 4 µm | Assumed |
| Source depth | 2.8 µm | Assumed, leaving 1.2 µm of controlled neck |
| Neck donor doping | 10¹⁷ cm⁻³ | Assumed; omitted in paper |
| Heavily doped drain contact thickness | 0.3 µm | Assumed numerical reservoir |
| Gate-metal retreat from the p/n interface | 0.01 µm | Numerical/contact geometry assumption |
| Relative dielectric constant | 9.7 | Adopted material parameter |
| Carrier statistics / ionization | Boltzmann / full ionization | Approximation |

The gate blocks occupy x = 0 to 1 µm and x = 2.2 to 3.2 µm, down to y = 4 µm. The central
source extends to y = 2.8 µm. The neck between y = 2.8 and 4 µm has donor density
10¹⁷ cm⁻³. The drift region extends from y = 4 to 14 µm, followed by the drain
reservoir. Contacts are at the source top, outer sides of the p+ gate blocks,
and drain bottom. Gate metal ends 10 nm inside the p+ block so that every
ohmic gate-contact node is p type. It does not include the p/n-interface
endpoint. Remaining exposed boundaries have zero normal electrical flux.

It is not consistent to use the tabulated drift doping in a narrow normally-on
neck without checking depletion. With an illustrative built-in potential of
2.8 V, ND = 1.5 × 10¹⁵ cm⁻³ gives one-sided depletion width 1.415 µm. A 1.2 µm full
gap would already be depleted at zero applied gate bias. Channel doping or
gate separation is an essential missing input, not a small numerical detail.

## Equations actually solved

The spatial equations are

    -div(epsilon grad(psi)) = q(p - n + ND - NA)
    div(Jn) = q R
    div(Jp) = -q R

with a Shockley-Read-Hall recombination closure

    R = (np - ni^2) / [tau_p(n+ni) + tau_n(p+ni)],

and assumed lifetimes tau_n = tau_p = 1 µs. The implementation uses the equivalent
signed equation convention in DEVSIM's standard drift-diffusion helpers.

For an oriented edge i → j, let ell be its length, z = (psi_i - psi_j) / UT_e, and
B(z) = z / (exp(z) - 1). The conservative current fluxes are

    Jn_ij = q mu_n,e UT_e/ell [n_j B(-z) - n_i B(z)]
    Jp_ij = q mu_p,e UT_e/ell [p_i B(-z) - p_j B(z)].

These are the integrated local constant-coefficient drift-diffusion equations,
not a plot-shaping formula. They retain diffusion and remain numerically
usable when the mesh-scale potential difference greatly exceeds UT.

The local temperature is an externally supplied nodal field. The code updates
the density of states, bandgap, intrinsic density, Einstein thermal voltage,
low-field mobilities and saturation velocities from it. Geometric edge averages
are used. The low-field bulk electron mobility is

    mu_n0 = 1141 (T/300)^(-2.8) / [1+(abs(ND-NA)/1.94e17)^0.61]

in cm²/(V·s). This is the earlier archive's empirical transport closure, not
a value inferred from the Figure 8 color map. The assumed hole mobility is
100 (T/300)^(-2.2) cm²/(V·s). The high-field edge closure is

    mu_e = mu_0,e / sqrt[1+(mu_0,e E_e/vsat_e)^2],

with electron vsat = 1.2 × 10⁷ (T/300)^(-0.44) cm/s and hole vsat = 10⁷ (T/300)^(-0.44) cm/s.
The field is the edge projection. This is an explicit local high-field
approximation; it does not supply a full carrier-energy or anisotropic
Boltzmann transport solution.

The hole/electron contact populations satisfy local charge neutrality and
mass action. Their electrostatic offsets retain the built-in junction voltage.
At each electrical solve the gate terminals are grounded; the source and drain
voltages are specified. In a cascode, the high-voltage JFET VGS is -VX, where
VX is its source voltage relative to the grounded high-voltage gate.

## Numerical method and API

The default triangular mesh has 6,380 semiconductor nodes and 12,420 triangles.
It uses finer spacing near the neck and dopant interfaces. Extended precision
is enabled for model evaluation, equation assembly, and the linear solver;
this matters because minority populations in SiC are extremely small.

Equilibrium Poisson is initialized from local charge-neutral potentials and
solved with logarithmic potential damping. Fully coupled drift diffusion then
uses ordinary potential updates, positive carrier updates, a drain-voltage
predictor, and adaptive bias continuation with rollback on failed solves.
The standalone JFET module uses a DD relative update criterion of 1e-5. The
executed pulse driver overrides it with a relative update tolerance of 1e-4
and an absolute update tolerance of 1e6; the carrier-density absolute updates
are in cm⁻³. It also independently requires the final potential Newton
update to be at most 1e-7 V. These are Newton-update checks, not directly
measured PDE-residual bounds. Tighter relative criteria can stall
on extremely small minority populations even when their absolute updates are
near numerical roundoff; charge/current and power balances are checked
independently.

Cold 400 V spatial refinement from 6,380 to 13,509 nodes (12,420 to 26,520
triangles) changes the drain current from 2.77244748 to 2.76663053 A/cm,
a decrease of 0.2098%. The peak reconstructed current density changes from
43,159.67 to 43,810.36 A/cm², an increase of 1.5076%. The refined current
balance is 1.39e-25 A/cm and relative conservative power discrepancy is
2.22e-16. This checks spatial discretization at the cold operating point;
it is not a transient thermal refinement study.

    from jfet_dd import JFET2D
    model = JFET2D()
    model.solve_bias(vd=400, vs=0, vg=0)
    fields = model.export('jfet_400V.npz')
    model.set_temperature(temperature_at_each_mesh_node)
    fields = model.export()

`set_temperature` performs the new electrical solve and rolls back both
temperature and carrier/potential state if convergence fails. The external heat
solver should supply a smaller temperature/time increment after such a failure.
`JFET2D.from_checkpoint(path)` rebuilds the same equations and restores all nodal
potentials, carrier densities, temperature, and contact biases. This skips
high-voltage continuation. NPZ coordinates are checked against the rebuilt mesh.

Contact currents are A/cm of out-of-plane device depth. They must not be quoted
as whole-device amperes without an independently specified total active width.
The current-density map itself needs no active-area calibration.

## Conservative electrical heating

Simply multiplying a reconstructed triangle current vector by a reconstructed
field vector can introduce a large discretization error. The delivered heat
source instead uses the same discrete currents and geometry as continuity.

For edge e of triangle K, let C_Ke be its partial dual-face length. Then

    P_K = sum_e [(Jn_e+Jp_e) (psi_i-psi_j) C_Ke]
    heat_K = P_K / area(K).

For a triangle, C_Ke = (ell_e/2) cot(theta_opposite). DEVSIM exposes this as
`ElementEdgeCouple`, so the implemented element model is

    (ElectronCurrent+HoleCurrent)*ElectricField*ElementEdgeCouple/EdgeInverseLength.

The three element-edge values are summed, then divided by triangle area.
For the corrected isothermal 400 V model, this gave 1108.9789915487443 W/cm,
equal to terminal electrical work at the exported precision. The drain current
was 2.7724474788718605 A/cm; the source current was its negative. Both gate
currents were approximately 1e-30 A/cm and the terminal current sum was
-1.83e-30 A/cm. The maximum reconstructed current density was
43,159.668 A/cm². These are numerical conservation checks and predictions for
the assumed device, not agreement with experiment.

`heat_W_cm3` is this conservative J dot E source. `dissipative_heat_W_cm3`
uses the same construction with negative quasi-Fermi-voltage gradients.
The vector product `Qjoule_W_cm3` is retained only as a diagnostic. J dot E
can be locally negative in diffusion-dominated junction regions; clipping it
would alter the global power balance. An exact carrier-plus-lattice energy
model would also retain carrier energy-flux and recombination-energy terms.

At 4 µs in the run with a maximum time step of 0.10 µs, the local hole-current
magnitude in the p+ gate blocks reaches about 2442 A/cm². Their net heating is
0.002468 W/cm, approximately 0.000827% of the total heat, and is negligible for
the main temperature rise. These local current patterns are sensitive to the
nonuniform-temperature contact reference and the omitted thermoelectric terms;
they should not be treated as a validated reproduction of the paper's gate-block
colors.

## Physical limits

There is no avalanche generation, tunneling, interface transport (this is the
JFET component), quantum confinement, or carrier-energy equation. Full dopant
ionization and Boltzmann contact statistics are particularly approximate in
the 10¹⁹ cm⁻³ reservoirs. Spatial temperature updates omit explicit
thermoelectric transport terms beyond local material/statistical coefficients.
The p/n implant geometry and transport laws are not calibrated to the paper.
An exact Figure 8 reproduction still requires the authors' dimensions,
profiles, contact/circuit setup, mobility/ionization models, thermal boundaries,
and mesh/time-step settings.

The global cold electric-field maximum is about 3.2 to 3.6 MV/cm at the abrupt
upper n+/p+ source/gate interface, where the computed current is negligible.
Below y = 3.9 µm, including the conducting throat and drift, the maximum is
about 0.73 to 0.77 MV/cm. The first maximum should not be mistaken for a
high-voltage-drift avalanche prediction; the junction profile and reservoir
approximations control it.
