# Final MOSFET model: common SiC bulk transport, version sic-common-v1

The final comparison uses `mos2d_common.py`. Bulk 4H-SiC mobility, saturation velocity, high-field interpolation, and edge averages are the same in the JFET and MOSFET. This common material description removes differences in bulk transport laws from the comparison of the two architectures. No input was selected to fit the published curves or to enforce either device's thermal ordering. The MOS surface channel retains a separately disclosed interface mobility assumption.

## Frozen source

- Model version: `sic-common-v1`.
- SHA-256 of `mos2d_common.py`: `bf972542f43e631dedf23b8d2b58244a3f39f4cefabc30265d5846ad7296aa06`.
- Production cold checkpoint: `checkpoints/mos_common_400V_checkpoint.npz`.
- Production cold fields: `checkpoints/mos_common_400V_fields.npz`.
- Packaged numerical and material record: `verification/mos_cold_mesh_comparison.json`.
- A previously converged state was used only as a Newton initial guess. The common-material PDE system was then solved to convergence at 400 V.

## Shared material laws

Let \(t=T/(300\,\mathrm{K})\), and let \(N=|N_D-N_A|\) be the magnitude of the net ionized doping, expressed in cm⁻³. The bulk electron mobility is

\[
\mu_{n,\mathrm{bulk}}=
\frac{1141\,t^{-2.8}}
{1+\left(N/(1.94\times10^{17})\right)^{0.61}}
\quad \mathrm{cm^2/(V\,s)}.
\]

The hole mobility is \(100\,t^{-2.2}\ \mathrm{cm^2/(V\,s)}\), with no added doping dependence in this selected closure. Electron and hole saturation velocities are, respectively, \(1.2\times10^7 t^{-0.44}\) and \(1.0\times10^7 t^{-0.44}\) cm/s. For both carriers, the field-dependent mobility is

\[
\mu(E)=\frac{\mu_0}{\sqrt{1+(\mu_0 E_{\mathrm{edge}}/v_{\mathrm{sat}})^2}}.
\]

All edge averages of thermal voltage, low-field mobility, and saturation velocity are geometric, matching the JFET implementation.

The explicit MOS interface window, \(x=2.75\text{–}3.05\ \mu\mathrm m\) and \(y<0.05\ \mu\mathrm m\), instead uses an electron low-field mobility of \(50\,t^{-1.5}\ \mathrm{cm^2/(V\,s)}\). This represents an interface assumption. It retains the same electron saturation velocity and the same \(\beta=2\) high-field form as the bulk model.

Both devices use the following material relations:

| Quantity | Model |
| --- | --- |
| SiC relative permittivity | \(\epsilon_r=9.7\) |
| Conduction-band effective density of states | \(N_C=1.8\times10^{19}t^{1.5}\ \mathrm{cm^{-3}}\) |
| Valence-band effective density of states | \(N_V=2.1\times10^{19}t^{1.5}\ \mathrm{cm^{-3}}\) |
| Bandgap | \(E_g=3.265-6.5\times10^{-4}T^2/(T+1300)\) eV, with \(T\) in kelvin |
| Intrinsic carrier concentration | \(n_i=\sqrt{N_C N_V}\exp[-E_g/(2V_T)]\), with the numerical bandgap in eV and \(V_T\) in volts |
| Thermal voltage | \(V_T=k_B T/q\) |
| SRH electron and hole lifetimes | 1 µs each |

Dopants are fully ionized, and carrier statistics are classical. These material and transport closures do not constitute a complete microscopic collision-integral calculation.

## MOS geometry and boundaries

Table 1 of the paper supplies source and drain doping of \(1.0\times10^{19}\ \mathrm{cm^{-3}}\), p-body doping of \(2.5\times10^{17}\ \mathrm{cm^{-3}}\), drift doping of \(1.5\times10^{15}\ \mathrm{cm^{-3}}\), an 8 µm epitaxial thickness, a 0.2 µm channel length, and a 50 nm oxide thickness.

The additional geometric assumptions are:

| Region or feature | Assumed extent |
| --- | --- |
| Stripe half-cell | 5 µm wide |
| p body | \(x=0\text{–}3\ \mu\mathrm m\), \(y=0\text{–}1\ \mu\mathrm m\) |
| n⁺ source | \(x=0.3\text{–}2.8\ \mu\mathrm m\), \(y=0\text{–}0.2\ \mu\mathrm m\) |
| n⁺ drain | \(y=8\text{–}8.2\ \mu\mathrm m\) |
| Oxide and gate | \(x=2.7\text{–}5\ \mu\mathrm m\) |

The source and body contacts are tied to 0 V, the gate is at 20 V, and the drain is at 400 V. All other exterior electrical boundaries are insulating. The source-to-body edge spacing from \(x=2.8\) to \(3.0\ \mu\mathrm m\) provides the stated 0.2 µm channel. The electrothermal simulation extends the thermal domain independently of the electrical domain.

The assumed gate work function is 4.1 eV, the SiC electron affinity is 3.7 eV, and the oxide relative permittivity is 3.9. Additional fixed and interface charge is zero. Ohmic contact potentials include their equilibrium Fermi offsets. In the intrinsic-level potential reference,

\[
\psi_{\mathrm{contact}}=V_{\mathrm{contact}}+V_T\ln(n_0/n_i),
\]

\[
\psi_{\mathrm{gate}}=V_G+\chi+\frac{E_g}{2}
+\frac{V_T}{2}\ln(N_C/N_V)-\Phi_m.
\]

The energy quantities in the second expression use their numerical values in eV, giving the corresponding potential offsets in volts.

**Gate-offset temperature convention.** The code evaluates the temperature-dependent gate offset using the arithmetic mean of the temperatures at **all SiC nodes with \(y=0\)**. This is a node average, not an area-weighted average, and it is not restricted to the nodes below the gate. The resulting single offset is applied to the gate contact. This is a reduced contact approximation under a nonuniform temperature field; it does not solve a spatial metal-temperature or thermoelectric contact model.

The oxide interface enforces continuity of potential and normal electric displacement.

## Cold convergence and mesh sensitivity

At \(T=300\ \mathrm K\), \(V_{GS}=20\ \mathrm V\), and \(V_{DS}=400\ \mathrm V\):

| Quantity | Coarse | Finer, used for production |
| --- | ---: | ---: |
| Semiconductor nodes | 3,658 | 5,396 |
| Triangles | 7,076 | 10,500 |
| \(I_D\) per stripe width, A/cm | 3.5311451780 | 3.5778384062 |
| Conservative heat, W/cm | 1412.4580712 | 1431.1353625 |
| Maximum reconstructed \(J\), A/cm² | \(3.7756899\times10^7\) | \(4.5632131\times10^7\) |
| Maximum classical \(n/N_C\) | 6.3200 | 7.3167 |

Terminal current changes by +1.3223%, and the surface current maximum changes by +20.8577%. This establishes a finite mesh sensitivity; it does not establish full convergence of the nanometre-scale peak. The paper's colour-bar endpoint need not be its actual maximum.

On the finer mesh, the source current and the negative drain current agree to displayed precision. The body current is \(-8.77\times10^{-29}\) A/cm, and conservative heat equals \((400\ \mathrm V)I_D\) to displayed precision. The final potential Newton update is \(2.34\times10^{-12}\) V. The maximum carrier update is \(8.86\times10^5\ \mathrm{cm^{-3}}\), below the selected \(1.0\times10^6\ \mathrm{cm^{-3}}\) criterion.

This is a Newton update criterion, not a directly measured PDE residual. The relative update tolerance is \(1.0\times10^{-4}\), with an independent potential-update bound of \(1.0\times10^{-7}\) V. This mixed check prevents negligible minority densities from dominating a relative stopping test.

## Heat export and limits

`heat_W_cm3` is the conservative triangle sum of \(J_{\mathrm{edge}}\,\Delta\psi_{\mathrm{edge}}\,\ell^*_{\mathrm{edge}}\), divided by triangle area, where \(\ell^*_{\mathrm{edge}}\) is the dual-edge length. The product of separately averaged current and field vectors is exported separately for diagnostics. Local negative electrostatic work is retained.

The conservative integral equals the discrete electrostatic contact power. At uniform temperature, with identical n⁺ source and drain offsets and negligible body current, this equals \(V_{DS}I_D\).

The module accepts a scalar or nodal lattice temperature. Local effective densities of states, intrinsic density, mobility, and saturation velocity change accordingly, and both carrier equations and Poisson's equation are solved again. Explicit thermodiffusion, temperature-gradient band-edge terms, and Peltier terms are omitted. The model also omits quantum confinement, Fermi–Dirac corrections, incomplete ionization, impact ionization, tunnelling, hot-carrier energy transport, interface traps, and oxide damage. The \(n/N_C\) diagnostic demonstrates the classical-statistics limitation at the inversion interface.

No Gaussian current or heat distribution was prescribed. The spatial solution follows the coupled PDEs on the specified mesh. No assertion is made that this independent model duplicates the unpublished SILVACO input deck.
