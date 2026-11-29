//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file eos_helmholtz.cpp
//! \brief Unit test of the EOS<> wrapper getters added for the nuclear network coupling
//! with the Helmholtz policy: GetTemperatureFromEntropy, GetDensityFromPressure*,
//! GetSpecificHeat, GetSpecificInternalEnergyDX, and their unit conversion. Round trips
//! over a (n, T, Y) grid inside the table range, in geometric_solar units and on a cgs
//! copy of the EOS, and prim -> cons -> prim through the primitive solver.
//!
//! With <problem>/eos_input set it is a driver for cross-code comparisons instead of a
//! test (see EOSDriver below).

#include <cstdio>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "athena.hpp"
#include "parameter_input.hpp"
#include "globals.hpp"
#include "mesh/mesh.hpp"
#include "coordinates/adm.hpp"
#include "eos/eos.hpp"
#include "mhd/mhd.hpp"
#include "dyn_grmhd/dyn_grmhd.hpp"

namespace {
//! \fn EOSDriver
//! \brief Evaluates the EOS at the points listed in the file <problem>/eos_input. Each
//! line holds
//!   rho [g/cm^3]   T [K]   X_0 ... X_{N-1}
//! with rho = m_u n_b and the mass fractions in the species order of the network
//! (nuclear/network/network.hpp). Empty lines and lines starting with # are skipped.
//! One line per point is written to <problem>/eos_output (default eos_input + ".out"):
//!   rho  T  n_b [fm^-3]  P [erg/cm^3]  e [erg/cm^3]  eps  Gamma_1  cs^2
//! e = rho c^2 (1 + eps) is the total energy density, eps is in units of c^2 and
//! contains the mass excess, cs^2 is the relativistic sound speed squared in units of
//! c^2 and Gamma_1 = cs^2 (e + P)/P. eos must be in cgs code units.
void EOSDriver(ParameterInput *pin,
               Primitive::EOS<Primitive::EOSHelmholtz, Primitive::ResetFloor> eos) {
  if (global_variable::my_rank != 0) { return; }
  const std::string fin = pin->GetString("problem", "eos_input");
  const std::string fout = pin->GetOrAddString("problem", "eos_output", fin + ".out");
  const int ns = eos.GetNSpecies();
  const int nin = 2 + ns, nout = 6;

  std::vector<Real> pts;
  std::ifstream in(fin);
  if (!in) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "EOSDriver: cannot open " << fin << std::endl;
    exit(EXIT_FAILURE);
  }
  for (std::string line; std::getline(in, line);) {
    if (line.find_first_not_of(" \t\r") == std::string::npos || line[0] == '#') continue;
    std::istringstream ss(line);
    int nread = 0;
    for (Real v; nread < nin && ss >> v; ++nread) { pts.push_back(v); }
    if (nread != nin) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "EOSDriver: expected " << nin << " values (rho, T, "
                << ns << " mass fractions) in line '" << line << "'" << std::endl;
      exit(EXIT_FAILURE);
    }
  }
  const int npts = pts.size()/nin;

  // The table lives in device memory, so the evaluation runs in a kernel
  DvceArray2D<Real> d_in("eos_driver_in", npts, nin), d_out("eos_driver_out", npts, nout);
  auto h_in = Kokkos::create_mirror_view(d_in);
  for (int i = 0; i < npts; ++i) {
    for (int v = 0; v < nin; ++v) { h_in(i, v) = pts[i*nin + v]; }
  }
  Kokkos::deep_copy(d_in, h_in);
  const Real mb = eos.GetBaryonMass();  // [g], times the cm^-3 -> fm^-3 factor
  const Real c = Primitive::MakeCGS().c;
  Kokkos::parallel_for("eos_driver", Kokkos::RangePolicy<>(DevExeSpace(), 0, npts),
  KOKKOS_LAMBDA(const int &i) {
    Real Y[MAX_SPECIES] = {0.0};
    for (int s = 0; s < ns; ++s) { Y[s] = d_in(i, 2 + s); }
    const Real n = d_in(i, 0)/mb;
    const Real T = d_in(i, 1);
    const Real p = eos.GetPressure(n, T, Y);
    const Real e = eos.GetEnergy(n, T, Y);
    const Real cs = eos.GetSoundSpeed(n, T, Y)/c;
    d_out(i, 0) = n;
    d_out(i, 1) = p;
    d_out(i, 2) = e;
    d_out(i, 3) = eos.GetSpecificInternalEnergy(n, T, Y)/(c*c);
    d_out(i, 4) = cs*cs*(e + p)/p;
    d_out(i, 5) = cs*cs;
  });
  auto h_out = Kokkos::create_mirror_view(d_out);
  Kokkos::deep_copy(h_out, d_out);

  std::FILE *fp = std::fopen(fout.c_str(), "w");
  if (fp == nullptr) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "EOSDriver: cannot open " << fout << std::endl;
    exit(EXIT_FAILURE);
  }
  std::fprintf(fp, "# rho[g/cm^3] T[K] n_b[fm^-3] P[erg/cm^3] e[erg/cm^3] eps[c^2] "
                   "Gamma_1 cs^2[c^2]\n");
  for (int i = 0; i < npts; ++i) {
    std::fprintf(fp, "%.16e %.16e", h_in(i, 0), h_in(i, 1));
    for (int v = 0; v < nout; ++v) { std::fprintf(fp, " %.16e", h_out(i, v)); }
    std::fprintf(fp, "\n");
  }
  std::fclose(fp);
  std::cout << "EOSHelmholtz driver: " << npts << " points written to " << fout
            << std::endl;
}
} // namespace

void ProblemGenerator::EOSHelmholtz(ParameterInput *pin, const bool restart) {
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;

  if (pmbp->pdyngr == nullptr ||
      pin->GetString("mhd", "dyn_eos").compare("helmholtz") != 0 ||
      pin->GetString("mhd", "dyn_error").compare("reset_floor") != 0) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "EOSHelmholtz unit test needs DynGRMHD with mhd/dyn_eos = helmholtz "
              << "and mhd/dyn_error = reset_floor\n";
    exit(EXIT_FAILURE);
  }

  auto &ps = static_cast<dyngr::DynGRMHDPS<Primitive::EOSHelmholtz,
                                           Primitive::ResetFloor>*>(pmbp->pdyngr)
             ->eos.ps;
  auto &eos = ps.GetEOSMutable();
  auto eos_cgs = eos;  // shallow copy, shares the table
  eos_cgs.SetCodeUnitSystem(Primitive::MakeCGS());

  if (pin->DoesParameterExist("problem", "eos_input")) {
    EOSDriver(pin, eos_cgs);
    pmbp->padm->SetADMVariables(pmbp);
    return;
  }

  // Conversion factors geometric_solar -> cgs for the unit check
  const Primitive::UnitSystem gs = Primitive::MakeGeometricSolar();
  const Primitive::UnitSystem cgs = Primitive::MakeCGS();
  const Real Tc = gs.TemperatureConversion(cgs);
  const Real EM = gs.EnergyConversion(cgs)/gs.MassConversion(cgs);
  const Real SM = gs.EntropyConversion(cgs)/gs.MassConversion(cgs);

  // Grid in the physically meaningful window of the table, <problem>/nmin..nmax [fm^-3]
  // (defaults ~1.7e3..1.7e11 g/cm^3) and Tmin..Tmax [code units, defaults 1e-5..10 MeV,
  // 1e5..1e11 K], shrunk 5% in ln n and ln T at both ends. Outside it the electron
  // table runs to supranuclear density and to 1e13 K, where nuclei have dissolved and
  // pairs or radiation make P independent of n. At low n and T the Coulomb positivity
  // guard makes P(n) non-monotonic; such points are accepted below via the inversion's
  // contract (P(n1) = p) and counted.
  const int nn = pin->GetOrAddInteger("problem", "nn", 64);
  const int nT = pin->GetOrAddInteger("problem", "nT", 64);
  const int nY = 4;
  const Real nmin = pin->GetOrAddReal("problem", "nmin", 1.0e-12);
  const Real nmax = pin->GetOrAddReal("problem", "nmax", 1.0e-4);
  const Real Tmin = pin->GetOrAddReal("problem", "Tmin", 1.0e-5);
  const Real Tmax = pin->GetOrAddReal("problem", "Tmax", 10.0);
  Real lnmin = log(fmax(eos.GetMinimumDensity(), nmin));
  Real lnmax = log(fmin(eos.GetMaximumDensity(), nmax));
  Real lTmin = log(fmax(eos.GetMinimumTemperature(), Tmin));
  Real lTmax = log(fmin(eos.GetMaximumTemperature(), Tmax));
  const Real shrink = 0.05;
  const Real dn_tot = lnmax - lnmin, dT_tot = lTmax - lTmin;
  lnmin += shrink*dn_tot; lnmax -= shrink*dn_tot;
  lTmin += shrink*dT_tot; lTmax -= shrink*dT_tot;
  const Real dln = (lnmax - lnmin)/(nn - 1);
  const Real dlT = (lTmax - lTmin)/(nT - 1);

  const Real tol = static_cast<Real>(std::numeric_limits<float>::epsilon());
  const Real tol_cv = 0.1;      // table derivative vs secant of the interpolant
  // The biquintic scheme takes cv from a second derivative of the Hermite interpolant
  // (differences of node values over the cell width squared), which amplifies the
  // roundoff of the T unit conversion, to 1e-7 in cold degenerate matter.
  const Real tol_units = 1e-6;
  const Real tol_p = 1e-12;     // pressure residual of the density inversions

  bool success_all = true;
  Real max_cv_dev = 0.0;
  Real max_dx_dev = 0.0;
  int n_contract = 0;  // n(p,.) points off the round trip but with P(n1) = p
  int n_unreach = 0;   // NaN results of the density inversions (see the getters)
  Real max_c2p_dev = 0.0;
  int n_tau_neg = 0;   // c2p round trips with tau < 0
  Kokkos::parallel_reduce("ut_helmholtz",
                          Kokkos::RangePolicy<>(DevExeSpace(), 0, nn*nT*nY),
  KOKKOS_LAMBDA(const int &idx, bool &success, Real &cv_dev, Real &dx_dev, int &ncon,
                int &nunr, Real &c2p_dev, int &ntau) {
    const int in = idx/(nT*nY);
    const int iT = (idx - in*nT*nY)/nY;
    const int iY = idx - in*nT*nY - iT*nY;

    Real Y[MAX_SPECIES] = {0.0};
    if (iY == 0) { Y[0] = 1.0; }                                   // pure He4
    else if (iY == 1) { Y[1] = 1.0; }                              // pure C12
    else if (iY == 2) { Y[2] = 1.0; }                              // pure O16 (eb < 0)
    else { Y[0] = 1.0/3.0; Y[1] = 1.0/3.0; Y[2] = 1.0/3.0; }        // equal thirds

    const Real n = exp(lnmin + in*dln);
    const Real T = exp(lTmin + iT*dlT);
    auto fail = [&](const char *what, Real val, Real err) {
      Kokkos::printf("%s failed at n = %.10e T = %.10e iY = %d: value %.10e err %.3e\n", // NOLINT
                     what, n, T, iY, val, err);
      success = false;
    };
    // The Coulomb entropy fit jumps at Gamma = 1 (Yakovlev & Shalybkov, 0.007 kB per
    // ion), so an s inside the gap has no exact T. The inversion is accepted when the
    // target lies between the entropies just below and just above the returned T.
    auto s_bracketed = [&](Real Tt, Real st) {
      Real s_lo = eos.GetEntropy(n, Tt*(1.0 - 1.0e-8), Y);
      Real s_hi = eos.GetEntropy(n, Tt*(1.0 + 1.0e-8), Y);
      Real width = fabs(s_hi - s_lo) + tol*fabs(st);
      return fabs(st - 0.5*(s_lo + s_hi)) <= 0.5*width;
    };

    // (a) T -> s -> T
    Real s = eos.GetEntropy(n, T, Y);
    Real T1 = eos.GetTemperatureFromEntropy(n, s, Y);
    Real err = fabs(T1/T - 1.0);
    if (!(err <= tol) && !s_bracketed(T1, s)) fail("T(n,s)", T1, err);

    // (b) n -> p -> n at fixed T. Off the round trip (ill-conditioned where radiation
    // dominates, non-monotonic P(n) where the Coulomb guard switches) the inversion
    // must still satisfy its contract P(n1, T) = p.
    // Where pairs dominate, P depends on n only through the ions (1e-7 of P and
    // less). The biquintic electron pressure has an interpolation error of that size
    // within a cell, so P(n) has several roots there. Those points are held to the
    // contract but not counted as rare events.
    const Real n_pair = 0.183*T*T*T/(197.327*197.327*197.327)*exp(-0.511/T);
    const bool pair_dom = !(0.49*n > 10.0*n_pair);
    Real p = eos.GetPressure(n, T, Y);
    Real n1 = eos.GetDensityFromPressureTemperature(p, T, Y);
    err = fabs(n1/n - 1.0);
    if (!isfinite(n1)) {
      nunr++;  // converged onto a jump of P(n), no solution in that cell
    } else if (!(err <= tol)) {
      Real errp = fabs(eos.GetPressure(n1, T, Y)/p - 1.0);
      if (!(errp <= tol_p)) fail("n(p,T): P(n1,T) != p", n1, errp);
      if (!pair_dom) { ncon++; }
    }

    // (c) (p, s) -> (n, T). NaN means the isentrope leaves the table at the solution.
    // At the entropy jump the solution is n2 with P(n2, T2) = p and T2 at the jump, so
    // off the round trip check the contract.
    Real T2;
    Real n2 = eos.GetDensityFromPressureEntropy(p, s, Y, &T2);
    err = fabs(n2/n - 1.0);
    if (!isfinite(n2)) {
      nunr++;
    } else if (!(err <= tol)) {
      if (!pair_dom) { ncon++; }
      Real p2 = eos.GetPressure(n2, T2, Y);
      Real errp = fabs(p2/p - 1.0);
      if (!(errp <= tol_p)) fail("n(p,s): P(n2,T2) != p", n2, errp);
      // the n used inside the inversion is n2, so bracket s at (n2, T2)
      Real s_lo = eos.GetEntropy(n2, T2*(1.0 - 1.0e-8), Y);
      Real s_hi = eos.GetEntropy(n2, T2*(1.0 + 1.0e-8), Y);
      if (!(fabs(s - 0.5*(s_lo + s_hi)) <= 0.5*(fabs(s_hi - s_lo) + tol*fabs(s)))) {
        fail("n(p,s): s not bracketed", T2, fabs(T2/T - 1.0));
      }
    } else {
      err = fabs(T2/T - 1.0);
      if (!(err <= tol) && !s_bracketed(T2, s)) fail("T(p,s)", T2, err);
    }

    // (d) cv vs central finite difference of eps in T
    Real cv = eos.GetSpecificHeat(n, T, Y);
    Real dT = 1.0e-3*T;
    Real cv_fd = (eos.GetSpecificInternalEnergy(n, T + dT, Y) -
                  eos.GetSpecificInternalEnergy(n, T - dT, Y))/(2.0*dT);
    err = fabs(cv/cv_fd - 1.0);
    cv_dev = fmax(cv_dev, err);
    if (!(err <= tol_cv) || !(cv > 0.0)) fail("cv vs FD", cv, err);

    // (e) deps/dX_k - deps/dX_j vs central finite difference of eps along e_k - e_j
    // (sum dX = 0, so the k-independent constant of the getter drops out) at the mixed
    // composition, with the table-derivative vs secant tolerance. The electron and Zbar
    // Coulomb terms only contribute if a species has Z/A != 1/2, which the He4/C12/O16
    // network does not have. Where pairs
    // dominate (n_e below ~10 pair densities) the FD reference itself is the 1e-5
    // residue of a cancellation in the interpolated u_e, so that pair is skipped.
    Real dedX[MAX_SPECIES], dedX_cgs[MAX_SPECIES];
    eos.GetSpecificInternalEnergyDX(n, T, Y, dedX);
    eos_cgs.GetSpecificInternalEnergyDX(n, T*Tc, Y, dedX_cgs);
    if (iY == 3) {
      const Real h = 1.0e-3;
      const int jmax = (0.49*n > 10.0*n_pair) ? 3 : 2;
      for (int j = 1; j < jmax; ++j) {
        Real Yp[MAX_SPECIES], Ym[MAX_SPECIES];
        for (int s = 0; s < 3; ++s) { Yp[s] = Y[s]; Ym[s] = Y[s]; }
        Yp[0] += h; Yp[j] -= h;
        Ym[0] -= h; Ym[j] += h;
        Real d_fd = (eos.GetSpecificInternalEnergy(n, T, Yp) -
                     eos.GetSpecificInternalEnergy(n, T, Ym))/(2.0*h);
        Real d = dedX[0] - dedX[j];
        err = fabs(d/d_fd - 1.0);
        dx_dev = fmax(dx_dev, err);
        if (!(err <= tol_cv)) {
          fail((j == 1) ? "dedX[0]-dedX[1] vs FD" : "dedX[0]-dedX[2] vs FD", d, err);
          Kokkos::printf("  FD value %.10e\n", d_fd);  // NOLINT
        }
        err = fabs((dedX_cgs[0] - dedX_cgs[j])/(d*EM) - 1.0);
        if (!(err <= tol_units)) fail("dedX units", dedX_cgs[0] - dedX_cgs[j], err);
      }
    }

    // (f) cgs copy against the geometric_solar values through the unit factors
    Real cv_cgs = eos_cgs.GetSpecificHeat(n, T*Tc, Y);
    err = fabs(cv_cgs/(cv*EM/Tc) - 1.0);
    if (!(err <= tol_units)) fail("cv units", cv_cgs, err);
    Real T_cgs = eos_cgs.GetTemperatureFromEntropy(n, s*SM, Y);
    err = fabs(T_cgs/(T1*Tc) - 1.0);
    if (!(err <= tol_units)) fail("T(n,s) units", T_cgs, err);

    // (g) prim -> cons -> prim through the primitive solver in flat space, slowly moving
    // fluid. eps contains the mass excess relative to m_u, so tau < 0 for cold O16.
    // The temperature is not compared: it is ill-conditioned in e where the electrons
    // are degenerate. eps is, as an absolute error (h is of order one).
    Real prim[NPRIM] = {0.0}, prim1[NPRIM] = {0.0}, cons[NCONS] = {0.0};
    Real b3[NMAG] = {0.0};
    Real g3[NSPMETRIC] = {1.0, 0.0, 0.0, 1.0, 0.0, 1.0};
    const Real Wv = 0.01;
    prim[PRH] = n;
    prim[PVX] = Wv;
    prim[PPR] = p;
    prim[PTM] = T;
    for (int s = 0; s < 3; ++s) { prim[PYF + s] = Y[s]; }
    ps.PrimToCon(prim, cons, b3, g3);
    if (cons[CTA] < 0.0) { ntau++; }
    Primitive::SolverResult res = ps.ConToPrim(prim1, cons, b3, g3, g3);
    err = fmax(fmax(fabs(prim1[PRH]/n - 1.0), fabs(prim1[PVX]/Wv - 1.0)),
               fmax(fabs(prim1[PPR]/p - 1.0),
                    fabs(eos.GetSpecificInternalEnergy(prim1[PRH], prim1[PTM], Y) -
                         eos.GetSpecificInternalEnergy(n, T, Y))));
    c2p_dev = fmax(c2p_dev, err);
    if (res.error != Primitive::Error::SUCCESS || res.cons_floor || res.prim_floor ||
        !(err <= tol)) {
      fail("c2p round trip", prim1[PPR], err);
    }
  }, Kokkos::LAnd<bool>(success_all), Kokkos::Max<Real>(max_cv_dev),
     Kokkos::Max<Real>(max_dx_dev), Kokkos::Sum<int>(n_contract),
     Kokkos::Sum<int>(n_unreach), Kokkos::Max<Real>(max_c2p_dev),
     Kokkos::Sum<int>(n_tau_neg));

  if (global_variable::my_rank == 0) {
    std::cout << "EOSHelmholtz unit test: " << nn*nT*nY
              << " points, max |cv/cv_fd - 1| = " << max_cv_dev
              << ", max |dedX/dedX_fd - 1| = " << max_dx_dev
              << ", n(p,.) accepted via P residual: " << n_contract
              << ", n(p,.) unreachable: " << n_unreach
              << ", max c2p round trip deviation = " << max_c2p_dev
              << " (" << n_tau_neg << " points with tau < 0)" << std::endl;
  }
  // Every grid point is a solution with T inside the table, so NaN or contract-only
  // results must stay rare (multi-root Coulomb-guard points). A getter that always
  // returned NaN, or always a wrong branch, must not pass.
  const int max_rare = nn*nT*nY/100;
  if (n_unreach > max_rare || n_contract > max_rare) {
    std::cout << "Too many unreachable or contract-only points (limit " << max_rare
              << ")\n";
    success_all = false;
  }
  if (!success_all) {
    std::cout << "The test was not successful...\n";
    exit(EXIT_FAILURE);
  }
  std::cout << "Test Passed!\n";

  // Minkowski ADM variables, so the run does not end in c2p failures
  pmbp->padm->SetADMVariables(pmbp);
  return;
}
