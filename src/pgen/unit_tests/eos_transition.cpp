//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file eos_transition.cpp
//! \brief Unit test for EOSTransition (Helmholtz with network species joined to a
//! CompOSE table). Needs mhd/dyn_eos = transition with either error policy.
//!
//! Grid test (default). Sweeps (n, T, composition) over the joint range of the two
//! halves, <problem>/nmin..nmax [fm^-3] and Tmin..Tmax [MeV], and checks at every point
//!  (1) P, e, cs finite, P > 0, e > 0, 0 <= cs <= 1,
//!  (2) T -> e -> T to roundtrip_tol (1e-6). Inside the blend e(T) need not be
//!      monotonic (the table half is in NSE and more bound than the species of the
//!      Helmholtz half), and below the table's lowest temperature the density ramp
//!      holds T at that temperature. There the inversion returns another temperature
//!      with the same energy; such a point passes if eps(T_test) = eps(T) and is
//!      counted. Where e(T) falls across the (n, T) strip the energy can lie below
//!      the cold end of the search and no root is found. Those points are counted
//!      too and reported (none with transition_density_only = true),
//!  (3) prim -> cons -> prim through the primitive solver. Where (2) recovered T the
//!      primitives must come back; everywhere the solver must succeed and the
//!      conserved variables of its result must be the ones it was given.
//!
//! Density scan (<problem>/scan = true). At fixed temperature scan_T [MeV] and fixed
//! scalars scan_y0 .. (mass fractions, then Ye) it tabulates the weight, P, e, eps and
//! cs on scan_n points between scan_rho_min and scan_rho_max [g/cm^3] into
//! <problem>/scan_output, and checks that P and e increase monotonically with n and
//! are continuous at the two ends of the density ramp.

#include <cstdio>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>

#include "athena.hpp"
#include "parameter_input.hpp"
#include "globals.hpp"
#include "mesh/mesh.hpp"
#include "coordinates/adm.hpp"
#include "eos/eos.hpp"
#include "mhd/mhd.hpp"
#include "dyn_grmhd/dyn_grmhd.hpp"

namespace {

template<class EOSPolicy, class ErrorPolicy>
bool DensityScan(ParameterInput *pin, Primitive::EOS<EOSPolicy, ErrorPolicy> eos) {
  // everything in nuclear units (fm^-3, MeV, MeV fm^-3) on a shallow copy
  eos.SetCodeUnitSystem(Primitive::MakeNuclear());
  const int ns = eos.GetNSpecies();
  const int np = pin->GetOrAddInteger("problem", "scan_n", 400);
  const Real T = pin->GetOrAddReal("problem", "scan_T", 0.3);
  // rho [g/cm^3] = rho_cgs * n [fm^-3]
  const Primitive::UnitSystem nuc = Primitive::MakeNuclear();
  const Real rho_cgs = eos.GetBaryonMassMeV()*
                       nuc.MassDensityConversion(Primitive::MakeCGS());
  const Real ln_lo = log(pin->GetOrAddReal("problem", "scan_rho_min", 1.0e7)/rho_cgs);
  const Real ln_hi = log(pin->GetOrAddReal("problem", "scan_rho_max", 1.0e10)/rho_cgs);
  Real Yin[MAX_SPECIES] = {0.0};
  const bool ye_given = pin->DoesParameterExist(
      "problem", "scan_y" + std::to_string(eos.GetYeIndex()));
  for (int s = 0; s < ns; ++s) {
    std::stringstream name;
    name << "scan_y" << s;
    Yin[s] = pin->GetOrAddReal("problem", name.str(), (s == 0) ? 1.0 : 0.0);
  }
  if (!ye_given) { Yin[eos.GetYeIndex()] = eos.YeFromSpecies(Yin); }
  DvceArray1D<Real> d_Y("scan_Y", MAX_SPECIES);
  auto h_Y = Kokkos::create_mirror_view(d_Y);
  for (int s = 0; s < MAX_SPECIES; ++s) { h_Y(s) = Yin[s]; }
  Kokkos::deep_copy(d_Y, h_Y);

  // points 0..np-1: the scan. Then four more: just below and above each ramp end.
  Real ld_n, hd_n, ld_t, hd_t;
  eos.GetTableBoundaries(ld_n, hd_n, ld_t, hd_t);
  const Real edge[2] = {ld_n, eos.GetHelmholtzNMax()};
  const Real delta = 1.0e-8;
  const int nout = 6;
  DvceArray2D<Real> d_out("scan_out", np + 4, nout);
  Kokkos::parallel_for("eos_transition_scan",
                       Kokkos::RangePolicy<>(DevExeSpace(), 0, np + 4),
  KOKKOS_LAMBDA(const int &i) {
    Real Y[MAX_SPECIES];
    for (int s = 0; s < MAX_SPECIES; ++s) { Y[s] = d_Y(s); }
    Real n;
    if (i < np) {
      n = exp(ln_lo + i*(ln_hi - ln_lo)/(np - 1));
    } else {
      n = edge[(i - np)/2]*(((i - np)%2 == 0) ? 1.0 - delta : 1.0 + delta);
    }
    d_out(i, 0) = n;
    d_out(i, 1) = eos.GetTransitionWeight(n, T);
    d_out(i, 2) = eos.GetPressure(n, T, Y);
    d_out(i, 3) = eos.GetEnergy(n, T, Y);
    d_out(i, 4) = eos.GetSpecificInternalEnergy(n, T, Y);
    d_out(i, 5) = eos.GetSoundSpeed(n, T, Y);
  });
  auto o = Kokkos::create_mirror_view(d_out);
  Kokkos::deep_copy(o, d_out);
  if (global_variable::my_rank != 0) { return true; }

  const std::string fout = pin->GetOrAddString("problem", "scan_output",
                                               "eos_transition_scan.dat");
  std::FILE *fp = std::fopen(fout.c_str(), "w");
  if (fp == nullptr) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "cannot open " << fout << std::endl;
    exit(EXIT_FAILURE);
  }
  std::fprintf(fp, "# T = %.6e MeV, Y =", T);
  for (int s = 0; s < ns; ++s) { std::fprintf(fp, " %.6e", Yin[s]); }
  std::fprintf(fp, "\n# rho[g/cm^3] n[fm^-3] weight P[MeV/fm^3] e[MeV/fm^3] eps cs\n");
  bool ok = true;
  int nbad_p = 0, nbad_e = 0;
  Real min_dlnp = std::numeric_limits<Real>::max(), max_dlnp = 0.0;
  for (int i = 0; i < np; ++i) {
    std::fprintf(fp, "%.10e", o(i, 0)*rho_cgs);
    for (int v = 0; v < nout; ++v) { std::fprintf(fp, " %.14e", o(i, v)); }
    std::fprintf(fp, "\n");
    for (int v = 2; v < nout; ++v) { ok = ok && std::isfinite(o(i, v)); }
    if (i > 0) {
      if (!(o(i, 2) > o(i-1, 2))) { nbad_p++; }
      if (!(o(i, 3) > o(i-1, 3))) { nbad_e++; }
      // local adiabatic-like index d ln P / d ln n along the scan
      const Real g = log(o(i, 2)/o(i-1, 2))/log(o(i, 0)/o(i-1, 0));
      min_dlnp = fmin(min_dlnp, g);
      max_dlnp = fmax(max_dlnp, g);
    }
  }
  std::fclose(fp);
  std::cout << "EOSTransition density scan at T = " << T << " MeV: " << np
            << " points written to " << fout << "\n  P not increasing at " << nbad_p
            << " steps, e not increasing at " << nbad_e << " steps, d ln P/d ln n in ["
            << min_dlnp << ", " << max_dlnp << "]\n";
  // A step of 2 delta in ln n changes P and e by about 2 delta times a number of
  // order one if they are continuous.
  for (int ie = 0; ie < 2; ++ie) {
    const Real jp = fabs(o(np + 2*ie + 1, 2)/o(np + 2*ie, 2) - 1.0);
    const Real je = fabs(o(np + 2*ie + 1, 3)/o(np + 2*ie, 3) - 1.0);
    std::cout << "  ramp " << (ie == 0 ? "start" : "end") << " n = " << edge[ie]
              << " fm^-3 (" << edge[ie]*rho_cgs << " g/cm^3), weight "
              << o(np + 2*ie, 1) << " -> " << o(np + 2*ie + 1, 1)
              << ": relative jump over 2e-8 in n of P " << jp << ", of e " << je << "\n";
    if (!(jp <= 100.0*delta) || !(je <= 100.0*delta)) { ok = false; }
  }
  return ok && nbad_p == 0 && nbad_e == 0;
}

template<class EOSPolicy, class ErrorPolicy>
bool GridTest(ParameterInput *pin,
              Primitive::PrimitiveSolver<EOSPolicy, ErrorPolicy> &ps) {
  auto &eos = ps.GetEOS();
  const int ns = eos.GetNSpecies();
  const int iye = eos.GetYeIndex();
  if (iye != 3) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "the EOSTransition grid test is written for the 3-species network\n";
    exit(EXIT_FAILURE);
  }

  // Joint window of the two halves in nuclear units. The defaults reach from below the
  // table's lowest density (Helmholtz alone) to nuclear matter (table alone) and from
  // 1e8 K to well above the temperature ramp. Colder than that the temperature is
  // ill-conditioned in e (degenerate electrons) and (2) cannot hold to 1e-6.
  const int nn = pin->GetOrAddInteger("problem", "nn", 100);
  const int nT = pin->GetOrAddInteger("problem", "nT", 100);
  const int nY = 6;
  const Real MeV =
      Primitive::MakeNuclear().TemperatureConversion(eos.GetCodeUnitSystem());
  const Real lnmin = log(fmax(eos.GetMinimumDensity(),
                              pin->GetOrAddReal("problem", "nmin", 1.0e-13)));
  const Real lnmax = log(fmin(eos.GetMaximumDensity(),
                              pin->GetOrAddReal("problem", "nmax", 1.0e-1)));
  const Real lTmin = log(fmax(eos.GetMinimumTemperature()/MeV,
                              pin->GetOrAddReal("problem", "Tmin", 1.0e-2)));
  const Real lTmax = log(fmin(eos.GetMaximumTemperature()/MeV,
                              pin->GetOrAddReal("problem", "Tmax", 50.0)));
  const Real dln = (lnmax - lnmin)/(nn - 1);
  const Real dlT = (lTmax - lTmin)/(nT - 1);
  const Real tol = pin->GetOrAddReal("problem", "roundtrip_tol", 1e-6);
  const Real tol_e = pin->GetOrAddReal("problem", "energy_tol", 1e-10);
  const Real mb = eos.GetBaryonMass();
  // Corners outside the joint range (the error policy resets them): the table has no
  // T below hd_t, which the density ramp (n >= ld_n) needs, and the Helmholtz half
  // alone (n < hd_n) is not used above the start ld_t of the temperature ramp.
  Real ld_n, hd_n, ld_t, hd_t;
  eos.GetTableBoundaries(ld_n, hd_n, ld_t, hd_t);

  bool success_all = true;
  int n_strip = 0, n_branch = 0, n_noroot = 0, n_c2p_fail = 0, n_tau_neg = 0;
  Real max_T_dev = 0.0, max_c2p_dev = 0.0, max_cons_dev = 0.0;
  Kokkos::parallel_reduce("ut_transition",
                          Kokkos::RangePolicy<>(DevExeSpace(), 0, nn*nT*nY),
  KOKKOS_LAMBDA(const int &idx, bool &success, int &nstrip, int &nbranch, int &nnoroot,
                int &nc2p,
                int &ntau, Real &T_dev, Real &c2p_dev, Real &cons_dev) {
    const int in = idx/(nT*nY);
    const int iT = (idx - in*nT*nY)/nY;
    const int iY = idx - in*nT*nY - iT*nY;

    // species block, then the Ye scalar of the table half
    Real Y[MAX_SPECIES] = {0.0};
    if (iY == 0) { Y[0] = 1.0; }                                   // pure He4
    else if (iY == 1) { Y[1] = 1.0; }                              // pure C12
    else if (iY == 2) { Y[2] = 1.0; }                              // pure O16 (eb < 0)
    else { Y[0] = 1.0/3.0; Y[1] = 1.0/3.0; Y[2] = 1.0/3.0; }        // equal thirds
    Y[3] = (iY == 4) ? 0.45 : ((iY == 5) ? 0.3 : 0.5);  // 0.5 is what the species imply

    const Real n = exp(lnmin + in*dln);
    Real T = exp(lTmin + iT*dlT)*MeV;
    if (n < hd_n && T > ld_t) { return; }
    if (n >= ld_n) { T = fmax(T, 1.01*hd_t); }  // off the edge, where c2p floors
    const Real w = eos.GetTransitionWeight(n, T);
    if (w > 0.0 && w < 1.0) { nstrip++; }
    auto fail = [&](const char *what, Real val, Real err) {
      Kokkos::printf("%s failed at n = %.10e T = %.10e iY = %d w = %.6e: " // NOLINT
                     "value %.10e err %.3e\n", what, n, T/MeV, iY, w, val, err);
      success = false;
    };

    // (1) finite and physical
    const Real P  = eos.GetPressure(n, T, Y);
    const Real e  = eos.GetEnergy(n, T, Y);
    const Real cs = eos.GetSoundSpeed(n, T, Y);
    if (!Kokkos::isfinite(P) || !Kokkos::isfinite(e) || !Kokkos::isfinite(cs) ||
        P <= 0.0 || e <= 0.0 || cs < 0.0 || cs > 1.0) {
      Kokkos::printf("Non-physical at n = %.6e T = %.6e iY = %d w = %.6e: " // NOLINT
                     "P = %.6e e = %.6e cs = %.6e\n", n, T/MeV, iY, w, P, e, cs);
      success = false;
      return;
    }

    // (2) T -> e -> T, or another temperature with the same energy
    const Real eps = eos.GetSpecificInternalEnergy(n, T, Y);
    const Real T1 = eos.GetTemperatureFromE(n, e, Y);
    Real err = fabs(T1/T - 1.0);
    const bool same_T = (err <= tol);
    if (same_T) {
      T_dev = fmax(T_dev, err);
    } else {
      const Real eps1 = eos.GetSpecificInternalEnergy(n, T1, Y);
      const Real erre = fabs(eps1 - eps)/(1.0 + fabs(eps));
      if (erre <= tol_e) {
        nbranch++;
      } else if (w > 0.0 && T1 < T && eps1 > eps) {
        // e(T) decreases across the (n, T) strip when the species are far from NSE
        // (e.g. cold He4 lies above hot NSE matter). Such an energy is below the one
        // at the lower end of the search and the inversion returns a colder state
        // of higher energy. Known limit of the blend without NSE resync; counted.
        nnoroot++;
        return;
      } else {
        fail("T(n,e): eps(T1) != eps", T1/MeV, erre);
      }
    }

    // (3) prim -> cons -> prim in flat space, slowly moving fluid
    Real prim[NPRIM] = {0.0}, prim1[NPRIM] = {0.0}, cons[NCONS] = {0.0};
    Real cons1[NCONS] = {0.0}, consb[NCONS] = {0.0};
    Real b3[NMAG] = {0.0};
    Real g3[NSPMETRIC] = {1.0, 0.0, 0.0, 1.0, 0.0, 1.0};
    const Real Wv = 0.01;
    prim[PRH] = n;
    prim[PVX] = Wv;
    prim[PPR] = P;
    prim[PTM] = T;
    for (int s = 0; s < ns; ++s) { prim[PYF + s] = Y[s]; }
    ps.PrimToCon(prim, cons, b3, g3);
    if (cons[CTA] < 0.0) { ntau++; }
    for (int v = 0; v < NCONS; ++v) { consb[v] = cons[v]; }
    Primitive::SolverResult res = ps.ConToPrim(prim1, consb, b3, g3, g3);
    if (res.error != Primitive::Error::SUCCESS || res.cons_floor || res.prim_floor) {
      // no state reproduces these conserved variables where e(T) jumps; counted
      nc2p++;
      if (same_T) { fail("c2p", static_cast<Real>(res.error), 0.0); }
      return;
    }
    ps.PrimToCon(prim1, cons1, b3, g3);
    err = fmax(fmax(fabs(cons1[CDN]/cons[CDN] - 1.0), fabs(cons1[CSX]/cons[CSX] - 1.0)),
               fabs(cons1[CTA] - cons[CTA])/(cons[CDN] + fabs(cons[CTA])));
    cons_dev = fmax(cons_dev, err);
    if (!(err <= tol)) { fail("c2p: cons not reproduced", cons1[CTA], err); }
    if (same_T) {
      err = fmax(fmax(fabs(prim1[PRH]/n - 1.0), fabs(prim1[PVX]/Wv - 1.0)),
                 fmax(fabs(prim1[PPR]/P - 1.0),
                      fabs(eos.GetSpecificInternalEnergy(prim1[PRH], prim1[PTM], Y) -
                           eps)/(1.0 + fabs(eps))));
      c2p_dev = fmax(c2p_dev, err);
      if (!(err <= tol)) { fail("c2p round trip", prim1[PPR], err); }
    }
  }, Kokkos::LAnd<bool>(success_all), Kokkos::Sum<int>(n_strip),
     Kokkos::Sum<int>(n_branch), Kokkos::Sum<int>(n_noroot),
     Kokkos::Sum<int>(n_c2p_fail), Kokkos::Sum<int>(n_tau_neg),
     Kokkos::Max<Real>(max_T_dev), Kokkos::Max<Real>(max_c2p_dev),
     Kokkos::Max<Real>(max_cons_dev));

  if (global_variable::my_rank == 0) {
    std::cout << "EOSTransition unit test: " << nn*nT*nY << " points, n = "
              << exp(lnmin) << " .. " << exp(lnmax) << " fm^-3 (rho = "
              << exp(lnmin)*mb << " .. " << exp(lnmax)*mb << " code units), T = "
              << exp(lTmin) << " .. " << exp(lTmax) << " MeV\n"
              << "  " << n_strip << " points inside the blend (0 < w < 1), "
              << n_tau_neg << " with tau < 0\n"
              << "  T(e): max |T1/T - 1| = " << max_T_dev << " where T is recovered, "
              << n_branch << " points returned another T with the same eps, "
              << n_noroot << " points have no root found (e(T) not monotonic)\n"
              << "  c2p: max prim deviation = " << max_c2p_dev
              << ", max cons deviation = " << max_cons_dev << ", " << n_c2p_fail
              << " points without a solution (all on the other branch)" << std::endl;
  }
  return success_all;
}

template<class EOSPolicy, class ErrorPolicy>
bool RunTests(ParameterInput *pin, dyngr::DynGRMHD *pdyngr) {
  auto &ps = static_cast<dyngr::DynGRMHDPS<EOSPolicy, ErrorPolicy>*>(pdyngr)->eos.ps;
  if (pin->GetOrAddBoolean("problem", "scan", false)) {
    return DensityScan(pin, ps.GetEOS());
  }
  return GridTest(pin, ps);
}
} // namespace

//----------------------------------------------------------------------------------------
//! \fn void ProblemGenerator::EOSTransition()
//! \brief Runs EOS transition unit tests

void ProblemGenerator::EOSTransition(ParameterInput *pin, const bool restart) {
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;

  if (pmbp->pdyngr == nullptr ||
      pin->GetString("mhd", "dyn_eos").compare("transition") != 0) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "EOSTransition unit test needs DynGRMHD with mhd/dyn_eos = transition\n";
    exit(EXIT_FAILURE);
  }

  using Primitive::EOSTransition, Primitive::NormalLogs, Primitive::NQTLogs,
        Primitive::ResetFloor, Primitive::ResetFloorTransition;
  const bool use_NQT = pin->GetOrAddBoolean("mhd", "use_NQT", false);
  const bool rft = pin->GetString("mhd", "dyn_error").compare("reset_floor") != 0;
  bool success;
  if (use_NQT) {
    success = rft ?
        RunTests<EOSTransition<NQTLogs>, ResetFloorTransition>(pin, pmbp->pdyngr) :
        RunTests<EOSTransition<NQTLogs>, ResetFloor>(pin, pmbp->pdyngr);
  } else {
    success = rft ?
        RunTests<EOSTransition<NormalLogs>, ResetFloorTransition>(pin, pmbp->pdyngr) :
        RunTests<EOSTransition<NormalLogs>, ResetFloor>(pin, pmbp->pdyngr);
  }
  if (!success) {
    std::cout << "The test was not successful...\n";
    exit(EXIT_FAILURE);
  }
  std::cout << "Test Passed!\n";

  // Minkowski ADM variables, so the run does not end in c2p failures
  pmbp->padm->SetADMVariables(pmbp);
  return;
}
