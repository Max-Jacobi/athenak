//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file dual_energy_c2p.cpp
//  \brief Unit test of the dual-energy primitive recovery (PrimitiveSolver::dual_energy)
//  with a CompOSE table. Needs <mhd> dyn_eos = compose, nscalars = 2, dual_energy = true.
//
//  Random states (n, T, Yq, Wv, B) in flat space with rho > 2 rho_de are converted to
//  conserved variables, with D*s from s(n, T, Y), and recovered again:
//    1. unperturbed: entropy branch, n, T, Wv recovered to tol_rel
//    2. tau + 0.5 eta W^2 P: still entropy branch, same T, tau reset to the entropy state
//    3. tau + 2 eta W^2 P:   energy branch, entropy synced upward
//    4. tau - 2 eta W^2 P:   entropy branch (energy deficits are always accepted)
//  It also reports the largest relative T error of the plain energy recovery on the
//  unperturbed states, the conditioning problem the scheme addresses.

#include <iostream>
#include <string>

#include <Kokkos_Random.hpp>

#include "athena.hpp"
#include "parameter_input.hpp"
#include "globals.hpp"
#include "mesh/mesh.hpp"
#include "coordinates/adm.hpp"
#include "eos/eos.hpp"
#include "mhd/mhd.hpp"
#include "dyn_grmhd/dyn_grmhd.hpp"

template<class LogPolicy>
bool DualEnergyTests(Mesh* pmesh, ParameterInput *pin);

void ProblemGenerator::DualEnergyC2P(ParameterInput *pin, const bool restart) {
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  if (pmbp->pdyngr == nullptr ||
      pin->GetString("mhd", "dyn_eos").compare("compose") != 0 ||
      !pin->GetOrAddBoolean("mhd", "dual_energy", false)) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "dual_energy_c2p needs DynGRMHD with dyn_eos = compose, nscalars = 2 "
              << "and dual_energy = true" << std::endl;
    exit(EXIT_FAILURE);
  }
  bool ok = pin->GetOrAddBoolean("mhd", "use_NQT", false) ?
            DualEnergyTests<Primitive::NQTLogs>(pmy_mesh_, pin) :
            DualEnergyTests<Primitive::NormalLogs>(pmy_mesh_, pin);
  if (!ok) {
    std::cout << "The test was not successful...\n";
    exit(EXIT_FAILURE);
  }
  std::cout << "Test Passed!\n";
  pmbp->padm->SetADMVariables(pmbp);
}

template<class LogPolicy>
bool DualEnergyTests(Mesh *pmesh, ParameterInput *pin) {
  MeshBlockPack *pmbp = pmesh->pmb_pack;
  auto ps = static_cast<dyngr::DynGRMHDPS<Primitive::EOSCompOSE<LogPolicy>,
                                          Primitive::ResetFloor>*>(pmbp->pdyngr)->eos.ps;
  const auto &eos = ps.GetEOS();
  const Real mb = eos.GetBaryonMass();

  const int nstates = pin->GetOrAddInteger("problem", "nstates", 100000);
  const Real lrho_lo = std::log(pin->GetOrAddReal("problem", "rho_lo", 2.0*ps.rho_de));
  const Real lrho_hi = std::log(pin->GetOrAddReal("problem", "rho_hi", 3.0e-3));
  // states below the temperature floor would be floored, so sample from the floor up
  const Real lT_lo = std::log(std::max(eos.GetMinimumTemperature(),
                                       eos.GetTemperatureFloor()));
  const Real lT_hi = std::log(pin->GetOrAddReal("problem", "T_hi", 50.0));
  const Real Y_lo = eos.GetMinimumSpeciesFraction(0);
  const Real Y_hi = eos.GetMaximumSpeciesFraction(0);
  const Real v_max = pin->GetOrAddReal("problem", "v_max", 0.5);
  const Real sigma_max = pin->GetOrAddReal("problem", "sigma_max", 0.1);  // B^2/rho
  const Real tol = pin->GetOrAddReal("problem", "tol_rel", 1.0e-9);
  const Real eta = ps.eta_de;
  const int seed = pin->GetOrAddInteger("problem", "seed", 12345);
  Kokkos::Random_XorShift64_Pool<> pool(seed);

  // counters (GlobalSum entries) and largest errors
  enum {kFail1, kFail2, kFail3, kFail4, kErr, kNotEnt, kNEnergyBad, kMulti};
  bool all_ok = true;
  for (int mag = 0; mag < 2; ++mag) {
    array_sum::GlobalSum cnt;
    Real err_s = 0.0, err_E = 0.0, err_tau = 0.0;
    Kokkos::parallel_reduce("de_c2p_test", Kokkos::RangePolicy<>(DevExeSpace(), 0, nstates),
    KOKKOS_LAMBDA(const int idx, array_sum::GlobalSum &c, Real &es, Real &eE, Real &et) {
      auto gen = pool.get_state();
      const Real rho = Kokkos::exp(lrho_lo + (lrho_hi - lrho_lo)*gen.drand());
      // every 4th state cold (T = T_min), where tau sits on the tau floor
      const Real T = (idx % 4 == 0) ? Kokkos::exp(lT_lo)
                                    : Kokkos::exp(lT_lo + (lT_hi - lT_lo)*gen.drand());
      const Real Yq = Y_lo + (Y_hi - Y_lo)*gen.drand();
      // isotropic random directions for v and B
      Real dir[2][3];
      for (int d = 0; d < 2; ++d) {
        const Real cth = 2.0*gen.drand() - 1.0, phi = 2.0*M_PI*gen.drand();
        const Real sth = Kokkos::sqrt(1.0 - cth*cth);
        dir[d][0] = sth*Kokkos::cos(phi); dir[d][1] = sth*Kokkos::sin(phi); dir[d][2] = cth;
      }
      const Real v = v_max*gen.drand();
      const Real Bmag = mag ? Kokkos::sqrt(sigma_max*gen.drand()*rho) : 0.0;
      pool.free_state(gen);

      const Real W = 1.0/Kokkos::sqrt(1.0 - v*v);
      Real g3d[NSPMETRIC] = {1.0, 0.0, 0.0, 1.0, 0.0, 1.0};
      Real g3u[NSPMETRIC] = {1.0, 0.0, 0.0, 1.0, 0.0, 1.0};
      Real b[NMAG] = {Bmag*dir[1][0], Bmag*dir[1][1], Bmag*dir[1][2]};

      Real prim[NPRIM] = {0.0}, cons0[NCONS] = {0.0};
      prim[PRH] = rho/mb;
      prim[PTM] = T;
      prim[PYF] = Yq;
      prim[PYF + 1] = eos.GetEntropyPerBaryon(prim[PRH], T, &prim[PYF]);
      prim[PPR] = eos.GetPressure(prim[PRH], T, &prim[PYF]);
      for (int d = 0; d < 3; ++d) prim[PVX + d] = W*v*dir[0][d];
      ps.PrimToCon(prim, cons0, b, g3d);
      const Real dtau = W*W*prim[PPR];  // de = (tau - tau_s)/(W^2 P) = perturbation/dtau

      array_sum::GlobalSum h;
      // Where the table's s(T) is not monotone (c_v < 0), T(s) is multi-valued and the
      // inversion returns the lowest root. Such states test the table, not the solver.
      if (Kokkos::fabs(eos.GetTemperatureFromEntropyPerBaryon(prim[PRH], prim[PYF + 1],
                                                             &prim[PYF])/T - 1.0) > tol) {
        h.the_array[kMulti] += 1;
        c += h;
        return;
      }
      Real p[NPRIM], cn[NCONS], bb[NMAG];
      auto solve = [&](Real pert) {
        for (int i = 0; i < NCONS; ++i) cn[i] = cons0[i];
        for (int i = 0; i < NMAG; ++i) bb[i] = b[i];
        cn[CTA] += pert*dtau;
        return ps.ConToPrim(p, cn, bb, g3d, g3u);
      };
      auto rel = [](Real a, Real b0) { return Kokkos::fabs(a/b0 - 1.0); };

      // 1. unperturbed
      Primitive::SolverResult r = solve(0.0);
      if (r.error != Primitive::Error::SUCCESS) h.the_array[kErr] += 1;
      if (!r.entropy_branch) h.the_array[kNotEnt] += 1;
      Real e1 = Kokkos::fmax(rel(p[PRH], prim[PRH]), rel(p[PTM], prim[PTM]));
      for (int d = 0; d < 3; ++d) {
        e1 = Kokkos::fmax(e1, Kokkos::fabs(p[PVX + d] - prim[PVX + d])/
                                Kokkos::fmax(W*v, 1e-6));
      }
      es = Kokkos::fmax(es, e1);
      if (e1 > tol || !r.entropy_branch) {
        h.the_array[kFail1] += 1;
        Kokkos::printf("fail1: n=%.6e T=%.6e Yq=%.4f s=%.6e v=%.3f | ent=%d err=%d n'=%.6e "
                       "T'=%.6e de=%.3e\n", prim[PRH], T, Yq, prim[PYF+1], v,
                       static_cast<int>(r.entropy_branch), static_cast<int>(r.error),
                       p[PRH], p[PTM], r.de_excess);
      }

      // 2. small excess: entropy branch, tau back to the entropy state
      r = solve(0.5*eta);
      const Real et2 = Kokkos::fabs(cn[CTA] - cons0[CTA])/dtau;
      et = Kokkos::fmax(et, et2);
      if (!r.entropy_branch || rel(p[PTM], prim[PTM]) > tol || et2 > 1e-6) {
        h.the_array[kFail2] += 1;
      }

      // 3. large excess: energy branch, s synced upward
      r = solve(2.0*eta);
      if (r.entropy_branch || !r.s_synced || p[PYF + 1] < prim[PYF + 1]*(1.0 - tol)) {
        h.the_array[kFail3] += 1;
      }

      // 4. deficit: entropy branch. In cold states this tau is below the tau floor, which
      //    must not count as a floor there (FOFC's floors-only check fails any floor).
      r = solve(-2.0*eta);
      if (!r.entropy_branch || r.cons_floor || rel(p[PTM], prim[PTM]) > tol) {
        h.the_array[kFail4] += 1;
      }

      // energy recovery alone on the unperturbed state (report only)
      auto ps_E = ps;
      ps_E.dual_energy = false;
      for (int i = 0; i < NCONS; ++i) cn[i] = cons0[i];
      for (int i = 0; i < NMAG; ++i) bb[i] = b[i];
      r = ps_E.ConToPrim(p, cn, bb, g3d, g3u);
      const Real eT = rel(p[PTM], prim[PTM]);
      eE = Kokkos::fmax(eE, eT);
      if (eT > 1e-3) h.the_array[kNEnergyBad] += 1;

      c += h;
    }, Kokkos::Sum<array_sum::GlobalSum>(cnt), Kokkos::Max<Real>(err_s),
       Kokkos::Max<Real>(err_E), Kokkos::Max<Real>(err_tau));

    std::cout << (mag ? "B != 0" : "B = 0 ") << ": " << nstates << " states, "
              << cnt.the_array[kMulti] << " skipped (table s(T) not monotone there)\n"
              << "  solver errors             " << cnt.the_array[kErr] << "\n"
              << "  not entropy branch        " << cnt.the_array[kNotEnt] << "\n"
              << "  1 unperturbed failures    " << cnt.the_array[kFail1]
              << "  (max rel err n,T,Wv " << err_s << ")\n"
              << "  2 +0.5 eta failures       " << cnt.the_array[kFail2]
              << "  (max |tau - tau_s|/(W^2 P) " << err_tau << ")\n"
              << "  3 +2 eta failures         " << cnt.the_array[kFail3] << "\n"
              << "  4 -2 eta failures         " << cnt.the_array[kFail4] << "\n"
              << "  energy recovery: max rel T error " << err_E << ", "
              << cnt.the_array[kNEnergyBad] << " states off by > 1e-3\n";
    for (int k = kFail1; k <= kNotEnt; ++k) {
      all_ok = all_ok && (cnt.the_array[k] == 0);
    }
  }
  return all_ok;
}
