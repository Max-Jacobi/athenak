//========================================================================================
// PrimitiveSolver equation-of-state framework
// Copyright(C) 2023 Jacob M. Fields <jmf6719@psu.edu>
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file eos_transition.cpp
//  \brief Host-side setup for the device EOSTransition (table read + bounds).

#include <math.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>

#include "athena.hpp"
#include "globals.hpp"
#include "eos_transition.hpp"
#include "logs.hpp"

namespace Primitive {

template<typename LogPolicy>
void EOSTransition<LogPolicy>::SetTransition(Real n_start, Real n_end,
                                             Real T_start, Real T_end) {
  if (m_initialized) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "EOSTransition: transition must be set before initialization."
              << std::endl;
    std::exit(EXIT_FAILURE);
  }
  if (n_start <= n_end) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "EOSTransition: density transition start (" << n_start
              << ") is not larger than end (" << n_end << ")." << std::endl;
    std::exit(EXIT_FAILURE);
  }
  if (T_start <= T_end) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "EOSTransition: temperature transition start (" << T_start
              << ") is not larger than end (" << T_end << ")." << std::endl;
    std::exit(EXIT_FAILURE);
  }
  trans_ln_start   = std::log(n_start);
  trans_ln_end     = std::log(n_end);
  m_trans_ln_width = std::log(n_start/n_end);
  trans_T_start    = T_start;
  trans_T_end      = T_end;
  m_trans_T_width  = T_start - T_end;
}

template<typename LogPolicy>
void EOSTransition<LogPolicy>::SetSpecies(int n, const Real *A, const Real *Z,
                                          const Real *dm, const Real *g) {
  if (n + 1 > MAX_SPECIES) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "EOSTransition: " << n << " species plus the Ye scalar exceed "
              << "MAX_SPECIES = " << MAX_SPECIES << std::endl;
    std::exit(EXIT_FAILURE);
  }
  helmholtz_eos.SetSpecies(n, A, Z, dm, g);
  m_iye = n;
  n_species = n + 1;
}

template<typename LogPolicy>
void EOSTransition<LogPolicy>::SetBaryonMass(Real new_mb) {
  helmholtz_eos.SetBaryonMass(new_mb);
  compose_eos.SetBaryonMass(new_mb);
  // Enthalpy per baryon [MeV] is bounded below by the rest mass per baryon of the most
  // bound state either half can reach. These are absolute masses, independent of the
  // reference mass: Fe56 (mFe/56 = 930.412 MeV), the species of the Helmholtz half, and
  // the table's own minimum (below Fe56 for nuclear matter near saturation). With
  // mb = m_u this makes h_min = m_min_h/mb < 1.
  m_min_h = std::min({mFe/56.0, helmholtz_eos.m_min_h, compose_eos.m_min_h});
  mb      = new_mb;
}

template<typename LogPolicy>
void EOSTransition<LogPolicy>::update_bounds() {
  min_n       = helmholtz_eos.min_n;
  min_T       = helmholtz_eos.min_T;
  max_n       = compose_eos.max_n;
  max_T       = compose_eos.max_T;
  for (int i = 0; i < m_iye; ++i) {
    min_Y[i] = 0.0;
    max_Y[i] = 1.0;
  }
  min_Y[m_iye] = compose_eos.min_Y[0];
  max_Y[m_iye] = compose_eos.max_Y[0];

  if (std::isnan(m_helm_n_max)) {
    m_helm_n_max = std::min(helmholtz_eos.max_n, 1e-6);
  }
  if (std::isnan(m_helm_T_max)) {
    m_helm_T_max = std::min(helmholtz_eos.max_T, compose_eos.max_T);
  }

  Real const ln10 = std::log(10.0);
  m_ln_n_h0      = std::log(m_helm_n_max) - m_helm_n_ramp_dec*ln10;
  m_id_ln_n_ramp = 1.0/(m_helm_n_ramp_dec*ln10);
  m_ln_T_h0      = std::log(m_helm_T_max) - m_helm_T_ramp_dec*ln10;
  m_id_ln_T_ramp = 1.0/(m_helm_T_ramp_dec*ln10);
  m_n_h0         = std::exp(m_ln_n_h0);
  m_ln_T_cmin    = std::log(compose_eos.min_T);
  if (m_density_only) {
    // Park the (n, T) strip above every density: its factor u vanishes identically
    // (ln < trans_ln_end always), the NSE shortcut never applies, and the strip solver
    // scans the whole compose temperature grid below helm_T_max.
    trans_ln_end     = 0.5*std::log(std::numeric_limits<Real>::max());
    trans_ln_start   = trans_ln_end + 1.0;
    m_trans_ln_width = 1.0;
    trans_T_end      = compose_eos.min_T;
    trans_T_start    = std::min(compose_eos.max_T, helmholtz_eos.max_T);
    m_trans_T_width  = trans_T_start - trans_T_end;
  }
  m_n_start      = std::exp(trans_ln_start);

  Real const edge_tol = 1.0 - 1e-10;
  if (m_helm_n_max*edge_tol > compose_eos.max_n ||
      m_n_h0 < compose_eos.min_n*edge_tol) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "EOSTransition: the density ramp [" << m_n_h0 << ", " << m_helm_n_max
              << "] fm^-3 below helm_n_max is not inside the compose table ["
              << compose_eos.min_n << ", " << compose_eos.max_n << "]." << std::endl;
    std::exit(EXIT_FAILURE);
  }
  if (m_density_only) {
    // no strip to validate
  } else if (trans_T_end < compose_eos.min_T*edge_tol) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "EOSTransition: trans_T_end (" << trans_T_end
              << ") below compose table minimum temperature (" << compose_eos.min_T
              << ")." << std::endl;
    std::exit(EXIT_FAILURE);
  }
  if (!m_density_only &&
      trans_T_start > std::min(compose_eos.max_T, helmholtz_eos.max_T)) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "EOSTransition: trans_T_start (" << trans_T_start
              << ") above joint table maximum temperature." << std::endl;
    std::exit(EXIT_FAILURE);
  }
  if (!m_density_only && std::exp(trans_ln_end) < compose_eos.min_n*edge_tol) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "EOSTransition: trans_n_end (" << std::exp(trans_ln_end)
              << ") below compose table minimum density (" << compose_eos.min_n
              << ")." << std::endl;
    std::exit(EXIT_FAILURE);
  }
  if (!m_density_only &&
      std::exp(trans_ln_start) > std::min(compose_eos.max_n, helmholtz_eos.max_n)) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "EOSTransition: trans_n_start (" << std::exp(trans_ln_start)
              << ") above joint table maximum density." << std::endl;
    std::exit(EXIT_FAILURE);
  }
  if (m_helm_n_max > helmholtz_eos.max_n) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "EOSTransition: helm_n_max (" << m_helm_n_max
              << ") above helmholtz table maximum density (" << helmholtz_eos.max_n
              << ")." << std::endl;
    std::exit(EXIT_FAILURE);
  }

  // Compose temperature-grid indices. The compose grid stores log2_(T); its
  // spacing inverse is m_id_log_t, and node 0 corresponds to log2_(min_T).
  const Real lt0  = log2_(compose_eos.min_T);
  const Real idlt = compose_eos.m_id_log_t;
  comp_it_trans_start = (log2_(trans_T_start) - lt0)*idlt + 1;
  comp_it_trans_end   = (log2_(trans_T_end)   - lt0)*idlt;
  comp_it_helm_tmax   = (log2_(m_helm_T_max)  - lt0)*idlt + 1;

  int const it_max    = static_cast<int>(compose_eos.m_nt) - 1;
  comp_it_trans_end   = std::max(0, std::min(comp_it_trans_end, it_max - 1));
  comp_it_trans_start = std::max(comp_it_trans_end + 1,
                                 std::min(comp_it_trans_start, it_max));
  comp_it_helm_tmax   = std::max(comp_it_trans_end + 1,
                                 std::min(comp_it_helm_tmax, it_max));
}

template<typename LogPolicy>
void EOSTransition<LogPolicy>::InitializeTables(std::string fname,
                                                std::string helm_fname) {
  if (m_initialized) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "EOSTransition: InitializeTables should only be called once."
              << std::endl;
    std::exit(EXIT_FAILURE);
  }
  if (m_iye < 1) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "EOSTransition: SetSpecies must be called before reading the tables"
              << std::endl;
    std::exit(EXIT_FAILURE);
  }
  compose_eos.ReadTableFromFile(fname);
  helmholtz_eos.ReadTableFromFile(helm_fname);
  // Default transition strips: T in [0.5, 0.6] MeV (just below NSE dropout at
  // T9 = 7); density one decade above the compose low-density edge (fallback).
  if (std::isnan(m_trans_T_width) || std::isnan(m_trans_ln_width)) {
    SetTransition(10.0*compose_eos.min_n, compose_eos.min_n, 0.6, 0.5);
  }
  // One reference mass for both halves, rho = m_u n_b (the compose data are not
  // rescaled, only the zero of eps moves).
  SetBaryonMass(EOSHelmholtz::m_u);
  update_bounds();
  m_initialized = true;

  if (global_variable::my_rank == 0) {
    // rho [g/cm^3] of a density n [fm^-3] at the reference mass
    Real const rho_cgs = mb*eos_units.MassDensityConversion(MakeCGS());
    std::cout << "EOSTransition: mb = " << mb << " MeV for both halves, h_min = "
              << m_min_h/mb << "\n"
              << "  scalars: " << m_iye << " mass fractions, then Ye at index " << m_iye
              << " (table range " << min_Y[m_iye] << " .. " << max_Y[m_iye] << ")\n"
              << "  Helmholtz half: n = " << helmholtz_eos.min_n << " .. "
              << helmholtz_eos.max_n << " fm^-3, T = " << helmholtz_eos.min_T << " .. "
              << helmholtz_eos.max_T << " MeV\n"
              << "  CompOSE half:   n = " << compose_eos.min_n << " .. "
              << compose_eos.max_n << " fm^-3, T = " << compose_eos.min_T << " .. "
              << compose_eos.max_T << " MeV, composition channels "
              << (compose_eos.m_has_composition ? "present" : "ABSENT") << "\n"
              << "  density ramp: w = 0 below " << m_n_h0 << " fm^-3 ("
              << m_n_h0*rho_cgs << " g/cm^3), w = 1 above helm_n_max = "
              << m_helm_n_max << " fm^-3 (" << m_helm_n_max*rho_cgs << " g/cm^3)\n"
              << "  temperature ramp: " << std::exp(m_ln_T_h0) << " .. " << m_helm_T_max
              << " MeV\n";
    if (m_density_only) {
      std::cout << "  (n, T) strip: off (density-only blend)" << std::endl;
    } else {
      std::cout << "  (n, T) strip: n = " << std::exp(trans_ln_end) << " .. "
                << std::exp(trans_ln_start) << " fm^-3, T = " << trans_T_end << " .. "
                << trans_T_start << " MeV" << std::endl;
    }
  }
}

template class EOSTransition<NormalLogs>;
template class EOSTransition<NQTLogs>;

}  // namespace Primitive
