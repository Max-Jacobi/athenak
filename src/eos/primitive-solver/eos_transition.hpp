#ifndef EOS_PRIMITIVE_SOLVER_EOS_TRANSITION_HPP_
#define EOS_PRIMITIVE_SOLVER_EOS_TRANSITION_HPP_
//========================================================================================
// PrimitiveSolver equation-of-state framework
// Copyright(C) 2023 Jacob M. Fields <jmf6719@psu.edu>
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file eos_transition.hpp
//  \brief Device port of EOSTransition: a density/temperature blend between the
//         CompOSE (NSE) table and the Helmholtz (out-of-NSE) thermal EOS.
//
//  The two sub-EOSs are held by value; their tables live in Kokkos Views so the
//  whole policy is device-copyable. All log/exp math internal to the blend uses
//  natural logs; compose grid nodes and table values are decoded via the
//  compose LogPolicy (log2_/exp2_).
//
//  SCALAR LAYOUT. Y[] = { X_0 .. X_{ns-1}, Ye } with ns the number of species of the
//  Helmholtz half (the nuclear network species, EOSHelmholtz::SetSpecies):
//    Y[0 .. ns-1]  mass fractions, sum(X) = 1; only the Helmholtz half reads them. Its
//                  Ye, ion number and rest mass per baryon are sums over the species.
//    Y[ns]         electron fraction; only the CompOSE half reads it (clamped to the
//                  table range). The Helmholtz half never does.
//  n_species = ns + 1 and n_extra_scalars = 1, so that the EOS wrapper normalizes and
//  limits the species block only.
//
//  REFERENCE MASS. mb = m_u in both halves, rho = m_u n_b. The CompOSE data are not
//  rescaled: the table stores the total energy density e, so only the zero of
//  eps = e/(mb n) - 1 moves. eps is negative for matter bound more strongly than m_u
//  (down to -1.16e-3 for cold Fe56). There is no free binding-energy scalar: in the
//  Helmholtz half the mass excess follows from the species, and across the blend the
//  conserved energy is kept while the temperature takes whatever value reproduces it.

#include <cassert>
#include <string>
#include <limits>

#include <Kokkos_Core.hpp>

#include "../../athena.hpp"
#include "ps_types.hpp"
#include "eos_policy_interface.hpp"
#include "unit_system.hpp"
#include "logs.hpp"
#include "numtools_root.hpp"
#include "eos_compose.hpp"
#include "eos_helmholtz.hpp"

namespace Primitive {

template<typename LogPolicy>
class EOSTransition : public EOSPolicyInterface, public LogPolicy,
                      public SupportsEntropy, public SupportsMassFractions,
                      public SupportsTransition {
 private:
  using LogPolicy::log2_;
  using LogPolicy::exp2_;

 public:
  //! One trailing scalar (Ye) behind the mass-fraction block, see the file header.
  static constexpr int n_extra_scalars = 1;

 protected:
  EOSTransition() {
    n_species = 1;  // the Ye slot; SetSpecies adds the species block in front
    m_iye = 0;
    eos_units = MakeNuclear();
    m_initialized = false;
    m_density_only = false;

    for (int i = 0; i < MAX_SPECIES; ++i) {
      min_Y[i] = 0.0;
      max_Y[i] = 1.0;
    }

    m_min_h          = std::numeric_limits<Real>::max();
    m_trans_T_width  = std::numeric_limits<Real>::quiet_NaN();
    m_trans_ln_width = std::numeric_limits<Real>::quiet_NaN();
    trans_T_start    = std::numeric_limits<Real>::quiet_NaN();
    trans_T_end      = std::numeric_limits<Real>::quiet_NaN();
    trans_ln_start   = std::numeric_limits<Real>::quiet_NaN();
    trans_ln_end     = std::numeric_limits<Real>::quiet_NaN();
    m_helm_n_max     = std::numeric_limits<Real>::quiet_NaN();
    m_helm_T_max     = std::numeric_limits<Real>::quiet_NaN();
    m_helm_n_ramp_dec = 1.0;
    m_helm_T_ramp_dec = 0.5;
    m_ln_n_h0 = std::numeric_limits<Real>::quiet_NaN();
    m_ln_T_h0 = std::numeric_limits<Real>::quiet_NaN();
    m_n_h0 = std::numeric_limits<Real>::quiet_NaN();
    m_ln_T_cmin = std::numeric_limits<Real>::quiet_NaN();
    m_id_ln_n_ramp = std::numeric_limits<Real>::quiet_NaN();
    m_id_ln_T_ramp = std::numeric_limits<Real>::quiet_NaN();
    root.iterations = 500;
  }

  //--------------------------------------------------------------------------
  // Transition weight: 1 => pure compose (NSE), 0 => pure Helmholtz.
  //--------------------------------------------------------------------------
  KOKKOS_INLINE_FUNCTION Real TransitionFactor(Real n, Real T) const {
    return TransitionFactor(n, T, Kokkos::log(n), Kokkos::log(T));
  }
  KOKKOS_INLINE_FUNCTION Real TransitionFactor(Real n, Real T, Real ln, Real lT) const {
    if ((n > m_helm_n_max) || (T > m_helm_T_max)) {
      return 1.0;
    }
    if (n < compose_eos.min_n) {
      return 0.0;
    }
    if (T < compose_eos.min_T) {
      if (n < m_n_h0) { return 0.0; }
      T  = compose_eos.min_T;
      lT = m_ln_T_cmin;
    }
    Real u = Kokkos::fmin(1.0, Kokkos::fmax(0.0, (T - trans_T_end)/m_trans_T_width));
    u *= Kokkos::fmin(1.0, Kokkos::fmax(0.0, (ln - trans_ln_end)/m_trans_ln_width));
    Real v_n = Kokkos::fmin(1.0, Kokkos::fmax(0.0, (ln - m_ln_n_h0)*m_id_ln_n_ramp));
    Real v_T = Kokkos::fmin(1.0, Kokkos::fmax(0.0, (lT - m_ln_T_h0)*m_id_ln_T_ramp));
    return 1.0 - (1.0 - u)*(1.0 - v_n)*(1.0 - v_T);
  }

  //--------------------------------------------------------------------------
  // Temperature floor of the density ramp band (n >= n_h0, where w >= v_n > 0): the
  // compose half is not defined below its table edge, the inversions never return less
  // and ResetFloorTransition floors T there to the same value, so the forward EOS uses it
  // too.
  //--------------------------------------------------------------------------
  KOKKOS_INLINE_FUNCTION Real BandT(Real n, Real T) const {
    return (n >= m_n_h0 && T < compose_eos.min_T) ? compose_eos.min_T : T;
  }

  //--------------------------------------------------------------------------
  // The electron fraction handed to the compose half: the Ye scalar, clamped to the
  // table range.
  //--------------------------------------------------------------------------
  KOKKOS_INLINE_FUNCTION Real ComposeYq(const Real *Y) const {
    return Kokkos::fmax(min_Y[m_iye], Kokkos::fmin(Y[m_iye], max_Y[m_iye]));
  }

  //--------------------------------------------------------------------------
  // Fast path: for n above the Helmholtz cutoff the weight is identically 1,
  // so delegate straight to the compose table.
  //--------------------------------------------------------------------------
  KOKKOS_INLINE_FUNCTION bool Interior(Real n) const {
    return n > m_helm_n_max;
  }

  //--------------------------------------------------------------------------
  // Thermodynamic quantities (blended).
  //--------------------------------------------------------------------------
  KOKKOS_INLINE_FUNCTION Real Pressure(Real n, Real T, Real *Y) const {
    Real yq = ComposeYq(Y);
    if (Interior(n)) { return compose_eos.Pressure(n, T, &yq); }
    return PressureSanitized(n, T, Y, &yq);
  }

  KOKKOS_INLINE_FUNCTION Real Entropy(Real n, Real T, Real *Y) const {
    Real yq = ComposeYq(Y);
    if (Interior(n)) { return compose_eos.Entropy(n, T, &yq); }
    T = BandT(n, T);
    Real w = TransitionFactor(n, T);
    if (w == 1.0) { return compose_eos.Entropy(n, T, &yq); }
    if (w == 0.0) { return helmholtz_eos.Entropy(n, T, Y); }
    return helmholtz_eos.Entropy(n, T, Y)*(1 - w) +
           compose_eos.Entropy(n, T, &yq)*w;
  }

  KOKKOS_INLINE_FUNCTION Real SpecificInternalEnergy(Real n, Real T,
                                                     const Real *Y) const {
    Real yq = ComposeYq(Y);
    if (Interior(n)) { return compose_eos.SpecificInternalEnergy(n, T, &yq); }
    return SpecificInternalEnergySanitized(n, T, const_cast<Real *>(Y), &yq);
  }

  KOKKOS_INLINE_FUNCTION Real Energy(Real n, Real T, const Real *Y) const {
    return (SpecificInternalEnergy(n, T, Y) + 1.0)*mb*n;
  }

  KOKKOS_INLINE_FUNCTION Real Enthalpy(Real n, Real T, Real *Y) const {
    return (Pressure(n, T, Y) + Energy(n, T, Y))/n;
  }

  KOKKOS_INLINE_FUNCTION Real SoundSpeed(Real n, Real T, Real *Y) const {
    Real yq = ComposeYq(Y);
    if (Interior(n)) { return compose_eos.SoundSpeed(n, T, &yq); }
    T = BandT(n, T);
    Real w = TransitionFactor(n, T);
    if (w == 1.0) { return compose_eos.SoundSpeed(n, T, &yq); }
    if (w == 0.0) { return helmholtz_eos.SoundSpeed(n, T, Y); }
    return helmholtz_eos.SoundSpeed(n, T, Y)*(1 - w) +
           compose_eos.SoundSpeed(n, T, &yq)*w;
  }

  //--------------------------------------------------------------------------
  // Temperature inversions.
  //--------------------------------------------------------------------------
  //! guess_it, when given, warm-starts the Helmholtz-branch temperature
  //! bracket across c2p iterations. It is validated inside
  //! EOSHelmholtz::temperature_from_var, so a stale index (or one written
  //! while the iterate was on the other side of the cutoff) is harmless.
  KOKKOS_INLINE_FUNCTION Real TemperatureFromE(Real n, Real e, Real *Y,
                                               int *guess_it = nullptr) const {
    if (Interior(n)) {
      Real yq = ComposeYq(Y);
      return compose_eos.TemperatureFromE(n, e, &yq);
    }
    return TemperatureFromEps(n, e/(mb*n) - 1.0, Y, guess_it);
  }

  KOKKOS_INLINE_FUNCTION Real TemperatureFromEps(Real n, Real eps, Real *Y,
                                                 int *guess_it = nullptr) const {
    Real yq = ComposeYq(Y);
    if (Interior(n)) { return compose_eos.TemperatureFromEps(n, eps, &yq); }
    return TemperatureFromEpsSanitized(n, eps, Y, &yq, guess_it);
  }

  KOKKOS_INLINE_FUNCTION Real TemperatureFromP(Real n, Real p, Real *Y) const {
    Real yq = ComposeYq(Y);
    if (Interior(n)) { return compose_eos.TemperatureFromP(n, p, &yq); }
    return TemperatureFromPSanitized(n, p, Y, &yq);
  }

  //--------------------------------------------------------------------------
  // Internal variants taking the species block Yn (read by the Helmholtz half; it
  // normalizes sum(X) and repairs a non-positive sum itself) and the clamped
  // compose electron fraction yq, prepared once by the public accessors and reused
  // by the nested calls of the temperature inversions. (The `Sanitized` suffix is
  // GR-Athena++'s -- kept for greppability.)
  //--------------------------------------------------------------------------
  KOKKOS_INLINE_FUNCTION Real PressureSanitized(Real n, Real T, Real *Yn,
                                                Real *yq) const {
    T = BandT(n, T);
    Real w = TransitionFactor(n, T);
    if (w == 1.0) { return compose_eos.Pressure(n, T, yq); }
    if (w == 0.0) { return helmholtz_eos.Pressure(n, T, Yn); }
    return helmholtz_eos.Pressure(n, T, Yn)*(1 - w) +
           compose_eos.Pressure(n, T, yq)*w;
  }

  KOKKOS_INLINE_FUNCTION Real SpecificInternalEnergySanitized(Real n, Real T,
                                                              Real *Yn, Real *yq) const {
    T = BandT(n, T);
    Real w = TransitionFactor(n, T);
    if (w == 1.0) { return compose_eos.SpecificInternalEnergy(n, T, yq); }
    if (w == 0.0) { return helmholtz_eos.SpecificInternalEnergy(n, T, Yn); }
    return helmholtz_eos.SpecificInternalEnergy(n, T, Yn)*(1 - w) +
           compose_eos.SpecificInternalEnergy(n, T, yq)*w;
  }

  KOKKOS_INLINE_FUNCTION Real MinimumPressureSanitized(Real n, Real *Yn,
                                                       Real *yq) const {
    return PressureSanitized(n, (Kokkos::log(n) >= m_ln_n_h0) ? compose_eos.min_T
                                                              : min_T, Yn, yq);
  }
  KOKKOS_INLINE_FUNCTION Real MaximumPressureSanitized(Real n, Real *Yn,
                                                       Real *yq) const {
    return PressureSanitized(n, max_T, Yn, yq);
  }
  KOKKOS_INLINE_FUNCTION Real MinimumSpecificInternalEnergySanitized(Real n, Real *Yn,
                                                                     Real *yq) const {
    return SpecificInternalEnergySanitized(
        n, (Kokkos::log(n) >= m_ln_n_h0) ? compose_eos.min_T : min_T, Yn, yq);
  }
  KOKKOS_INLINE_FUNCTION Real MaximumSpecificInternalEnergySanitized(Real n, Real *Yn,
                                                                     Real *yq) const {
    return SpecificInternalEnergySanitized(n, max_T, Yn, yq);
  }

  KOKKOS_INLINE_FUNCTION Real TemperatureFromEpsSanitized(Real n, Real eps,
                                                          Real *Yn, Real *yq,
                                                          int *guess_it = nullptr) const {
    if (n < compose_eos.min_n) {
      return helmholtz_eos.TemperatureFromEps(n, eps, Yn, guess_it);
    }
    // NSE shortcut (see NSEShortcut): straight to the compose inversion below.
    if (!NSEShortcut(n, Yn, yq, eps)) {
      // Bounds are evaluated lazily: floor-clamped states (the atmosphere) hit
      // the eps_min early-out, so the max bound is only computed when needed.
      Real eps_min = MinimumSpecificInternalEnergySanitized(n, Yn, yq);
      if (eps <= eps_min) {
        return (Kokkos::log(n) >= m_ln_n_h0) ? compose_eos.min_T : min_T;
      }
      Real eps_max = MaximumSpecificInternalEnergySanitized(n, Yn, yq);
      if (eps >= eps_max) { return max_T; }

      if (Kokkos::log(n) < m_ln_n_h0) {
        Real T_h = helmholtz_eos.TemperatureFromEps(n, eps, Yn, guess_it);
        if (TransitionFactor(n, T_h) == 0.0) { return T_h; }
      }
      Real T_b = temperature_from_var_trans(EOSCompOSE<LogPolicy>::ECLOGE,
                                            n*mb*(1 + eps), n, Yn, *yq);
      if (!Kokkos::isnan(T_b)) { return T_b; }
    }
    Real T_c = compose_eos.TemperatureFromEps(n, eps, yq);
    return T_c;
  }

  //--------------------------------------------------------------------------
  // NSE shortcut: for n >= n_start the weight is identically 1 at T >= T_start.
  // Below T_start the blend is a convex combination of two functions increasing
  // in T, so it never exceeds max(eps_c, eps_h) at T_start. Above that bound the
  // lowest root (the one the strip scan returns) is the unique compose root.
  //--------------------------------------------------------------------------
  KOKKOS_INLINE_FUNCTION bool NSEShortcut(Real n, Real *Yn, Real *yq,
                                          Real eps) const {
    return (n >= m_n_start) &&
           (eps >= compose_eos.SpecificInternalEnergy(n, trans_T_start, yq)) &&
           (eps >= helmholtz_eos.SpecificInternalEnergy(n, trans_T_start, Yn));
  }

  KOKKOS_INLINE_FUNCTION Real TemperatureFromPSanitized(Real n, Real p,
                                                        Real *Yn, Real *yq) const {
    if (n < compose_eos.min_n) { return helmholtz_eos.TemperatureFromP(n, p, Yn); }
    // Lazy bounds, as in TemperatureFromEpsSanitized.
    Real p_min = MinimumPressureSanitized(n, Yn, yq);
    if (p <= p_min) {
      return (Kokkos::log(n) >= m_ln_n_h0) ? compose_eos.min_T : min_T;
    }
    Real p_max = MaximumPressureSanitized(n, Yn, yq);
    if (p >= p_max) { return max_T; }

    if (Kokkos::log(n) < m_ln_n_h0) {
      Real T_h = helmholtz_eos.TemperatureFromP(n, p, Yn);
      if (TransitionFactor(n, T_h) == 0.0) { return T_h; }
    }
    Real T_b = temperature_from_var_trans(EOSCompOSE<LogPolicy>::ECLOGP,
                                          p, n, Yn, *yq);
    if (!Kokkos::isnan(T_b)) { return T_b; }
    return compose_eos.TemperatureFromP(n, p, yq);
  }

  //--------------------------------------------------------------------------
  // Extrema (used by the temperature inversions and the error policy).
  //--------------------------------------------------------------------------
  KOKKOS_INLINE_FUNCTION Real MinimumEnthalpy() const { return m_min_h; }

  KOKKOS_INLINE_FUNCTION Real MinimumPressure(Real n, Real *Y) const {
    return (Kokkos::log(n) >= m_ln_n_h0) ? Pressure(n, compose_eos.min_T, Y)
                                         : Pressure(n, min_T, Y);
  }
  KOKKOS_INLINE_FUNCTION Real MaximumPressure(Real n, Real *Y) const {
    return Pressure(n, max_T, Y);
  }
  KOKKOS_INLINE_FUNCTION Real MinimumEntropy(Real n, Real *Y) const {
    return (Kokkos::log(n) >= m_ln_n_h0) ? Entropy(n, compose_eos.min_T, Y)
                                         : Entropy(n, min_T, Y);
  }
  KOKKOS_INLINE_FUNCTION Real MaximumEntropy(Real n, Real *Y) const {
    return Entropy(n, max_T, Y);
  }
  KOKKOS_INLINE_FUNCTION Real MinimumSpecificInternalEnergy(Real n, Real *Y) const {
    return (Kokkos::log(n) >= m_ln_n_h0) ? SpecificInternalEnergy(n, compose_eos.min_T, Y)
                                         : SpecificInternalEnergy(n, min_T, Y);
  }
  KOKKOS_INLINE_FUNCTION Real MaximumSpecificInternalEnergy(Real n, Real *Y) const {
    return SpecificInternalEnergy(n, max_T, Y);
  }
  KOKKOS_INLINE_FUNCTION Real MinimumEnergy(Real n, Real *Y) const {
    return (MinimumSpecificInternalEnergy(n, Y) + 1.0)*mb*n;
  }
  KOKKOS_INLINE_FUNCTION Real MaximumEnergy(Real n, Real *Y) const {
    return (MaximumSpecificInternalEnergy(n, Y) + 1.0)*mb*n;
  }

 public:
  //--------------------------------------------------------------------------
  // INTERFACE FOR THE NSE RESYNC (stage 2, not implemented here).
  //
  // A later task that writes the NSE composition back into the network species
  // where the table half takes over needs, per cell (all in EOS units, n in fm^-3,
  // T in MeV, Y in the layout of the file header):
  //   GetTransitionFactor(n, T)       the weight w (1: table alone, 0: network alone)
  //   TableComposition(n, T, Y, c)    the table's NSE composition at (n, T, Y[ns])
  //   YeFromSpecies(Y)                Ye implied by the species block, to keep Y[ns]
  //                                   and the species consistent when one is rewritten
  //   HelmholtzSpecificInternalEnergy(n, T, Y) / the blended SpecificInternalEnergy
  //                                   to keep the energy fixed while X changes
  // HasTableComposition() tells whether the table carries the composition channels.
  // The same weight reaches non-templated code as EOS::GetTransitionWeight(n, T) (code
  // units). The burn (nuclear/nuclear_burn.cpp) already uses it to skip w > 0.
  //--------------------------------------------------------------------------
  KOKKOS_INLINE_FUNCTION Real GetTransitionFactor(Real n, Real T) const {
    if (Interior(n)) { return 1.0; }
    return TransitionFactor(n, BandT(n, T));
  }

  //! Indices into the array filled by TableComposition
  enum TableCompositionIndex {
    TCYN = 0,  //! free neutrons per baryon
    TCYP = 1,  //! free protons per baryon
    TCXA = 2,  //! mass fraction of alphas (plus H2, H3, He3 if tabulated)
    TCXH = 3,  //! mass fraction of the representative heavy nucleus
    TCAH = 4,  //! its mass number
    TCZH = 5,  //! its charge number
    TCNVAR = 6
  };
  //! NSE composition of the compose table at (n, T, Ye = Y[ns]). Not normalized: the
  //! table fractions need not sum to 1.
  KOKKOS_INLINE_FUNCTION void TableComposition(Real n, Real T, const Real *Y,
                                               Real comp[TCNVAR]) const {
    Real yq = ComposeYq(Y);
    comp[TCYN] = compose_eos.FrYn(n, T, &yq);
    comp[TCYP] = compose_eos.FrYp(n, T, &yq);
    comp[TCXA] = compose_eos.FrXa(n, T, &yq);
    comp[TCXH] = compose_eos.FrXh(n, T, &yq);
    comp[TCAH] = compose_eos.AN(n, T, &yq);
    comp[TCZH] = compose_eos.ZN(n, T, &yq);
  }
  KOKKOS_INLINE_FUNCTION bool HasTableComposition() const {
    return compose_eos.m_has_composition;
  }

  //! Electron fraction implied by the species block (what the Helmholtz half uses).
  KOKKOS_INLINE_FUNCTION Real YeFromSpecies(const Real *Y) const {
    return helmholtz_eos.composition(Y).ye;
  }
  //! Index of the Ye scalar in Y[] (= number of mass fractions in front of it).
  KOKKOS_INLINE_FUNCTION int GetYeIndex() const { return m_iye; }

  //! eps of the Helmholtz half alone, whatever the weight.
  KOKKOS_INLINE_FUNCTION Real HelmholtzSpecificInternalEnergy(Real n, Real T,
                                                              const Real *Y) const {
    return helmholtz_eos.SpecificInternalEnergy(n, T, Y);
  }

  //! The Helmholtz half as its own policy object (shares the electron table). Lets
  //! code written for EOS<EOSHelmholtz, .> (the nuclear burn) run on the w = 0 side.
  const EOSHelmholtz &GetHelmholtzEOS() const { return helmholtz_eos; }

  //! Raw baryon mass in EOS (nuclear, MeV) units, for per-baryon energetics.
  KOKKOS_INLINE_FUNCTION Real GetBaryonMassMeV() const { return mb; }
  //! Density [fm^-3] above which the CompOSE fast path applies (no Helmholtz branch).
  KOKKOS_INLINE_FUNCTION Real GetHelmholtzNMax() const { return m_helm_n_max; }

  //! Physical nucleon masses [MeV] as carried by the compose table.
  KOKKOS_INLINE_FUNCTION Real GetTableNeutronMass() const {
    return compose_eos.GetTableNeutronMass();
  }
  KOKKOS_INLINE_FUNCTION Real GetTableProtonMass() const {
    return compose_eos.GetTableProtonMass();
  }

  KOKKOS_INLINE_FUNCTION bool IsInitialized() const { return m_initialized; }

  /// The species count is fixed by SetSpecies (+1 for Ye); anything else is a
  /// parfile error.
  KOKKOS_INLINE_FUNCTION void SetNSpecies(int n) { assert(n == n_species); }

  /// Effective low/high-density and temperature validity limits for the
  /// error policy. ld_* are the ramp starts; hd_* the compose table edges.
  KOKKOS_INLINE_FUNCTION void GetTableBoundaries(Real &ld_n, Real &hd_n,
                                                 Real &ld_t, Real &hd_t) const {
    ld_n = Kokkos::exp(m_ln_n_h0);
    ld_t = Kokkos::exp(m_ln_T_h0);
    hd_n = compose_eos.min_n;
    hd_t = compose_eos.min_T;
  }

  //--------------------------------------------------------------------------
  // Host-side setup (defined in eos_transition.cpp).
  //--------------------------------------------------------------------------
  /// Species of the Helmholtz half, see EOSHelmholtz::SetSpecies. Must precede
  /// InitializeTables. Sets n_species = n + 1 (the Ye scalar goes last).
  void SetSpecies(int n, const Real *A, const Real *Z, const Real *dm,
                  const Real *g = nullptr);
  void InitializeTables(std::string fname, std::string helm_fname);
  void SetTransition(Real n_start, Real n_end, Real T_start, Real T_end);
  /// Switch the (n, T) strip off, leaving the density ramp below helm_n_max (and the
  /// temperature ramp below helm_T_max) as the only blend: with helm_n_max = n(1e9 g/cc)
  /// and helm_n_ramp_dec = 1 the weight rises linearly in log n from 0 at 1e8 g/cc to
  /// 1 at 1e9 g/cc, whatever the temperature. Before InitializeTables.
  void SetDensityOnly(bool density_only) { m_density_only = density_only; }
  void SetHelmholtzTMax(Real T_max) {
    m_helm_T_max = T_max;
    if (m_initialized) update_bounds();
  }
  void SetHelmholtzNMax(Real n_max) {
    m_helm_n_max = n_max;
    if (m_initialized) update_bounds();
  }
  void SetHelmholtzCoulomb(bool use) { helmholtz_eos.SetCoulomb(use); }
  void SetHelmholtzInterpolation(const std::string &scheme) {
    helmholtz_eos.SetInterpolation(scheme);
  }
  void SetHelmholtzRampDecades(Real n_dec, Real T_dec) {
    m_helm_n_ramp_dec = n_dec; m_helm_T_ramp_dec = T_dec;
    if (m_initialized) update_bounds();
  }

 private:
  /// Set the baryon mass of both halves and the minimum enthalpy.
  void SetBaryonMass(Real new_mb);

  void update_bounds();

  //--------------------------------------------------------------------------
  // Strip solver: invert P or e (var_lin, linear) for temperature across the
  // blended region. Returns NaN if no root is bracketed. The node scan compares
  // in linear space (same sign as the log residual, one log per node less); the
  // root polish uses the natural-log residual. Compose grid nodes and table
  // values are decoded via exp2_.
  //--------------------------------------------------------------------------
  KOKKOS_INLINE_FUNCTION Real temperature_from_var_trans(int iv, Real var_lin,
                                                         Real n, Real *Y,
                                                         Real Yq) const {
    Real const var = Kokkos::log(var_lin);
    int in, iy;
    Real wn0, wn1, wy0, wy1;
    Real const ln_n = Kokkos::log(n);
    compose_eos.weight_idx_ln(&wn0, &wn1, &in, log2_(n));
    compose_eos.weight_idx_yq(&wy0, &wy1, &iy, Yq);
    // Loop invariants of the Helmholtz evaluations: the (n, Y)-only ion/Coulomb terms
    // and log(n Ye), with the Ye of the species block (not the compose Yq).
    const EOSHelmholtz::CoulombPrep cp = helmholtz_eos.coulomb_prep(n, Y);
    Real const ln_ne = Kokkos::log(n*cp.comp.ye);

    // T at compose grid node it.
    auto T_node = [=](int it) {
      return exp2_(compose_eos.m_log_t(it));
    };
    // Compose table value (log2 of P or e) interpolated in (n, Ye) at node it.
    auto vcomp_node = [=](int it) {
      return wn0*(wy0*compose_eos.m_table(iv, in+0, iy+0, it) +
                  wy1*compose_eos.m_table(iv, in+0, iy+1, it)) +
             wn1*(wy0*compose_eos.m_table(iv, in+1, iy+0, it) +
                  wy1*compose_eos.m_table(iv, in+1, iy+1, it));
    };
    auto f = [=](int it) {
      Real T  = T_node(it);
      Real lT = Kokkos::log(T);
      Real w  = TransitionFactor(n, T, ln_n, lT);
      Real var_helm = (iv == EOSCompOSE<LogPolicy>::ECLOGP)
                    ? helmholtz_eos.pressure_at(n, T, ln_ne, lT, Y, cp)
                    : helmholtz_eos.energy_at(n, T, ln_ne, lT, Y, cp);
      Real var_comp = exp2_(vcomp_node(it));
      return var_lin - (var_helm*(1 - w) + var_comp*w);
    };

    int nt_max = static_cast<int>(compose_eos.m_nt) - 1;
    int ilo_0 = (ln_n >= m_ln_n_h0) ? 0 : comp_it_trans_end;
    int ihi_0 = (ln_n < trans_ln_start)
              ? ((comp_it_helm_tmax < nt_max) ? comp_it_helm_tmax : nt_max)
              : comp_it_trans_start;
    if (ihi_0 < ilo_0 + 1) { ihi_0 = ilo_0 + 1; }

    int ilo = ilo_0;
    int ihi = ihi_0;
    Real flo = f(ilo);
    Real fhi = flo;
    bool bracketed = false;
    for (int i = ilo_0; i < ihi_0; ++i) {
      Real fnext = f(i + 1);
      if (flo*fnext <= 0) {
        ilo = i; ihi = i + 1; fhi = fnext; bracketed = true;
        break;
      }
      flo = fnext;
    }
    if (!bracketed) { return Kokkos::Experimental::quiet_NaN_v<Real>; }

    if (flo == 0) { return T_node(ilo); }
    if (fhi == 0) { return T_node(ihi); }

    // The root is sought in the compose table's own T variable (log2_ of the
    // LogPolicy, linear between nodes), so that the result inverts the forward compose
    // interpolation exactly.
    Real v0 = vcomp_node(ilo);
    Real v1 = vcomp_node(ihi);
    Real dv = v1 - v0;
    Real lt0 = compose_eos.m_log_t(ilo);
    Real dlt = compose_eos.m_log_t(ihi) - lt0;

    Real wt;
    Real lb = 0.0;
    Real ub = 1.0;
    root.FalsePositionModified(RootFunction, lb, ub, wt, 1e-13, 1e-15,
                               iv, ilo, v0, dv, lt0, dlt, n, ln_n, ln_ne, cp, Y, var,
                               this);
    return exp2_(lt0 + wt*dlt);
  }

  //--------------------------------------------------------------------------
  // Root functor for the strip solver (blended log(var) residual in wt).
  //--------------------------------------------------------------------------
  class RootFunctor {
   public:
    KOKKOS_INLINE_FUNCTION
    Real operator()(Real wt, int iv, int it, Real v0, Real dv, Real lt0, Real dlt,
                    Real n, Real ln, Real ln_ne, EOSHelmholtz::CoulombPrep cp,
                    Real *Y, Real var, const EOSTransition *peos) const {
      Real t  = peos->exp2_(lt0 + wt*dlt);  // lt0, dlt: compose log2_(T) node/spacing
      Real lt = Kokkos::log(t);
      Real f_trans = peos->TransitionFactor(n, t, ln, lt);
      Real var_helm = (iv == EOSCompOSE<LogPolicy>::ECLOGP)
                    ? peos->helmholtz_eos.pressure_at(n, t, ln_ne, lt, Y, cp)
                    : peos->helmholtz_eos.energy_at(n, t, ln_ne, lt, Y, cp);
      Real var_comp = peos->exp2_(v0 + wt*dv);
      Real var_pt   = Kokkos::log(var_comp*f_trans + var_helm*(1 - f_trans));
      return (var - var_pt)/var;
    }
  };

 protected:
  EOSCompOSE<LogPolicy> compose_eos;
  EOSHelmholtz          helmholtz_eos;

  Real trans_T_start, trans_T_end, trans_ln_start, trans_ln_end;
  Real m_trans_T_width, m_trans_ln_width;
  Real m_min_h;
  bool m_initialized;

  Real m_helm_n_max, m_helm_T_max;
  Real m_helm_n_ramp_dec, m_helm_T_ramp_dec;
  Real m_ln_n_h0, m_ln_T_h0, m_id_ln_n_ramp, m_id_ln_T_ramp;
  Real m_n_h0, m_ln_T_cmin;  // exp(m_ln_n_h0), log(compose min_T)
  Real m_n_start;             // exp(trans_ln_start)
  int  m_iye;                 // index of the Ye scalar = species of the Helmholtz half
  bool m_density_only;        // (n, T) strip switched off, see SetDensityOnly
  int  comp_it_trans_start, comp_it_trans_end, comp_it_helm_tmax;

  NumTools::Root root;
  RootFunctor RootFunction;

  static constexpr Real mFe = 52103.06261020851;  // atomic mass of 56Fe [MeV]
};

}  // namespace Primitive

#endif  // EOS_PRIMITIVE_SOLVER_EOS_TRANSITION_HPP_
