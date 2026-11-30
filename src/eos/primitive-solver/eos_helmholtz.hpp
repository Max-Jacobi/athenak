#ifndef EOS_PRIMITIVE_SOLVER_EOS_HELMHOLTZ_HPP_
#define EOS_PRIMITIVE_SOLVER_EOS_HELMHOLTZ_HPP_
//========================================================================================
// PrimitiveSolver equation-of-state framework
// Copyright(C) 2023 Jacob M. Fields <jmf6719@psu.edu>
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file eos_helmholtz.hpp
//  \brief Device port of EOSHelmholtz: a thermal EOS built on a tabulated
//         electron gas (2D in log n_e, log T) plus analytic ion/radiation terms.
//
//  The electron-gas table lives in Kokkos Views and evaluation is device
//  callable. Y[] holds the mass fractions of the network species (ScalarVariables);
//  Ye, the ion number per baryon and the rest mass per baryon are derived from them
//  and the per-species (A, Z, mass excess) set by SetSpecies.

///  \warning Assumes the table is uniformly spaced in log n_e and log T.

#include <cassert>
#include <string>
#include <limits>

#include <Kokkos_Core.hpp>

#include "../../athena.hpp"
#include "ps_types.hpp"
#include "eos_policy_interface.hpp"
#include "unit_system.hpp"

namespace Primitive {

template<typename LogPolicy> class EOSTransition;

class EOSHelmholtz : public EOSPolicyInterface, public SupportsEntropy,
                     public SupportsMassFractions, public SupportsTemperatureFromEntropy,
                     public SupportsSpecificHeat, public SupportsDensityFromPressure,
                     public SupportsCompositionDerivative {
  // The transition EOS holds an EOSHelmholtz as its low-density half.
  template<typename LP> friend class EOSTransition;

 public:
  enum TableVariables {
    ECLOGP   = 0,  //! log of electron pressure / 1 MeV fm^-3
    ECENT    = 1,  //! electron entropy per baryon [kb]
    ECLOGEPS = 2,  //! log of electron specific internal energy
    ECETA    = 3,  //! electron degeneracy parameter
    ECDEPSDT = 4,
    ECDPDN   = 5,
    ECDPDT   = 6,
    ECNVARS  = 7
  };

  /// Reads the table file (host only). The Ye range, and with it the density
  /// bounds, follows from the species list, so SetSpecies must come first.
  void ReadTableFromFile(std::string fname);

  /// Species list behind Y[]: mass number, charge number and ATOMIC mass excess
  /// [MeV] of each of the n species (host only). Atomic, because the electron
  /// table carries no rest mass and charge neutrality supplies exactly Z
  /// electrons per nucleus. A and Z need not be integers (effective species).
  /// g is the ground-state spin degeneracy 2J+1 entering the Sackur-Tetrode
  /// entropy; nullptr means 1. Sets n_species; validates, echoes on rank 0.
  void SetSpecies(int n, const Real *A, const Real *Z, const Real *dm,
                  const Real *g = nullptr);

  /// The species count is fixed by SetSpecies; anything else is a parfile error.
  KOKKOS_INLINE_FUNCTION void SetNSpecies(int n) { assert(n == n_species); }

  /// Set the baryon mass.
  ///
  /// N.B. mb is a convention, not a physical mass: the reference mass per
  /// baryon that defines rho = mb*n and the rest-mass/eps split. The default is m_u,
  /// which makes eps = eps_thermal + sum_i X_i dm_i/(A_i m_u).
  KOKKOS_INLINE_FUNCTION void SetBaryonMass(Real new_mb) { mb = new_mb; }

  /// Enable/disable the ion Coulomb (OCP) correction to P, eps and s.
  KOKKOS_INLINE_FUNCTION void SetCoulomb(bool use) { use_coulomb = use; }
  KOKKOS_INLINE_FUNCTION bool GetCoulomb() const { return use_coulomb; }

  /// Electron table scheme, "bilinear" (per channel, .athtab file) or "biquintic"
  /// (Timmes: Hermite interpolation of the free energy, helm_table.dat). Host only,
  /// before ReadTableFromFile.
  void SetInterpolation(const std::string &scheme);

  KOKKOS_INLINE_FUNCTION bool IsInitialized() const { return m_initialized; }

 protected:
  EOSHelmholtz() :
      m_log_ne("helm log ne", 1),
      m_log_t("helm log T", 1),
      m_t("helm T", 1),
      m_table("helm table", 1, 1, 1) {
    eos_units = MakeNuclear();
    // One reference mass: rho = m_u n and the mass excesses are relative to m_u.
    mb = m_u;
    m_initialized = false;
    m_id_log_ne = std::numeric_limits<Real>::quiet_NaN();
    m_id_log_t  = std::numeric_limits<Real>::quiet_NaN();
    m_nn = 0;
    m_nt = 0;
    m_ne_min = std::numeric_limits<Real>::quiet_NaN();
    m_ne_max = std::numeric_limits<Real>::quiet_NaN();
    for (int s = 0; s < MAX_SPECIES; ++s) {
      min_Y[s] = 0.0;
      max_Y[s] = 1.0;
    }
    n_species = 0;  // SetSpecies must be called before the table is read
  }

  KOKKOS_INLINE_FUNCTION Real TemperatureFromE(Real n, Real e, Real *Y,
                                               int *guess_it = nullptr) const {
    return TemperatureFromEps(n, e/(mb*n) - 1.0, Y, guess_it);
  }

  //! Temperature from specific internal energy. guess_it, when given,
  //! warm-starts the bracket hunt with the table index found by a previous
  //! call (the c2p iteration hot path).
  KOKKOS_INLINE_FUNCTION Real TemperatureFromEps(Real n, Real eps, Real *Y,
                                                 int *guess_it = nullptr) const {
    // temperature_from_var clamps to [min_T, max_T]
    return temperature_from_var(ECLOGEPS, eps, n, Y, guess_it);
  }

  KOKKOS_INLINE_FUNCTION Real TemperatureFromP(Real n, Real p, Real *Y) const {
    return temperature_from_var(ECLOGP, p, n, Y);
  }

  KOKKOS_INLINE_FUNCTION Real TemperatureFromEntropy(Real n, Real s, Real *Y) const {
    return temperature_from_var(ECENT, s, n, Y);
  }

  //! Density at which the pressure is p at fixed T. NaN if p is not bracketed by
  //  the table's density range at this composition.
  KOKKOS_INLINE_FUNCTION Real DensityFromPressureTemperature(Real p, Real T,
                                                             Real *Y) const {
    return density_from_pressure(p, Y, [=](Real) { return T; });
  }

  //! Density on the isentrope s at which the pressure is p; the temperature there
  //  through T. NaN (both) if p is not bracketed, or if s is outside the entropies
  //  attainable at the solution (TemperatureFromEntropy clamps to min_T/max_T there,
  //  so that n would not be on the isentrope).
  KOKKOS_INLINE_FUNCTION Real DensityFromPressureEntropy(Real p, Real s, Real *Y,
                                                         Real *T = nullptr) const {
    Real n = density_from_pressure(p, Y, [&](Real nt) {
      return TemperatureFromEntropy(nt, s, Y);
    });
    Real Ts = Kokkos::Experimental::quiet_NaN_v<Real>;
    if (Kokkos::isfinite(n)) {
      if (s >= Entropy(n, min_T, Y) && s <= Entropy(n, max_T, Y)) {
        Ts = TemperatureFromEntropy(n, s, Y);
      } else {
        n = Kokkos::Experimental::quiet_NaN_v<Real>;
      }
    }
    if (T != nullptr) { *T = Ts; }
    return n;
  }

  KOKKOS_INLINE_FUNCTION Real SpecificInternalEnergy(Real n, Real T,
                                                     const Real *Y) const {
    return eval_lin_at_nty(ECLOGEPS, n, T, Y);
  }

  KOKKOS_INLINE_FUNCTION Real Energy(Real n, Real T, const Real *Y) const {
    return (SpecificInternalEnergy(n, T, Y) + 1.0)*n*mb;
  }

  KOKKOS_INLINE_FUNCTION Real Pressure(Real n, Real T, Real *Y) const {
    return eval_lin_at_nty(ECLOGP, n, T, Y);
  }

  KOKKOS_INLINE_FUNCTION Real Entropy(Real n, Real T, Real *Y) const {
    return eval_lin_at_nty(ECENT, n, T, Y);
  }

  //! (d eps/dT) at fixed n, Y [1/MeV]: table channel plus radiation, ion and Coulomb.
  KOKKOS_INLINE_FUNCTION Real SpecificHeat(Real n, Real T, Real *Y) const {
    return eval_lin_at_nty(ECDEPSDT, n, T, Y);
  }

  //! (d eps/dX_k) at fixed n, T, k = 0..n_species-1, up to a k-independent constant
  //! (the d/dX of the sum(X) normalisation in composition()). Only differences
  //! dedX_k - dedX_j are meaningful, which is all a composition change with
  //! sum(dX) = 0 needs. Binding, ion, electron and Coulomb terms; radiation does not
  //! depend on X. The electron term is d(n_e u_e)/dn_e at fixed T = mu_e - T dmu_e/dT
  //! = -T^2 (d eta/dT) at fixed n_e (eta kinetic, like u_e), from the table's eta
  //! channel. The equivalent u_e + (P_e - T dP_e/dT)/n_e cancels to O(1e-5) where
  //! pairs dominate and is useless from interpolated channels there.
  KOKKOS_INLINE_FUNCTION void SpecificInternalEnergyDX(Real n, Real T, const Real *Y,
                                                       Real *dedX) const {
    const CoulombPrep cp = coulomb_prep(n, Y);
    const Real ye    = cp.comp.ye;
    const Real ln_ne = Kokkos::log(n*ye);
    const Real lT    = Kokkos::log(T);
    const Real mu_e  = -T*(m_biquintic ? elec(ECNVARS, n*ye, T, ln_ne, lT)
                                       : dlnt_at_lnty(ECETA, ln_ne, lT));
    // Coulomb: d(y_chg u(Gamma))/dX_k with Gamma ~ n^(1/3) Ye^2 y_chg^(-5/3) / T, under
    // the same positivity guard as the Coulomb energy in ECLOGEPS
    Real cyc = 0.0, cze = 0.0;
    if (use_coulomb) {
      const CoulombTerms c = coulomb_terms(cp, n, T, lT, Y);
      if (c.y_chg > 0.0) {
        const Real u_e  = elec(ECLOGEPS, n*ye, T, ln_ne, lT);
        const Real eth  = ye*u_e/mb + asol*T*T*T*T/(n*mb) + 1.5*T*cp.comp.inv_abar/mb;
        const Real ecoul = c.y_chg*T*c.u/mb;
        if (eth + ecoul > 0.0) {
          cyc = T*(c.u - 5.0/3.0*c.gamma*c.du);
          cze = 2.0*T*c.gamma*c.du*c.y_chg/ye;
        }
      }
    }
    for (int k = 0; k < n_species; ++k) {
      const Real yc = (m_Z[k] > 0.0) ? m_inv_A[k] : 0.0;
      dedX[k] = (m_dmoa[k] + 1.5*T*m_inv_A[k] + (mu_e + cze)*m_zoa[k] + cyc*yc)/mb;
    }
  }

  KOKKOS_INLINE_FUNCTION Real Enthalpy(Real n, Real T, Real *Y) const {
    return (Pressure(n, T, Y) + Energy(n, T, Y))/n;
  }

  KOKKOS_INLINE_FUNCTION Real SoundSpeed(Real n, Real T, Real *Y) const {
    // Timmes & Arnett (1999) Gamma_1 from the (n, T) derivatives. One table
    // point (log n_e, log T) and one Coulomb prep serve all five channels.
    const CoulombPrep cp = coulomb_prep(n, Y);
    const Real ln_ne = Kokkos::log(n*cp.comp.ye);
    const Real lT    = Kokkos::log(T);
    const Real ne    = n*cp.comp.ye;
    // electron values of P, eps, dP/dT, deps/dT, dP/dn
    const int chan[5] = {ECLOGP, ECLOGEPS, ECDPDT, ECDEPSDT, ECDPDN};
    Real el[5];
    if (m_biquintic) {  // one cell and one n_e sum per n_e derivative for all channels
      int in, it;
      Real w0, w1, a0[2][3], a1[2][3];
      weight_idx_ln(&w0, &w1, &in, ln_ne);
      weight_idx_lt(&w0, &w1, &it, lT);
      herm_nsums(in, it, ne, 0, a0);
      herm_nsums(in, it, ne, 1, a1);
      el[0] = herm_tsum(ECLOGP,   it, ne, T, a1);
      el[1] = herm_tsum(ECLOGEPS, it, ne, T, a0);
      el[2] = herm_tsum(ECDPDT,   it, ne, T, a1);
      el[3] = herm_tsum(ECDEPSDT, it, ne, T, a0);
      el[4] = herm_cell(ECDPDN, in, it, ne, T);
    } else {
      for (int c = 0; c < 5; ++c) { el[c] = elec(chan[c], ne, T, ln_ne, lT); }
    }
    auto ch = [&](int c) {
      return add_rad_ion_lin(chan[c], el[c], n, T, lT, Y, cp);
    };
    Real pres    = ch(0);
    Real eps     = ch(1);
    Real dpresdt = ch(2);                                   // dP/dT [fm^-3]
    Real cv      = ch(3);                                   // deps/dT [1/MeV]
    Real dpresdn = ch(4);                                   // dP/dn [MeV]
    Real chit    = T/pres*dpresdt;
    Real chin    = n/pres*dpresdn;
    Real x       = pres*chit/(n*mb*T*cv);
    Real gam1    = chit*x + chin;
    Real z = 1.0 + (1.0 + eps)*n*mb/pres;
    return Kokkos::sqrt(gam1/z);
  }

  KOKKOS_INLINE_FUNCTION Real ElectronChemicalPotential(Real n, Real T, Real *Y) const {
    return eval_lin_at_nty(ECETA, n, T, Y)*T + me;
  }

  KOKKOS_INLINE_FUNCTION Real MinimumEnthalpy() const { return m_min_h; }
  KOKKOS_INLINE_FUNCTION Real MinimumPressure(Real n, Real *Y) const {
    return Pressure(n, min_T, Y);
  }
  KOKKOS_INLINE_FUNCTION Real MaximumPressure(Real n, Real *Y) const {
    return Pressure(n, max_T, Y);
  }
  KOKKOS_INLINE_FUNCTION Real MinimumEnergy(Real n, Real *Y) const {
    return Energy(n, min_T, Y);
  }
  KOKKOS_INLINE_FUNCTION Real MaximumEnergy(Real n, Real *Y) const {
    return Energy(n, max_T, Y);
  }
  KOKKOS_INLINE_FUNCTION Real MinimumInternalEnergy(Real n, Real *Y) const {
    return SpecificInternalEnergy(n, min_T, Y);
  }
  KOKKOS_INLINE_FUNCTION Real MaximumInternalEnergy(Real n, Real *Y) const {
    return SpecificInternalEnergy(n, max_T, Y);
  }
  KOKKOS_INLINE_FUNCTION Real MinimumEntropy(Real n, Real *Y) const {
    return Entropy(n, min_T, Y);
  }
  KOKKOS_INLINE_FUNCTION Real MaximumEntropy(Real n, Real *Y) const {
    return Entropy(n, max_T, Y);
  }

 private:
  //! Per-baryon sums over the species: electrons, ions, charged ions, and the
  //! rest mass per baryon in units of mb minus one (mbar = m_u + sum X_i dm_i/A_i).
  //! The last is the binding-energy term that used to be its own advected scalar.
  struct Composition {
    Real ye;        // electrons per baryon
    Real inv_abar;  // ions per baryon = 1/Abar
    Real y_chg;     // charged ions per baryon (free neutrons carry no charge)
    Real eb;        // mbar/mb - 1
  };
  //! The sums are taken over X/sum(X): limited reconstructions of the individual
  //! species do not sum to 1 at a smeared composition contact, and since Ye
  //! inherits that error the electron pressure would too. A non-positive sum (a
  //! floor-overwritten cell) falls back to pure species 0.
  KOKKOS_INLINE_FUNCTION Composition composition(const Real *Y) const {
    Composition c = {0.0, 0.0, 0.0, 0.0};
    Real xsum = 0.0;
    for (int s = 0; s < n_species; ++s) { xsum += Y[s]; }
    Real dmoa = 0.0;
    if (xsum > 0.0) {
      const Real inv = 1.0/xsum;
      for (int s = 0; s < n_species; ++s) {
        const Real xi = Y[s]*inv;
        const Real yi = xi*m_inv_A[s];
        c.inv_abar += yi;
        c.ye       += xi*m_zoa[s];
        dmoa       += xi*m_dmoa[s];
        if (m_Z[s] > 0.0) { c.y_chg += yi; }
      }
    } else {
      c.inv_abar = m_inv_A[0];
      c.ye       = m_zoa[0];
      dmoa       = m_dmoa[0];
      if (m_Z[0] > 0.0) { c.y_chg = c.inv_abar; }
    }
    c.eb = (m_u + dmoa)/mb - 1.0;
    return c;
  }

  // Classical one-component-plasma Coulomb correction for a single mean ion averaged
  // over the charged species (free neutrons carry no charge). Yakovlev & Shalybkov
  // (1989) fits with the Timmes Helmholtz coefficients.
  // Returns the per-ion energy u = E_C/(N_i T), du/dGamma and the per-ion entropy s
  // [kB]; y_chg = 0 means no correction. Not applied to the chemical potentials.
  struct CoulombTerms {
    Real y_chg;  // charged ions per baryon
    Real gamma;  // plasma coupling parameter
    Real u;      // E_C per ion in units of T
    Real du;     // du/dGamma
    Real ucv;    // u - Gamma du, written without the O(Gamma) cancellation (enters
                 // d/dT of the Coulomb energy and pressure)
    Real s;      // S_C per ion in kB
  };
  // The (n, Y)-only part of the ion and Coulomb terms. Gamma = Gamma_T/T at fixed
  // (n, Y), so the ion-sphere cbrt and log(Gamma_T) are taken once per prep and every
  // temperature then costs a division, and for Gamma < 1 one exp in place of the pow.
  // Callers that evaluate many temperatures at one (n, Y) (the inversions, the
  // multi-channel SoundSpeed) build the prep once.
  struct CoulombPrep {
    Composition comp;
    Real y_chg;       // charged ions per baryon entering the correction; 0 = off
    Real gamma_T;     // Gamma*T = zbar^2 e^2/a_i [MeV]
    Real ln_gamma_T;  // log(gamma_T)
  };
  KOKKOS_INLINE_FUNCTION CoulombPrep coulomb_prep(Real n, const Real *Y) const {
    CoulombPrep cp = {composition(Y), 0.0, 0.0, 0.0};
    if (!use_coulomb) { return cp; }
    const Real y_chg = cp.comp.y_chg;
    if (!(y_chg > 1e-30) || !(cp.comp.ye > 0.0)) {
      return cp;
    }
    Real zbar  = cp.comp.ye/y_chg;  // charge neutrality
    Real a_i   = Kokkos::cbrt(3.0/(4.0*M_PI*n*y_chg));
    cp.y_chg      = y_chg;
    cp.gamma_T    = zbar*zbar*esqu/a_i;
    cp.ln_gamma_T = Kokkos::log(cp.gamma_T);
    return cp;
  }
  //! lT = log(T). p_e, when known (the P channel), saves the electron-pressure lookup
  //! of the positivity guard.
  KOKKOS_INLINE_FUNCTION CoulombTerms coulomb_terms(const CoulombPrep &cp, Real n,
                                                     Real T, Real lT, const Real *Y,
                                                     Real p_e = -1.0) const {
    CoulombTerms c = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    if (!(cp.y_chg > 0.0) || !(T > 0.0)) {
      return c;
    }
    const Real y_chg = cp.y_chg;
    const Real gamma = cp.gamma_T/T;
    const Real lng   = cp.ln_gamma_T - lT;  // log(gamma)
    constexpr Real a1 = -0.898004, b1 = 0.96786, c1 = 0.220703,
                   d1 = -0.86097, e1 = 2.5269;
    constexpr Real a2 = 0.29561, b2 = 1.9885, c2 = 0.288675;
    if (gamma >= 1.0) {
      Real x = Kokkos::sqrt(Kokkos::sqrt(gamma));  // gamma^(1/4)
      c.u  = a1*gamma + b1*x + c1/x + d1;
      c.du = a1 + 0.25*(b1*x - c1/x)/gamma;
      c.ucv = 0.75*b1*x + 1.25*c1/x + d1;
      c.s  = -(3.0*b1*x - 5.0*c1/x + d1*(lng - 1.0) - e1);
    } else {
      Real x = gamma*Kokkos::sqrt(gamma);  // gamma^(3/2)
      Real y = Kokkos::exp(b2*lng);        // gamma^b2
      c.u  = -3.0*c2*x + a2*y;
      c.du = (-4.5*c2*x + a2*b2*y)/gamma;
      c.ucv = 1.5*c2*x + a2*(1.0 - b2)*y;
      c.s  = -(c2*x - a2*(b2 - 1.0)/b2*y);
    }
    const Real pcoul = n*y_chg*T*c.u/3.0;
    const Real p_ir  = asol/3.0*T*T*T*T + n*cp.comp.inv_abar*T;
    if (p_ir + pcoul <= 0.0) {
      if (p_e < 0.0) {
        p_e = elec(ECLOGP, n*cp.comp.ye, T, Kokkos::log(n*cp.comp.ye), lT);
      }
      if (p_e + p_ir + pcoul <= 0.0) {
        return CoulombTerms{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
      }
    }
    c.y_chg = y_chg;
    c.gamma = gamma;
    return c;
  }

  /// Add the analytic radiation + ion terms to an electron-gas value from elec()
  /// (P_e and u_e themselves, not their logs). lT = log(T); cp = coulomb_prep(n, Y).
  /// ECLOGP and ECLOGEPS return the total itself, not its log.
  KOKKOS_INLINE_FUNCTION Real add_rad_ion_lin(int vi, Real var, Real n, Real T,
                                              Real lT, const Real *Y,
                                              const CoulombPrep &cp) const {
    const Real Ye      = cp.comp.ye;
    const Real eps_fac = Ye/mb;
    switch (vi) {
      case ECLOGP: {
        Real pele = var;
        Real ptot = pele + (asol/3.0*T*T*T*T + n*cp.comp.inv_abar*T);
        if (use_coulomb) {
          const CoulombTerms c = coulomb_terms(cp, n, T, lT, Y, pele);
          Real pcoul = n*c.y_chg*T*c.u/3.0;
          if (ptot + pcoul > 0.0) { ptot += pcoul; }
        }
        return ptot;
      }
      case ECENT: {
        Real srad = 4.0*asol/3.0*T*T*T/n;
        // Sackur-Tetrode per species; a vanishing species contributes 0, not 0*inf.
        // Ground-state spin degeneracy only (no excited states): fine below a few GK
        // for light nuclei, exact for n and p.
        Real xsum = 0.0;
        for (int s = 0; s < n_species; ++s) { xsum += Y[s]; }
        const Real xnorm = (xsum > 0.0) ? 1.0/xsum : 0.0;
        Real sion = 0.0;
        for (int s = 0; s < n_species; ++s) {
          const Real yi = ((xsum > 0.0) ? Y[s]*xnorm : (s == 0 ? 1.0 : 0.0))*m_inv_A[s];
          if (yi > 0.0) {
            sion += yi*(2.5 - Kokkos::log(n*yi/m_g[s]*Kokkos::pow(sac_const/(m_mion[s]*T),
                                                                    1.5)));
          }
        }
        Real scoul = 0.0;
        if (use_coulomb) {
          const CoulombTerms c = coulomb_terms(cp, n, T, lT, Y);
          scoul = c.y_chg*c.s;
        }
        return Ye*var + srad + sion + scoul;
      }
      case ECLOGEPS: {
        Real erad  = asol*T*T*T*T/(n*mb);
        Real eion  = 1.5*T*cp.comp.inv_abar/mb;
        // Positivity guard on the thermal energy only: the binding offset eb is a
        // convention relative to mb (negative for the Fe group) and must not decide
        // whether the Coulomb energy is kept.
        Real eth = eps_fac*var + erad + eion;
        if (use_coulomb) {
          const CoulombTerms c = coulomb_terms(cp, n, T, lT, Y);
          Real ecoul = c.y_chg*T*c.u/mb;
          if (eth + ecoul > 0.0) { eth += ecoul; }
        }
        return eth + cp.comp.eb;
      }
      case ECDEPSDT: {
        Real deraddt = 4.0*asol*T*T*T/(n*mb);
        Real deiondt = 1.5*cp.comp.inv_abar/mb;
        Real decouldt = 0.0;
        if (use_coulomb) {
          // d/dT of y_chg*T*u(Gamma)/mb with dGamma/dT = -Gamma/T, included under the
          // same condition as the Coulomb energy in ECLOGEPS (which needs the thermal
          // eps itself, one more table lookup)
          const CoulombTerms c = coulomb_terms(cp, n, T, lT, Y);
          if (c.y_chg > 0.0) {
            Real eps_e = elec(ECLOGEPS, n*Ye, T, Kokkos::log(n*Ye), lT);
            Real eth   = eps_fac*eps_e + asol*T*T*T*T/(n*mb) + 1.5*T*cp.comp.inv_abar/mb;
            Real ecoul = c.y_chg*T*c.u/mb;
            if (eth + ecoul > 0.0) { decouldt = c.y_chg*c.ucv/mb; }
          }
        }
        return eps_fac*var + deraddt + deiondt + decouldt;
      }
      case ECDPDN: {
        Real dpiondn = T*cp.comp.inv_abar;
        Real dpcouldn = 0.0;
        if (use_coulomb) {
          // d/dn of n*y_chg*T*u(Gamma)/3 with dGamma/dn = Gamma/(3n)
          const CoulombTerms c = coulomb_terms(cp, n, T, lT, Y);
          dpcouldn = c.y_chg*T*(c.u + c.gamma*c.du/3.0)/3.0;
        }
        return Ye*var + dpiondn + dpcouldn;
      }
      case ECDPDT: {
        Real dpraddt = 4.0/3.0*asol*T*T*T;
        Real dpiondt = n*cp.comp.inv_abar;
        Real dpcouldt = 0.0;
        if (use_coulomb) {
          // d/dT of n*y_chg*T*u(Gamma)/3 with dGamma/dT = -Gamma/T
          const CoulombTerms c = coulomb_terms(cp, n, T, lT, Y);
          dpcouldt = n*c.y_chg*c.ucv/3.0;
        }
        return var + dpraddt + dpiondt + dpcouldt;
      }
      case ECETA:
      default:
        return var;
    }
  }

  /// Full channel value at (n, T, Y); ECLOGP/ECLOGEPS return P and eps themselves.
  KOKKOS_INLINE_FUNCTION Real eval_lin_at_nty(int vi, Real n, Real T,
                                              const Real *Y) const {
    const Real lT = Kokkos::log(T);
    const CoulombPrep cp = coulomb_prep(n, Y);
    const Real ne = n*cp.comp.ye;
    Real var = elec(vi, ne, T, Kokkos::log(ne), lT);
    if (vi == ECETA) { return var; }  // no analytic terms
    return add_rad_ion_lin(vi, var, n, T, lT, Y, cp);
  }

  /// Pressure and energy density with ln_ne = log(n Ye), lT = log(T) and the prep
  /// supplied by the caller (temperature scans at fixed n, Y).
  KOKKOS_INLINE_FUNCTION Real pressure_at(Real n, Real T, Real ln_ne, Real lT,
                                          const Real *Y, const CoulombPrep &cp) const {
    return add_rad_ion_lin(ECLOGP, elec(ECLOGP, n*cp.comp.ye, T, ln_ne, lT),
                           n, T, lT, Y, cp);
  }
  KOKKOS_INLINE_FUNCTION Real energy_at(Real n, Real T, Real ln_ne, Real lT,
                                        const Real *Y, const CoulombPrep &cp) const {
    return (add_rad_ion_lin(ECLOGEPS, elec(ECLOGEPS, n*cp.comp.ye, T, ln_ne, lT),
                            n, T, lT, Y, cp) + 1.0)*n*mb;
  }

  KOKKOS_INLINE_FUNCTION void weight_idx_ln(Real *w0, Real *w1, int *in,
                                            Real log_n) const {
    *in = (log_n - m_log_ne(0))*m_id_log_ne;
    if (*in > m_nn - 2) {
      *in = m_nn - 2;
    } else if (*in < 0) {
      *in = 0;
    }
    *w1 = (log_n - m_log_ne(*in))*m_id_log_ne;
    *w0 = 1.0 - (*w1);
  }

  KOKKOS_INLINE_FUNCTION void weight_idx_lt(Real *w0, Real *w1, int *it,
                                            Real log_t) const {
    *it = (log_t - m_log_t(0))*m_id_log_t;
    if (*it > m_nt - 2) {
      *it = m_nt - 2;
    } else if (*it < 0) {
      *it = 0;
    }
    *w1 = (log_t - m_log_t(*it))*m_id_log_t;
    *w0 = 1.0 - (*w1);
  }

  /// Electron-gas value of channel iv at n_e = exp(ln_ne), T = exp(lT), by the scheme
  /// selected with SetInterpolation. Linear: P_e and u_e, not their logs.
  KOKKOS_INLINE_FUNCTION Real elec(int iv, Real ne, Real T, Real ln_ne, Real lT) const {
    if (m_biquintic) {
      int in, it;
      Real w0, w1;
      weight_idx_ln(&w0, &w1, &in, ln_ne);
      weight_idx_lt(&w0, &w1, &it, lT);
      return herm_cell(iv, in, it, ne, T);
    }
    return lin(iv, eval_at_lnty(iv, ln_ne, lT));
  }

  /// Undo the log of the log-stored bilinear channels.
  static KOKKOS_INLINE_FUNCTION Real lin(int iv, Real v) {
    return (iv == ECLOGP || iv == ECLOGEPS) ? Kokkos::exp(v) : v;
  }

  /// Hermite basis functions of Timmes & Swesty (2000) on a cell of width h at
  /// x in [0, 1]: w[k][j] multiplies the k-th derivative at node j, ord is the
  /// derivative taken of the interpolant.
  static KOKKOS_INLINE_FUNCTION void quintic_basis(Real x, Real h, int ord,
                                                   Real w[3][2]) {
    const Real z[2] = {x, 1.0 - x};
    for (int j = 0; j < 2; ++j) {
      const Real y = z[j], sg = 1.0 - 2.0*j;  // d/dx of the mirrored function flips sign
      if (ord == 0) {
        w[0][j] = y*y*y*(y*(-6.0*y + 15.0) - 10.0) + 1.0;
        w[1][j] = sg*h*y*(y*y*(y*(-3.0*y + 8.0) - 6.0) + 1.0);
        w[2][j] = h*h*0.5*y*y*(y*(y*(-y + 3.0) - 3.0) + 1.0);
      } else if (ord == 1) {
        w[0][j] = sg/h*y*y*(y*(-30.0*y + 60.0) - 30.0);
        w[1][j] = y*y*(y*(-15.0*y + 32.0) - 18.0) + 1.0;
        w[2][j] = sg*h*0.5*y*(y*(y*(-5.0*y + 12.0) - 9.0) + 2.0);
      } else {
        w[0][j] = y*(y*(-120.0*y + 180.0) - 60.0)/(h*h);
        w[1][j] = sg/h*y*(y*(-60.0*y + 96.0) - 36.0);
        w[2][j] = 0.5*(y*(y*(-20.0*y + 36.0) - 18.0) + 2.0);
      }
    }
  }
  static KOKKOS_INLINE_FUNCTION void cubic_basis(Real x, Real h, int ord, Real w[2][2]) {
    const Real z[2] = {x, 1.0 - x};
    for (int j = 0; j < 2; ++j) {
      const Real y = z[j], sg = 1.0 - 2.0*j;
      if (ord == 0) {
        w[0][j] = y*y*(2.0*y - 3.0) + 1.0;
        w[1][j] = sg*h*y*(y*(y - 2.0) + 1.0);
      } else {
        w[0][j] = sg/h*y*(6.0*y - 6.0);
        w[1][j] = y*(3.0*y - 4.0) + 1.0;
      }
    }
  }

  /// Electron channel iv in table cell (in, it) by the Timmes scheme: biquintic Hermite
  /// interpolation of the free energy per electron F(n_e, T) for P_e = n_e^2 F_n,
  /// s_e = -F_T, u_e = F - T F_T and their T derivatives, bicubic for dP_e/dn_e and
  /// eta. Linear in n_e and T as in helmholtz.f90; the table was converted to
  /// (fm^-3, MeV) when read. iv = ECNVARS is d eta/d ln T.
  KOKKOS_INLINE_FUNCTION Real herm_cell(int iv, int in, int it, Real ne, Real T) const {
    const Real hn = m_ne(in+1) - m_ne(in);
    const Real ht = m_t(it+1) - m_t(it);
    const Real xn = (ne - m_ne(in))/hn;
    const Real xt = (T - m_t(it))/ht;
    Real v = 0.0;
    if (iv == ECDPDN || iv == ECETA || iv == ECNVARS) {
      Real wn[2][2], wt[2][2];
      cubic_basis(xn, hn, 0, wn);
      cubic_basis(xt, ht, (iv == ECNVARS) ? 1 : 0, wt);
      const int c0 = (iv == ECDPDN) ? HDPDN : HETA;
      for (int jn = 0; jn < 2; ++jn) {
        for (int jt = 0; jt < 2; ++jt) {
          for (int kt = 0; kt < 2; ++kt) {
            for (int kn = 0; kn < 2; ++kn) {
              v += m_herm(in+jn, it+jt, c0 + 2*kt + kn)*wt[kt][jt]*wn[kn][jn];
            }
          }
        }
      }
      // dP/dn_e is clipped at zero as in helmholtz.f90
      return (iv == ECDPDN) ? Kokkos::fmax(v, 0.0) : (iv == ECNVARS) ? v*T : v;
    }
    Real a[2][3];
    herm_nsums(in, it, ne, (iv == ECLOGP || iv == ECDPDT) ? 1 : 0, a);
    return herm_tsum(iv, it, ne, T, a);
  }

  /// herm_nsum at both T nodes of cell (in, it), for the n_e derivative of order ord.
  KOKKOS_INLINE_FUNCTION void herm_nsums(int in, int it, Real ne, int ord,
                                         Real a[2][3]) const {
    const Real hn = m_ne(in+1) - m_ne(in);
    Real wn[3][2];
    quintic_basis((ne - m_ne(in))/hn, hn, ord, wn);
    herm_nsum(in, it, wn, a[0]);
    herm_nsum(in, it+1, wn, a[1]);
  }

  /// The n_e direction of the biquintic sum at T node it: a[k] multiplies the T basis
  /// function of order k at that node. wn is the n_e basis, of the n_e derivative
  /// wanted. Scans in T at fixed n_e do this once per node.
  KOKKOS_INLINE_FUNCTION void herm_nsum(int in, int it, const Real wn[3][2],
                                        Real a[3]) const {
    for (int k = 0; k < 3; ++k) {
      a[k] = 0.0;
      for (int kn = 0; kn < 3; ++kn) {
        a[k] += m_herm(in, it, 3*k + kn)*wn[kn][0] + m_herm(in+1, it, 3*k + kn)*wn[kn][1];
      }
    }
  }

  /// The T direction of the biquintic sum in cell it, a[j] from herm_nsum at node it+j.
  KOKKOS_INLINE_FUNCTION Real herm_tsum(int iv, int it, Real ne, Real T,
                                        const Real a[2][3]) const {
    const Real ht = m_t(it+1) - m_t(it);
    const Real xt = (T - m_t(it))/ht;
    Real wt[3][2];
    quintic_basis(xt, ht, (iv == ECLOGP || iv == ECLOGEPS) ? 0
                        : (iv == ECDEPSDT) ? 2 : 1, wt);
    if (iv == ECLOGEPS) {  // F - T F_T in one sum
      Real wt1[3][2];
      quintic_basis(xt, ht, 1, wt1);
      for (int k = 0; k < 3; ++k) {
        for (int j = 0; j < 2; ++j) { wt[k][j] -= T*wt1[k][j]; }
      }
    }
    Real v = 0.0;
    for (int k = 0; k < 3; ++k) { v += a[0][k]*wt[k][0] + a[1][k]*wt[k][1]; }
    switch (iv) {
      case ECLOGP: case ECDPDT: return ne*ne*v;
      case ECENT:               return -v;
      case ECDEPSDT:            return -T*v;
      default:                  return v;  // ECLOGEPS
    }
  }

  /// Electron-gas-only bilinear interpolation (no analytic terms).
  KOKKOS_INLINE_FUNCTION Real eval_at_lnty(int iv, Real log_n, Real log_t) const {
    int in, it;
    Real wn0, wn1, wt0, wt1;
    weight_idx_ln(&wn0, &wn1, &in, log_n);
    weight_idx_lt(&wt0, &wt1, &it, log_t);
    return wn0*(wt0*m_table(iv, in+0, it+0) + wt1*m_table(iv, in+0, it+1)) +
           wn1*(wt0*m_table(iv, in+1, it+0) + wt1*m_table(iv, in+1, it+1));
  }

  /// d/d(log T) of the bilinear interpolant of a channel, constant within a T cell.
  KOKKOS_INLINE_FUNCTION Real dlnt_at_lnty(int iv, Real log_n, Real log_t) const {
    int in, it;
    Real wn0, wn1, wt0, wt1;
    weight_idx_ln(&wn0, &wn1, &in, log_n);
    weight_idx_lt(&wt0, &wt1, &it, log_t);
    return (wn0*(m_table(iv, in+0, it+1) - m_table(iv, in+0, it+0)) +
            wn1*(m_table(iv, in+1, it+1) - m_table(iv, in+1, it+0)))*m_id_log_t;
  }

  /// Invert one table variable for temperature at fixed (n, Y). Returns min_T (max_T)
  /// if var is not above (below) its value there, so callers need no bounds. var is
  /// the target value itself (P, eps or s), not its log:
  /// the root of var - value is the root of log var - log value, and staying linear
  /// saves a log per evaluation. The analytic terms make f nonlinear in log T inside a
  /// cell, so refine with a false-position (Anderson-Bjorck) iteration.
  KOKKOS_INLINE_FUNCTION Real temperature_from_var(int iv, Real var, Real n,
                                                   const Real *Y,
                                                   int *guess_it = nullptr) const {
    // (n, Y)-only parts of the ion/Coulomb terms, identical at every T.
    const CoulombPrep cp = coulomb_prep(n, Y);
    int in;
    Real wn0, wn1;
    const Real ne = n*cp.comp.ye;
    weight_idx_ln(&wn0, &wn1, &in, Kokkos::log(ne));
    // Biquintic: the n_e basis is the same at every T of the scan. iv is P, eps or s.
    const bool herm = m_biquintic;
    Real wnh[3][2];
    if (herm) {
      const Real hn = m_ne(in+1) - m_ne(in);
      quintic_basis((ne - m_ne(in))/hn, hn, (iv == ECLOGP) ? 1 : 0, wnh);
    }

    auto f = [=](int it) {
      Real var_pt;
      if (herm) {  // the interpolant at a T node is the node datum itself
        Real a[3];
        herm_nsum(in, it, wnh, a);
        var_pt = (iv == ECLOGP) ? ne*ne*a[0]
               : (iv == ECENT)  ? -a[1] : a[0] - m_t(it)*a[1];
      } else {
        var_pt = lin(iv, wn0*m_table(iv, in+0, it) + wn1*m_table(iv, in+1, it));
      }
      var_pt = add_rad_ion_lin(iv, var_pt, n, m_t(it), m_log_t(it), Y, cp);
      return var - var_pt;
    };

    int ilo = 0;
    int ihi = m_nt - 1;
    Real flo, fhi;
    bool bracketed = false;

    // Hunt locally around the warm-start index first. f = var - var_pt is
    // monotone in it for these channels, so f < 0 puts the root to the left.
    // A miss (stale index, or one left behind by another call) fails the sign
    // check and falls through to the full search below, so any int is safe.
    if (guess_it != nullptr && *guess_it >= 0 && *guess_it < m_nt - 1) {
      int itg = *guess_it;
      Real fl = f(itg);
      Real fh = f(itg + 1);
      if (fl*fh <= 0) {
        ilo = itg; ihi = itg + 1; flo = fl; fhi = fh; bracketed = true;
      } else if (fl < 0 && itg > 0) {              // try shifting left
        Real fl_minus = f(itg - 1);
        if (fl_minus*fl <= 0) {
          ilo = itg - 1; ihi = itg; flo = fl_minus; fhi = fl; bracketed = true;
        }
      } else if (fh > 0 && itg + 2 < m_nt) {       // try shifting right
        Real fh_plus = f(itg + 2);
        if (fh*fh_plus <= 0) {
          ilo = itg + 1; ihi = itg + 2; flo = fh; fhi = fh_plus; bracketed = true;
        }
      }
    }

    if (!bracketed) {
      // Floor-clamped states (the atmosphere) leave after one evaluation.
      ilo = 0;
      ihi = m_nt - 1;
      flo = f(ilo);
      if (flo <= 0) { return min_T; }
      fhi = f(ihi);
      if (fhi >= 0) { return max_T; }
    }
    while (ihi - ilo > 1) {
      int ip = ilo + (ihi - ilo)/2;
      Real fp = f(ip);
      if (fp*flo <= 0) {
        ihi = ip;
        fhi = fp;
      } else {
        ilo = ip;
        flo = fp;
      }
    }
    if (guess_it != nullptr) { *guess_it = ilo; }
    Real lthi = m_log_t(ihi);
    Real ltlo = m_log_t(ilo);
    if (flo == 0) { return m_t(ilo); }
    if (fhi == 0) { return m_t(ihi); }

    Real const v_lo = herm ? 0.0
                    : wn0*m_table(iv, in+0, ilo) + wn1*m_table(iv, in+1, ilo);
    Real const v_hi = herm ? 0.0
                    : wn0*m_table(iv, in+0, ihi) + wn1*m_table(iv, in+1, ihi);
    Real ah[2][3];
    if (herm) {
      herm_nsum(in, ilo, wnh, ah[0]);
      herm_nsum(in, ihi, wnh, ah[1]);
    }
    auto g = [=](Real lt) {
      const Real T = Kokkos::exp(lt);
      Real var_pt;
      if (herm) {
        var_pt = herm_tsum(iv, ilo, ne, T, ah);
      } else {
        Real wt = (lt - ltlo)/(lthi - ltlo);
        var_pt  = lin(iv, (1.0 - wt)*v_lo + wt*v_hi);
      }
      return var - add_rad_ion_lin(iv, var_pt, n, T, lt, Y, cp);
    };

    Real la = ltlo, lb_ = lthi;
    Real fa = flo, fb = fhi;
    Real lt   = la - fa*(lb_ - la)/(fb - fa);
    int side  = 0;
    for (int i = 0; i < 50; ++i) {
      Real ft = g(lt);
      if (ft == 0.0) { break; }
      if (ft*fa > 0) {
        if (side == 1) {
          Real m = 1.0 - ft/fa;
          fb = (m > 0) ? fb*m : 0.5*fb;
        }
        la = lt; fa = ft; side = 1;
      } else {
        if (side == -1) {
          Real m = 1.0 - ft/fb;
          fa = (m > 0) ? fa*m : 0.5*fa;
        }
        lb_ = lt; fb = ft; side = -1;
      }
      Real lt_new = la - fa*(lb_ - la)/(fb - fa);
      if (Kokkos::fabs(lt_new - lt) <= 1e-13*(Kokkos::fabs(lt_new) + 1e-13)) {
        lt = lt_new;
        break;
      }
      lt = lt_new;
    }
    return Kokkos::exp(lt);
  }

  /// Invert the pressure for the density at fixed composition, with the temperature
  /// given by T_of(n) (a constant, or T(n, s) on an isentrope). Same scheme as
  /// temperature_from_var with the roles swapped: bracket between neighbouring n_e
  /// nodes by bisection on the node index, then false position (Anderson-Bjorck) in
  /// ln n inside that cell, where the electron interpolant is smooth. Returns NaN if p
  /// is not bracketed by the table's density range at this composition. Meant for
  /// initial data: every residual costs a full pressure evaluation, and on an
  /// isentrope a temperature inversion as well. P(n) need not be monotonic (the
  /// Coulomb positivity guard switches at low T); the result is then one of several
  /// solutions.
  template <class TFn>
  KOKKOS_INLINE_FUNCTION Real density_from_pressure(Real p, Real *Y, TFn&& T_of) const {
    const Real nan = Kokkos::Experimental::quiet_NaN_v<Real>;
    const Real ye = composition(Y).ye;
    if (!(ye > 0.0) || !(p > 0.0)) { return nan; }
    const Real lye = Kokkos::log(ye);  // ln n = ln n_e - ln Ye

    auto g = [&](Real ln) {
      Real n = Kokkos::exp(ln);
      return Pressure(n, T_of(n), Y) - p;
    };
    auto f = [&](int in) { return g(m_log_ne(in) - lye); };

    // Bracket from the lowest and highest nodes where P is finite: the electron table
    // can have non-finite entries along its edges (e.g. P = NaN at the lowest density
    // for a band of T), which would otherwise reject a root well inside the table.
    int ilo = 0, ihi = m_nn - 1;
    Real flo = f(ilo), fhi = f(ihi);
    while (!Kokkos::isfinite(flo) && ilo < ihi) { flo = f(++ilo); }
    while (!Kokkos::isfinite(fhi) && ihi > ilo) { fhi = f(--ihi); }

    if (!(flo*fhi <= 0.0)) { return nan; }  // no sign change, or NaN
    while (ihi - ilo > 1) {
      int ip = ilo + (ihi - ilo)/2;
      Real fp = f(ip);
      if (fp*flo <= 0) {
        ihi = ip;
        fhi = fp;
      } else {
        ilo = ip;
        flo = fp;
      }
    }
    if (flo == 0) { return Kokkos::exp(m_log_ne(ilo) - lye); }
    if (fhi == 0) { return Kokkos::exp(m_log_ne(ihi) - lye); }

    Real la = m_log_ne(ilo) - lye, lb_ = m_log_ne(ihi) - lye;
    Real fa = flo, fb = fhi;
    Real ln   = la - fa*(lb_ - la)/(fb - fa);
    int side  = 0;
    for (int i = 0; i < 50; ++i) {
      Real fn = g(ln);
      if (fn == 0.0) { break; }
      if (fn*fa > 0) {
        if (side == 1) {
          Real m = 1.0 - fn/fa;
          fb = (m > 0) ? fb*m : 0.5*fb;
        }
        la = ln; fa = fn; side = 1;
      } else {
        if (side == -1) {
          Real m = 1.0 - fn/fb;
          fa = (m > 0) ? fa*m : 0.5*fa;
        }
        lb_ = ln; fb = fn; side = -1;
      }
      Real ln_new = la - fa*(lb_ - la)/(fb - fa);
      if (Kokkos::fabs(ln_new - ln) <= 1e-13*(Kokkos::fabs(ln_new) + 1.0)) {
        ln = ln_new;
        break;
      }
      ln = ln_new;
    }
    // P(n) jumps where the Coulomb positivity guard switches, and the iteration can
    // converge onto that jump (or run out of steps) without P = p. A finite n is
    // returned only if it solves the equation.
    if (!(Kokkos::fabs(g(ln)) <= 1e-10*p)) { return nan; }
    return Kokkos::exp(ln);
  }

 private:
  Real m_id_log_ne, m_id_log_t;
  int m_nn, m_nt;
  Real m_ne_min, m_ne_max;  // electron-density edges of the table [fm^-3]
  Real m_min_h;
  bool m_initialized;
  bool use_coulomb = true;  // ion Coulomb (OCP) correction
  bool m_biquintic = true;  // Timmes Hermite scheme instead of bilinear channels

  // Species list (see SetSpecies) and the per-species factors the composition
  // sums use: 1/A, Z/A, dm/A [MeV] and the nuclear mass A m_u + dm - Z me [MeV].
  Real m_A[MAX_SPECIES], m_Z[MAX_SPECIES], m_dm[MAX_SPECIES], m_g[MAX_SPECIES];
  Real m_inv_A[MAX_SPECIES], m_zoa[MAX_SPECIES], m_dmoa[MAX_SPECIES], m_mion[MAX_SPECIES];

  /// Density bounds from the table edges and the Ye range of the species list.
  void update_density_bounds();
  void read_timmes_table(const std::string &fname);

  // Table storage on device.
  DvceArray1D<Real> m_log_ne;
  DvceArray1D<Real> m_log_t;
  DvceArray1D<Real> m_t;       // exp(m_log_t), so scans need no exp per node
  DvceArray3D<Real> m_table;   // (ECNVARS, m_nn, m_nt), bilinear only
  // Biquintic only: n_e nodes and, per node, F and its derivatives at index
  // 3*(T order) + (n_e order), then dP/dn_e and eta with their first and cross
  // derivatives at HDPDN/HETA + 2*(T order) + (n_e order).
  enum { HDPDN = 9, HETA = 13, HNVARS = 17 };
  DvceArray1D<Real> m_ne;
  DvceArray3D<Real> m_herm;    // (m_nn, m_nt, HNVARS)

 public:
  // CODATA 2018 for what unit_system.hpp (CODATA 2014) does not define. e^2 and the
  // radiation constant are derived from them.
  static constexpr Real hbarc = 197.3269804;        // MeV fm
  static constexpr Real alpha_fs = 7.2973525693e-3;  // fine-structure constant
  static constexpr Real asol = M_PI*M_PI/(15.0*hbarc*hbarc*hbarc);  // (MeV fm)^-3
  static constexpr Real sac_const = hbarc*hbarc*2.0*M_PI;           // (MeV fm)^2
  static constexpr Real me = 0.51099895000;         // MeV
  static constexpr Real esqu = alpha_fs*hbarc;      // e^2 [MeV fm]
  static constexpr Real m_u = 931.49410242;         // atomic mass unit [MeV]
};

}  // namespace Primitive

#endif  // EOS_PRIMITIVE_SOLVER_EOS_HELMHOLTZ_HPP_
