//========================================================================================
// PrimitiveSolver equation-of-state framework
// Copyright(C) 2023 Jacob M. Fields <jmf6719@psu.edu>
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file eos_helmholtz.cpp
//  \brief Host-side setup of EOSHelmholtz: species list and .athtab electron table.

#include <math.h>

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>

#include <Kokkos_Core.hpp>

#include "athena.hpp"
#include "globals.hpp"
#include "eos_helmholtz.hpp"
#include "utils/tr_table.hpp"

namespace Primitive {

void EOSHelmholtz::SetSpecies(int n, const Real *A, const Real *Z, const Real *dm,
                              const Real *g) {
  if (n < 1 || n > MAX_SPECIES) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "EOSHelmholtz::SetSpecies: " << n << " species, MAX_SPECIES is "
              << MAX_SPECIES << std::endl;
    std::exit(EXIT_FAILURE);
  }
  for (int s = 0; s < n; ++s) {
    if (!(A[s] > 0.0) || !(Z[s] >= 0.0) || !(Z[s] <= A[s]) || !std::isfinite(dm[s]) ||
        (g != nullptr && !(g[s] > 0.0))) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "EOSHelmholtz::SetSpecies: species " << s << " has A = "
                << A[s] << ", Z = " << Z[s] << ", dm = " << dm[s]
                << ", g = " << (g ? g[s] : 1.0) << std::endl;
      std::exit(EXIT_FAILURE);
    }
  }
  n_species = n;
  m_min_h = std::numeric_limits<Real>::max();
  if (global_variable::my_rank == 0) {
    std::cout << "EOSHelmholtz species (A, Z, atomic mass excess dm [MeV], dm/A, "
              << "spin degeneracy g):\n";
  }
  for (int s = 0; s < n; ++s) {
    if (global_variable::my_rank == 0) {
      std::printf("  %2d  A = %8.4f  Z = %8.4f  dm = %12.6f  dm/A = %10.6f  g = %g\n",
                  s, A[s], Z[s], dm[s], dm[s]/A[s], g ? g[s] : 1.0);
    }
    m_g[s]     = g ? g[s] : 1.0;
    m_A[s]     = A[s];
    m_Z[s]     = Z[s];
    m_dm[s]    = dm[s];
    m_inv_A[s] = 1.0/A[s];
    m_zoa[s]   = Z[s]/A[s];
    m_dmoa[s]  = dm[s]/A[s];
    m_mion[s]  = A[s]*m_u + dm[s] - Z[s]*me;
    // enthalpy per baryon is bounded below by the rest mass per baryon
    m_min_h = std::min(m_min_h, m_u + m_dmoa[s]);
  }
  if (m_initialized) { update_density_bounds(); }
}

void EOSHelmholtz::update_density_bounds() {
  // Conservative: n in [min_n, max_n] keeps n*Ye inside the table for every Ye the
  // species list can produce.
  // Neutral species (free neutrons) do not bound Ye from below: a cell without
  // electrons is outside the electron table whatever its density, so the lowest
  // Ye of the charged species sets the guard.
  Real ye_min = 1.0, ye_max = 0.0;
  for (int s = 0; s < n_species; ++s) {
    if (m_Z[s] > 0.0) { ye_min = std::min(ye_min, m_zoa[s]); }
    ye_max = std::max(ye_max, m_zoa[s]);
  }
  if (!(ye_max > 0.0)) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "EOSHelmholtz: the species list has no charged species" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  min_n = m_ne_min/ye_min;
  max_n = m_ne_max/ye_max;
}

void EOSHelmholtz::SetInterpolation(const std::string &scheme) {
  if (scheme != "bilinear" && scheme != "biquintic") {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "EOSHelmholtz: helm_interp = " << scheme
              << ", must be bilinear or biquintic" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  m_biquintic = (scheme == "biquintic");
}

//! Timmes' helm_table.dat (ASCII, 541 x 201 nodes, log10 d = -12..15 with
//! d = n_e/N_A [g cm^-3], log10 T[K] = 3..13). Blocks, T outer and d inner: F per gram
//! with fd, ft, fdd, ftt, fdt, fddt, fdtt, fddtt; dP/dd; eta; n_e (not used), the
//! last three each with their d, T and dT derivatives. Converted here to F per electron
//! [MeV] and dP/dn_e [MeV] as functions of n_e [fm^-3] and T [MeV].
void EOSHelmholtz::read_timmes_table(const std::string &fname) {
  const int nn = 541, nt = 201;
  const Real avn = 6.02214179e23;   // N_A the table was built with
  const UnitSystem cgs = MakeCGS();
  const Real cn = avn*1e-39;          // n_e [fm^-3] per d
  const Real ct = cgs.kb/cgs.MeV;     // MeV per K
  const Real cf = 1.0/(avn*cgs.MeV);  // MeV per electron per erg/g

  std::ifstream file(fname, std::ios::binary);
  std::string buf((std::istreambuf_iterator<char>(file)),
                  std::istreambuf_iterator<char>());
  if (!file) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "EOSHelmholtz: cannot read the electron table '" << fname << "'"
              << std::endl;
    std::exit(EXIT_FAILURE);
  }
  if (buf.compare(0, 1, "<") == 0) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "EOSHelmholtz: '" << fname << "' is an .athtab table of bilinear "
              << "channels. helm_interp = biquintic (the default) needs Timmes' "
              << "helm_table.dat." << std::endl
              << "Give that file, or set helm_interp = bilinear in <mhd> to keep "
              << "using the .athtab table." << std::endl;
    std::exit(EXIT_FAILURE);
  }

  m_nn = nn;
  m_nt = nt;
  Kokkos::realloc(m_log_ne, nn);
  Kokkos::realloc(m_log_t,  nt);
  Kokkos::realloc(m_t,      nt);
  Kokkos::realloc(m_ne,     nn);
  Kokkos::realloc(m_herm,   nn, nt, HNVARS);
  auto h_log_ne = Kokkos::create_mirror_view(m_log_ne);
  auto h_log_t  = Kokkos::create_mirror_view(m_log_t);
  auto h_t      = Kokkos::create_mirror_view(m_t);
  auto h_ne     = Kokkos::create_mirror_view(m_ne);
  auto h_herm   = Kokkos::create_mirror_view(m_herm);

  for (int in = 0; in < nn; ++in) {
    h_ne(in) = cn*std::pow(10.0, -12.0 + in*27.0/(nn - 1));
    h_log_ne(in) = log(h_ne(in));
  }
  for (int it = 0; it < nt; ++it) {
    h_t(it) = ct*std::pow(10.0, 3.0 + it*10.0/(nt - 1));
    h_log_t(it) = log(h_t(it));
  }
  m_ne_min = h_ne(0);
  m_ne_max = h_ne(nn-1);
  min_T = h_t(0);
  max_T = h_t(nt-1);
  m_id_log_ne = 1.0/(h_log_ne(1) - h_log_ne(0));
  m_id_log_t  = 1.0/(h_log_t(1) - h_log_t(0));

  // (T order, n_e order) of the columns of the free-energy block and of the others
  const int kf[9][2] = {{0, 0}, {0, 1}, {1, 0}, {0, 2}, {2, 0},
                        {1, 1}, {1, 2}, {2, 1}, {2, 2}};
  const int kc[4][2] = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
  const char *p = buf.c_str();
  auto read_block = [&](int ncol, const int (*k)[2], int c0, int stride, Real fac) {
    for (int it = 0; it < nt; ++it) {
      for (int in = 0; in < nn; ++in) {
        for (int c = 0; c < ncol; ++c) {
          char *end;
          const Real v = std::strtod(p, &end);
          if (end == p) {
            std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                      << std::endl << "EOSHelmholtz: '" << fname
                      << "' is not a 541 x 201 helm_table.dat" << std::endl;
            std::exit(EXIT_FAILURE);
          }
          p = end;
          h_herm(in, it, c0 + stride*k[c][0] + k[c][1]) =
              v*fac/(std::pow(ct, k[c][0])*std::pow(cn, k[c][1]));
        }
      }
    }
  };
  read_block(9, kf, 0,     3, cf);
  read_block(4, kc, HDPDN, 2, cf);
  read_block(4, kc, HETA,  2, 1.0);

  Kokkos::deep_copy(m_log_ne, h_log_ne);
  Kokkos::deep_copy(m_log_t,  h_log_t);
  Kokkos::deep_copy(m_t,      h_t);
  Kokkos::deep_copy(m_ne,     h_ne);
  Kokkos::deep_copy(m_herm,   h_herm);
  m_initialized = true;
  update_density_bounds();
}

void EOSHelmholtz::ReadTableFromFile(std::string fname) {
  if (m_initialized) {
    return;
  }
  if (n_species < 1) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "EOSHelmholtz: SetSpecies must be called before reading the table"
              << std::endl;
    std::exit(EXIT_FAILURE);
  }
  if (m_biquintic) {
    read_timmes_table(fname);
    return;
  }
  TableReader::Table table;
  auto read_result = table.ReadTable(fname);
  if (read_result.error != TableReader::ReadResult::SUCCESS) {
    std::cout << read_result.message << "\n"
              << "Helmholtz table could not be read. helm_interp = bilinear needs an "
              << ".athtab table.\n";
    std::exit(EXIT_FAILURE);
  }
  assert(table.GetNDimensions() == 2);

  auto& point_info = table.GetPointInfo();
  m_nn = point_info[0].second;
  m_nt = point_info[1].second;

  // The table is a function of the electron number density n_e and of T. Its "eps" and
  // "depsdt" fields are the electron energy per electron divided by the atomic mass unit
  // of the table generator, the header scalar "mb". Multiplying by that same number
  // below gives the energy per electron [MeV], whatever the reference mass mb of this
  // EOS is (m_u, set in the constructor). The table's own mass unit goes nowhere else.
  auto& scalars = table.GetScalars();
  const Real mb_file = scalars.at("mb");

  Kokkos::realloc(m_log_ne, m_nn);
  Kokkos::realloc(m_log_t,  m_nt);
  Kokkos::realloc(m_t,      m_nt);
  Kokkos::realloc(m_table,  ECNVARS, m_nn, m_nt);

  auto host_log_ne = Kokkos::create_mirror_view(m_log_ne);
  auto host_log_t  = Kokkos::create_mirror_view(m_log_t);
  auto host_table  = Kokkos::create_mirror_view(m_table);

  { // n_e grid
    Real* ne = table["ne"];
    m_ne_min = ne[0];
    m_ne_max = ne[m_nn-1];
    for (int in = 0; in < m_nn; ++in) {
      host_log_ne(in) = log(ne[in]);
    }
    m_id_log_ne = 1.0/(host_log_ne(1) - host_log_ne(0));
  }

  { // T grid
    Real* t = table["t"];
    min_T = t[0];
    max_T = t[m_nt-1];
    for (int it = 0; it < m_nt; ++it) {
      host_log_t(it) = log(t[it]);
    }
    m_id_log_t = 1.0/(host_log_t(1) - host_log_t(0));
  }

  auto fill_channel = [&](int iv, const char* field, int mode, Real fac) {
    // mode 0: copy; mode 1: log(); mode 2: log(v*fac); mode 3: v*fac
    Real* d = table[field];
    for (int in = 0; in < m_nn; ++in) {
      for (int it = 0; it < m_nt; ++it) {
        int iflat = it + m_nt*in;
        Real v = d[iflat];
        Real out;
        switch (mode) {
          case 1: out = log(v); break;
          case 2:
            if (v <= 0.0) {
              std::cout << "Helmholtz table: non-positive value in '" << field
                        << "', cannot take log.\n";
              std::exit(EXIT_FAILURE);
            }
            out = log(v*fac);
            break;
          case 3: out = v*fac; break;
          default: out = v; break;
        }
        host_table(iv, in, it) = out;
      }
    }
  };

  fill_channel(ECLOGP,   "p",      1, 1.0);
  fill_channel(ECENT,    "s",      0, 1.0);
  fill_channel(ECLOGEPS, "eps",    2, mb_file);
  fill_channel(ECETA,    "eta",    0, 1.0);
  fill_channel(ECDEPSDT, "depsdt", 3, mb_file);
  fill_channel(ECDPDN,   "dpdn",   0, 1.0);
  fill_channel(ECDPDT,   "dpdt",   0, 1.0);

  Kokkos::deep_copy(m_log_ne, host_log_ne);
  Kokkos::deep_copy(m_log_t,  host_log_t);
  {
    // exp(log t) rather than t: bit-identical to the exp(m_log_t) it replaces.
    auto host_t = Kokkos::create_mirror_view(m_t);
    for (int it = 0; it < m_nt; ++it) { host_t(it) = exp(host_log_t(it)); }
    Kokkos::deep_copy(m_t, host_t);
  }
  Kokkos::deep_copy(m_table,  host_table);

  m_initialized = true;
  update_density_bounds();
}

}  // namespace Primitive
