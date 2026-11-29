#ifndef EOS_PRIMITIVE_SOLVER_EOS_POLICY_INTERFACE_HPP_
#define EOS_PRIMITIVE_SOLVER_EOS_POLICY_INTERFACE_HPP_
//========================================================================================
// PrimitiveSolver equation-of-state framework
// Copyright(C) 2023 Jacob M. Fields <jmf6719@psu.edu>
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file eos_policy_interface.hpp
//  \brief Defines a class that provides all the common class
//         member variables needed by an EOSPolicy.

#include "ps_types.hpp"
#include "unit_system.hpp"

namespace Primitive {

struct UnitSystem;

class EOSPolicyInterface {
 protected:
  EOSPolicyInterface() = default;
  ~EOSPolicyInterface() = default;

  /// Number of trailing species slots that are NOT mass fractions. A policy with
  /// SupportsMassFractions keeps its mass fractions in Y[0 .. n_species-1-n_extra_scalars]
  /// (the block constrained by sum(X) = 1) and anything else behind them. The
  /// transition EOS carries one such scalar, the electron fraction of the table half.
  static constexpr int n_extra_scalars = 0;

  /// Number of particle species
  int n_species;
  /// Baryon mass
  Real mb;
  /// maximum number density
  Real max_n;
  /// minimum number density
  Real min_n;
  /// maximum temperature
  Real max_T;
  /// minimum temperature
  Real min_T;
  /// maximum Y
  Real min_Y[MAX_SPECIES];
  /// minimum Y
  Real max_Y[MAX_SPECIES];
  /// Code unit system
  UnitSystem code_units;
  /// EOS unit system
  UnitSystem eos_units;
};

} // namespace Primitive

#endif  // EOS_PRIMITIVE_SOLVER_EOS_POLICY_INTERFACE_HPP_
