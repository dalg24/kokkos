/*
Copyright (c) 2019, Lawrence Livermore National Security, LLC
and DESUL project contributors. See the COPYRIGHT file for details.
Source: https://github.com/desul/desul

SPDX-License-Identifier: (BSD-3-Clause)
*/

#ifndef DESUL_ATOMICS_COMPARE_EXCHANGE_SCOPECALLER_HPP_
#define DESUL_ATOMICS_COMPARE_EXCHANGE_SCOPECALLER_HPP_

#include <desul/atomics/Common.hpp>

namespace desul {

#define DESUL_ATOMIC_EXCHANGE_SCOPECALLER(MEMORY_ORDER)               \
  template <class T>                                                  \
  DESUL_INLINE_FUNCTION T atomic_exchange(                            \
      T* dest, T value, MEMORY_ORDER, MemoryScopeCaller) {            \
    T return_val = *dest;                                             \
    *dest = value;                                                    \
    return return_val;                                                \
  }

DESUL_ATOMIC_EXCHANGE_SCOPECALLER(MemoryOrderSeqCst)
DESUL_ATOMIC_EXCHANGE_SCOPECALLER(MemoryOrderAcqRel)
DESUL_ATOMIC_EXCHANGE_SCOPECALLER(MemoryOrderRelease)
DESUL_ATOMIC_EXCHANGE_SCOPECALLER(MemoryOrderAcquire)
DESUL_ATOMIC_EXCHANGE_SCOPECALLER(MemoryOrderRelaxed)

#undef DESUL_ATOMIC_EXCHANGE_SCOPECALLER

template <class T, class SuccessOrder, class FailureOrder>
DESUL_INLINE_FUNCTION bool atomic_compare_exchange_strong(
    T* dest, T& expected, T desired, SuccessOrder, FailureOrder, MemoryScopeCaller) {
  if (Impl::bitwise_equal(*dest, expected)) {
    *dest = desired;
    return true;
  }
  expected = *dest;
  return false;
}

template <class T, class SuccessOrder, class FailureOrder>
DESUL_INLINE_FUNCTION bool atomic_compare_exchange_weak(
    T* dest, T& expected, T desired, SuccessOrder, FailureOrder, MemoryScopeCaller) {
  return atomic_compare_exchange_strong(dest,
                                        expected,
                                        desired,
                                        SuccessOrder(),
                                        FailureOrder(),
                                        MemoryScopeCaller());
}

}  // namespace desul

#endif
