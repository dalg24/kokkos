/*
Copyright (c) 2019, Lawrence Livermore National Security, LLC
and DESUL project contributors. See the COPYRIGHT file for details.
Source: https://github.com/desul/desul

SPDX-License-Identifier: (BSD-3-Clause)
*/

#ifndef DESUL_ATOMICS_COMPARE_EXCHANGE_GCC_HPP_
#define DESUL_ATOMICS_COMPARE_EXCHANGE_GCC_HPP_

#include <desul/atomics/Common.hpp>
#include <desul/atomics/Lock_Array.hpp>
#include <desul/atomics/Lock_Free_Types_GCC.hpp>
#include <desul/atomics/Thread_Fence_GCC.hpp>
#include <type_traits>

namespace desul {
namespace Impl {

// clang-format off
// Disable warning for large atomics on clang 7 and up (checked with godbolt)
// error: large atomic operation may incur significant performance penalty [-Werror,-Watomic-alignment]
// https://godbolt.org/z/G7YhqhbG6
// clang-format on
#if defined(__clang__) && (__clang_major__ >= 7) && !defined(__APPLE__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Watomic-alignment"
#endif

template <class T, class MemoryOrder, class MemoryScope>
std::enable_if_t<host_atomic_always_lock_free<T>, T> host_atomic_exchange(T* dest,
                                                                          T value,
                                                                          MemoryOrder,
                                                                          MemoryScope) {
  T return_val;
  __atomic_exchange(dest, &value, &return_val, GCCMemoryOrder<MemoryOrder>::value);
  return return_val;
}

template <class T, class SuccessOrder, class FailureOrder, class MemoryScope>
std::enable_if_t<host_atomic_always_lock_free<T>, bool>
host_atomic_compare_exchange_strong(T* dest,
                                    T& expected,
                                    dont_deduce_this_parameter_t<const T> desired,
                                    SuccessOrder,
                                    FailureOrder,
                                    MemoryScope) {
  return __atomic_compare_exchange(dest,
                                   &expected,
                                   const_cast<T*>(&desired),
                                   /*weak=*/false,
                                   GCCMemoryOrder<SuccessOrder>::value,
                                   GCCMemoryOrder<FailureOrder>::value);
}

template <class T, class SuccessOrder, class FailureOrder, class MemoryScope>
std::enable_if_t<host_atomic_always_lock_free<T>, bool> host_atomic_compare_exchange_weak(
    T* dest,
    T& expected,
    dont_deduce_this_parameter_t<const T> desired,
    SuccessOrder,
    FailureOrder,
    MemoryScope) {
  return __atomic_compare_exchange(dest,
                                   &expected,
                                   const_cast<T*>(&desired),
                                   /*weak=*/true,
                                   GCCMemoryOrder<SuccessOrder>::value,
                                   GCCMemoryOrder<FailureOrder>::value);
}

template <class T, class MemoryOrder, class MemoryScope>
std::enable_if_t<!host_atomic_always_lock_free<T>, T> host_atomic_exchange(
    T* const dest,
    dont_deduce_this_parameter_t<const T> val,
    MemoryOrder /*order*/,
    MemoryScope scope) {
  // Acquire a lock for the address
  // clang-format off
  while (!lock_address((void*)dest, scope)) {}
  // clang-format on

  host_atomic_thread_fence(MemoryOrderAcquire(), scope);
  T return_val = *dest;
  *dest = val;
  host_atomic_thread_fence(MemoryOrderRelease(), scope);
  unlock_address((void*)dest, scope);
  return return_val;
}

template <class T, class SuccessOrder, class FailureOrder, class MemoryScope>
std::enable_if_t<!host_atomic_always_lock_free<T>, bool>
host_atomic_compare_exchange_strong(T* const dest,
                                    T& expected,
                                    dont_deduce_this_parameter_t<const T> desired,
                                    SuccessOrder,
                                    FailureOrder,
                                    MemoryScope scope) {
  // Acquire a lock for the address
  // clang-format off
  while (!lock_address((void*)dest, scope)) {}
  // clang-format on

  host_atomic_thread_fence(MemoryOrderAcquire(), scope);
  const bool success = bitwise_equal(*dest, expected);
  if (success) {
    *dest = desired;
    host_atomic_thread_fence(MemoryOrderRelease(), scope);
  } else {
    expected = *dest;
  }
  unlock_address((void*)dest, scope);
  return success;
}

template <class T, class SuccessOrder, class FailureOrder, class MemoryScope>
std::enable_if_t<!host_atomic_always_lock_free<T>, bool>
host_atomic_compare_exchange_weak(T* const dest,
                                  T& expected,
                                  dont_deduce_this_parameter_t<const T> desired,
                                  SuccessOrder success,
                                  FailureOrder failure,
                                  MemoryScope scope) {
  return host_atomic_compare_exchange_strong(
      dest, expected, desired, success, failure, scope);
}

#if defined(__clang__) && (__clang_major__ >= 7) && !defined(__APPLE__)
#pragma GCC diagnostic pop
#endif

}  // namespace Impl
}  // namespace desul

#endif
