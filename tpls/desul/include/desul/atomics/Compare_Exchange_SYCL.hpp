/*
Copyright (c) 2019, Lawrence Livermore National Security, LLC
and DESUL project contributors. See the COPYRIGHT file for details.
Source: https://github.com/desul/desul

SPDX-License-Identifier: (BSD-3-Clause)
*/

#ifndef DESUL_ATOMICS_COMPARE_EXCHANGE_SYCL_HPP_
#define DESUL_ATOMICS_COMPARE_EXCHANGE_SYCL_HPP_

#include <desul/atomics/Adapt_SYCL.hpp>
#include <desul/atomics/Common.hpp>
#include <desul/atomics/Lock_Array_SYCL.hpp>
#include <desul/atomics/Lock_Free_Types_SYCL.hpp>
#include <desul/atomics/Thread_Fence_SYCL.hpp>

// FIXME_SYCL SYCL2020 dictates that <sycl/sycl.hpp> is the header to include
// but icpx 2022.1.0 and earlier versions only provide <CL/sycl.hpp>
#if __has_include(<sycl/sycl.hpp>)
#include <sycl/sycl.hpp>
#else
#include <CL/sycl.hpp>
#endif

namespace desul {
namespace Impl {

// sycl_atomic_ref derives the failure order from the (success) memory order.
#define DESUL_IMPL_SYCL_COMPARE_EXCHANGE(BYTES, CAS_TYPE, STRONG_OR_WEAK)                \
  template <class T, class SuccessOrder, class FailureOrder, class MemoryScope>        \
  std::enable_if_t<sizeof(T) == BYTES, bool>                                           \
  device_atomic_compare_exchange_##STRONG_OR_WEAK(                                     \
      T* const dest,                                                                   \
      T& expected,                                                                     \
      dont_deduce_this_parameter_t<const T> desired,                                   \
      SuccessOrder,                                                                    \
      FailureOrder,                                                                    \
      MemoryScope) {                                                                   \
    static_assert(sizeof(CAS_TYPE) == BYTES,                                           \
                  "this function assumes " #CAS_TYPE " has the size of T");            \
    sycl_atomic_ref<CAS_TYPE, SuccessOrder, MemoryScope> dest_ref(                     \
        *reinterpret_cast<CAS_TYPE*>(dest));                                           \
    return dest_ref.compare_exchange_##STRONG_OR_WEAK(                                 \
        *reinterpret_cast<CAS_TYPE*>(&expected),                                       \
        *reinterpret_cast<const CAS_TYPE*>(&desired));                                 \
  }

DESUL_IMPL_SYCL_COMPARE_EXCHANGE(4, unsigned int, strong)
DESUL_IMPL_SYCL_COMPARE_EXCHANGE(4, unsigned int, weak)
DESUL_IMPL_SYCL_COMPARE_EXCHANGE(8, unsigned long long int, strong)
DESUL_IMPL_SYCL_COMPARE_EXCHANGE(8, unsigned long long int, weak)

#undef DESUL_IMPL_SYCL_COMPARE_EXCHANGE

template <class T, class MemoryOrder, class MemoryScope>
std::enable_if_t<sizeof(T) == 4, T> device_atomic_exchange(T* const dest,
                                                           T value,
                                                           MemoryOrder,
                                                           MemoryScope) {
  static_assert(sizeof(unsigned int) == 4,
                "this function assumes an unsigned int is 32-bit");
  sycl_atomic_ref<unsigned int, MemoryOrder, MemoryScope> dest_ref(
      *reinterpret_cast<unsigned int*>(dest));
  unsigned int return_val = dest_ref.exchange(*reinterpret_cast<unsigned int*>(&value));
  return reinterpret_cast<T&>(return_val);
}

template <class T, class MemoryOrder, class MemoryScope>
std::enable_if_t<sizeof(T) == 8, T> device_atomic_exchange(T* const dest,
                                                           T value,
                                                           MemoryOrder,
                                                           MemoryScope) {
  static_assert(sizeof(unsigned long long int) == 8,
                "this function assumes an unsigned long long is 64-bit");
  sycl_atomic_ref<unsigned long long int, MemoryOrder, MemoryScope> dest_ref(
      *reinterpret_cast<unsigned long long int*>(dest));
  unsigned long long int return_val =
      dest_ref.exchange(*reinterpret_cast<unsigned long long int*>(&value));
  return reinterpret_cast<T&>(return_val);
}

template <class T, class SuccessOrder, class FailureOrder, class MemoryScope>
std::enable_if_t<!device_atomic_always_lock_free<T>, bool>
device_atomic_compare_exchange_strong(T* const dest,
                                      T& expected,
                                      dont_deduce_this_parameter_t<const T> desired,
                                      SuccessOrder,
                                      FailureOrder,
                                      MemoryScope scope) {
  // This is a way to avoid deadlock in a subgroup
  bool success = false;
  int done = 0;
#if defined(__INTEL_LLVM_COMPILER) && __INTEL_LLVM_COMPILER >= 20250000
  auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
#else
  auto sg = sycl::ext::oneapi::experimental::this_sub_group();
#endif
  using sycl::ext::oneapi::group_ballot;
  using sycl::ext::oneapi::sub_group_mask;
  sub_group_mask active = group_ballot(sg, 1);
  sub_group_mask done_active = group_ballot(sg, 0);
  while (active != done_active) {
    if (!done) {
      if (lock_address_sycl((void*)dest, scope)) {
        if (std::is_same<SuccessOrder, MemoryOrderSeqCst>::value)
          atomic_thread_fence(MemoryOrderRelease(), scope);
        atomic_thread_fence(MemoryOrderAcquire(), scope);
        success = bitwise_equal(*dest, expected);
        if (success) {
          *dest = desired;
          device_atomic_thread_fence(MemoryOrderRelease(), scope);
        } else {
          expected = *dest;
        }
        unlock_address_sycl((void*)dest, scope);
        done = 1;
      }
    }
    done_active = group_ballot(sg, done);
  }
  return success;
}

template <class T, class SuccessOrder, class FailureOrder, class MemoryScope>
std::enable_if_t<!device_atomic_always_lock_free<T>, bool>
device_atomic_compare_exchange_weak(T* const dest,
                                    T& expected,
                                    dont_deduce_this_parameter_t<const T> desired,
                                    SuccessOrder success,
                                    FailureOrder failure,
                                    MemoryScope scope) {
  return device_atomic_compare_exchange_strong(
      dest, expected, desired, success, failure, scope);
}

template <class T, class MemoryOrder, class MemoryScope>
std::enable_if_t<!device_atomic_always_lock_free<T>, T> device_atomic_exchange(
    T* const dest, T value, MemoryOrder, MemoryScope scope) {
  // This is a way to avoid deadlock in a subgroup
  T return_val;
  int done = 0;
#if defined(__INTEL_LLVM_COMPILER) && __INTEL_LLVM_COMPILER >= 20250000
  auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
#else
  auto sg = sycl::ext::oneapi::experimental::this_sub_group();
#endif
  using sycl::ext::oneapi::group_ballot;
  using sycl::ext::oneapi::sub_group_mask;
  sub_group_mask active = group_ballot(sg, 1);
  sub_group_mask done_active = group_ballot(sg, 0);
  while (active != done_active) {
    if (!done) {
      if (lock_address_sycl((void*)dest, scope)) {
        if (std::is_same<MemoryOrder, MemoryOrderSeqCst>::value)
          atomic_thread_fence(MemoryOrderRelease(), scope);
        device_atomic_thread_fence(MemoryOrderAcquire(), scope);
        return_val = *dest;
        *dest = value;
        device_atomic_thread_fence(MemoryOrderRelease(), scope);
        unlock_address_sycl((void*)dest, scope);
        done = 1;
      }
    }
    done_active = group_ballot(sg, done);
  }
  return return_val;
}

}  // namespace Impl
}  // namespace desul

#endif
