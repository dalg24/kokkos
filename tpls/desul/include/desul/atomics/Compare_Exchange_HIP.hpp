/*
Copyright (c) 2019, Lawrence Livermore National Security, LLC
and DESUL project contributors. See the COPYRIGHT file for details.
Source: https://github.com/desul/desul

SPDX-License-Identifier: (BSD-3-Clause)
*/

#ifndef DESUL_ATOMICS_COMPARE_EXCHANGE_HIP_HPP_
#define DESUL_ATOMICS_COMPARE_EXCHANGE_HIP_HPP_

#include <desul/atomics/Adapt_HIP.hpp>
#include <desul/atomics/Common.hpp>
#include <desul/atomics/Lock_Array_HIP.hpp>
#include <desul/atomics/Lock_Free_Types_HIP.hpp>
#include <desul/atomics/Thread_Fence_HIP.hpp>
#include <type_traits>

namespace desul {
namespace Impl {

template <class T, class SuccessOrder, class FailureOrder, class MemoryScope>
__device__ std::enable_if_t<device_atomic_always_lock_free<T>, bool>
device_atomic_compare_exchange_strong(T* const dest,
                                      T& expected,
                                      dont_deduce_this_parameter_t<const T> desired,
                                      SuccessOrder,
                                      FailureOrder,
                                      MemoryScope) {
  return __hip_atomic_compare_exchange_strong(dest,
                                              &expected,
                                              desired,
                                              HIPMemoryOrder<SuccessOrder>::value,
                                              HIPMemoryOrder<FailureOrder>::value,
                                              HIPMemoryScope<MemoryScope>::value);
}

template <class T, class SuccessOrder, class FailureOrder, class MemoryScope>
__device__ std::enable_if_t<device_atomic_always_lock_free<T>, bool>
device_atomic_compare_exchange_weak(T* const dest,
                                    T& expected,
                                    dont_deduce_this_parameter_t<const T> desired,
                                    SuccessOrder,
                                    FailureOrder,
                                    MemoryScope) {
  return __hip_atomic_compare_exchange_weak(dest,
                                            &expected,
                                            desired,
                                            HIPMemoryOrder<SuccessOrder>::value,
                                            HIPMemoryOrder<FailureOrder>::value,
                                            HIPMemoryScope<MemoryScope>::value);
}

template <class T, class MemoryOrder, class MemoryScope>
__device__ std::enable_if_t<device_atomic_always_lock_free<T>, T>
device_atomic_exchange(T* const dest, T value, MemoryOrder, MemoryScope) {
  T return_val = __hip_atomic_exchange(dest,
                                       value,
                                       HIPMemoryOrder<MemoryOrder>::value,
                                       HIPMemoryScope<MemoryScope>::value);
  return return_val;
}

template <class T, class SuccessOrder, class FailureOrder, class MemoryScope>
__device__ std::enable_if_t<!device_atomic_always_lock_free<T>, bool>
device_atomic_compare_exchange_strong(T* const dest,
                                      T& expected,
                                      dont_deduce_this_parameter_t<const T> desired,
                                      SuccessOrder,
                                      FailureOrder,
                                      MemoryScope scope) {
  // This is a way to avoid deadlock in a warp or wave front
  bool success = false;
  int done = 0;
  unsigned long long int active = __ballot(1);
  unsigned long long int done_active = 0;
  while (active != done_active) {
    if (!done) {
      if (lock_address_hip((void*)dest, scope)) {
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
        unlock_address_hip((void*)dest, scope);
        done = 1;
      }
    }
    done_active = __ballot(done);
  }
  return success;
}

template <class T, class SuccessOrder, class FailureOrder, class MemoryScope>
__device__ std::enable_if_t<!device_atomic_always_lock_free<T>, bool>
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
__device__ std::enable_if_t<!device_atomic_always_lock_free<T>, T>
device_atomic_exchange(T* const dest, T value, MemoryOrder, MemoryScope scope) {
  // This is a way to avoid deadlock in a warp or wave front
  T return_val;
  int done = 0;
  unsigned long long int active = __ballot(1);
  unsigned long long int done_active = 0;
  while (active != done_active) {
    if (!done) {
      if (lock_address_hip((void*)dest, scope)) {
        if (std::is_same<MemoryOrder, MemoryOrderSeqCst>::value)
          atomic_thread_fence(MemoryOrderRelease(), scope);
        device_atomic_thread_fence(MemoryOrderAcquire(), scope);
        return_val = *dest;
        *dest = value;
        device_atomic_thread_fence(MemoryOrderRelease(), scope);
        unlock_address_hip((void*)dest, scope);
        done = 1;
      }
    }
    done_active = __ballot(done);
  }
  return return_val;
}

}  // namespace Impl
}  // namespace desul

#endif
