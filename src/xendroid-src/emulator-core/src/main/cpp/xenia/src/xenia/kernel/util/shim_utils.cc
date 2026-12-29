/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2015 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include "xenia/base/platform.h"
#include "xenia/kernel/util/shim_utils.h"
#include "xenia/kernel/xthread.h"
namespace xe {
namespace kernel {
namespace shim {

thread_local StringBuffer string_buffer_;

XE_FIBER_TLS_ACCESS StringBuffer* thread_local_string_buffer() {
  // Not a constant: callers must ask again after a fiber switch.
  __asm__ volatile("" ::: "memory");
  return &string_buffer_;
}

XThread* ContextParam::CurrentXThread() const {
  return XThread::GetCurrentThread();
}

}  // namespace shim
}  // namespace kernel
}  // namespace xe
