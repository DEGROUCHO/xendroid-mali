/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2013 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_KERNEL_XAM_XAM_MODULE_H_
#define XENIA_KERNEL_XAM_XAM_MODULE_H_

#include <mutex>
#include <span>
#include <string>
#include <unordered_map>

#include "xenia/cpu/export_resolver.h"
#include "xenia/kernel/kernel_module.h"
#include "xenia/kernel/kernel_state.h"
#include "xenia/kernel/xam/xnet_startup_params.h"

namespace xe {
namespace kernel {
namespace xam {

class XamModule : public KernelModule {
 public:
  XamModule(Emulator* emulator, KernelState* kernel_state);
  virtual ~XamModule();

  static void RegisterExportTable(xe::cpu::ExportResolver* export_resolver);

  struct LoaderData {
    bool launch_data_present = false;
    std::string host_path;  // Full host path to next title to load
    std::string
        launch_path;  // Full guest path to next xex. might be default.xex

    uint32_t launch_flags = 0;
    std::vector<uint8_t> launch_data;
  };

  const LoaderData& loader_data() const { return loader_data_; }
  LoaderData& loader_data() { return loader_data_; }

  // XNetStartup, or WSAStartup with |wsa| and no |params|. Only the first
  // start since everything was cleaned up takes its parameters.
  void StartXNet(bool wsa, std::span<const uint8_t> params);
  // XNetCleanup, or WSACleanup with |wsa|.
  void CleanupXNet(bool wsa);
  StartupParams xnet_startup_params();

  // Blocks XNet hands the title for it to release.
  enum class XNetBlock { kQos, kDns };
  void AddXNetBlock(XNetBlock kind, uint32_t guest_address);
  // Forgets a block, false when the title got no block of |kind| there.
  bool RemoveXNetBlock(XNetBlock kind, uint32_t guest_address);

 private:
  LoaderData loader_data_;

  std::mutex xnet_mutex_;
  std::mutex xnet_blocks_mutex_;
  std::unordered_map<uint32_t, XNetBlock> xnet_blocks_;
  uint32_t xnet_starts_ = 0, wsa_starts_ = 0;
  StartupParams xnet_startup_params_ = NormalizeStartupParams({});
};

}  // namespace xam
}  // namespace kernel
}  // namespace xe

#endif  // XENIA_KERNEL_XAM_XAM_MODULE_H_
