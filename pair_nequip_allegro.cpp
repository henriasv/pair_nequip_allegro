/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://lammps.sandia.gov/, Sandia National Laboratories
   Steve Plimpton, sjplimp@sandia.gov

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

/* ----------------------------------------------------------------------
   Contributing author: Anders Johansson (Harvard)
------------------------------------------------------------------------- */

#include "atom.h"
#include "comm.h"
#include "domain.h"
#include "error.h"
#include "force.h"
#include "memory.h"
#include "neigh_list.h"
#include "neigh_request.h"
#include "neighbor.h"
#include "output.h"
#include "potential_file_reader.h"
#include "tokenizer.h"
#include "update.h"
#include <pair_nequip_allegro.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <numeric>
#include <filesystem>
#include <sstream>
#include <string>
#include <torch/csrc/jit/runtime/graph_executor.h>
#include <torch/library.h>
#include <torch/script.h>
#include <torch/torch.h>
#include <vector>

#include <mpi.h>

#include <dlfcn.h>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <unistd.h>

// Freezing is broken from C++ in <=1.10; so we've dropped support.
#if (TORCH_VERSION_MAJOR == 1 && TORCH_VERSION_MINOR <= 10)
#error "PyTorch version < 1.11 is not supported"
#endif

#ifdef NEQUIP_AOT_COMPILE
// torch 2.6 required for AOT Inductor
#if (TORCH_VERSION_MAJOR < 2 && TORCH_VERSION_MINOR <= 6)
#error "NEQUIP_AOT_COMPILE requires PyTorch >= 2.6"
#endif
#include <torch/csrc/inductor/aoti_package/model_package_loader.h>
#include <torch/csrc/inductor/aoti_runner/model_container_runner.h>
#endif

using namespace LAMMPS_NS;

// === Route 2b op bridge: thread-local active pair + global op registration ===
// Active pair for the current model call (per thread). The registered ops below use it to reach
// `Comm::forward_comm`/`reverse_comm`. Null => no LAMMPS comm context => identity (single rank,
// ASE, export tracing) -- which is exactly the behaviour the M3 `.pt2` was validated against.
thread_local LAMMPS_NS::NequIPGhostExchangeBridge *LAMMPS_NS::active_nequip_bridge = nullptr;

namespace {
// Per-layer feature halo: overwrite ghost rows of `[ntotal, F]` from their owning atoms. The
// active pair decides host-staged (plain CommBrick) vs device-resident (Kokkos CommKokkos).
torch::Tensor ghost_exchange_impl(const torch::Tensor &node_features) {
  auto *bridge = LAMMPS_NS::active_nequip_bridge;
  if (bridge == nullptr) return node_features.clone();    // identity: no comm context
  return bridge->forward_exchange_t(node_features);
}
// Transpose of the halo for the in-model autograd (force) pass: accumulate ghost-row grads onto
// owners and zero the ghost rows (the forward output's ghost rows don't depend on ghost inputs).
torch::Tensor ghost_exchange_reverse_impl(const torch::Tensor &grad_features) {
  auto *bridge = LAMMPS_NS::active_nequip_bridge;
  if (bridge == nullptr) return grad_features.clone();
  return bridge->reverse_exchange_t(grad_features);
}
}    // namespace

// Define the ops in the LAMMPS runtime process: the compiled `.pt2` looks them up by name in the
// dispatcher at run time. The nequip Python package defines the same schema in the *compile*
// process; those are separate processes, so there is no double-definition. Arg names/schema must
// match what the model was traced against (`node_features`, `grad_features`; functional).
TORCH_LIBRARY(nequip_lammps, m) {
  m.def("ghost_exchange(Tensor node_features) -> Tensor");
  m.def("ghost_exchange_reverse(Tensor grad_features) -> Tensor");
}
TORCH_LIBRARY_IMPL(nequip_lammps, CompositeExplicitAutograd, m) {
  m.impl("ghost_exchange", &ghost_exchange_impl);
  m.impl("ghost_exchange_reverse", &ghost_exchange_reverse_impl);
}

template <bool nequip_mode> PairNequIPAllegro<nequip_mode>::PairNequIPAllegro(LAMMPS *lmp) : Pair(lmp)
{
  restartinfo = 0;
  manybody_flag = 1;

  // Bounded DEFAULT sizing for the per-layer ghost-feature halo (Route 2b), refined in
  // `coeff()` once the model is known: exact width from the model's
  // `pair_nequip_feature_width` metadata stamp, or 0 for non-multirank models (this pair
  // then never initiates comm). LAMMPS sizes `buf_send`/`buf_recv` from
  // `max(comm_forward, comm_reverse)` at setup (after pair_coeff) and `forward_comm(this,
  // size)` does NOT grow them. The default only remains in force for older multirank
  // models compiled before the width stamp existed; `*_exchange()` hard-errors if a model
  // ever exceeds it (rather than silently overflowing the buffer and corrupting the heap).
  comm_forward = 2048;
  comm_reverse = 2048;

  if (comm->me == 0)
    std::cout << "NequIP/Allegro is using input precision " << typeid(inputtype).name()
              << " and output precision " << typeid(outputtype).name() << std::endl;
  ;

  // === set variables based on environment variables ===
  // debug mode
  if (const char *env_p = std::getenv("_NEQUIP_LOG_LEVEL")) {
    if (std::string(env_p) == "DEBUG") {
        std::cout << "Debug mode enabled, since _NEQUIP_LOG_LEVEL is set to DEBUG\n";
        debug_mode = 1;
    }
  }

  // NOTE: the single-rank restriction for `pair_nequip` is enforced in `init_style()`, not here:
  // whether the model is multi-rank-capable (declares `num_local_ghost_atoms`, enabling per-layer
  // ghost exchange) is only known after `coeff()` loads it. Multi-rank models lift the restriction.

  // === set device ===
  if (torch::cuda::is_available()) {
    int deviceidx = -1;
    if (comm->nprocs > 1) {
      MPI_Comm shmcomm;
      MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &shmcomm);
      int shmrank;
      MPI_Comm_rank(shmcomm, &shmrank);
      deviceidx = shmrank;
    }
    if (deviceidx >= 0) {
      int devicecount = torch::cuda::device_count();
      if (deviceidx >= devicecount) {
        if (devicecount == 1) {
          // Each rank sees one GPU: the launcher set CUDA_VISIBLE_DEVICES / ROCR_VISIBLE_DEVICES
          // per rank (srun --gpus-per-task=1, --gpu-bind, or a select_gpu wrapper as on LUMI).
          // Use it. (Ranks that share one visible GPU also end up here and share it, as
          // the KOKKOS and GPU packages allow.)
          deviceidx = 0;
        } else if (debug_mode) {
          // To allow testing multi-rank calls, we need to support multiple ranks with one GPU
          std::cerr << "WARNING (Allegro): my rank (" << deviceidx
                    << ") is bigger than the number of visible devices (" << devicecount
                    << "), wrapping around to use device " << deviceidx % devicecount
                    << " again!!!";
          deviceidx = deviceidx % devicecount;
        } else {
          // Otherwise, more ranks than GPUs is an error
          std::cerr << "ERROR (Allegro): my rank (" << deviceidx
                    << ") is bigger than the number of visible devices (" << devicecount << ")!!!";
          // error->one, not error->all: only the ranks beyond the device count get here, and
          // error->all waits for every rank, so it would hang instead of stopping.
          error->one(FLERR,
                     "pair_allegro: mismatch between number of ranks and number of available GPUs");
        }
      }
    }
    device = c10::Device(torch::kCUDA, deviceidx);
  } else {
    device = torch::kCPU;
  }
  if (debug_mode) std::cout << "NequIP/Allegro is using device " << device << "\n";
}

template <bool nequip_mode> PairNequIPAllegro<nequip_mode>::~PairNequIPAllegro()
{
  if (copymode) return;
  if (allocated) {
    memory->destroy(setflag);
    memory->destroy(cutsq);
    memory->destroy(cutoff_matrix);
  }
}

template <bool nequip_mode> void PairNequIPAllegro<nequip_mode>::init_style()
{
  if (atom->tag_enable == 0) error->all(FLERR, "Pair style Allegro requires atom IDs");

  if (nequip_mode && is_multirank) {
    // Multi-rank native pair_nequip (Route 2b). Local atoms' full neighbor lists already include
    // ghost neighbors, so REQ_GHOST is unnecessary; the per-layer halo of node features is handled
    // by the registered exchange ops via Comm. Newton must be on so LAMMPS reverse-communicates
    // the ghost forces (dE_owned/dx_ghost) home, exactly like the allegro path.
    neighbor->add_request(this, NeighConst::REQ_FULL);
    if (!force->newton_pair)
      error->all(FLERR, "multi-rank pair_style nequip requires newton pair on");
    return;
  }

  // Single-rank pair_nequip cannot be decomposed across ranks.
  if (nequip_mode && comm->nprocs > 1)
    error->all(FLERR,
               "pair_style nequip: this model is single-rank (it does not declare the "
               "`num_local_ghost_atoms` input), but you are running on {} MPI ranks. Re-compile "
               "it for multi-GPU:\n"
               "  nequip-compile <model>.nequip.zip <out>.nequip.pt2 --mode aotinductor "
               "--target pair_nequip --device cuda --modifiers enable_PairNequIPGhostExchange\n"
               "(append enable_OpenEquivariance for the OEQ kernels; a stale packaged model is "
               "auto-refreshed by nequip-compile). Otherwise run on a single MPI rank.",
               comm->nprocs);

  // Request a full neighbor list.
  if (lmp->kokkos) {
    neighbor->add_request(this, NeighConst::REQ_FULL);
  } else {
    // Non-kokkos needs ghost to avoid segfaults
    neighbor->add_request(this, NeighConst::REQ_FULL | NeighConst::REQ_GHOST);
  }

  if (!nequip_mode && force->newton_pair == 0) error->all(FLERR, "Pair style allegro requires newton pair on");
  if (nequip_mode && force->newton_pair) error->all(FLERR, "Pair style nequip requires newton pair off");
}

template <bool nequip_mode> double PairNequIPAllegro<nequip_mode>::init_one(int i, int j)
{
  return cutoff;
}

template <bool nequip_mode> void PairNequIPAllegro<nequip_mode>::allocate()
{
  allocated = 1;
  int n = atom->ntypes;

  memory->create(setflag, n + 1, n + 1, "pair:setflag");
  memory->create(cutsq, n + 1, n + 1, "pair:cutsq");
  memory->create(cutoff_matrix, n, n, "pair:cutoff_matrix");
}

template <bool nequip_mode> void PairNequIPAllegro<nequip_mode>::settings(int narg, char ** /*arg*/)
{
  // "allegro" should be the only word after "pair_style" in the input file.
  if (narg > 0) error->all(FLERR, "Illegal pair_style command, too many arguments");
}

// Minimal little-endian readers for the ZIP records below.
namespace {
inline uint32_t zip_rd_u16(const unsigned char *p)
{
  return uint32_t(p[0]) | (uint32_t(p[1]) << 8);
}
inline uint32_t zip_rd_u32(const unsigned char *p)
{
  return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) |
         (uint32_t(p[3]) << 24);
}
}    // namespace

template <bool nequip_mode>
std::vector<std::string>
PairNequIPAllegro<nequip_mode>::extract_embedded_op_libraries(const std::string &model_path)
{
  // `nequip-compile --target pair_nequip` embeds the custom-op shared libraries
  // (uncompressed/STORED) inside the `.nequip.pt2` zip under the
  // "nequip_custom_op_libs/" prefix, so the artifact is self-contained for this C++
  // consumer (which cannot `import` the Python library that would otherwise register
  // the ops). We parse the zip's central directory by hand (no external dependency;
  // we control the writer, so only STORED entries are expected), extract each such
  // `.so` to a temporary file, and return the paths for the caller to dlopen.
  // Best-effort: returns empty if the file is not a zip or carries no embedded libs
  // (the common, non-OEQ case).
  std::vector<std::string> extracted;

  std::ifstream f(model_path, std::ios::binary);
  if (!f) return extracted;

  // --- locate the End Of Central Directory (EOCD) record by scanning the tail ---
  f.seekg(0, std::ios::end);
  const std::streamoff file_size = f.tellg();
  if (file_size < 22) return extracted;
  const std::streamoff scan = std::min<std::streamoff>(file_size, 22 + 65535);
  std::vector<unsigned char> tail(static_cast<size_t>(scan));
  f.seekg(file_size - scan, std::ios::beg);
  f.read(reinterpret_cast<char *>(tail.data()), scan);
  if (!f) return extracted;

  std::streamoff eocd = -1;
  for (std::streamoff i = scan - 22; i >= 0; --i) {
    if (tail[i] == 0x50 && tail[i + 1] == 0x4b && tail[i + 2] == 0x05 && tail[i + 3] == 0x06) {
      eocd = i;
      break;
    }
  }
  if (eocd < 0) return extracted;

  const unsigned char *e = tail.data() + eocd;
  const uint32_t n_entries = zip_rd_u16(e + 10);
  const uint32_t cd_size = zip_rd_u32(e + 12);
  const uint32_t cd_off = zip_rd_u32(e + 16);
  if (cd_size == 0) return extracted;

  // --- read the central directory ---
  std::vector<unsigned char> cd(cd_size);
  f.seekg(cd_off, std::ios::beg);
  f.read(reinterpret_cast<char *>(cd.data()), cd_size);
  if (!f) return extracted;

  const std::string prefix = "nequip_custom_op_libs/";
  std::filesystem::path tmp_dir;    // created lazily on first hit

  size_t pos = 0;
  for (uint32_t k = 0; k < n_entries && pos + 46 <= cd.size(); ++k) {
    const unsigned char *c = cd.data() + pos;
    if (!(c[0] == 0x50 && c[1] == 0x4b && c[2] == 0x01 && c[3] == 0x02)) break;
    const uint32_t method = zip_rd_u16(c + 10);
    const uint32_t comp_size = zip_rd_u32(c + 20);
    const uint32_t name_len = zip_rd_u16(c + 28);
    const uint32_t extra_len = zip_rd_u16(c + 30);
    const uint32_t comment_len = zip_rd_u16(c + 32);
    const uint32_t lh_off = zip_rd_u32(c + 42);
    const std::string name(reinterpret_cast<const char *>(c + 46), name_len);
    pos += 46 + name_len + extra_len + comment_len;

    if (name.size() <= prefix.size() || name.compare(0, prefix.size(), prefix) != 0) continue;
    if (name.size() < 3 || name.compare(name.size() - 3, 3, ".so") != 0) continue;
    if (method != 0) {
      if (comm->me == 0)
        std::cerr << "NequIP/Allegro: embedded op library '" << name << "' is compressed "
                  << "(method " << method << "); skipping (expected STORED).\n";
      continue;
    }

    // --- read the local file header to find where the data begins ---
    unsigned char lh[30];
    f.seekg(lh_off, std::ios::beg);
    f.read(reinterpret_cast<char *>(lh), 30);
    if (!f || !(lh[0] == 0x50 && lh[1] == 0x4b && lh[2] == 0x03 && lh[3] == 0x04)) continue;
    const uint32_t lh_name_len = zip_rd_u16(lh + 26);
    const uint32_t lh_extra_len = zip_rd_u16(lh + 28);
    const std::streamoff data_off =
        std::streamoff(lh_off) + 30 + lh_name_len + lh_extra_len;

    std::vector<char> data(comp_size);
    f.seekg(data_off, std::ios::beg);
    f.read(data.data(), comp_size);
    if (!f) continue;

    if (tmp_dir.empty()) {
      tmp_dir = std::filesystem::temp_directory_path() /
                ("nequip_oplibs_" + std::to_string(static_cast<long>(::getpid())));
      std::error_code ec;
      std::filesystem::create_directories(tmp_dir, ec);
    }
    const std::filesystem::path out = tmp_dir / std::filesystem::path(name).filename();
    std::ofstream of(out, std::ios::binary | std::ios::trunc);
    of.write(data.data(), comp_size);
    of.close();
    if (of) extracted.push_back(out.string());
  }

  return extracted;
}

template <bool nequip_mode>
void PairNequIPAllegro<nequip_mode>::load_extra_op_libraries(const std::string &model_path)
{
  // Compiled models may call custom Torch operators provided by separate shared
  // libraries (e.g. OpenEquivariance's `libtorch_tp_jit.so`). In Python these ops are
  // registered as a side effect of `import openequivariance`; in this standalone C++
  // process nothing imports them, so we must dlopen them (RTLD_GLOBAL runs their
  // `TORCH_LIBRARY` registrars) BEFORE loading the model, otherwise the load aborts
  // with e.g. "Could not find schema for libtorch_tp_jit::jit_conv_forward".
  // Library paths are collected from, in order:
  //   1. libraries embedded in the model's `.nequip.pt2` by `nequip-compile` (the
  //      self-contained default; extracted to temp files just-in-time),
  //   2. a sidecar file "<model_path>.oplibs" (one path per line; blank lines and '#'
  //      comments ignored; relative paths are resolved against the model's directory
  //      so the model+lib stay portable together),
  //   3. the env var NEQUIP_OP_LIBRARIES (colon-separated paths), an explicit override.
  std::vector<std::string> libs = extract_embedded_op_libraries(model_path);

  const std::filesystem::path model_dir = std::filesystem::path(model_path).parent_path();
  std::ifstream sidecar(model_path + ".oplibs");
  if (sidecar) {
    std::string line;
    while (std::getline(sidecar, line)) {
      const auto b = line.find_first_not_of(" \t\r\n");
      if (b == std::string::npos) continue;
      const auto e = line.find_last_not_of(" \t\r\n");
      line = line.substr(b, e - b + 1);
      if (line.empty() || line[0] == '#') continue;
      std::filesystem::path p(line);
      libs.push_back((p.is_relative() ? (model_dir / p) : p).string());
    }
  }

  if (const char *env_p = std::getenv("NEQUIP_OP_LIBRARIES")) {
    std::stringstream ss(env_p);
    std::string item;
    while (std::getline(ss, item, ':'))
      if (!item.empty()) libs.push_back(item);
  }

  for (const std::string &lib : libs) {
    if (comm->me == 0) std::cout << "NequIP/Allegro: loading custom op library " << lib << "\n";
    if (dlopen(lib.c_str(), RTLD_NOW | RTLD_GLOBAL) == nullptr) {
      const char *de = dlerror();
      error->all(FLERR, "NequIP/Allegro: failed to dlopen custom op library '" + lib +
                            "': " + (de ? de : "unknown error"));
    }
  }
}

template <bool nequip_mode> void PairNequIPAllegro<nequip_mode>::coeff(int narg, char **arg)
{
  if (!allocated) allocate();

  int ntypes = atom->ntypes;

  for (int i = 1; i <= ntypes; i++)
    for (int j = i; j <= ntypes; j++) setflag[i][j] = 0;

  // === parse arg ===
  // should be exactly 3 arguments following "pair_coeff" in the input file.
  if (narg != (3 + ntypes)) {
    error->all(FLERR,
	        "Incorrect args for pair coefficients, should be * * <model>.nequip.pth/pt2 <type1> <type2> ... <typen>");
  }

  // Ensure I,J args are "* *".
  if (strcmp(arg[0], "*") != 0 || strcmp(arg[1], "*") != 0)
    error->all(FLERR, "Incorrect args for pair coefficients");

  // set model path
  model_path = std::string(arg[2]);
  // condition `use_aot` on extension `.nequip.pth` vs `.nequip.pt2`
  std::string ts_ext = ".nequip.pth";
  std::string aot_ext = ".nequip.pt2";
  if (model_path.size() >= ts_ext.size() && model_path.compare(model_path.size() - ts_ext.size(), ts_ext.size(), ts_ext) == 0) {
    use_aot = false;
  } else if (model_path.size() >= aot_ext.size() && model_path.compare(model_path.size() - aot_ext.size(), aot_ext.size(), aot_ext) == 0) {
	use_aot = true;
  }
  else {
    throw std::runtime_error("Only accepts model paths with extension `.nequip.pth` or `.nequip.pt2`, but found" + model_path);
  }

  // pair_style nequip/allegro cannot be re-initialized within one LAMMPS
  // process: a 2nd compiled-model (AOTInductor) load re-enters process-global
  // Torch + custom-op (OEQ) state that does not re-initialize cleanly and
  // segfaults. Trip cleanly on the 2nd load (e.g. after `clear`) instead of
  // crashing. The flag is process-scoped (static) and never reset, because the
  // obstruction is process-global Torch state that outlives the pair object.
  if (use_aot) {
    static bool aot_model_loaded_in_process = false;
    if (aot_model_loaded_in_process)
      error->all(FLERR,
        "pair_style nequip/allegro cannot be re-initialized within a single "
        "LAMMPS process. This is a second compiled-model (AOTInductor) load in "
        "this process -- most often triggered by 'clear', or by issuing "
        "'pair_style nequip' a second time. The AOTInductor model and its "
        "registered Torch custom ops are process-global and do not "
        "re-initialize cleanly. What to do instead:\n"
        "  * Many configurations, one model: keep the SAME pair_style/"
        "pair_coeff and change the system in place (change_box, displace_atoms, "
        "set, then 'run 0'), or use 'rerun' over a trajectory -- no 'clear' "
        "needed; any number of 'run' commands is supported. (A scripted EOS is "
        "a box-scaling loop with one model, not clear/read_data per point.)\n"
        "  * Genuinely independent setups: run each in its own LAMMPS "
        "invocation (one process per setup).");
    aot_model_loaded_in_process = true;
  }

  // Load any custom Torch op libraries the compiled model depends on (e.g. OEQ's
  // libtorch_tp_jit.so) BEFORE loading the model, so their operators are registered.
  load_extra_op_libraries(model_path);

  // set up metadata dict
  std::unordered_map<std::string, std::string> metadata;

  // load model and metadata depending on torchscript vs aot
  if (comm->me == 0) std::cout << "NequIP/Allegro: Loading model from " << model_path << "\n";
  if (!use_aot) {
    metadata = {
	  {"r_max", ""},
	  {"per_edge_type_cutoff", ""},
	  {"type_names", ""},
	  {"num_types", ""},
	  {"allow_tf32", ""}
    };
    // === TorchScript ===
    torchscript_model = torch::jit::load(model_path, device, metadata);
    // TODO:  Python will do this, but we probably should still do it here?
	torchscript_model.eval();
    // TODO : think about whether to move freezing into Python in nequip-compile
    // If the model is not already frozen, we should freeze it:
    // This is the check used by PyTorch: https://github.com/pytorch/pytorch/blob/master/torch/csrc/jit/api/module.cpp#L476
    if (torchscript_model.hasattr("training")) {
      // TODO (general):  use LAMMPS logging tools more consistently?
      if (comm->me == 0) std::cout << "NequIP/Allegro: Freezing TorchScript model...\n";
      torchscript_model = torch::jit::freeze(torchscript_model);
    }
  } else {
#ifndef NEQUIP_AOT_COMPILE
    throw std::runtime_error("AOT Inductor compiled model (`.nequip.pt2` extension) found but pair style not compiled with `NEQUIP_AOT_COMPILE`");
#else
    // === AOT ===
    // Pin the model (incl. its constant weights) to THIS rank's GPU. The loader places constants
    // on `device_index` at construction; default (-1) = current device = cuda:0 for every rank,
    // which on a multi-GPU run leaves rank r's weights on cuda:0 while its inputs are on cuda:r
    // -> cross-device memory fault. Passing device.index() loads them on cuda:r directly.
    aot_model = std::make_unique<torch::inductor::AOTIModelPackageLoader>(
        model_path, "model", /*run_single_threaded=*/false, /*num_runners=*/1,
        /*device_index=*/device.is_cuda() ? device.index() : -1);
    metadata = aot_model->get_metadata();

    // set up input and output order
    // Check if the model specifies its own input/output order
    if (metadata.find("nequip_aoti_inputs") != metadata.end()){ //After moving to C++20, this can use a .contains("nequip_aoti_inputs") instead.
      auto split_metadata_string = [](const std::string &metadata_string) {
          std::istringstream iss(metadata_string);
          std::vector<std::string> out;
          for (std::string tok; iss >> tok; ) out.push_back(tok);
          return out;
        };
      
      model_input_order = split_metadata_string(metadata["nequip_aoti_inputs"]);
      model_output_order = split_metadata_string(metadata["nequip_aoti_outputs"]);
    } else { //Default input fields
      model_input_order = {"pos", "edge_index", "atom_types"};
      if (nequip_mode) {
        std::vector<std::string> additional_items = {"cell", "edge_cell_shift"};
        model_input_order.insert(model_input_order.end(), additional_items.begin(), additional_items.end());
      }
      //Default output fields
      model_output_order = {"atomic_energy", "forces", "virial"};
    }

    // multi-rank native pair_nequip: the model declares `num_local_ghost_atoms` as an input, which
    // signals the per-layer ghost-exchange path (this pair installs the real exchange ops).
    is_multirank = std::find(model_input_order.begin(), model_input_order.end(),
                             std::string("num_local_ghost_atoms")) != model_input_order.end();
    // Cross-check against the `pair_nequip_multirank` stamp `nequip-compile` writes (newer
    // models only). A present-but-disagreeing stamp means the model was compiled/packaged
    // inconsistently (e.g. the modifier was requested but the input got stripped) -- surface it
    // rather than silently trusting one signal. Absent stamp (older model) => no warning.
    {
      auto it = metadata.find("pair_nequip_multirank");
      if (it != metadata.end() && (it->second == "1") != is_multirank && comm->me == 0)
        std::cerr << "WARNING (NequIP): model metadata pair_nequip_multirank=" << it->second
                  << " disagrees with its declared inputs ("
                  << (is_multirank ? "multi-rank" : "single-rank")
                  << "); trusting the inputs. Re-compile the model to resolve.\n";
    }
    if (is_multirank && comm->me == 0)
      std::cout << "NequIP: multi-rank model detected -- per-layer ghost exchange enabled\n";
#endif
  }

  // === exact comm sizing (refines the constructor's bounded default) ===
  // This runs before LAMMPS allocates the comm buffers (Comm sizes them from
  // comm_forward/comm_reverse at setup, after all pair_coeff commands), so the values set
  // here are the ones that stick.
  if (is_multirank) {
    // `nequip-compile` stamps the widest per-node feature width (doubles/atom) that the
    // per-layer ghost exchange will move. Present => size the buffers exactly; absent
    // (older multirank model) => keep the constructor's bounded default, guarded by the
    // hard-error in `*_exchange_t` if a model ever exceeds it.
    auto itw = metadata.find("pair_nequip_feature_width");
    if (itw != metadata.end()) {
      const int w = std::atoi(itw->second.c_str());
      if (w > 0) {
        comm_forward = w;
        comm_reverse = w;
        if (comm->me == 0)
          std::cout << "NequIP: comm buffers sized exactly for the per-layer feature width ("
                    << w << " doubles/atom)\n";
      }
    }
  } else {
    // Not a multi-rank model: this pair never initiates forward/reverse comm, so restore
    // the upstream default (no per-atom comm buffer contribution from this pair).
    comm_forward = 0;
    comm_reverse = 0;
  }

  // === process metadata information ===
  if (debug_mode) {
    std::cout << "NequIP/Allegro: Information from model: " << metadata.size() << " key-value pairs\n";
    for (const auto &n : metadata) {
      std::cout << "Key:[" << n.first << "] Value:[" << n.second << "]\n";
    }
  }

  if (!use_aot) {
    // TorchScript -- hardcode DYNAMIC, 10 (same is true on Python side)
    torch::jit::FusionStrategy strategy = {{torch::jit::FusionBehavior::DYNAMIC, 10}};
    torch::jit::setFusionStrategy(strategy);
  }

  // TODO: should TF32 be set before loading the model? does it matter?
  // set whether to allow TF32 -- it gets saved as "0" or "1"
  bool allow_tf32 = std::stoi(metadata["allow_tf32"]);
  // see https://pytorch.org/docs/stable/notes/cuda.html
  at::globalContext().setAllowTF32CuBLAS(allow_tf32);
  at::globalContext().setAllowTF32CuDNN(allow_tf32);

  cutoff = std::stod(metadata["r_max"]);

  type_mapper.resize(ntypes, -1);
  std::stringstream ss;
  int num_model_types = std::stod(metadata["num_types"]);
  ss << metadata["type_names"];
  if (comm->me == 0)
    std::cout << "Type mapping:"
              << "\n";
  if (comm->me == 0)
    std::cout << "NequIP/Allegro type | NequIP/Allegro name | LAMMPS type | LAMMPS name"
              << "\n";
  for (int i = 0; i < num_model_types; i++) {
    std::string ele;
    ss >> ele;
    for (int itype = 1; itype <= ntypes; itype++) {
      if (ele.compare(arg[itype + 3 - 1]) == 0) {
        type_mapper[itype - 1] = i;
        if (comm->me == 0)
          std::cout << i << " | " << ele << " | " << itype << " | " << arg[itype + 3 - 1] << "\n";
      }
    }
  }

  // set setflag i,j for type pairs where both are mapped to elements
  for (int i = 1; i <= ntypes; i++) {
    for (int j = i; j <= ntypes; j++) {
      if ((type_mapper[i - 1] >= 0) && (type_mapper[j - 1] >= 0)) { setflag[i][j] = 1; }
    }
  }

  if (!metadata["per_edge_type_cutoff"].empty()) {
    std::stringstream matrix_string;
    matrix_string << metadata["per_edge_type_cutoff"];
    std::vector<int> reverse_type_mapper(num_model_types, -1);

    for (int i = 0; i < ntypes; i++) { reverse_type_mapper[type_mapper[i]] = i; }

    for (int i = 0; i < num_model_types; i++) {
      for (int j = 0; j < num_model_types; j++) {
        double cutij;
        matrix_string >> cutij;
        if (reverse_type_mapper[i] >= 0 && reverse_type_mapper[j] >= 0) {
          if (comm->me == 0) {
            printf("%s %s si=%d sj=%d ti=%d tj=%d cut=%.2f\n", arg[reverse_type_mapper[i] + 3],
                   arg[reverse_type_mapper[j] + 3], i, j, reverse_type_mapper[i],
                   reverse_type_mapper[j], cutij);
          }
          cutoff_matrix[reverse_type_mapper[i]][reverse_type_mapper[j]] = cutij;
        }
      }
    }
  } else {
    for (int i = 0; i < ntypes; i++) {
      for (int j = 0; j < ntypes; j++) { cutoff_matrix[i][j] = cutoff; }
    }
  }

}

// Force and energy computation
template <bool nequip_mode> void PairNequIPAllegro<nequip_mode>::compute(int eflag, int vflag)
{
  ev_init(eflag, vflag);

  // Atom forces
  double **f = atom->f;

  int inum = list->inum;
  if (inum==0) return;

  // Number of ghost atoms
  int nghost = list->gnum;
  // Total number of atoms
  int ntotal = inum + nghost;

  // Mapping from neigh list ordering to x/f ordering
  // (in case we want to support pair_coeff other than * * in the future)
  int *ilist = list->ilist;

  // create input to model (positions etc)
  auto input = preprocess();
  // For multi-rank models the per-layer ghost-exchange ops (called from inside the compiled
  // model) reach this pair's Comm through the thread-local bridge; arm it for the model call.
  if (is_multirank) active_nequip_bridge = this;
  // evaluate model
  auto output = call(input);
  if (is_multirank) active_nequip_bridge = nullptr;
  if (debug_mode && comm->me == 0) {
    std::cout << "NequIP/Allegro: Model outputs:";
    for (const auto &elem : output) {
      std::cout << " " << elem.key() << elem.value().sizes();
    }
    std::cout << "\n";
  }

  // extract forces and energies as CPU tensors
  torch::Tensor forces_tensor = output.at("forces").cpu();
  auto forces = forces_tensor.accessor<outputtype, 2>();

  torch::Tensor atomic_energy_tensor = output.at("atomic_energy").cpu();
  auto atomic_energies = atomic_energy_tensor.accessor<outputtype, 2>();
  outputtype atomic_energy_sum = atomic_energy_tensor.sum().data_ptr<outputtype>()[0];

  // store forces and energy
  // energy = sum of local atomic energies to avoid energy shift issues for ghost atoms
  // NequIP only produces forces on local atoms,
  // Allegro also on ghost atoms, these are reverse communicated w/Newton
  eng_vdwl = 0.0;
  if (is_multirank) {
    // Forces are in atom-index order (preprocess_multirank built pos that way). Ghost forces
    // (dE_owned/dx_ghost) go home via LAMMPS' newton reverse_comm of atom->f after compute().
    // The model's atomic_energy is already owned-masked, but we still sum over local atoms only.
    int nl = atom->nlocal;
    int nt = nl + atom->nghost;
#pragma omp parallel for reduction(+ : eng_vdwl)
    for (int i = 0; i < nt; i++) {
      f[i][0] += forces[i][0];
      f[i][1] += forces[i][1];
      f[i][2] += forces[i][2];
      if (i < nl) {
        if (eflag_atom) eatom[i] = atomic_energies[i][0];
        eng_vdwl += atomic_energies[i][0];
      }
    }
  } else {
    int nforces = nequip_mode ? inum : ntotal;
#pragma omp parallel for reduction(+ : eng_vdwl)
    for (int ii = 0; ii < nforces; ii++) {
      int i = ilist[ii];

      f[i][0] += forces[i][0];
      f[i][1] += forces[i][1];
      f[i][2] += forces[i][2];
      if (eflag_atom && ii < inum) eatom[i] = atomic_energies[i][0];
      if (ii < inum) eng_vdwl += atomic_energies[i][0];
    }
  }

  if (vflag) {
    torch::Tensor v_tensor = output.at("virial").cpu();
    auto v = v_tensor.accessor<outputtype, 3>();
    // Convert from 3x3 symmetric tensor format, which NequIP outputs, to the flattened form LAMMPS expects
    // First [0] index on v is batch
    virial[0] = v[0][0][0];
    virial[1] = v[0][1][1];
    virial[2] = v[0][2][2];
    virial[3] = v[0][0][1];
    virial[4] = v[0][0][2];
    virial[5] = v[0][1][2];
  }
  if (vflag_atom) { error->all(FLERR, "Pair styles nequip and allegro do not support per-atom virial"); }

  if (debug_mode && 2<1) {
    std::cout << "ALLEGRO CUSTOM OUTPUT" << std::endl;
    for (const auto &elem : output) {
      std::cout << elem.key() << "\n" << elem.value() << std::endl;
    }
  }

  for (const std::string &output_name : custom_output_names) {
    if (!output.contains(output_name)) error->all(FLERR, "missing {}", output_name);
    custom_output.insert_or_assign(output_name, output.at(output_name).detach());
  }
}

template <bool nequip_mode> c10::Dict<std::string, torch::Tensor> PairNequIPAllegro<nequip_mode>::call(c10::Dict<std::string, torch::Tensor> input) {
  // This function takes an "AtomicDataDict", calls the model, and returns an "AtomicDataDict"
  // Note that this function does NOT deal with devices, it assumes `input` is already on the right device and returns whatever device the model returns.
  // Moving to device is the responsibility of the calling code, since what device the original tensors are on varies between Kokkos and non-Kokkos anyway.

  // Pin the active accelerator to this rank's device for the whole model call. The AOTInductor
  // model launches kernels on the *current* device; on a multi-GPU run rank r's inputs live on
  // cuda:r, so without this the kernels can launch on cuda:0 and fault on cross-device memory.
  c10::OptionalDeviceGuard _device_guard;
  if (device.is_cuda() && device.index() >= 0) _device_guard.reset_device(device);

  // call the model depending on compilation mode
  c10::Dict<std::string, torch::Tensor> output;

  if (!use_aot) {
    // === TorchScript ===
    std::vector<torch::IValue> input_vector(1, input);

    // can't just do
    // ```output = model.forward(input_vector).toGenericDict();```
    // because of type mismatch, i.e.
    // ```: c10::Dict<std::string, at::Tensor> = c10::Dict<c10::IValue, c10::IValue>```
    auto generic_output = torchscript_model.forward(input_vector).toGenericDict();
    for (const auto& item : generic_output) {
      std::string key = item.key().toStringRef();
      torch::Tensor value = item.value().toTensor();
      output.insert(key, value);
    }
  } else {
#ifndef NEQUIP_AOT_COMPILE	  
	// should have errored out at load time in `coeff` but have error code here just in case
    throw std::runtime_error("AOT Inductor compiled model (`.nequip.pt2` extension) found but pair style not compiled with `NEQUIP_AOT_COMPILE`");
#else
    // === AOT ===
    // `input` dict -> `input_vector` according to `model_input_order`
    std::vector<torch::Tensor> input_vector;
    for (const std::string &input_field : model_input_order) {
      input_vector.push_back(input.at(input_field));
    }
    // run the model
    // TODO: do we need to run with cuda stream and get the cuda stream from Kokkos??
	// see https://github.com/pytorch/pytorch/blob/39ede99a33b0631330a3966e567d3c07d93aca17/torch/csrc/inductor/aoti_runner/model_container_runner.h#L27
	std::vector<torch::Tensor> output_vector = aot_model->run(input_vector);
    // `output_vector` -> `output` dict according to `model_output_order`
    std::vector<torch::Tensor>::iterator tensor_it = output_vector.begin();
    for (const std::string& key : model_output_order) {
      output.insert(key, *tensor_it++);
    }
#endif
  }
  return output;
}


template <bool nequip_mode> c10::Dict<std::string, torch::Tensor> PairNequIPAllegro<nequip_mode>::preprocess_multirank() {
  // === multi-rank native pair_nequip input build (Route 2b) ===
  // Everything is indexed in ATOM order (0..nlocal-1 local, nlocal..ntotal-1 ghost) so the row
  // order matches what Comm::forward_comm/reverse_comm expect during the per-layer exchange.
  double **x = atom->x;
  int *type = atom->type;
  int nlocal = atom->nlocal;
  int ntotal = nlocal + atom->nghost;    // comm ntotal -- ALL ghosts, matches the halo

  int inum = list->inum;                  // == nlocal (REQ_FULL, no ghost lists)
  int *ilist = list->ilist;
  int *numneigh = list->numneigh;
  int **firstneigh = list->firstneigh;

  // count edges -- from local atoms only; neighbors j may be ghosts (real indices)
  int nedges = 0;
  std::vector<int> neigh_per_atom(inum, 0);
#pragma omp parallel for reduction(+ : nedges)
  for (int ii = 0; ii < inum; ii++) {
    int i = ilist[ii];
    int jnum = numneigh[i];
    int *jlist = firstneigh[i];
    for (int jj = 0; jj < jnum; jj++) {
      int j = jlist[jj] & NEIGHMASK;
      double dx = x[i][0] - x[j][0];
      double dy = x[i][1] - x[j][1];
      double dz = x[i][2] - x[j][2];
      double rsq = dx * dx + dy * dy + dz * dz;
      double cutij = cutoff_matrix[type[i] - 1][type[j] - 1];
      if (rsq <= cutij * cutij) { neigh_per_atom[ii]++; nedges++; }
    }
  }
  std::vector<int> cumsum_neigh_per_atom(inum, 0);
  for (int ii = 1; ii < inum; ii++)
    cumsum_neigh_per_atom[ii] = cumsum_neigh_per_atom[ii - 1] + neigh_per_atom[ii - 1];

  torch::Tensor pos_tensor = torch::zeros({ntotal, 3}, torch::TensorOptions().dtype(inputtorchtype));
  torch::Tensor types_tensor = torch::zeros({ntotal}, torch::TensorOptions().dtype(torch::kInt64));
  torch::Tensor edges_tensor = torch::zeros({2, nedges}, torch::TensorOptions().dtype(torch::kInt64));
  // ghost positions are real => no periodic reconstruction => edge_cell_shift is identically zero
  torch::Tensor shift_tensor = torch::zeros({nedges, 3}, torch::TensorOptions().dtype(inputtorchtype));
  auto pos = pos_tensor.accessor<inputtype, 2>();
  auto types = types_tensor.accessor<long, 1>();
  auto edges = edges_tensor.accessor<long, 2>();

  // positions + types for ALL atoms (owned + ghost), real coordinates
#pragma omp parallel for
  for (int i = 0; i < ntotal; i++) {
    pos[i][0] = x[i][0];
    pos[i][1] = x[i][1];
    pos[i][2] = x[i][2];
    types[i] = type_mapper[type[i] - 1];
  }

  // edges: local atom i (dst) <- real neighbor j (src), no remap
#pragma omp parallel for
  for (int ii = 0; ii < inum; ii++) {
    int i = ilist[ii];
    int jnum = numneigh[i];
    int *jlist = firstneigh[i];
    int edge_counter = cumsum_neigh_per_atom[ii];
    for (int jj = 0; jj < jnum; jj++) {
      int j = jlist[jj] & NEIGHMASK;
      double dx = x[i][0] - x[j][0];
      double dy = x[i][1] - x[j][1];
      double dz = x[i][2] - x[j][2];
      double rsq = dx * dx + dy * dy + dz * dz;
      double cutij = cutoff_matrix[type[i] - 1][type[j] - 1];
      if (rsq > cutij * cutij) continue;
      edges[0][edge_counter] = i;    // dst = local owner
      edges[1][edge_counter] = j;    // src = real neighbor (ghost ok)
      edge_counter++;
    }
  }

  torch::Tensor cell_tensor = get_cell().unsqueeze(0);
  torch::Tensor nlg_tensor = torch::tensor(
      {static_cast<int64_t>(nlocal), static_cast<int64_t>(atom->nghost)},
      torch::TensorOptions().dtype(torch::kInt64));
  // truncate-to-nlocal marker: a `(nlocal,)` tensor whose ONLY role is to carry the owned
  // count as the model's backed `nlocal` dynamic dim (contents irrelevant). The model slices
  // every per-node op to `marker.shape[0]`.
  torch::Tensor marker_tensor =
      torch::zeros({static_cast<int64_t>(nlocal)}, torch::TensorOptions().dtype(torch::kInt64));

  c10::Dict<std::string, torch::Tensor> input;
  input.insert("pos", pos_tensor.to(device));
  input.insert("edge_index", edges_tensor.to(device));
  input.insert("atom_types", types_tensor.to(device));
  input.insert("cell", cell_tensor.to(device));
  input.insert("edge_cell_shift", shift_tensor.to(device));
  input.insert("num_local_ghost_atoms", nlg_tensor.to(device));
  input.insert("num_local_nodes_marker", marker_tensor.to(device));
  return input;
}

template <bool nequip_mode> c10::Dict<std::string, torch::Tensor> PairNequIPAllegro<nequip_mode>::preprocess() {
  if (is_multirank) return preprocess_multirank();
  // Atom positions, including ghost atoms
  double **x = atom->x;
  // Atom IDs, unique, reproducible, the "real" indices
  // Probably 1-based
  tagint *tag = atom->tag;
  // Atom types, 1-based
  int *type = atom->type;
  // Number of local/real atoms
  int nlocal = atom->nlocal;

  // Number of local/real atoms
  int inum = list->inum;
  assert(inum == nlocal);    // This should be true, if my understanding is correct
  // Number of ghost atoms
  int nghost = list->gnum;
  // Total number of atoms
  int ntotal = inum + nghost;
  // Mapping from neigh list ordering to x/f ordering
  int *ilist = list->ilist;
  // Number of neighbors per atom
  int *numneigh = list->numneigh;
  // Neighbor list per atom
  int **firstneigh = list->firstneigh;

  // Total number of bonds (sum of number of neighbors)
  int nedges = 0;

  // Number of bonds per atom
  std::vector<int> neigh_per_atom(nlocal, 0);

#pragma omp parallel for reduction(+ : nedges)
  for (int ii = 0; ii < nlocal; ii++) {
    int i = ilist[ii];

    int jnum = numneigh[i];
    int *jlist = firstneigh[i];
    for (int jj = 0; jj < jnum; jj++) {
      int j = jlist[jj];
      j &= NEIGHMASK;

      double dx = x[i][0] - x[j][0];
      double dy = x[i][1] - x[j][1];
      double dz = x[i][2] - x[j][2];

      double rsq = dx * dx + dy * dy + dz * dz;

      double cutij =
          cutoff_matrix[type[i] - 1]
                       [type[j] - 1];
      if (rsq <= cutij * cutij) {
        neigh_per_atom[ii]++;
        nedges++;
      }
    }
  }

  // Cumulative sum of neighbors, for knowing where to fill in the edges tensor
  std::vector<int> cumsum_neigh_per_atom(nlocal);

  for (int ii = 1; ii < nlocal; ii++) {
    cumsum_neigh_per_atom[ii] = cumsum_neigh_per_atom[ii - 1] + neigh_per_atom[ii - 1];
  }

  // NequIP only needs positions and types of local atoms,
  // Allegro also needs ghost atom info

  torch::Tensor pos_tensor =
      torch::zeros({nequip_mode ? inum : ntotal, 3}, torch::TensorOptions().dtype(inputtorchtype));
  torch::Tensor edges_tensor =
      torch::zeros({2, nedges}, torch::TensorOptions().dtype(torch::kInt64));
  torch::Tensor ij2type_tensor =
      torch::zeros({nequip_mode ? inum : ntotal}, torch::TensorOptions().dtype(torch::kInt64));

  auto pos = pos_tensor.accessor<inputtype, 2>();
  auto edges = edges_tensor.accessor<long, 2>();
  auto ij2type = ij2type_tensor.accessor<long, 1>();

  std::vector<int> tag2i(nequip_mode ? inum+1 : 0);
  torch::Tensor cell_tensor, cell_inv_tensor;
  torch::Tensor edge_cell_shifts_tensor;
  inputtype* edge_cell_shifts, *cell_inv;
  inputtype periodic_shift[3];
  if (nequip_mode) {
    // cell for NequIP
    cell_tensor = get_cell();
    cell_inv_tensor = cell_tensor.inverse().transpose(0,1);
    cell_inv = cell_inv_tensor.data_ptr<inputtype>();

    // edge cell shifts for NequIP;
    // the integer number of lattice vectors to add to x[j]-x[i]
    // for each edge
    // (note: x[j] and x[i] always within box, local atoms)
    edge_cell_shifts_tensor = torch::zeros({nedges,3}, torch::TensorOptions().dtype(inputtorchtype));
    edge_cell_shifts = edge_cell_shifts_tensor.data_ptr<inputtype>();

    // get tag mapping for NequIP
    // note: from 1 to nlocal (inclusive) since tags are 1-based
    get_tag2i(tag2i);
  }

  // Loop over atoms and neighbors,
  // store edges and _cell_shifts
  // ii follows the order of the neighbor lists,
  // i follows the order of x, f, etc.
  if (debug_mode) {
    if (nequip_mode) printf("NEQUIP edges: i j xi[:] xj[:] cell_shift[:] rij\n");
    else printf("Allegro edges: i j rij\n");
  }
#pragma omp parallel for if(!debug_mode)
  for (int ii = 0; ii < ntotal; ii++) {
    int i = ilist[ii];
    int itag = tag[i];
    int itype = type[i];

    if (!nequip_mode || ii<inum) {
      pos[i][0] = x[i][0];
      pos[i][1] = x[i][1];
      pos[i][2] = x[i][2];
      ij2type[i] = type_mapper[itype - 1];
    }

    if (ii >= nlocal) { continue; }

    int jnum = numneigh[i];
    int *jlist = firstneigh[i];

    int edge_counter = cumsum_neigh_per_atom[ii];
    for (int jj = 0; jj < jnum; jj++) {
      int j = jlist[jj];
      j &= NEIGHMASK;
      int jtag = tag[j];
      int jtype = type[j];

      double dx = x[i][0] - x[j][0];
      double dy = x[i][1] - x[j][1];
      double dz = x[i][2] - x[j][2];

      double rsq = dx * dx + dy * dy + dz * dz;

      double cutij =
          cutoff_matrix[itype - 1][jtype - 1];
      if (rsq > cutij * cutij) { continue; }

      edges[0][edge_counter] = i;
      edges[1][edge_counter] = nequip_mode ? tag2i[jtag] : j; // remap to local for NequIP

      // compute cell shift for NequIP as matrix product of inverse cell matrix
      // and edge vector
      inputtype *e_vec = &edge_cell_shifts[3*edge_counter];
      if constexpr (nequip_mode) {
        for (int d = 0; d < 3; d++)
          periodic_shift[d] = x[j][d] - x[tag2i[jtag]][d];

        // edge_cell_shift[e] = round(cell_inv.matmul(periodic_shift))
        for (int d = 0; d < 3; d++) {
          inputtype tmp = 0;
          for (int k = 0; k < 3; k++)
            tmp += cell_inv[3*d+k] * periodic_shift[k];

          e_vec[d] = std::round(tmp);
        }
      }
      if (debug_mode) {
        if (nequip_mode)
          printf("%d %d %.10g %.10g %.10g %.10g %.10g %.10g %.10g %.10g %.10g %.10g\n", itag-1, jtag-1,
              x[i][0],x[i][1],x[i][2],x[tag2i[jtag]][0],x[tag2i[jtag]][1],x[tag2i[jtag]][2],
              e_vec[0],e_vec[1],e_vec[2],sqrt(rsq));
        else printf("%d %d %.10g\n", itag - 1, jtag - 1, sqrt(rsq));
      }
      edge_counter++;
    }
  }
  if (debug_mode) {
    if (nequip_mode) printf("end NEQUIP edges\n");
    else printf("end Allegro edges\n");
  }

  if (debug_mode && nequip_mode) std::cout << "cell:\n" << cell_tensor << "\n";

  // create dictionary that goes into the model
  c10::Dict<std::string, torch::Tensor> input;
  input.insert("pos", pos_tensor.to(device));
  input.insert("edge_index", edges_tensor.to(device));
  input.insert("atom_types", ij2type_tensor.to(device));
  if (nequip_mode) {
    input.insert("edge_cell_shift", edge_cell_shifts_tensor.to(device));
	// reshape cell to (1, 3, 3), i.e. with batch dims for consistency with nequip conventions
    cell_tensor = cell_tensor.unsqueeze(0);
    input.insert("cell", cell_tensor.to(device));
  }

  return input;
}

template <bool nequip_mode> torch::Tensor PairNequIPAllegro<nequip_mode>::get_cell(){
  torch::Tensor cell_tensor = torch::zeros({3,3}, torch::TensorOptions().dtype(inputtorchtype));
  auto cell = cell_tensor.accessor<inputtype,2>();

  cell[0][0] = domain->boxhi[0] - domain->boxlo[0];

  cell[1][0] = domain->xy;
  cell[1][1] = domain->boxhi[1] - domain->boxlo[1];

  cell[2][0] = domain->xz;
  cell[2][1] = domain->yz;
  cell[2][2] = domain->boxhi[2] - domain->boxlo[2];

  return cell_tensor;
}

template <bool nequip_mode> void PairNequIPAllegro<nequip_mode>::get_tag2i(std::vector<int> &tag2i){
  int inum = list->inum;
  int *ilist = list->ilist;
  tagint *tag = atom->tag;
  for(int ii = 0; ii < inum; ii++){
    int i = ilist[ii];
    int itag = tag[i];

    // Inverse mapping from tag to x/f atom index
    tag2i[itag] = i;
  }
}

template <bool nequip_mode> void PairNequIPAllegro<nequip_mode>::add_custom_output(std::string name)
{
  custom_output_names.push_back(name);
}

// === Route 2b: per-layer feature halo via LAMMPS Comm ===
// `exch_buf` is a row-major `[ntotal, exch_ncol]` CPU double buffer (staged by the op). Node
// features are translation-invariant, so packing copies them verbatim (no pbc shift, unlike
// positions). forward = owners -> ghosts; reverse = ghosts -> owners (accumulate).

template <bool nequip_mode>
int PairNequIPAllegro<nequip_mode>::pack_forward_comm(int n, int *list, double *buf,
                                                      int /*pbc_flag*/, int * /*pbc*/)
{
  const long F = exch_ncol;
  int m = 0;
  for (int i = 0; i < n; i++) {
    const long base = (long) list[i] * F;
    for (long c = 0; c < F; c++) buf[m++] = exch_buf[base + c];
  }
  return m;
}

template <bool nequip_mode>
void PairNequIPAllegro<nequip_mode>::unpack_forward_comm(int n, int first, double *buf)
{
  const long F = exch_ncol;
  int m = 0;
  for (int i = 0; i < n; i++) {
    const long base = (long) (first + i) * F;
    for (long c = 0; c < F; c++) exch_buf[base + c] = buf[m++];
  }
}

template <bool nequip_mode>
int PairNequIPAllegro<nequip_mode>::pack_reverse_comm(int n, int first, double *buf)
{
  const long F = exch_ncol;
  int m = 0;
  for (int i = 0; i < n; i++) {
    const long base = (long) (first + i) * F;
    for (long c = 0; c < F; c++) buf[m++] = exch_buf[base + c];
  }
  return m;
}

template <bool nequip_mode>
void PairNequIPAllegro<nequip_mode>::unpack_reverse_comm(int n, int *list, double *buf)
{
  const long F = exch_ncol;
  int m = 0;
  for (int i = 0; i < n; i++) {
    const long base = (long) list[i] * F;
    for (long c = 0; c < F; c++) exch_buf[base + c] += buf[m++];
  }
}

template <bool nequip_mode>
torch::Tensor PairNequIPAllegro<nequip_mode>::forward_exchange_t(const torch::Tensor &node_features)
{
  // Host-staged forward halo: D2H (to double) -> CommBrick::forward_comm over host buffers -> H2D.
  auto f = node_features.contiguous();
  const int64_t ntotal = f.size(0);
  const int ncol = ntotal > 0 ? static_cast<int>(f.numel() / ntotal) : 0;
  // `comm_forward` (exact from the model's width stamp, or the bounded default for older
  // models -- see `coeff()`) sized `buf_send`/`buf_recv`; `pack_forward_comm` writes `ncol`
  // doubles/atom into them. Exceeding that bound would overflow the buffer.
  if (ncol > comm_forward)
    error->all(FLERR, "pair_nequip per-layer feature width ({} doubles/atom) exceeds the comm "
                      "buffer sizing ({}); re-compile the model with a nequip that stamps "
                      "pair_nequip_feature_width, or raise the default in PairNequIPAllegro",
               ncol, comm_forward);
  auto cpu = f.to(torch::kCPU, torch::kDouble).contiguous();
  exch_buf = cpu.data_ptr<double>();
  exch_ncol = ncol;
  comm->forward_comm(this, ncol);
  exch_buf = nullptr;
  exch_ncol = 0;
  return cpu.to(node_features.device(), node_features.dtype()).view_as(node_features);
}

template <bool nequip_mode>
torch::Tensor PairNequIPAllegro<nequip_mode>::reverse_exchange_t(const torch::Tensor &grad_features)
{
  auto g = grad_features.contiguous();
  const int64_t ntot_t = g.size(0);
  const int ncol = ntot_t > 0 ? static_cast<int>(g.numel() / ntot_t) : 0;
  if (ncol > comm_reverse)
    error->all(FLERR, "pair_nequip per-layer feature width ({} doubles/atom) exceeds the comm "
                      "buffer sizing ({}); re-compile the model with a nequip that stamps "
                      "pair_nequip_feature_width, or raise the default in PairNequIPAllegro",
               ncol, comm_reverse);
  auto cpu = g.to(torch::kCPU, torch::kDouble).contiguous();
  double *buf = cpu.data_ptr<double>();
  exch_buf = buf;
  exch_ncol = ncol;
  comm->reverse_comm(this, ncol);
  // dy[ghost] = 0: the forward halo output's ghost rows do not depend on ghost inputs, so after
  // accumulating ghost grads onto owners the ghost rows of the input gradient must be zeroed.
  const long F = ncol;
  const int nlocal = atom->nlocal;
  const int ntotal = nlocal + atom->nghost;
  for (int i = nlocal; i < ntotal; i++) {
    const long base = (long) i * F;
    for (long c = 0; c < F; c++) buf[base + c] = 0.0;
  }
  exch_buf = nullptr;
  exch_ncol = 0;
  return cpu.to(grad_features.device(), grad_features.dtype()).view_as(grad_features);
}

namespace LAMMPS_NS {
template class PairNequIPAllegro<false>;
template class PairNequIPAllegro<true>;
}    // namespace LAMMPS_NS
