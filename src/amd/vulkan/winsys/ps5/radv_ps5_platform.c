/*
 * Copyright © 2026 Mihawk
 *
 * SPDX-License-Identifier: MIT
 */

#include "radv_ps5_platform.h"

#include <assert.h>
#include <errno.h>
#include <inttypes.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#include "c11/threads.h"
#include "util/list.h"
#include "util/macros.h"
#include "util/simple_mtx.h"
#include "util/u_atomic.h"
#include "util/u_math.h"

#if defined(__PROSPERO__)
#include <ps5platform/agc.h>
#include <ps5platform/kernel.h>
#else
#include <sys/mman.h>
#endif

/* A first-fit allocator over a range of fixed-size granules, one bit each. The
 * console places buffers the GPU reaches through full addresses in a region it
 * maps at the address asked for (PS5_Vulkan R88); the host model places the
 * address window's buffers the same way. */
struct radv_ps5_granules {
   simple_mtx_t lock;
   uint64_t base;
   uint64_t granule_bytes;
   uint32_t count;
   uint64_t *used;
};

static bool
radv_ps5_granules_init(struct radv_ps5_granules *g, uint64_t base, uint64_t bytes, uint64_t granule_bytes)
{
   simple_mtx_init(&g->lock, mtx_plain);
   g->base = base;
   g->granule_bytes = granule_bytes;
   g->count = (uint32_t)(bytes / granule_bytes);
   g->used = calloc(DIV_ROUND_UP(g->count, 64), sizeof(uint64_t));
   return g->used != NULL;
}

static void
radv_ps5_granules_mark(struct radv_ps5_granules *g, uint32_t first, uint32_t count, bool used)
{
   for (uint32_t i = first; i < first + count; i++) {
      const uint64_t bit = UINT64_C(1) << (i % 64);
      if (used)
         g->used[i / 64] |= bit;
      else
         g->used[i / 64] &= ~bit;
   }
}

/* count free granules in a row, aligned to align_granules; UINT32_MAX if none. */
static uint32_t
radv_ps5_granules_take(struct radv_ps5_granules *g, uint32_t count, uint32_t align_granules)
{
   if (count == 0 || count > g->count)
      return UINT32_MAX;
   align_granules = MAX2(align_granules, 1);
   simple_mtx_lock(&g->lock);
   uint32_t start = 0;
   while (start + count <= g->count) {
      uint32_t run = 0;
      while (run < count && !(g->used[(start + run) / 64] & (UINT64_C(1) << ((start + run) % 64))))
         run++;
      if (run == count) {
         radv_ps5_granules_mark(g, start, count, true);
         simple_mtx_unlock(&g->lock);
         return start;
      }
      start = align(start + run + 1, align_granules);
   }
   simple_mtx_unlock(&g->lock);
   return UINT32_MAX;
}

static bool
radv_ps5_granules_free(const struct radv_ps5_granules *g, uint32_t first, uint32_t count)
{
   for (uint32_t i = first; i < first + count; i++) {
      if (g->used[i / 64] & (UINT64_C(1) << (i % 64)))
         return false;
   }
   return true;
}

/* The same from the top down: where captured buffers go, away from everything
 * else, so their addresses are still free when a replay asks for them. */
static uint32_t
radv_ps5_granules_take_top(struct radv_ps5_granules *g, uint32_t count, uint32_t align_granules)
{
   if (count == 0 || count > g->count)
      return UINT32_MAX;
   align_granules = MAX2(align_granules, 1);
   simple_mtx_lock(&g->lock);
   for (uint32_t start = (g->count - count) / align_granules * align_granules;;
        start -= align_granules) {
      if (radv_ps5_granules_free(g, start, count)) {
         radv_ps5_granules_mark(g, start, count, true);
         simple_mtx_unlock(&g->lock);
         return start;
      }
      if (start < align_granules)
         break;
   }
   simple_mtx_unlock(&g->lock);
   return UINT32_MAX;
}

/* Exactly the granules from first on, if they are all free. */
static bool
radv_ps5_granules_take_at(struct radv_ps5_granules *g, uint32_t first, uint32_t count)
{
   if (count == 0 || first >= g->count || count > g->count - first)
      return false;
   simple_mtx_lock(&g->lock);
   const bool free = radv_ps5_granules_free(g, first, count);
   if (free)
      radv_ps5_granules_mark(g, first, count, true);
   simple_mtx_unlock(&g->lock);
   return free;
}

static void
radv_ps5_granules_give(struct radv_ps5_granules *g, uint32_t first, uint32_t count)
{
   if (count == 0)
      return;
   simple_mtx_lock(&g->lock);
   radv_ps5_granules_mark(g, first, count, false);
   simple_mtx_unlock(&g->lock);
}

/* The device-memory region: 256 GiB at 0x4000000000, handed out in 2 MiB
 * granules. The GPU reads and writes the whole direct-memory pool there
 * (PS5_Vulkan R86-R88). */
#define RADV_PS5_REGION_BASE UINT64_C(0x4000000000)
#define RADV_PS5_REGION_BYTES (UINT64_C(256) << 30)

static struct radv_ps5_granules radv_ps5_region;
static once_flag radv_ps5_once = ONCE_FLAG_INIT;
static bool radv_ps5_ready;

uint64_t
radv_ps5_now_ns(void)
{
   struct timespec now;
   clock_gettime(CLOCK_MONOTONIC, &now);
   return (uint64_t)now.tv_sec * UINT64_C(1000000000) + (uint64_t)now.tv_nsec;
}

void
radv_ps5_sleep_us(unsigned microseconds)
{
   const struct timespec delay = {
      .tv_sec = microseconds / 1000000u,
      .tv_nsec = (long)(microseconds % 1000000u) * 1000l,
   };
   nanosleep(&delay, NULL);
}

void
radv_ps5_cpu_flush(const void *address, size_t bytes)
{
   if (bytes == 0)
      return;
   const uintptr_t line = 64;
   uintptr_t at = (uintptr_t)address & ~(line - 1);
   const uintptr_t end = (uintptr_t)address + bytes;
   __builtin_ia32_mfence();
   for (; at < end; at += line)
      __builtin_ia32_clflush((const void *)at);
   __builtin_ia32_mfence();
}

static bool
radv_ps5_window_contains(uint64_t address, uint64_t bytes)
{
   return address >= RADV_PS5_WINDOW_BASE && bytes <= RADV_PS5_WINDOW_BYTES &&
          address - RADV_PS5_WINDOW_BASE <= RADV_PS5_WINDOW_BYTES - bytes;
}

/* A 2 MiB piece of a sparse range: one bit for each page bound, and whether
 * anything is mapped in it. */
struct radv_ps5_piece {
   uint64_t bound[RADV_PS5_LARGE_BYTES / RADV_PS5_PAGE_BYTES / 64];
   bool mapped;
};

struct radv_ps5_pieces {
   struct list_head link;
   uint8_t *cpu;
   uint32_t count;
   struct radv_ps5_piece piece[];
};

/* Tracks the pieces of a range whose addresses are the caller's, and maps or
 * reserves them. */
static struct radv_ps5_pieces *radv_ps5_pieces_init(uint8_t *cpu, uint32_t count);
static void radv_ps5_pieces_finish(struct radv_ps5_pieces *pieces);

/* What a platform does to pages of a sparse range: map memory there, map the
 * placeholder an unbound page reads, or leave them reserved with nothing
 * mapped. */
static bool radv_ps5_vrange_map(uint8_t *at, uint64_t bytes, const struct radv_ps5_memory *memory, uint64_t offset);
static bool radv_ps5_vrange_fill(uint8_t *at, uint64_t bytes);
static bool radv_ps5_vrange_idle(uint8_t *at, uint64_t bytes);

#if defined(__PROSPERO__)

/* ------------------------------------------------------------------ console */

/* GPU-visible direct memory as ps5vk and the test runner allocate it: type 12,
 * mapped for CPU and GPU read and write. */
#define RADV_PS5_DIRECT_TYPE 12
#define RADV_PS5_PROTECTION                                                                        \
   (PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE | PS5_KERNEL_PROT_GPU_READ |              \
    PS5_KERNEL_PROT_GPU_WRITE)

static int32_t radv_ps5_agc_result = -1;

/* The top of the window, kept for the replayable window buffers (a ray tracing
 * pipeline's shader arenas when group handles are captured): the kernel
 * places every other window mapping, so an address captured among them may be
 * taken when it is replayed. Here the port places them, captures from the top
 * down and replays at their captured addresses; the range stays reserved
 * where nothing is mapped. */
#define RADV_PS5_WINDOW_REPLAY_BYTES (UINT64_C(256) << 20)
#define RADV_PS5_WINDOW_REPLAY_BASE  (RADV_PS5_WINDOW_BASE + RADV_PS5_WINDOW_BYTES - RADV_PS5_WINDOW_REPLAY_BYTES)
static struct radv_ps5_granules radv_ps5_window_replay;
static bool radv_ps5_window_replay_ready;

static void
radv_ps5_window_replay_init(void)
{
   void *at = (void *)(uintptr_t)RADV_PS5_WINDOW_REPLAY_BASE;
   if (sceKernelReserveVirtualRange(&at, RADV_PS5_WINDOW_REPLAY_BYTES, 0, RADV_PS5_LARGE_BYTES) != 0)
      return;
   if (at != (void *)(uintptr_t)RADV_PS5_WINDOW_REPLAY_BASE ||
       !radv_ps5_granules_init(&radv_ps5_window_replay, RADV_PS5_WINDOW_REPLAY_BASE, RADV_PS5_WINDOW_REPLAY_BYTES,
                               RADV_PS5_LARGE_BYTES)) {
      sceKernelMunmap(at, RADV_PS5_WINDOW_REPLAY_BYTES);
      return;
   }
   radv_ps5_window_replay_ready = true;
}

bool
radv_ps5_window_replayable(void)
{
   return radv_ps5_window_replay_ready;
}

static void
radv_ps5_platform_once(void)
{
   /* RADV's shader cache in the title's own folder, as ps5vk kept its compiled
    * shaders there (ps5vk-shader-cache), in the database form, which needs no
    * file mapping. A title may choose otherwise, as on Linux. */
   setenv("MESA_SHADER_CACHE_DIR", "/app0/radv-shader-cache", 0);
   setenv("MESA_DISK_CACHE_DATABASE", "1", 0);

   radv_ps5_agc_result = sceAgcInit(PS5_AGC_INIT_VERSION);
   if (radv_ps5_agc_result != 0)
      fprintf(stderr, "radv/ps5: sceAgcInit(%u) failed: 0x%08x\n", PS5_AGC_INIT_VERSION,
              (unsigned)radv_ps5_agc_result);
   radv_ps5_ready = radv_ps5_agc_result == 0 &&
                    radv_ps5_granules_init(&radv_ps5_region, RADV_PS5_REGION_BASE, RADV_PS5_REGION_BYTES,
                                           RADV_PS5_LARGE_BYTES);
   if (radv_ps5_ready)
      radv_ps5_window_replay_init();
}

bool
radv_ps5_platform_runs_gpu(void)
{
   return true;
}

uint64_t
radv_ps5_memory_pool_bytes(void)
{
   const int64_t bytes = sceKernelGetDirectMemorySize();
   return bytes > 0 ? (uint64_t)bytes : 0;
}

uint64_t
radv_ps5_memory_available_bytes(void)
{
   const int64_t pool = sceKernelGetDirectMemorySize();
   int64_t start = -1;
   size_t available = 0;
   if (pool <= 0 || sceKernelAvailableDirectMemorySize(0, pool, RADV_PS5_PAGE_BYTES, &start, &available) != 0)
      return 0;
   return available;
}

bool
radv_ps5_memory_alloc(uint64_t bytes, uint64_t alignment, bool window32, struct radv_ps5_memory *out)
{
   *out = (struct radv_ps5_memory){.physical = -1};
   bytes = align64(MAX2(bytes, 1), RADV_PS5_PAGE_BYTES);
   alignment = MAX2(alignment, PS5_KERNEL_DIRECT_ALIGNMENT);
   if (bytes >= RADV_PS5_LARGE_BYTES)
      alignment = MAX2(alignment, RADV_PS5_LARGE_BYTES);
   alignment = util_next_power_of_two64(alignment);

   int64_t physical = -1;
   if (sceKernelAllocateDirectMemory(0, sceKernelGetDirectMemorySize(), bytes, alignment,
                                     RADV_PS5_DIRECT_TYPE, &physical) != 0)
      return false;

   /* A window buffer goes where the kernel puts a mapping it is given no
    * address for, which is the window (PS5_Vulkan R86); anything else goes in
    * the device-memory region, at the address asked for. */
   void *hint = NULL;
   uint32_t granule = 0, granules = 0;
   if (!window32) {
      granules = (uint32_t)DIV_ROUND_UP(bytes, RADV_PS5_LARGE_BYTES);
      granule = radv_ps5_granules_take(&radv_ps5_region, granules,
                                       (uint32_t)MAX2(alignment / RADV_PS5_LARGE_BYTES, 1));
      if (granule == UINT32_MAX)
         granules = 0;
      else
         hint = (void *)(uintptr_t)(RADV_PS5_REGION_BASE + (uint64_t)granule * RADV_PS5_LARGE_BYTES);
   }

   void *address = hint;
   int32_t result = sceKernelMapDirectMemory(&address, bytes, RADV_PS5_PROTECTION, 0, physical, alignment);
   if (result != 0 && hint != NULL) {
      radv_ps5_granules_give(&radv_ps5_region, granule, granules);
      granules = 0;
      address = NULL;
      result = sceKernelMapDirectMemory(&address, bytes, RADV_PS5_PROTECTION, 0, physical, alignment);
   }
   if (result == 0 && address != hint) {
      radv_ps5_granules_give(&radv_ps5_region, granule, granules);
      granules = 0;
   }

   const uint64_t va = (uint64_t)(uintptr_t)address;
   const bool placed = result == 0 && address != NULL &&
                       (window32 ? radv_ps5_window_contains(va, bytes)
                                 : va < RADV_PS5_GPU_ADDRESS_LIMIT && bytes <= RADV_PS5_GPU_ADDRESS_LIMIT - va);
   if (!placed) {
      if (result == 0 && address != NULL)
         sceKernelMunmap(address, bytes);
      radv_ps5_granules_give(&radv_ps5_region, granule, granules);
      sceKernelReleaseDirectMemory(physical, bytes);
      out->map_refused = result != 0;
      return false;
   }

   *out = (struct radv_ps5_memory){
      .cpu = address,
      .bytes = bytes,
      .physical = physical,
      .granule = granule,
      .granules = granules,
   };
   return true;
}

static bool radv_ps5_map_fixed(uint8_t *at, uint64_t bytes, int64_t physical);

/* A replayable window buffer, in the window's replay range: captured from its
 * top, replayed at the captured address. */
static bool
radv_ps5_memory_alloc_window_replay(uint64_t bytes, uint64_t alignment, uint64_t replay_va,
                                    struct radv_ps5_memory *out)
{
   if (!radv_ps5_window_replay_ready)
      return false;
   alignment = util_next_power_of_two64(MAX2(alignment, RADV_PS5_LARGE_BYTES));
   const uint32_t granules = (uint32_t)DIV_ROUND_UP(bytes, RADV_PS5_LARGE_BYTES);
   uint32_t granule;
   if (replay_va) {
      if (replay_va < RADV_PS5_WINDOW_REPLAY_BASE || (replay_va - RADV_PS5_WINDOW_BASE) % alignment ||
          !radv_ps5_window_contains(replay_va, (uint64_t)granules * RADV_PS5_LARGE_BYTES))
         return false;
      granule = (uint32_t)((replay_va - RADV_PS5_WINDOW_REPLAY_BASE) / RADV_PS5_LARGE_BYTES);
      if (!radv_ps5_granules_take_at(&radv_ps5_window_replay, granule, granules))
         return false;
   } else {
      granule = radv_ps5_granules_take_top(&radv_ps5_window_replay, granules,
                                           (uint32_t)(alignment / RADV_PS5_LARGE_BYTES));
      if (granule == UINT32_MAX)
         return false;
   }

   const uint64_t span = (uint64_t)granules * RADV_PS5_LARGE_BYTES;
   uint8_t *const at = (uint8_t *)(uintptr_t)(RADV_PS5_WINDOW_REPLAY_BASE + (uint64_t)granule * RADV_PS5_LARGE_BYTES);
   int64_t physical = -1;
   if (sceKernelAllocateDirectMemory(0, sceKernelGetDirectMemorySize(), span, RADV_PS5_LARGE_BYTES,
                                     RADV_PS5_DIRECT_TYPE, &physical) != 0) {
      radv_ps5_granules_give(&radv_ps5_window_replay, granule, granules);
      return false;
   }
   if (!radv_ps5_map_fixed(at, span, physical)) {
      sceKernelReleaseDirectMemory(physical, span);
      radv_ps5_granules_give(&radv_ps5_window_replay, granule, granules);
      out->map_refused = true;
      return false;
   }
   *out = (struct radv_ps5_memory){
      .cpu = at,
      .bytes = span,
      .physical = physical,
      .granule = granule,
      .granules = granules,
      .window_replay = true,
   };
   return true;
}

/* A window buffer is replayed where the kernel agrees to put it: at the
 * captured address given as a hint, if nothing took it since. */
static UNUSED bool
radv_ps5_memory_replay_window(uint64_t bytes, uint64_t alignment, uint64_t replay_va, struct radv_ps5_memory *out)
{
   alignment = util_next_power_of_two64(MAX2(alignment, PS5_KERNEL_DIRECT_ALIGNMENT));
   if (replay_va % alignment || !radv_ps5_window_contains(replay_va, bytes))
      return false;
   int64_t physical = -1;
   if (sceKernelAllocateDirectMemory(0, sceKernelGetDirectMemorySize(), bytes, alignment, RADV_PS5_DIRECT_TYPE,
                                     &physical) != 0)
      return false;
   void *const hint = (void *)(uintptr_t)replay_va;
   void *address = hint;
   const int32_t result = sceKernelMapDirectMemory(&address, bytes, RADV_PS5_PROTECTION, 0, physical, alignment);
   if (result != 0 || address != hint) {
      if (result == 0 && address != NULL)
         sceKernelMunmap(address, bytes);
      sceKernelReleaseDirectMemory(physical, bytes);
      return false;
   }
   *out = (struct radv_ps5_memory){.cpu = address, .bytes = bytes, .physical = physical};
   return true;
}

bool
radv_ps5_memory_alloc_replayable(uint64_t bytes, uint64_t alignment, bool window32, uint64_t replay_va,
                                 struct radv_ps5_memory *out)
{
   *out = (struct radv_ps5_memory){.physical = -1};
   bytes = align64(MAX2(bytes, 1), RADV_PS5_PAGE_BYTES);
   if (window32)
      return radv_ps5_memory_alloc_window_replay(bytes, alignment, replay_va, out);
   alignment = util_next_power_of_two64(MAX2(alignment, RADV_PS5_LARGE_BYTES));
   const uint32_t granules = (uint32_t)DIV_ROUND_UP(bytes, RADV_PS5_LARGE_BYTES);
   const uint32_t align_granules = (uint32_t)(alignment / RADV_PS5_LARGE_BYTES);

   uint32_t granule;
   if (replay_va) {
      if (replay_va < RADV_PS5_REGION_BASE || (replay_va - RADV_PS5_REGION_BASE) % alignment ||
          (replay_va - RADV_PS5_REGION_BASE) / RADV_PS5_LARGE_BYTES > UINT32_MAX)
         return false;
      granule = (uint32_t)((replay_va - RADV_PS5_REGION_BASE) / RADV_PS5_LARGE_BYTES);
      if (!radv_ps5_granules_take_at(&radv_ps5_region, granule, granules))
         return false;
   } else {
      granule = radv_ps5_granules_take_top(&radv_ps5_region, granules, align_granules);
      if (granule == UINT32_MAX)
         return false;
   }

   int64_t physical = -1;
   if (sceKernelAllocateDirectMemory(0, sceKernelGetDirectMemorySize(), bytes, alignment, RADV_PS5_DIRECT_TYPE,
                                     &physical) != 0) {
      radv_ps5_granules_give(&radv_ps5_region, granule, granules);
      return false;
   }
   /* The address is a hint the kernel takes only where nothing is mapped:
    * anything else it chose is given back. */
   void *const hint = (void *)(uintptr_t)(RADV_PS5_REGION_BASE + (uint64_t)granule * RADV_PS5_LARGE_BYTES);
   void *address = hint;
   const int32_t result = sceKernelMapDirectMemory(&address, bytes, RADV_PS5_PROTECTION, 0, physical, alignment);
   if (result != 0 || address != hint) {
      if (result == 0 && address != NULL)
         sceKernelMunmap(address, bytes);
      radv_ps5_granules_give(&radv_ps5_region, granule, granules);
      sceKernelReleaseDirectMemory(physical, bytes);
      out->map_refused = result != 0;
      return false;
   }

   *out = (struct radv_ps5_memory){
      .cpu = address,
      .bytes = bytes,
      .physical = physical,
      .granule = granule,
      .granules = granules,
   };
   return true;
}

/* ------------------------------------------------------------ sparse ranges */

/* A sparse resource is a range of the device-memory region. A bound page is
 * a buffer's direct memory mapped there at a fixed address. An unbound page
 * in a 2 MiB piece with something bound is the shared zero block, so an
 * access to it neither faults nor reaches any buffer. What such a read
 * returns is whatever was written there before, which Vulkan allows without
 * residencyNonResidentStrict. A piece with nothing bound is the zero block
 * too, or only reserved (radv_ps5_pieces_init). */
static simple_mtx_t radv_ps5_zero_lock = SIMPLE_MTX_INITIALIZER;
static int64_t radv_ps5_zero_physical = -1;

static int64_t
radv_ps5_zero_block(void)
{
   simple_mtx_lock(&radv_ps5_zero_lock);
   if (radv_ps5_zero_physical < 0) {
      int64_t physical = -1;
      if (sceKernelAllocateDirectMemory(0, sceKernelGetDirectMemorySize(), RADV_PS5_LARGE_BYTES,
                                        RADV_PS5_LARGE_BYTES, RADV_PS5_DIRECT_TYPE, &physical) == 0) {
         void *cpu = NULL;
         if (sceKernelMapDirectMemory(&cpu, RADV_PS5_LARGE_BYTES, RADV_PS5_PROTECTION, 0, physical,
                                      RADV_PS5_LARGE_BYTES) == 0) {
            memset(cpu, 0, RADV_PS5_LARGE_BYTES);
            radv_ps5_cpu_flush(cpu, RADV_PS5_LARGE_BYTES);
            sceKernelMunmap(cpu, RADV_PS5_LARGE_BYTES);
            radv_ps5_zero_physical = physical;
         } else {
            sceKernelReleaseDirectMemory(physical, RADV_PS5_LARGE_BYTES);
         }
      }
   }
   const int64_t zero = radv_ps5_zero_physical;
   simple_mtx_unlock(&radv_ps5_zero_lock);
   return zero;
}

static bool
radv_ps5_map_fixed(uint8_t *at, uint64_t bytes, int64_t physical)
{
   void *address = at;
   return sceKernelMapDirectMemory(&address, bytes, RADV_PS5_PROTECTION, PS5_KERNEL_MAP_FIXED, physical,
                                   RADV_PS5_PAGE_BYTES) == 0 &&
          address == at;
}

static bool
radv_ps5_vrange_fill(uint8_t *at, uint64_t bytes)
{
   const int64_t zero = radv_ps5_zero_block();
   if (zero < 0)
      return false;
   for (uint64_t done = 0; done < bytes;) {
      const uint64_t piece = MIN2(bytes - done, RADV_PS5_LARGE_BYTES);
      if (!radv_ps5_map_fixed(at + done, piece, zero))
         return false;
      done += piece;
   }
   return true;
}

static bool
radv_ps5_vrange_map(uint8_t *at, uint64_t bytes, const struct radv_ps5_memory *memory, uint64_t offset)
{
   return memory->physical >= 0 && radv_ps5_map_fixed(at, bytes, memory->physical + (int64_t)offset);
}

/* Replaces what the pages held in one call, so nothing else can take their
 * addresses in between. */
static bool
radv_ps5_vrange_idle(uint8_t *at, uint64_t bytes)
{
   void *address = at;
   return sceKernelReserveVirtualRange(&address, bytes, PS5_KERNEL_MAP_FIXED, RADV_PS5_PAGE_BYTES) == 0 &&
          address == at;
}

/* A range in the window: a reservation where the kernel puts one it is given
 * no address for, or at the captured address if nothing took it since, as
 * window buffers are placed (radv_ps5_memory_alloc). */
static bool
radv_ps5_vrange_reserve_window(uint64_t bytes, uint64_t replay_va, struct radv_ps5_memory *out)
{
   const uint64_t span = align64(MAX2(bytes, 1), RADV_PS5_LARGE_BYTES);
   if (replay_va && (replay_va % RADV_PS5_LARGE_BYTES || !radv_ps5_window_contains(replay_va, span)))
      return false;
   void *at = (void *)(uintptr_t)replay_va;
   if (sceKernelReserveVirtualRange(&at, span, 0, RADV_PS5_LARGE_BYTES) != 0)
      return false;
   if ((replay_va && at != (void *)(uintptr_t)replay_va) || !radv_ps5_window_contains((uint64_t)(uintptr_t)at, span)) {
      sceKernelMunmap(at, span);
      return false;
   }
   if (!radv_ps5_vrange_fill(at, span)) {
      sceKernelMunmap(at, span);
      out->map_refused = true;
      return false;
   }
   *out = (struct radv_ps5_memory){.cpu = at, .bytes = span, .physical = -1};
   return true;
}

bool
radv_ps5_vrange_reserve(uint64_t bytes, bool window32, bool replayable, uint64_t replay_va,
                        struct radv_ps5_memory *out)
{
   *out = (struct radv_ps5_memory){.physical = -1};
   if (window32)
      return radv_ps5_vrange_reserve_window(bytes, replay_va, out);
   const uint32_t granules = (uint32_t)DIV_ROUND_UP(MAX2(bytes, 1), RADV_PS5_LARGE_BYTES);
   /* Placed as radv_ps5_memory_alloc_replayable places buffers. */
   uint32_t granule;
   if (replay_va) {
      if (replay_va < RADV_PS5_REGION_BASE || (replay_va - RADV_PS5_REGION_BASE) % RADV_PS5_LARGE_BYTES ||
          (replay_va - RADV_PS5_REGION_BASE) / RADV_PS5_LARGE_BYTES > UINT32_MAX)
         return false;
      granule = (uint32_t)((replay_va - RADV_PS5_REGION_BASE) / RADV_PS5_LARGE_BYTES);
      if (!radv_ps5_granules_take_at(&radv_ps5_region, granule, granules))
         return false;
   } else {
      granule = replayable ? radv_ps5_granules_take_top(&radv_ps5_region, granules, 1)
                           : radv_ps5_granules_take(&radv_ps5_region, granules, 1);
      if (granule == UINT32_MAX)
         return false;
   }
   uint8_t *const va = (uint8_t *)(uintptr_t)(RADV_PS5_REGION_BASE + (uint64_t)granule * RADV_PS5_LARGE_BYTES);
   const uint64_t span = (uint64_t)granules * RADV_PS5_LARGE_BYTES;
   struct radv_ps5_pieces *const pieces = radv_ps5_pieces_init(va, granules);
   if (!pieces) {
      sceKernelMunmap(va, span);
      radv_ps5_granules_give(&radv_ps5_region, granule, granules);
      return false;
   }
   *out = (struct radv_ps5_memory){
      .cpu = va,
      .bytes = span,
      .physical = -1,
      .granule = granule,
      .granules = granules,
      .pieces = pieces,
   };
   return true;
}

void
radv_ps5_vrange_release(struct radv_ps5_memory *range)
{
   if (!range->cpu)
      return;
   radv_ps5_pieces_finish(range->pieces);
   sceKernelMunmap(range->cpu, range->bytes);
   radv_ps5_granules_give(&radv_ps5_region, range->granule, range->granules);
   *range = (struct radv_ps5_memory){.physical = -1};
}

uint64_t
radv_ps5_vrange_space_bytes(void)
{
   return RADV_PS5_REGION_BYTES;
}

void
radv_ps5_memory_free(struct radv_ps5_memory *memory)
{
   if (!memory->cpu)
      return;
   if (memory->window_replay) {
      /* Back to a reservation, for the next capture or replay. */
      void *at = memory->cpu;
      if (sceKernelReserveVirtualRange(&at, memory->bytes, PS5_KERNEL_MAP_FIXED, RADV_PS5_PAGE_BYTES) != 0 ||
          at != memory->cpu)
         fprintf(stderr, "radv/ps5: the window's replay range at %p could not be reserved again\n",
                 (void *)memory->cpu);
      radv_ps5_granules_give(&radv_ps5_window_replay, memory->granule, memory->granules);
      sceKernelReleaseDirectMemory(memory->physical, memory->bytes);
      *memory = (struct radv_ps5_memory){.physical = -1};
      return;
   }
   const int32_t unmapped = sceKernelMunmap(memory->cpu, memory->bytes);
   if (unmapped != 0)
      fprintf(stderr, "radv/ps5: sceKernelMunmap(%p, %" PRIu64 ") failed: 0x%08x\n", (void *)memory->cpu,
              memory->bytes, (unsigned)unmapped);
   radv_ps5_granules_give(&radv_ps5_region, memory->granule, memory->granules);
   if (memory->physical >= 0)
      sceKernelReleaseDirectMemory(memory->physical, memory->bytes);
   *memory = (struct radv_ps5_memory){.physical = -1};
}

int
radv_ps5_submit(uint32_t *words, uint32_t count, volatile uint32_t *marker, uint32_t marker_value)
{
   (void)marker;
   (void)marker_value;
   radv_ps5_cpu_flush(words, (size_t)count * sizeof(uint32_t));
   struct ps5_agc_submit_description description = {
      .words = words,
      .word_count = count,
   };
   return sceAgcDriverSubmitDcb(&description);
}

int
radv_ps5_suspend_point(void)
{
   /* Without the suspend point the console starts a submission up to a
    * refresh late (PS5_Vulkan R68). */
   return sceAgcSuspendPoint();
}

int
radv_ps5_set_tess_factor_ring(uint64_t va, uint32_t size)
{
   return sceAgcDriverSetTFRing((uintptr_t)va, size);
}

int
radv_ps5_set_hs_offchip_param(uint32_t granularity, uint32_t buffering)
{
   return sceAgcDriverSetHsOffchipParam(granularity, buffering);
}

bool
radv_ps5_memory_map_at(const struct radv_ps5_memory *memory, void *address)
{
   if (memory->physical < 0)
      return false;
   void *at = address;
   const int32_t result = sceKernelMapDirectMemory(&at, memory->bytes, PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE,
                                                   PS5_KERNEL_MAP_FIXED, memory->physical, PS5_KERNEL_PAGE_SIZE);
   if (result == 0 && at != address) {
      sceKernelMunmap(at, memory->bytes);
      return false;
   }
   return result == 0;
}

bool
radv_ps5_memory_grant_gpu(void *address, uint64_t bytes)
{
   /* A title's anonymous memory takes GPU access this way, and a shader then
    * writes it through the CPU's address (HARDWARE_FINDINGS.md, 2026-09-27). */
   return sceKernelMprotect(address, bytes,
                            PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE | PS5_KERNEL_PROT_GPU_READ |
                               PS5_KERNEL_PROT_GPU_WRITE) == 0;
}

void
radv_ps5_memory_unmap_at(void *address, uint64_t bytes, bool reserve)
{
   if (reserve) {
      /* A reservation laid over the mapping replaces it, as a fixed mapping does. */
      void *at = address;
      if (sceKernelReserveVirtualRange(&at, bytes, PS5_KERNEL_MAP_FIXED, PS5_KERNEL_PAGE_SIZE) == 0 && at == address)
         return;
      fprintf(stderr, "radv/ps5: a placed mapping at %p could not be left reserved\n", address);
   }
   sceKernelMunmap(address, bytes);
}

#else

/* --------------------------------------------------------------- host model */

/* The window is reserved at the console's address, so 32-bit pointers carry
 * the same high word on both; buffers outside it are ordinary mappings. */
static struct radv_ps5_granules radv_ps5_window;
#define RADV_PS5_WINDOW_GRANULE UINT64_C(0x10000)

static void
radv_ps5_platform_once(void)
{
   void *const window = mmap((void *)(uintptr_t)RADV_PS5_WINDOW_BASE, RADV_PS5_WINDOW_BYTES, PROT_NONE,
                             MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED_NOREPLACE, -1, 0);
   if (window != (void *)(uintptr_t)RADV_PS5_WINDOW_BASE) {
      fprintf(stderr, "radv/ps5: the host model could not reserve the address window: %s\n", strerror(errno));
      if (window != MAP_FAILED)
         munmap(window, RADV_PS5_WINDOW_BYTES);
      return;
   }
   radv_ps5_ready = radv_ps5_granules_init(&radv_ps5_window, RADV_PS5_WINDOW_BASE, RADV_PS5_WINDOW_BYTES,
                                           RADV_PS5_WINDOW_GRANULE);
}

/* The Vulkan loader may unload the driver once its instances are gone and load
 * it again (the CTS does): the window goes with the library, or the next load
 * finds it taken. */
static void __attribute__((destructor))
radv_ps5_platform_unload(void)
{
   if (!radv_ps5_ready)
      return;
   munmap((void *)(uintptr_t)RADV_PS5_WINDOW_BASE, RADV_PS5_WINDOW_BYTES);
   free(radv_ps5_window.used);
   simple_mtx_destroy(&radv_ps5_window.lock);
}

bool
radv_ps5_platform_runs_gpu(void)
{
   return false;
}

uint64_t
radv_ps5_memory_pool_bytes(void)
{
   /* The console's pool is about 12 GiB; the model reports the same. */
   return UINT64_C(12) << 30;
}

uint64_t
radv_ps5_memory_available_bytes(void)
{
   return radv_ps5_memory_pool_bytes();
}

static void radv_ps5_model_free(struct radv_ps5_memory *memory);

/* The model counts the console's page tables: one for each 2 MiB of address
 * space with anything mapped, and no more of them than a title gets. */
#define RADV_PS5_MODEL_PAGE_TABLES 16380u
static simple_mtx_t radv_ps5_model_lock = SIMPLE_MTX_INITIALIZER;
static uint32_t radv_ps5_model_tables;

/* Called with the lock held. For host tests: RADV_PS5_MODEL_OTHER_TABLES is
 * how many the rest of the process holds. */
static uint32_t
radv_ps5_model_tables_left(void)
{
   static uint32_t limit;
   if (!limit) {
      const char *const others = getenv("RADV_PS5_MODEL_OTHER_TABLES");
      limit = RADV_PS5_MODEL_PAGE_TABLES - (others ? MIN2(atoi(others), 16000) : 0);
   }
   return limit - radv_ps5_model_tables;
}

static bool
radv_ps5_model_take(uint64_t bytes)
{
   const uint32_t tables = (uint32_t)DIV_ROUND_UP(bytes, RADV_PS5_LARGE_BYTES);
   simple_mtx_lock(&radv_ps5_model_lock);
   const bool done = tables <= radv_ps5_model_tables_left();
   if (done)
      radv_ps5_model_tables += tables;
   simple_mtx_unlock(&radv_ps5_model_lock);
   return done;
}

static void
radv_ps5_model_give(uint64_t bytes)
{
   simple_mtx_lock(&radv_ps5_model_lock);
   radv_ps5_model_tables -= (uint32_t)DIV_ROUND_UP(bytes, RADV_PS5_LARGE_BYTES);
   simple_mtx_unlock(&radv_ps5_model_lock);
}

static bool
radv_ps5_model_alloc(uint64_t bytes, uint64_t alignment, bool window32, struct radv_ps5_memory *out)
{
   *out = (struct radv_ps5_memory){.physical = -1};
   bytes = align64(MAX2(bytes, 1), RADV_PS5_PAGE_BYTES);
   if (window32) {
      const uint32_t count = (uint32_t)DIV_ROUND_UP(bytes, RADV_PS5_WINDOW_GRANULE);
      const uint32_t first = radv_ps5_granules_take(
         &radv_ps5_window, count, (uint32_t)MAX2(util_next_power_of_two64(alignment) / RADV_PS5_WINDOW_GRANULE, 1));
      if (first == UINT32_MAX)
         return false;
      uint8_t *const cpu = (uint8_t *)(uintptr_t)(RADV_PS5_WINDOW_BASE + (uint64_t)first * RADV_PS5_WINDOW_GRANULE);
      const uint64_t span = (uint64_t)count * RADV_PS5_WINDOW_GRANULE;
      if (mprotect(cpu, span, PROT_READ | PROT_WRITE) != 0) {
         radv_ps5_granules_give(&radv_ps5_window, first, count);
         return false;
      }
      *out = (struct radv_ps5_memory){.cpu = cpu, .bytes = span, .physical = -1, .granule = first, .granules = count};
      return true;
   }
   alignment = util_next_power_of_two64(MAX2(alignment, RADV_PS5_PAGE_BYTES));
   /* Over-allocate so the start can be aligned, then trim. */
   const uint64_t span = bytes + alignment;
   uint8_t *const raw = mmap(NULL, span, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
   if (raw == MAP_FAILED)
      return false;
   uint8_t *const cpu = (uint8_t *)align64((uint64_t)(uintptr_t)raw, alignment);
   if (cpu > raw)
      munmap(raw, cpu - raw);
   const uint8_t *const end = raw + span;
   if (cpu + bytes < end)
      munmap(cpu + bytes, end - (cpu + bytes));
   *out = (struct radv_ps5_memory){.cpu = cpu, .bytes = bytes, .physical = -1};
   return true;
}

static bool
radv_ps5_model_alloc_replayable(uint64_t bytes, uint64_t alignment, bool window32, uint64_t replay_va,
                                struct radv_ps5_memory *out)
{
   if (!replay_va)
      return radv_ps5_model_alloc(bytes, alignment, window32, out);
   *out = (struct radv_ps5_memory){.physical = -1};
   bytes = align64(MAX2(bytes, 1), RADV_PS5_PAGE_BYTES);
   if (window32) {
      const uint32_t count = (uint32_t)DIV_ROUND_UP(bytes, RADV_PS5_WINDOW_GRANULE);
      if (!radv_ps5_window_contains(replay_va, bytes) || (replay_va - RADV_PS5_WINDOW_BASE) % RADV_PS5_WINDOW_GRANULE)
         return false;
      const uint32_t first = (uint32_t)((replay_va - RADV_PS5_WINDOW_BASE) / RADV_PS5_WINDOW_GRANULE);
      if (!radv_ps5_granules_take_at(&radv_ps5_window, first, count))
         return false;
      uint8_t *const cpu = (uint8_t *)(uintptr_t)replay_va;
      const uint64_t span = (uint64_t)count * RADV_PS5_WINDOW_GRANULE;
      if (mprotect(cpu, span, PROT_READ | PROT_WRITE) != 0) {
         radv_ps5_granules_give(&radv_ps5_window, first, count);
         return false;
      }
      *out = (struct radv_ps5_memory){.cpu = cpu, .bytes = span, .physical = -1, .granule = first, .granules = count};
      return true;
   }
   if (replay_va % RADV_PS5_PAGE_BYTES)
      return false;
   void *const cpu = mmap((void *)(uintptr_t)replay_va, bytes, PROT_READ | PROT_WRITE,
                          MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED_NOREPLACE, -1, 0);
   if (cpu == MAP_FAILED)
      return false;
   if (cpu != (void *)(uintptr_t)replay_va) {
      munmap(cpu, bytes);
      return false;
   }
   *out = (struct radv_ps5_memory){.cpu = cpu, .bytes = bytes, .physical = -1};
   return true;
}

/* Memory outside the window starts a 2 MiB piece of its own on the console. */
bool
radv_ps5_memory_alloc_replayable(uint64_t bytes, uint64_t alignment, bool window32, uint64_t replay_va,
                                 struct radv_ps5_memory *out)
{
   if (!radv_ps5_model_alloc_replayable(bytes, alignment, window32, replay_va, out))
      return false;
   if (window32 || radv_ps5_model_take(out->bytes))
      return true;
   munmap(out->cpu, out->bytes);
   *out = (struct radv_ps5_memory){.physical = -1, .map_refused = true};
   return false;
}

bool
radv_ps5_memory_alloc(uint64_t bytes, uint64_t alignment, bool window32, struct radv_ps5_memory *out)
{
   return radv_ps5_memory_alloc_replayable(bytes, alignment, window32, 0, out);
}

/* The model places every window buffer itself (radv_ps5_window). */
bool
radv_ps5_window_replayable(void)
{
   return true;
}

bool
radv_ps5_memory_grant_gpu(void *address, uint64_t bytes)
{
   /* The model runs no GPU work: the memory stays the application's. */
   (void)address;
   (void)bytes;
   return true;
}

/* Sparse ranges in the model: plain memory, whose contents binds leave alone
 * (the model runs no GPU work to read through them). Pages with nothing
 * mapped on the console are inaccessible here, and take no page table. */
static uint64_t radv_ps5_model_mapped[RADV_PS5_GPU_ADDRESS_LIMIT / RADV_PS5_LARGE_BYTES / 64];

/* Marks the pieces the bytes lie in as mapped or not; false if that takes
 * more page tables than there are. */
static bool
radv_ps5_model_mark(const uint8_t *at, uint64_t bytes, bool mapped)
{
   const uint64_t first = (uint64_t)(uintptr_t)at / RADV_PS5_LARGE_BYTES;
   const uint64_t last = ((uint64_t)(uintptr_t)at + bytes - 1) / RADV_PS5_LARGE_BYTES;
   bool done = true;
   simple_mtx_lock(&radv_ps5_model_lock);
   for (uint64_t i = first; i <= last && done; i++) {
      uint64_t *const word = &radv_ps5_model_mapped[i / 64];
      const uint64_t bit = UINT64_C(1) << (i % 64);
      if (!(*word & bit) == !mapped)
         continue;
      if (mapped && radv_ps5_model_tables_left() == 0) {
         done = false;
         break;
      }
      *word ^= bit;
      radv_ps5_model_tables += mapped ? 1 : -1;
   }
   simple_mtx_unlock(&radv_ps5_model_lock);
   return done;
}

static bool
radv_ps5_vrange_fill(uint8_t *at, uint64_t bytes)
{
   if (mprotect(at, bytes, PROT_READ | PROT_WRITE) != 0)
      return false;
   if (radv_ps5_model_mark(at, bytes, true))
      return true;
   mprotect(at, bytes, PROT_NONE);
   return false;
}

static bool
radv_ps5_vrange_map(uint8_t *at, uint64_t bytes, const struct radv_ps5_memory *memory, uint64_t offset)
{
   (void)memory;
   (void)offset;
   return radv_ps5_vrange_fill(at, bytes);
}

/* Whole pieces, as radv_ps5_vrange_bind leaves them. */
static bool
radv_ps5_vrange_idle(uint8_t *at, uint64_t bytes)
{
   return mprotect(at, bytes, PROT_NONE) == 0 && radv_ps5_model_mark(at, bytes, false);
}

void
radv_ps5_vrange_release(struct radv_ps5_memory *range)
{
   if (!range->cpu)
      return;
   radv_ps5_pieces_finish(range->pieces);
   radv_ps5_model_mark(range->cpu, range->bytes, false);
   radv_ps5_model_free(range);
}

bool
radv_ps5_vrange_reserve(uint64_t bytes, bool window32, bool replayable, uint64_t replay_va,
                        struct radv_ps5_memory *out)
{
   const uint64_t span = align64(MAX2(bytes, 1), RADV_PS5_LARGE_BYTES);
   /* As the console places a captured range, and within what the model counts. */
   if (replay_va && (replay_va % RADV_PS5_LARGE_BYTES || replay_va > RADV_PS5_GPU_ADDRESS_LIMIT - span))
      return false;
   if (!radv_ps5_model_alloc_replayable(span, RADV_PS5_LARGE_BYTES, window32, replayable ? replay_va : 0, out))
      return false;
   if (!window32)
      out->pieces = radv_ps5_pieces_init(out->cpu, (uint32_t)(span / RADV_PS5_LARGE_BYTES));
   if (window32 ? radv_ps5_vrange_fill(out->cpu, span) : out->pieces != NULL)
      return true;
   radv_ps5_vrange_release(out);
   out->map_refused = true;
   return false;
}

uint64_t
radv_ps5_vrange_space_bytes(void)
{
   return UINT64_C(256) << 30;
}

void
radv_ps5_memory_free(struct radv_ps5_memory *memory)
{
   if (memory->cpu && !radv_ps5_window_contains((uint64_t)(uintptr_t)memory->cpu, memory->bytes))
      radv_ps5_model_give(memory->bytes);
   radv_ps5_model_free(memory);
}

static void
radv_ps5_model_free(struct radv_ps5_memory *memory)
{
   if (!memory->cpu)
      return;
   if (radv_ps5_window_contains((uint64_t)(uintptr_t)memory->cpu, memory->bytes)) {
      /* Back to reserved, and zero when it is handed out again. */
      mmap(memory->cpu, memory->bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED, -1, 0);
      radv_ps5_granules_give(&radv_ps5_window, memory->granule, memory->granules);
   } else {
      munmap(memory->cpu, memory->bytes);
   }
   *memory = (struct radv_ps5_memory){.physical = -1};
}

int
radv_ps5_submit(uint32_t *words, uint32_t count, volatile uint32_t *marker, uint32_t marker_value)
{
   /* For host tests: RADV_PS5_MODEL_SUBMISSIONS names a file each AGC
    * submission is appended to, as its word count, then its words. */
   const char *const path = getenv("RADV_PS5_MODEL_SUBMISSIONS");
   if (path && *path) {
      FILE *const file = fopen(path, "ab");
      if (file) {
         fwrite(&count, sizeof(count), 1, file);
         fwrite(words, sizeof(*words), count, file);
         fclose(file);
      }
   }
   /* Nothing runs the words on a PC; the submission completes at once. */
   if (marker)
      *marker = marker_value;
   return 0;
}

int
radv_ps5_suspend_point(void)
{
   return 0;
}

int
radv_ps5_set_tess_factor_ring(uint64_t va, uint32_t size)
{
   (void)va;
   (void)size;
   return 0;
}

int
radv_ps5_set_hs_offchip_param(uint32_t granularity, uint32_t buffering)
{
   (void)granularity;
   (void)buffering;
   return 0;
}

bool
radv_ps5_memory_map_at(const struct radv_ps5_memory *memory, void *address)
{
   /* The host model's memory is anonymous: nothing maps it twice. */
   (void)memory;
   (void)address;
   return false;
}

void
radv_ps5_memory_unmap_at(void *address, uint64_t bytes, bool reserve)
{
   (void)address;
   (void)bytes;
   (void)reserve;
}

#endif

static bool
radv_ps5_piece_idle(const struct radv_ps5_piece *piece)
{
   for (uint32_t i = 0; i < ARRAY_SIZE(piece->bound); i++) {
      if (piece->bound[i])
         return false;
   }
   return true;
}

/* A title gets about 16,380 page tables, each for 2 MiB of its address space
 * with anything mapped in it, whatever is mapped and however little; past
 * that every mapping in the process is refused, with memory still free.
 * vkd3d-proton makes every sparse buffer 2 MiB at least, since address space
 * costs nothing elsewhere, and a Direct3D 12 game can keep over thirteen
 * thousand of them with memory bound in fewer than half.
 *
 * While the driver's memory and its sparse ranges need no more than this many
 * tables, pieces with nothing bound map the zero block, so an access to them
 * is harmless. The rest of the tables are left to everything else in the
 * process, which the driver cannot count: 3,900 to 4,950 in the game above.
 * From then on, or once a mapping is refused, such pieces are only reserved,
 * the ones there are included (radv_ps5_vrange_sweep), which takes no table:
 * a piece takes one when its first page is bound and gives it back with its
 * last. An access to a reserved piece can fault, so this is for games that
 * would run out otherwise. The window's buffers and ranges are few: they are
 * not counted, and its ranges always stay mapped. */
#define RADV_PS5_DRIVER_TABLES 10240u
static simple_mtx_t radv_ps5_pieces_lock = SIMPLE_MTX_INITIALIZER;
static struct list_head radv_ps5_pieces_live = {&radv_ps5_pieces_live, &radv_ps5_pieces_live};
static uint32_t radv_ps5_pieces_mapped;
static uint32_t radv_ps5_memory_tables;
static bool radv_ps5_pieces_scarce;
static bool radv_ps5_pieces_sweep_due;

/* The rest are called with the lock held. */
static bool
radv_ps5_piece_fill(struct radv_ps5_pieces *pieces, uint32_t i)
{
   struct radv_ps5_piece *const piece = &pieces->piece[i];
   if (!radv_ps5_vrange_fill(pieces->cpu + i * RADV_PS5_LARGE_BYTES, RADV_PS5_LARGE_BYTES))
      return false;
   radv_ps5_pieces_mapped += !piece->mapped;
   piece->mapped = true;
   return true;
}

static bool
radv_ps5_piece_reserve(struct radv_ps5_pieces *pieces, uint32_t i)
{
   struct radv_ps5_piece *const piece = &pieces->piece[i];
   if (!radv_ps5_vrange_idle(pieces->cpu + i * RADV_PS5_LARGE_BYTES, RADV_PS5_LARGE_BYTES))
      return false;
   radv_ps5_pieces_mapped -= piece->mapped;
   piece->mapped = false;
   return true;
}

static void
radv_ps5_pieces_turn_scarce(void)
{
   if (radv_ps5_pieces_scarce)
      return;
   radv_ps5_pieces_scarce = true;
   radv_ps5_pieces_sweep_due = true;
}

static void
radv_ps5_pieces_drop(struct radv_ps5_pieces *pieces)
{
   list_del(&pieces->link);
   for (uint32_t i = 0; i < pieces->count; i++)
      radv_ps5_pieces_mapped -= pieces->piece[i].mapped;
}

static struct radv_ps5_pieces *
radv_ps5_pieces_init(uint8_t *cpu, uint32_t count)
{
   struct radv_ps5_pieces *const pieces = calloc(1, sizeof(*pieces) + count * sizeof(pieces->piece[0]));
   if (!pieces)
      return NULL;
   pieces->cpu = cpu;
   pieces->count = count;

   simple_mtx_lock(&radv_ps5_pieces_lock);
   bool filled = !radv_ps5_pieces_scarce &&
                 (uint64_t)radv_ps5_memory_tables + radv_ps5_pieces_mapped + count <= RADV_PS5_DRIVER_TABLES;
   list_addtail(&pieces->link, &radv_ps5_pieces_live);
   for (uint32_t i = 0; i < count && filled; i++)
      filled = radv_ps5_piece_fill(pieces, i);
   bool done = filled;
   if (!filled) {
      /* Over what filled pieces may take, or refused one of them. */
      done = radv_ps5_vrange_idle(cpu, count * RADV_PS5_LARGE_BYTES);
      if (done) {
         for (uint32_t i = 0; i < count; i++) {
            radv_ps5_pieces_mapped -= pieces->piece[i].mapped;
            pieces->piece[i].mapped = false;
         }
         radv_ps5_pieces_turn_scarce();
      } else {
         radv_ps5_pieces_drop(pieces);
      }
   }
   simple_mtx_unlock(&radv_ps5_pieces_lock);
   if (!done) {
      free(pieces);
      return NULL;
   }
   return pieces;
}

void
radv_ps5_vrange_count_memory(const struct radv_ps5_memory *memory, int direction)
{
   const uint32_t tables = (uint32_t)DIV_ROUND_UP(memory->bytes, RADV_PS5_LARGE_BYTES);
   simple_mtx_lock(&radv_ps5_pieces_lock);
   radv_ps5_memory_tables += direction > 0 ? tables : -tables;
   if (direction > 0 && !list_is_empty(&radv_ps5_pieces_live) &&
       (uint64_t)radv_ps5_memory_tables + radv_ps5_pieces_mapped > RADV_PS5_DRIVER_TABLES)
      radv_ps5_pieces_turn_scarce();
   simple_mtx_unlock(&radv_ps5_pieces_lock);
}

bool
radv_ps5_vrange_run_short(void)
{
   simple_mtx_lock(&radv_ps5_pieces_lock);
   const bool helps = !list_is_empty(&radv_ps5_pieces_live);
   if (helps)
      radv_ps5_pieces_turn_scarce();
   simple_mtx_unlock(&radv_ps5_pieces_lock);
   return helps;
}

bool
radv_ps5_vrange_sweep_due(void)
{
   return p_atomic_read(&radv_ps5_pieces_sweep_due);
}

void
radv_ps5_vrange_sweep(void)
{
   simple_mtx_lock(&radv_ps5_pieces_lock);
   list_for_each_entry (struct radv_ps5_pieces, pieces, &radv_ps5_pieces_live, link) {
      for (uint32_t i = 0; i < pieces->count; i++) {
         /* One that cannot be reserved keeps the zero block. */
         if (pieces->piece[i].mapped && radv_ps5_piece_idle(&pieces->piece[i]))
            radv_ps5_piece_reserve(pieces, i);
      }
   }
   p_atomic_set(&radv_ps5_pieces_sweep_due, false);
   simple_mtx_unlock(&radv_ps5_pieces_lock);
}

void
radv_ps5_vrange_sweep_cancel(void)
{
   p_atomic_set(&radv_ps5_pieces_sweep_due, false);
}

static void
radv_ps5_pieces_finish(struct radv_ps5_pieces *pieces)
{
   if (!pieces)
      return;
   simple_mtx_lock(&radv_ps5_pieces_lock);
   radv_ps5_pieces_drop(pieces);
   simple_mtx_unlock(&radv_ps5_pieces_lock);
   free(pieces);
}

bool
radv_ps5_vrange_bind(struct radv_ps5_memory *range, uint64_t offset, uint64_t bytes,
                     const struct radv_ps5_memory *memory, uint64_t memory_offset)
{
   if (offset % RADV_PS5_PAGE_BYTES || bytes % RADV_PS5_PAGE_BYTES || offset > range->bytes ||
       bytes > range->bytes - offset)
      return false;
   if (memory && (memory_offset % RADV_PS5_PAGE_BYTES || memory_offset > memory->bytes ||
                  bytes > memory->bytes - memory_offset))
      return false;
   if (bytes == 0)
      return true;
   if (!range->pieces)
      return memory ? radv_ps5_vrange_map(range->cpu + offset, bytes, memory, memory_offset)
                    : radv_ps5_vrange_fill(range->cpu + offset, bytes);

   bool done = true;
   simple_mtx_lock(&radv_ps5_pieces_lock);
   for (uint64_t at = offset; at < offset + bytes && done;) {
      const uint32_t i = (uint32_t)(at / RADV_PS5_LARGE_BYTES);
      const uint64_t within = at % RADV_PS5_LARGE_BYTES;
      const uint64_t span = MIN2(offset + bytes - at, RADV_PS5_LARGE_BYTES - within);
      struct radv_ps5_piece *const piece = &range->pieces->piece[i];
      struct radv_ps5_piece left = *piece;
      for (uint64_t page = within / RADV_PS5_PAGE_BYTES; page < (within + span) / RADV_PS5_PAGE_BYTES; page++) {
         if (memory)
            left.bound[page / 64] |= UINT64_C(1) << (page % 64);
         else
            left.bound[page / 64] &= ~(UINT64_C(1) << (page % 64));
      }

      if (memory) {
         /* The rest of a reserved piece reads the zero block from here on. */
         done = (piece->mapped || radv_ps5_piece_fill(range->pieces, i)) &&
                radv_ps5_vrange_map(range->cpu + at, span, memory, memory_offset + (at - offset));
         if (!done && piece->mapped && radv_ps5_pieces_scarce && radv_ps5_piece_idle(piece))
            radv_ps5_piece_reserve(range->pieces, i);
      } else if (piece->mapped) {
         done = (radv_ps5_pieces_scarce && radv_ps5_piece_idle(&left) && radv_ps5_piece_reserve(range->pieces, i)) ||
                radv_ps5_vrange_fill(range->cpu + at, span);
      }
      if (done)
         memcpy(piece->bound, left.bound, sizeof(piece->bound));
      at += span;
   }
   simple_mtx_unlock(&radv_ps5_pieces_lock);
   return done;
}

bool
radv_ps5_platform_init(void)
{
   call_once(&radv_ps5_once, radv_ps5_platform_once);
   return radv_ps5_ready;
}
