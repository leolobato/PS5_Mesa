/*
 * Copyright © 2026 Mihawk
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef RADV_PS5_PLATFORM_H
#define RADV_PS5_PLATFORM_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* What the PS5 winsys needs from the console: direct memory the CPU and the GPU
 * share at one address, submission of PM4 words, and the CPU cache control the
 * GPU's view of that memory requires. On the console these are the exported
 * kernel and AGC functions (ps5platform/kernel.h, ps5platform/agc.h); a host
 * build models them, so the driver runs on a PC for everything that does not
 * need the GPU to execute (device creation, pipeline compilation, API tests).
 */

/* The high word the shaders' 32-bit pointers carry. Everything RADV reaches
 * through one -- descriptor sets, push constants, vertex-buffer descriptors,
 * shader code -- is a RADEON_FLAG_32BIT buffer in this word's 4 GiB window
 * (PS5_Vulkan R86-R88: resources the GPU is handed a full address for may lie
 * anywhere below 2^47). */
#define RADV_PS5_ADDRESS32_HI 2u
#define RADV_PS5_WINDOW_BASE ((uint64_t)RADV_PS5_ADDRESS32_HI << 32)
#define RADV_PS5_WINDOW_BYTES (UINT64_C(1) << 32)

/* The GPU reaches full addresses below this, and so does the user half of the
 * CPU's address space. */
#define RADV_PS5_GPU_ADDRESS_LIMIT (UINT64_C(1) << 47)

/* Direct memory is granted in 16 KiB pages; allocations of at least 2 MiB get
 * 2 MiB alignment, which is also the granule of the device-memory region. */
#define RADV_PS5_PAGE_BYTES UINT64_C(0x4000)
#define RADV_PS5_LARGE_BYTES UINT64_C(0x200000)

struct radv_ps5_memory {
   /* The CPU mapping, which is also the GPU address. */
   uint8_t *cpu;
   uint64_t bytes;
   /* The direct-memory allocation behind it; -1 on the host. */
   int64_t physical;
   /* The device-memory region granules the mapping took, if any, or the
    * window's replay range's (window_replay). */
   uint32_t granule;
   uint32_t granules;
   bool window_replay;
   /* A sparse range: what each of its 2 MiB pieces holds
    * (radv_ps5_pieces_init). NULL if every page of it stays mapped. */
   struct radv_ps5_pieces *pieces;
   /* Set by an allocation that failed: there was memory and an address for it,
    * and the kernel refused to map it there. */
   bool map_refused;
};

/* Initialises AGC once per process. It has to run from the title's own
 * executable, which the driver archive is linked into. */
bool radv_ps5_platform_init(void);

/* Whether a replayable window buffer can be placed at its captured address
 * again, whatever else the process mapped since (radv_ps5_memory_alloc_replayable). */
bool radv_ps5_window_replayable(void);

/* Whether submitted words run on a GPU. The host model completes a submission
 * without running it. */
bool radv_ps5_platform_runs_gpu(void);

bool radv_ps5_memory_alloc(uint64_t bytes, uint64_t alignment, bool window32,
                           struct radv_ps5_memory *out);
void radv_ps5_memory_free(struct radv_ps5_memory *memory);
/* Memory for capture and replay. A capture outside the window goes at the
 * top of the device-memory region, away from everything else; a replay goes
 * at replay_va exactly or not at all (in the window, where the kernel places
 * buffers, only if nothing took the address since). */
bool radv_ps5_memory_alloc_replayable(uint64_t bytes, uint64_t alignment, bool window32, uint64_t replay_va,
                                      struct radv_ps5_memory *out);

/* Host memory the application allocated, given GPU read and write access
 * where the CPU keeps its own: the GPU then reaches it at the CPU's address
 * (VK_EXT_external_memory_host). Whole pages. */
bool radv_ps5_memory_grant_gpu(void *address, uint64_t bytes);

/* Sparse resources: a range reserved in the device-memory region, or in the
 * window for one the shaders reach through a 32-bit pointer (a descriptor
 * buffer), unbound until pieces of a buffer's memory are bound into it.
 * Offsets and sizes are whole pages. */
/* Placed for capture and replay as radv_ps5_memory_alloc_replayable places
 * buffers when replayable or replay_va is set. */
bool radv_ps5_vrange_reserve(uint64_t bytes, bool window32, bool replayable, uint64_t replay_va,
                             struct radv_ps5_memory *out);
void radv_ps5_vrange_release(struct radv_ps5_memory *range);
/* Binds bytes of memory, from memory_offset on, at offset in the range; a NULL
 * memory unbinds them. */
bool radv_ps5_vrange_bind(struct radv_ps5_memory *range, uint64_t offset, uint64_t bytes,
                          const struct radv_ps5_memory *memory, uint64_t memory_offset);
/* Counts the page tables of a buffer outside the window as it comes (1) and
 * goes (-1). */
void radv_ps5_vrange_count_memory(const struct radv_ps5_memory *memory, int direction);
/* Whether pieces with nothing bound have to stop keeping a page table. The
 * caller then calls radv_ps5_vrange_sweep with no GPU work running that could
 * read them. */
bool radv_ps5_vrange_sweep_due(void);
void radv_ps5_vrange_sweep(void);
/* The GPU stopped before a sweep could run: nothing waits for it again. */
void radv_ps5_vrange_sweep_cancel(void);
/* After a mapping was refused (map_refused): makes a sweep due unless there
 * was one, and says whether trying again can help. */
bool radv_ps5_vrange_run_short(void);
uint64_t radv_ps5_vrange_space_bytes(void);

/* The direct-memory pool, which the CPU draws on too, and what it has left. */
uint64_t radv_ps5_memory_pool_bytes(void);
uint64_t radv_ps5_memory_available_bytes(void);

/* Writes back and invalidates the CPU cache lines of a range, and orders the
 * evictions before what follows. */
void radv_ps5_cpu_flush(const void *address, size_t bytes);

/* Submits count PM4 words at words (GPU-visible memory whose CPU lines have
 * been flushed). The words end with a packet that writes marker_value to
 * marker once they have run; the host model writes it at once. */
int radv_ps5_submit(uint32_t *words, uint32_t count, volatile uint32_t *marker, uint32_t marker_value);
/* The suspend point that makes the console start what was submitted; 0 or the
 * system software's error. Nothing to do in the host model. */
int radv_ps5_suspend_point(void);
/* The tessellation factor ring the GPU uses from the next submission on (AGC
 * owns its registers); 0 or the system software's error. */
int radv_ps5_set_tess_factor_ring(uint64_t va, uint32_t size);

/* Maps memory's direct memory a second time for the CPU, at address, replacing
 * whatever the range held (a placed mapping). */
bool radv_ps5_memory_map_at(const struct radv_ps5_memory *memory, void *address);
/* Undoes it, leaving the range reserved if reserve is set. */
void radv_ps5_memory_unmap_at(void *address, uint64_t bytes, bool reserve);
/* VGT_HS_OFFCHIP_PARAM's fields for the next submissions (AGC owns it too);
 * 0 or the system software's error. */
int radv_ps5_set_hs_offchip_param(uint32_t granularity, uint32_t buffering);

uint64_t radv_ps5_now_ns(void);
void radv_ps5_sleep_us(unsigned microseconds);

#endif /* RADV_PS5_PLATFORM_H */
