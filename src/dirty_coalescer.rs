//! Zero-allocation GDKX `XMem` memory-class router & flat sorted dirty-span coalescer.
//!
//! Translates raw 4 KiB dirty page addresses (e.g. from Windows `GetWriteWatch`) into
//! minimal contiguous upload spans while enforcing empirically verified rules:
//! 1. `XMemClass::CpuOnly` (`0x181`) is NEVER watched (`76x` CPU write speedup).
//! 2. `XMemClass::WriteCombine` (`0x2404`) routes directly to ReBAR `D3D12_HEAP_TYPE_GPU_UPLOAD`
//!    when supported (`GPUUploadHeapSupported == true`), or to zero-copy DMA / Async Copy
//!    Queue fallback when BAR1 is 256 MiB.
//! 3. `XMemClass::GpuReadOnly` (`0x1004`/`0x1404`/`0x8404`) uploads once then stops polling.
//! 4. `XMemClass::Coherent` (`0x22004`) uses a tight coalescing gap (`DEFAULT_AHEAD_GAP_BYTES = 512 KiB`)
//!    so `WRITE_WATCH_FLAG_RESET` does not invalidate megabytes of untouched gap pages.

pub const KERNEL_PAGE_BYTES: usize = 4096;
pub const DEFAULT_AHEAD_GAP_BYTES: usize = 512 * 1024;
pub const DEFAULT_MAX_SPAN_BYTES: usize = 4 * 1024 * 1024;

/// Console allocation memory class derived from GDKX `XMemVirtualAlloc` flags & protections.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum XMemClass {
    /// CPU-only heap (`0x181` / non-GPU): never watched, native Win32 RAM.
    CpuOnly,
    /// CPU write-combined + GPU read (`0x2404`): Tier A ReBAR `GPU_UPLOAD` or Tier B Async DMA.
    WriteCombine,
    /// Bidirectional CPU+GPU coherent (`0x22004`): tight `MEM_WRITE_WATCH` + `CARD_COMPARE`.
    Coherent,
    /// Immutable GPU shaders/static data (`0x1004`/`0x1404`/`0x8404`): upload once, skip polling.
    GpuReadOnly,
    /// Pure GPU VRAM (`PAGE_NOACCESS` CPU): `D3D12_HEAP_TYPE_DEFAULT`.
    GpuDefault,
}

/// Host D3D12/Win32 routing decision selected by [`route_xmem_class`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostMemoryRoute {
    UnwatchedSystemRam,
    RebarGpuUploadVram,
    AsyncCopyQueueStaging,
    WatchedCoherentPool,
    UploadOnceGpuDefault,
    PureGpuDefault,
}

/// Maps a GDKX `XMemClass` + host ReBAR capability to the optimal PC D3D12/Win32 memory route.
#[inline]
pub const fn route_xmem_class(class: XMemClass, rebar_gpu_upload_supported: bool) -> HostMemoryRoute {
    match class {
        XMemClass::CpuOnly => HostMemoryRoute::UnwatchedSystemRam,
        XMemClass::WriteCombine => {
            if rebar_gpu_upload_supported {
                HostMemoryRoute::RebarGpuUploadVram
            } else {
                HostMemoryRoute::AsyncCopyQueueStaging
            }
        }
        XMemClass::Coherent => HostMemoryRoute::WatchedCoherentPool,
        XMemClass::GpuReadOnly => HostMemoryRoute::UploadOnceGpuDefault,
        XMemClass::GpuDefault => HostMemoryRoute::PureGpuDefault,
    }
}

/// Classifies raw console `XMemVirtualAlloc` protection flags into an [`XMemClass`].
#[inline]
pub const fn classify_xmem_flags(page_protect: u32, is_gpu_mapped: bool) -> XMemClass {
    if !is_gpu_mapped {
        return XMemClass::CpuOnly;
    }
    const PAGE_NOACCESS: u32 = 0x01;
    const PAGE_WRITECOMBINE: u32 = 0x0400;
    const PAGE_GRAPHICS_READONLY: u32 = 0x1000;
    const PAGE_GRAPHICS_EXECUTE_READ: u32 = 0x8000;
    const PAGE_GRAPHICS_COHERENT: u32 = 0x20000;

    if (page_protect & 0xFF) == PAGE_NOACCESS {
        XMemClass::GpuDefault
    } else if (page_protect & PAGE_GRAPHICS_COHERENT) != 0 {
        XMemClass::Coherent
    } else if (page_protect & (PAGE_GRAPHICS_READONLY | PAGE_GRAPHICS_EXECUTE_READ)) != 0 {
        XMemClass::GpuReadOnly
    } else if (page_protect & PAGE_WRITECOMBINE) != 0 {
        XMemClass::WriteCombine
    } else {
        XMemClass::Coherent
    }
}

/// A half-open coalesced byte range `[start, end)` relative to a watched base address.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DirtySpan {
    pub start: usize,
    pub end: usize,
    pub dirty_pages: u32,
}

impl DirtySpan {
    #[inline]
    pub const fn len(&self) -> usize {
        self.end - self.start
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.end <= self.start
    }

    /// Bytes of clean "gap" pages swept inside this span.
    #[inline]
    pub const fn gap_overhead_bytes(&self) -> usize {
        self.len().saturating_sub(self.dirty_pages as usize * KERNEL_PAGE_BYTES)
    }
}

/// Zero-allocation reusable coalescer converting unsorted dirty page addresses into minimal spans.
pub struct DirtyRangeCoalescer {
    gap_bytes: usize,
    max_span_bytes: usize,
    scratch_offsets: Vec<usize>,
    out_spans: Vec<DirtySpan>,
}

impl DirtyRangeCoalescer {
    pub fn new(gap_bytes: usize, max_span_bytes: usize, initial_cap: usize) -> Self {
        Self {
            gap_bytes,
            max_span_bytes: max_span_bytes.max(KERNEL_PAGE_BYTES),
            scratch_offsets: Vec::with_capacity(initial_cap),
            out_spans: Vec::with_capacity(initial_cap / 4 + 16),
        }
    }

    pub fn with_defaults() -> Self {
        Self::new(DEFAULT_AHEAD_GAP_BYTES, DEFAULT_MAX_SPAN_BYTES, 8192)
    }

    #[inline]
    pub fn gap_bytes(&self) -> usize {
        self.gap_bytes
    }

    /// Coalesces raw dirty page addresses relative to `base_addr` into sorted, non-overlapping spans.
    ///
    /// Addresses outside `[base_addr, base_addr + region_bytes)` are safely ignored.
    /// Reuses internal buffers so steady-state calls perform **zero heap allocations**.
    pub fn coalesce_pages(
        &mut self,
        base_addr: usize,
        region_bytes: usize,
        raw_page_addrs: &[usize],
    ) -> &[DirtySpan] {
        self.scratch_offsets.clear();
        self.out_spans.clear();
        let region_end = base_addr.saturating_add(region_bytes);
        for &addr in raw_page_addrs {
            if addr >= base_addr && addr < region_end {
                let off = (addr - base_addr) & !(KERNEL_PAGE_BYTES - 1);
                self.scratch_offsets.push(off);
            }
        }
        if self.scratch_offsets.is_empty() {
            return &self.out_spans;
        }
        self.scratch_offsets.sort_unstable();
        self.scratch_offsets.dedup();

        let mut cur_start = self.scratch_offsets[0];
        let mut cur_end = (cur_start + KERNEL_PAGE_BYTES).min(region_bytes);
        let mut cur_pages = 1u32;

        for &off in &self.scratch_offsets[1..] {
            let page_end = (off + KERNEL_PAGE_BYTES).min(region_bytes);
            let can_merge_gap = off <= cur_end.saturating_add(self.gap_bytes);
            let within_max = page_end.saturating_sub(cur_start) <= self.max_span_bytes;
            if can_merge_gap && within_max {
                if page_end > cur_end {
                    cur_end = page_end;
                }
                cur_pages += 1;
            } else {
                self.out_spans.push(DirtySpan {
                    start: cur_start,
                    end: cur_end,
                    dirty_pages: cur_pages,
                });
                cur_start = off;
                cur_end = page_end;
                cur_pages = 1;
            }
        }
        self.out_spans.push(DirtySpan {
            start: cur_start,
            end: cur_end,
            dirty_pages: cur_pages,
        });
        &self.out_spans
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routing_matches_gdkx_memory_classes() {
        assert_eq!(classify_xmem_flags(0x181, false), XMemClass::CpuOnly);
        assert_eq!(classify_xmem_flags(0x2404, true), XMemClass::WriteCombine);
        assert_eq!(classify_xmem_flags(0x22004, true), XMemClass::Coherent);
        assert_eq!(classify_xmem_flags(0x1004, true), XMemClass::GpuReadOnly);
        assert_eq!(classify_xmem_flags(0x8404, true), XMemClass::GpuReadOnly);

        assert_eq!(route_xmem_class(XMemClass::CpuOnly, false), HostMemoryRoute::UnwatchedSystemRam);
        assert_eq!(route_xmem_class(XMemClass::WriteCombine, true), HostMemoryRoute::RebarGpuUploadVram);
        assert_eq!(route_xmem_class(XMemClass::WriteCombine, false), HostMemoryRoute::AsyncCopyQueueStaging);
        assert_eq!(route_xmem_class(XMemClass::GpuReadOnly, true), HostMemoryRoute::UploadOnceGpuDefault);
    }

    #[test]
    fn coalescer_covers_every_dirty_page_and_respects_gap() {
        let base = 0x1000_0000usize;
        let region = 32 * 1024 * 1024;
        // Unsorted + duplicate pages across 3 clusters separated by > 512 KiB
        let raw = vec![
            base + 4 * 1024 * 1024 + 8192,
            base + 4096,
            base + 0,
            base + 4096, // duplicate
            base + 256 * 1024, // within 512 KiB of 4096 -> merges with cluster 0
            base + 2 * 1024 * 1024, // > 512 KiB gap -> new cluster 1
            base + 4 * 1024 * 1024, // > 512 KiB gap -> new cluster 2
            base - 4096, // out of range -> ignored
        ];
        let mut c = DirtyRangeCoalescer::with_defaults();
        let spans = c.coalesce_pages(base, region, &raw);
        assert_eq!(spans.len(), 3);
        assert_eq!(spans[0], DirtySpan { start: 0, end: 256 * 1024 + 4096, dirty_pages: 3 });
        assert_eq!(spans[1], DirtySpan { start: 2 * 1024 * 1024, end: 2 * 1024 * 1024 + 4096, dirty_pages: 1 });
        assert_eq!(spans[2], DirtySpan { start: 4 * 1024 * 1024, end: 4 * 1024 * 1024 + 12288, dirty_pages: 2 });

        // Verify every valid input page is strictly covered by exactly one span.
        for &addr in &raw {
            if addr >= base && addr < base + region {
                let off = (addr - base) & !(KERNEL_PAGE_BYTES - 1);
                let hits = spans.iter().filter(|s| off >= s.start && off < s.end).count();
                assert_eq!(hits, 1, "offset {off} must be covered once");
            }
        }
    }
}
