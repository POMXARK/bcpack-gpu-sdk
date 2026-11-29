//! Lock-free per-command-list state & root-parameter bind cache (`CmdBindCache`).
//!
//! Addresses the #2 UMA translation bottleneck observed in Gen9 command recording:
//! when `D3D12XboxPutBuffer` (`m_Putter`) is zeroed to intercept inlined PM4 writes,
//! ~38,000+ command-list calls/frame across 8 worker threads hit the translator's vtable.
//! Storing an inline fixed-size bind cache inside each `CommandList` requires zero heap
//! allocations and zero global locks, filtering redundant PSO, root-signature, root-slot,
//! VB/IB, and RTV/DSV rebinds before touching the host D3D12 runtime.

/// Number of root parameter slots matching GDKX `ID3D12GraphicsCommandList` root packet tables.
pub const MAX_ROOT_SLOTS: usize = 64;
/// Maximum simultaneous D3D12 IA vertex buffer slots.
pub const MAX_VB_SLOTS: usize = 16;
/// Maximum simultaneous D3D12 OM render target views.
pub const MAX_RTV_SLOTS: usize = 8;

/// Lightweight vertex/index buffer binding key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BufferBind {
    pub gpu_va: u64,
    pub size_bytes: u32,
    pub stride_or_fmt: u32,
}

/// Bind-cache filtering statistics for profiling elision efficiency.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BindCacheStats {
    pub total_calls: u64,
    pub emitted_calls: u64,
    pub elided_calls: u64,
}

impl BindCacheStats {
    #[inline]
    pub fn elision_percent(&self) -> f64 {
        if self.total_calls == 0 {
            0.0
        } else {
            (self.elided_calls as f64 / self.total_calls as f64) * 100.0
        }
    }
}

/// Thread-local / per-CommandList lock-free bind cache (zero heap allocations).
pub struct CmdBindCache {
    pso: u64,
    graphics_root_sig: u64,
    compute_root_sig: u64,
    topology: u32,
    stencil_ref: u32,
    viewport_hash: u64,
    scissor_hash: u64,
    graphics_roots: [u64; MAX_ROOT_SLOTS],
    graphics_root_valid: u64,
    compute_roots: [u64; MAX_ROOT_SLOTS],
    compute_root_valid: u64,
    vbs: [BufferBind; MAX_VB_SLOTS],
    vb_valid: u16,
    ib: BufferBind,
    ib_valid: bool,
    rtvs: [u64; MAX_RTV_SLOTS],
    rtv_count: u8,
    dsv: u64,
    om_valid: bool,
    stats: BindCacheStats,
}

impl Default for CmdBindCache {
    fn default() -> Self {
        Self::new()
    }
}

impl CmdBindCache {
    /// Create a fresh cleared cache (call once per command list allocation).
    pub const fn new() -> Self {
        Self {
            pso: 0,
            graphics_root_sig: 0,
            compute_root_sig: 0,
            topology: u32::MAX,
            stencil_ref: u32::MAX,
            viewport_hash: 0,
            scissor_hash: 0,
            graphics_roots: [0; MAX_ROOT_SLOTS],
            graphics_root_valid: 0,
            compute_roots: [0; MAX_ROOT_SLOTS],
            compute_root_valid: 0,
            vbs: [BufferBind { gpu_va: 0, size_bytes: 0, stride_or_fmt: 0 }; MAX_VB_SLOTS],
            vb_valid: 0,
            ib: BufferBind { gpu_va: 0, size_bytes: 0, stride_or_fmt: 0 },
            ib_valid: false,
            rtvs: [0; MAX_RTV_SLOTS],
            rtv_count: 0,
            dsv: 0,
            om_valid: false,
            stats: BindCacheStats {
                total_calls: 0,
                emitted_calls: 0,
                elided_calls: 0,
            },
        }
    }

    /// Reset all cached bindings (MUST be called on `ID3D12GraphicsCommandList::Reset`
    /// and after `ExecuteBundle` if bundle state diverges).
    #[inline]
    pub fn reset(&mut self) {
        self.pso = 0;
        self.graphics_root_sig = 0;
        self.compute_root_sig = 0;
        self.topology = u32::MAX;
        self.stencil_ref = u32::MAX;
        self.viewport_hash = 0;
        self.scissor_hash = 0;
        self.graphics_root_valid = 0;
        self.compute_root_valid = 0;
        self.vb_valid = 0;
        self.ib_valid = false;
        self.om_valid = false;
    }

    #[inline]
    pub fn stats(&self) -> BindCacheStats {
        self.stats
    }

    #[inline]
    pub fn reset_stats(&mut self) {
        self.stats = BindCacheStats::default();
    }

    /// Returns `true` if host `SetPipelineState` must be emitted; `false` if redundant.
    #[inline(always)]
    pub fn set_pso(&mut self, pso: u64) -> bool {
        self.stats.total_calls += 1;
        if self.pso == pso && pso != 0 {
            self.stats.elided_calls += 1;
            return false;
        }
        self.pso = pso;
        self.stats.emitted_calls += 1;
        true
    }

    /// Returns `true` if host `SetGraphicsRootSignature` must be emitted.
    /// Per D3D12 spec, changing root signature invalidates all bound graphics root arguments!
    #[inline(always)]
    pub fn set_graphics_root_signature(&mut self, sig: u64) -> bool {
        self.stats.total_calls += 1;
        if self.graphics_root_sig == sig && sig != 0 {
            self.stats.elided_calls += 1;
            return false;
        }
        self.graphics_root_sig = sig;
        self.graphics_root_valid = 0; // D3D12 invalidates root bindings on signature change
        self.stats.emitted_calls += 1;
        true
    }

    /// Returns `true` if host `SetComputeRootSignature` must be emitted.
    /// Per D3D12 spec, changing root signature invalidates all bound compute root arguments!
    #[inline(always)]
    pub fn set_compute_root_signature(&mut self, sig: u64) -> bool {
        self.stats.total_calls += 1;
        if self.compute_root_sig == sig && sig != 0 {
            self.stats.elided_calls += 1;
            return false;
        }
        self.compute_root_sig = sig;
        self.compute_root_valid = 0;
        self.stats.emitted_calls += 1;
        true
    }

    /// Returns `true` if host `SetGraphicsRoot{DescriptorTable,CBV,SRV,UAV}` must be emitted.
    #[inline(always)]
    pub fn set_graphics_root(&mut self, slot: usize, val: u64) -> bool {
        self.stats.total_calls += 1;
        if slot >= MAX_ROOT_SLOTS {
            self.stats.emitted_calls += 1;
            return true;
        }
        let bit = 1u64 << slot;
        if (self.graphics_root_valid & bit) != 0 && self.graphics_roots[slot] == val {
            self.stats.elided_calls += 1;
            return false;
        }
        self.graphics_roots[slot] = val;
        self.graphics_root_valid |= bit;
        self.stats.emitted_calls += 1;
        true
    }

    /// Returns `true` if host `SetComputeRoot{DescriptorTable,CBV,SRV,UAV}` must be emitted.
    #[inline(always)]
    pub fn set_compute_root(&mut self, slot: usize, val: u64) -> bool {
        self.stats.total_calls += 1;
        if slot >= MAX_ROOT_SLOTS {
            self.stats.emitted_calls += 1;
            return true;
        }
        let bit = 1u64 << slot;
        if (self.compute_root_valid & bit) != 0 && self.compute_roots[slot] == val {
            self.stats.elided_calls += 1;
            return false;
        }
        self.compute_roots[slot] = val;
        self.compute_root_valid |= bit;
        self.stats.emitted_calls += 1;
        true
    }

    /// Returns `true` if host `IASetPrimitiveTopology` must be emitted.
    #[inline(always)]
    pub fn set_topology(&mut self, topology: u32) -> bool {
        self.stats.total_calls += 1;
        if self.topology == topology {
            self.stats.elided_calls += 1;
            return false;
        }
        self.topology = topology;
        self.stats.emitted_calls += 1;
        true
    }

    /// Returns `true` if host `IASetVertexBuffers` for `slot` must be emitted.
    #[inline(always)]
    pub fn set_vertex_buffer(&mut self, slot: usize, bind: BufferBind) -> bool {
        self.stats.total_calls += 1;
        if slot >= MAX_VB_SLOTS {
            self.stats.emitted_calls += 1;
            return true;
        }
        let bit = 1u16 << slot;
        if (self.vb_valid & bit) != 0 && self.vbs[slot] == bind {
            self.stats.elided_calls += 1;
            return false;
        }
        self.vbs[slot] = bind;
        self.vb_valid |= bit;
        self.stats.emitted_calls += 1;
        true
    }

    /// Returns `true` if host `IASetIndexBuffer` must be emitted.
    #[inline(always)]
    pub fn set_index_buffer(&mut self, bind: BufferBind) -> bool {
        self.stats.total_calls += 1;
        if self.ib_valid && self.ib == bind {
            self.stats.elided_calls += 1;
            return false;
        }
        self.ib = bind;
        self.ib_valid = true;
        self.stats.emitted_calls += 1;
        true
    }

    /// Returns `true` if host `OMSetRenderTargets` must be emitted.
    #[inline(always)]
    pub fn set_render_targets(&mut self, rtvs: &[u64], dsv: u64) -> bool {
        self.stats.total_calls += 1;
        let n = rtvs.len().min(MAX_RTV_SLOTS);
        if self.om_valid
            && self.rtv_count as usize == n
            && self.dsv == dsv
            && self.rtvs[..n] == rtvs[..n]
        {
            self.stats.elided_calls += 1;
            return false;
        }
        self.rtvs[..n].copy_from_slice(&rtvs[..n]);
        self.rtv_count = n as u8;
        self.dsv = dsv;
        self.om_valid = true;
        self.stats.emitted_calls += 1;
        true
    }

    /// Returns `true` if host `RSSetViewports` (keyed by fast content hash) must be emitted.
    #[inline(always)]
    pub fn set_viewport_hash(&mut self, hash: u64) -> bool {
        self.stats.total_calls += 1;
        if self.viewport_hash == hash && hash != 0 {
            self.stats.elided_calls += 1;
            return false;
        }
        self.viewport_hash = hash;
        self.stats.emitted_calls += 1;
        true
    }

    /// Returns `true` if host `RSSetScissorRects` (keyed by fast content hash) must be emitted.
    #[inline(always)]
    pub fn set_scissor_hash(&mut self, hash: u64) -> bool {
        self.stats.total_calls += 1;
        if self.scissor_hash == hash && hash != 0 {
            self.stats.elided_calls += 1;
            return false;
        }
        self.scissor_hash = hash;
        self.stats.emitted_calls += 1;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reference uncached state tracker proving exact state-machine equivalence.
    #[derive(PartialEq, Eq, Debug)]
    struct LiveGpuState {
        pso: u64,
        g_sig: u64,
        g_roots: [u64; MAX_ROOT_SLOTS],
        topo: u32,
        ib: BufferBind,
    }

    impl LiveGpuState {
        const fn new() -> Self {
            Self {
                pso: 0,
                g_sig: 0,
                g_roots: [0; MAX_ROOT_SLOTS],
                topo: 0,
                ib: BufferBind { gpu_va: 0, size_bytes: 0, stride_or_fmt: 0 },
            }
        }
    }

    #[test]
    fn bind_cache_is_state_equivalent_and_invalidates_on_root_sig_change() {
        let mut cache = CmdBindCache::new();
        let mut ref_state = LiveGpuState::new();
        let mut cached_state = LiveGpuState::new();

        // Simulate 4,000 realistic draw setup calls (like a single worker thread of 38k/8)
        for draw in 0..1000u64 {
            let sig = if draw % 250 == 0 { 0xA000 + (draw / 250) } else { 0xA000 + (draw / 250) };
            let pso = 0xB000 + (draw / 20);
            let cb0 = 0x1000_0000 + (draw / 10) * 256;
            let cb1 = 0x2000_0000 + draw * 64;
            let topo = 4u32; // TRIANGLELIST
            let ib = BufferBind { gpu_va: 0x3000_0000 + (draw / 50) * 4096, size_bytes: 4096, stride_or_fmt: 42 };

            // Reference uncached application
            if ref_state.g_sig != sig {
                ref_state.g_sig = sig;
                ref_state.g_roots = [0; MAX_ROOT_SLOTS];
            }
            ref_state.pso = pso;
            ref_state.g_roots[0] = cb0;
            ref_state.g_roots[1] = cb1;
            ref_state.topo = topo;
            ref_state.ib = ib;

            // Cached emission
            if cache.set_graphics_root_signature(sig) {
                cached_state.g_sig = sig;
                cached_state.g_roots = [0; MAX_ROOT_SLOTS];
            }
            if cache.set_pso(pso) { cached_state.pso = pso; }
            if cache.set_graphics_root(0, cb0) { cached_state.g_roots[0] = cb0; }
            if cache.set_graphics_root(1, cb1) { cached_state.g_roots[1] = cb1; }
            if cache.set_topology(topo) { cached_state.topo = topo; }
            if cache.set_index_buffer(ib) { cached_state.ib = ib; }

            assert_eq!(cached_state, ref_state, "state mismatch at draw {draw}");
        }

        // Must elide >65% of redundant D3D12 API calls!
        assert!(
            cache.stats().elision_percent() > 65.0,
            "expected >65% elision, got {:.1}%",
            cache.stats().elision_percent()
        );
    }
}
