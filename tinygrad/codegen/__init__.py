from typing import cast
from dataclasses import replace
import itertools
from tinygrad.helpers import DISABLE_FAST_IDIV, DEVECTORIZE, TRANSCENDENTAL, SPEC, DEBUG, VIZ, IMAGE, TracingKey, Context, getenv, prod
from tinygrad.uop.ops import PatternMatcher, graph_rewrite, UOp, pm_lower_index_dtype, Ops, UPat, track_rewrites, KernelInfo, pyrender, _substitute, AxisType
from tinygrad.dtype import PtrDType
from tinygrad.uop.spec import type_verify, program_spec, kernel_spec
from tinygrad.renderer import Renderer, ProgramSpec, Estimates
from tinygrad.dtype import dtypes
from tinygrad.helpers import panic
from tinygrad.codegen.opt import Opt

# import all pattern matchers here
from tinygrad.codegen.gpudims import pm_add_gpudims
from tinygrad.uop.symbolic import sym, symbolic_simple, gep_pushing, symbolic, pm_move_where_on_load
from tinygrad.uop.decompositions import get_late_rewrite_patterns, get_transcendental_patterns, pm_dtype_decomps
from tinygrad.codegen.late.expander import expander, pm_pre_expander, pm_group_for_reduce
from tinygrad.codegen.late.devectorizer import load_store_folding, load_store_indexing, devectorize, pm_reduce, \
  ReduceContext, correct_load_store, pm_render, pm_add_loads, pm_make_images
from tinygrad.codegen.opt.postrange import apply_opts
from tinygrad.codegen.simplify import pm_simplify_ranges, pm_flatten_range, pm_split_ranges, pm_load_collapse
from tinygrad.schedule.rangeify import pm_add_buffers_local, rangeify_codegen, pm_mops, pm_syntactic_sugar, pm_store_ranges
from tinygrad.codegen.late.linearizer import CFGContext, pm_split_ends, pm_add_control_flow, linearize
from tinygrad.renderer.amd.elf import do_assemble_amd

def full_rewrite_to_sink(sink:UOp, ren:Renderer|None=None, optimize:bool=True) -> UOp:
  if ren is None: ren = Renderer()

  if VIZ: graph_rewrite(sink, PatternMatcher([]), name="View Base AST")
  if DEBUG >= 5: print(pyrender(sink))
  if SPEC: type_verify(sink, kernel_spec)

  # preprocess
  sink = graph_rewrite(sink, pm_mops+pm_syntactic_sugar+pm_store_ranges, ctx=itertools.count(1000), name="early movement ops", bottom_up=True)

  # first we optimize
  if optimize:
    # collapse loads reduce (indexing by a tensor)
    sink = graph_rewrite(sink, pm_load_collapse, name="load collapse")

    # split ranges
    sink = graph_rewrite(sink, pm_split_ranges+pm_flatten_range, ctx={}, name="split ranges")

    # symbolic (NOTE: this is a requirement for pm_simplify_ranges to be correct)
    sink = graph_rewrite(sink, sym+pm_flatten_range, name="initial symbolic")

    # optimize (schedule) the AST
    sink = graph_rewrite(sink, pm_flatten_range+pm_simplify_ranges, ctx={}, name="simplify ranges")

    # do postrange optimization, BEAM or hand_coded_optimizations
    sink = apply_opts(sink, ren)

  # ** expander (expand_rewrite) **
  sink = graph_rewrite(sink, sym+pm_move_where_on_load, name="postopt symbolic")

  # expand
  sink = graph_rewrite(sink, sym+pm_pre_expander+pm_group_for_reduce+expander, name="expander")

  # TC shared memory: DISABLED at this point (moved to after devectorizer)
  if False and getenv("TC_SMEM", 0) and ren.device in ("CUDA", "NV"):
    from tinygrad.dtype import AddrSpace as _AS
    wmma_nodes = [u for u in sink.toposort() if u.op == Ops.WMMA]
    if wmma_nodes:
      wmma_indices = set()
      for w in wmma_nodes:
        for u in w.toposort():
          if u.op == Ops.INDEX and any(p.op == Ops.PARAM for p in u.src[0].toposort()):
            wmma_indices.add(u)
      if wmma_indices:
        # Strategy: substitute each PARAM with AFTER(DEFINE_LOCAL, BARRIER(STORE))
        # The PARAM appears as src[0] of INDEX. When we swap PARAM → smem_param,
        # every INDEX that used this PARAM now points to shared memory.
        # The STORE copies global→shared, BARRIER ensures completion before reads.
        param_subs: dict[UOp, UOp] = {}
        smem_counter = itertools.count(500)
        for idx in wmma_indices:
          param = idx.src[0]
          if param in param_subs: continue
          # Create DEFINE_LOCAL matching the PARAM's type/size but with LOCAL addrspace
          base = param.dtype.base if hasattr(param.dtype, 'base') else dtypes.half
          size = param.dtype.size if hasattr(param.dtype, 'size') and param.dtype.size else 1024
          smem = UOp(Ops.DEFINE_LOCAL, base.ptr(size, addrspace=_AS.LOCAL), arg=next(smem_counter))
          # Cooperative store: each thread stores its element(s) from global to shared
          # Use the original INDEX (which reads from PARAM) as the source value
          # Store to smem at the same address
          do_store = smem.index(idx.src[1]).store(idx)
          barriered = do_store.barrier()
          # Replace PARAM with: AFTER(DEFINE_LOCAL, BARRIER(STORE(smem, global_data)))
          # This ensures: store→barrier→read ordering
          param_subs[param] = smem.after(barriered)

        if param_subs:
          sink = graph_rewrite(sink, _substitute, param_subs, bottom_up=True, walk=True, name="tc_smem")
          if DEBUG >= 2: print(f"TC_SMEM: swapped {len(param_subs)} PARAMs to shared memory")

  # add locals
  sink = graph_rewrite(sink, pm_add_buffers_local+rangeify_codegen, ctx=itertools.count(0), name="add local buffers")

  # ** devectorizer (full_graph_rewrite) **
  # remove reduce
  sink = graph_rewrite(sink, pm_reduce+gep_pushing, ctx=ReduceContext(), name="remove_reduce")

  # add gpu dims (late). this works after devectorize, but it's faster here
  sink = graph_rewrite(sink, pm_add_gpudims, ctx=ren, name="add gpudims")

  # **** optimizations are done, now we lower to actual code ****

  # add loads
  sink = graph_rewrite(sink, pm_add_loads, name="** add loads (code)")

  # TC shared memory tiling: bufferize WMMA input LOADs through shared memory (DISABLED — pre-add-buffers handles it)
  if False and getenv("TC_SMEM", 0) and ren.device in ("CUDA", "NV"):
    # Find LOAD ops that feed into WMMA and wrap them in BUFFERIZE→LOCAL
    wmma_nodes = [u for u in sink.toposort() if u.op == Ops.WMMA]
    if wmma_nodes:
      from tinygrad.dtype import AddrSpace as _AS
      from tinygrad.schedule.rangeify import BufferizeOpts as _BO
      # Collect all LOAD ops that are ancestors of WMMA
      wmma_loads = set()
      for w in wmma_nodes:
        for u in w.toposort():
          if u.op == Ops.LOAD and u.dtype != dtypes.float:  # skip accumulator loads (float)
            wmma_loads.add(u)
      if wmma_loads:
        # Find ranges for cooperative loading — need at least one
        all_ranges = [u for u in sink.toposort() if u.op == Ops.RANGE]
        local_warp_ranges = [r for r in all_ranges if isinstance(r.arg, tuple) and len(r.arg) >= 2
                             and r.arg[1] in {AxisType.LOCAL, AxisType.WARP}]
        if not local_warp_ranges:
          local_warp_ranges = [r for r in all_ranges if isinstance(r.arg, tuple) and len(r.arg) >= 2
                               and r.arg[1] in {AxisType.GLOBAL, AxisType.LOOP}][:1]
        # Bufferize each LOAD through shared memory
        # Use the LOAD's own ranges (the reduce loop range) for the tile dimensions
        subs = {}
        for load in wmma_loads:
          try:
            load_rngs = list(load.ranges.keys())
            if not load_rngs: continue
            subs[load] = load.bufferize(*load_rngs, arg=_BO(0, _AS.LOCAL))
          except Exception as e:
            if DEBUG >= 3: print(f"TC_SMEM: failed to bufferize LOAD: {e}")
        if subs:
          sink = graph_rewrite(sink, _substitute, subs, bottom_up=True, walk=True, name="tc_smem_loads")
          # Re-materialize the BUFFERIZE nodes as DEFINE_LOCAL + STORE + BARRIER
          sink = graph_rewrite(sink, pm_add_buffers_local+rangeify_codegen, ctx=itertools.count(100), name="tc smem buffers")
          if DEBUG >= 2: print(f"TC_SMEM: routed {len(subs)} WMMA LOADs through shared memory")

  # async shared memory copy: replace synchronous STORE→shared with cp.async
  if getenv("ASYNC_SMEM", 0) and ren.device in ("CUDA", "NV"):
    sink = graph_rewrite(sink, pm_async_store_to_shared, name="async shared memory")

  # create image buffers
  if IMAGE and ren.device in {"QCOM", "CL", "PYTHON"}: sink = graph_rewrite(sink, pm_make_images, name="create image buffers", bottom_up=True)

  # devectorize (TODO: does this need opts?)
  if DEVECTORIZE >= 2: pm_devectorize = sym+load_store_folding+load_store_indexing
  elif DEVECTORIZE: pm_devectorize = sym+devectorize+load_store_folding+correct_load_store+load_store_indexing
  else: pm_devectorize = sym+load_store_folding+correct_load_store+load_store_indexing
  if DEVECTORIZE >= 0: sink = graph_rewrite(sink, pm_devectorize, ctx=ren, name="devectorize")

  # TC shared memory: swap PARAM → DEFINE_LOCAL for WMMA inputs AFTER devectorizer
  # At this point, all INDEX ops are scalar (devectorized), so shared memory addressing works
  if getenv("TC_SMEM", 0) and ren.device in ("CUDA", "NV"):
    from tinygrad.dtype import AddrSpace as _AS
    # Find WMMA ops and their PARAM ancestors
    wmma_nodes = [u for u in sink.toposort() if u.op == Ops.WMMA]
    if wmma_nodes:
      wmma_params = set()
      for w in wmma_nodes:
        for u in w.toposort():
          if u.op == Ops.PARAM and u.dtype != dtypes.float.ptr(u.dtype.size if hasattr(u.dtype,'size') else 0):
            wmma_params.add(u)
      param_subs = {}
      smem_counter = itertools.count(500)
      coop_range_counter = itertools.count(900)
      # Compute per-PARAM tile sizes; skip PARAMs whose per-block tile exceeds the budget.
      # H100 (sm_90+) supports up to ~228KB dynamic shared memory per block (~116K halfs).
      # The CUDA renderer auto-switches static __shared__ → extern __shared__ pool when total > 48KB.
      # MAX_SMEM_HALFS_PER_PARAM caps each PARAM individually; total across all PARAMs must
      # also fit in the device's MAX_SHARED_MEMORY_PER_BLOCK_OPTIN limit.
      MAX_SMEM_HALFS_PER_PARAM = getenv("TC_SMEM_BUDGET_HALFS", 114688)  # 224KB per PARAM (sm_90 max)
      # Find global REDUCE range and its bound (used for K-tile decision)
      _ridx_range_global = None
      for u in sink.toposort():
        if u.op == Ops.RANGE and isinstance(u.arg, tuple) and u.arg[1] == AxisType.REDUCE:
          _ridx_range_global = u
      _n_reduce = (_ridx_range_global.src[0].arg
                   if _ridx_range_global is not None and _ridx_range_global.src and _ridx_range_global.src[0].op == Ops.CONST
                   else 1)
      param_tile_info = {}  # param -> (smem_size, indices, param_gidx_set, is_k_tile, ridx_stride, is_full_matrix)
      k_tiled_params = set()  # tracked here, used in read substitution below
      full_matrix_params: set[UOp] = set()  # PARAMs loaded as the full global matrix (no gidx zeroing)
      contiguous_params: set[UOp] = set()  # PARAMs whose per-block data is contiguous in global mem
      _bail = False
      for param in wmma_params:
        indices = [u for u in sink.toposort() if u.op == Ops.INDEX and u.src[0] is param]
        total_size = param.dtype.size if hasattr(param.dtype, 'size') and param.dtype.size else 1024
        param_gidx_set = set()
        for idx in indices:
          for u in idx.src[1].toposort():
            if u.op == Ops.SPECIAL and isinstance(u.arg, str) and u.arg.startswith('g'):
              param_gidx_set.add(u)
        n_blocks = prod([(s.src[0].arg if s.src and s.src[0].op == Ops.CONST else 1) for s in param_gidx_set]) if param_gidx_set else 1
        per_block_size = max(total_size // max(n_blocks, 1), 1024)
        # Find the gidx strides for this PARAM by inspecting MUL(gidx, const) patterns
        gidx_strides: dict[UOp, int] = {}
        for idx in indices:
          for u in idx.src[1].toposort():
            if u.op == Ops.MUL:
              for sp in param_gidx_set:
                if sp in u.src[0].toposort():
                  for s in u.src:
                    if s.op == Ops.CONST and isinstance(s.arg, int) and s.arg > 0:
                      gidx_strides[sp] = max(gidx_strides.get(sp, 0), s.arg)
        # Cooperative load is correct ONLY if per-block data is contiguous in global memory.
        # For matmul this means: max gidx stride == per_block_size (one block = one contiguous chunk).
        # Counter-example: 256x256 matrix B with M/N blocking — B per_block=32768 but col-stride=128.
        max_gidx_stride = max(gidx_strides.values()) if gidx_strides else per_block_size
        is_contiguous = (not gidx_strides) or (max_gidx_stride == per_block_size)
        if is_contiguous: contiguous_params.add(param)
        # K-tile detection: find ridx_stride for this PARAM
        _ridx_stride = None
        for idx in indices:
          if any(u is _ridx_range_global for u in idx.src[1].toposort()):
            for u in idx.src[1].toposort():
              if u.op == Ops.MUL and _ridx_range_global in u.src[0].toposort():
                for s in u.src:
                  if s.op == Ops.CONST and isinstance(s.arg, int) and s.arg > 1:
                    _ridx_stride = s.arg
            break
        # Decide load mode:
        #   1. per-block contiguous: load just this block's slice (most efficient)
        #   2. full-matrix: per-block is non-contiguous BUT the entire matrix fits in budget;
        #      load the whole global matrix into smem (each block redundantly, L2 caches it)
        #      and don't zero gidx in reads (smem mirrors global layout exactly)
        #   3. skip: neither fits → fall back to direct loads
        is_full_matrix = False
        if not is_contiguous:
          if total_size <= MAX_SMEM_HALFS_PER_PARAM and getenv("TC_SMEM_FULL_MATRIX", 1):
            is_full_matrix = True
            full_matrix_params.add(param)
          else:
            if DEBUG >= 2: print(f"TC_SMEM: skipping PARAM (non-contiguous, per_block={per_block_size}, total={total_size}, budget={MAX_SMEM_HALFS_PER_PARAM})")
            continue
        # K-tile if Ridx0 contiguously partitions per-block data AND user enables it
        # K-tile alone is slightly slower than load-once (more barriers/iters); it's the
        # foundation for double-buffered cp.async, where the slowdown is hidden by overlap.
        # K-tile is incompatible with full-matrix mode.
        is_k_tile = (not is_full_matrix and _ridx_stride is not None
                     and _ridx_stride * _n_reduce == per_block_size and getenv("TC_SMEM_KTILE", 0))
        smem_size = total_size if is_full_matrix else ((per_block_size // _n_reduce) if is_k_tile else per_block_size)
        if smem_size > MAX_SMEM_HALFS_PER_PARAM:
          if DEBUG >= 2: print(f"TC_SMEM: skipping PARAM — smem {smem_size} > {MAX_SMEM_HALFS_PER_PARAM} halfs")
          if is_full_matrix: full_matrix_params.discard(param)
          continue
        mode = 'full-matrix' if is_full_matrix else ('K-tile' if is_k_tile else 'load-once')
        if DEBUG >= 2: print(f"TC_SMEM: param per_block={per_block_size}, total={total_size}, mode={mode}, smem={smem_size}")
        param_tile_info[param] = (smem_size, indices, param_gidx_set, is_k_tile, _ridx_stride, is_full_matrix)
      # Iterate only PARAMs that survived the per-PARAM checks
      wmma_params = set(param_tile_info.keys())

      # Coalesced barrier setup: collect all per-PARAM store groups, then issue ONE
      # commit_group + wait_group + barrier covering ALL of them.
      per_param_groups: list[UOp] = []
      per_param_smems: list[tuple[UOp, UOp]] = []  # (param, smem)

      for param in wmma_params:
        base = param.dtype.base if hasattr(param.dtype, 'base') else dtypes.half
        tile_size, indices, _, is_k_tile, k_ridx_stride, is_full_matrix = param_tile_info[param]
        if is_k_tile: k_tiled_params.add(param)
        smem = UOp(Ops.DEFINE_LOCAL, base.ptr(tile_size, addrspace=_AS.LOCAL), arg=next(smem_counter))
        if indices:
          # Store from GLOBAL to SHARED memory
          # Shared memory addresses must be LOCAL (no gidx0 block offset)
          # Find SPECIAL ops (blockIdx) in the address and zero them out for smem
          param_copy = param.replace(tag="global_src")
          # Find all SPECIAL (blockIdx) ops in the address expressions
          specials = {}
          for idx in indices:
            for u in idx.src[1].toposort():
              if u.op == Ops.SPECIAL and 'g' in str(u.arg):
                specials[u] = UOp.const(dtypes.int, 0)
          # COOPERATIVE TILE LOADING
          # Instead of each thread storing its own elements, ALL threads
          # cooperatively load a contiguous tile from global → shared memory.
          # Each thread loads tile_size/n_threads elements at coalesced addresses.
          stores = []

          # Find gidx SPECIAL ops to zero out in shared memory addresses
          gidx_zeros = {}
          for idx in indices:
            for u in idx.src[1].toposort():
              if u.op == Ops.SPECIAL and isinstance(u.arg, str) and u.arg.startswith('g'):
                gidx_zeros[u] = UOp.const(u.dtype, 0)

          # Find the REDUCE range (Ridx0) and ALL threadIdx SPECIAL ops
          ridx_range = None
          lidx_specials = {}  # arg -> UOp, e.g. 'lidx0' -> UOp, 'lidx1' -> UOp
          for u in sink.toposort():
            if u.op == Ops.RANGE and isinstance(u.arg, tuple) and u.arg[1] == AxisType.REDUCE:
              ridx_range = u
            if u.op == Ops.SPECIAL and isinstance(u.arg, str) and u.arg.startswith('lidx'):
              lidx_specials[u.arg] = u
          lidx_special = lidx_specials.get('lidx0')

          # Compute tile_base: the starting global address for this reduce iteration
          # Find an INDEX address that depends on Ridx0 and extract the Ridx0 coefficient
          ridx_stride = None
          sample_idx = None
          for idx in indices:
            ridx_in_addr = [u for u in idx.src[1].toposort() if u is ridx_range]
            if ridx_in_addr:
              sample_idx = idx
              # The stride of Ridx0 in the address = addr(Ridx0=1) - addr(Ridx0=0)
              # Approximate: find MUL(Ridx0, const) in the address
              for u in idx.src[1].toposort():
                if u.op == Ops.MUL and ridx_range in u.src[0].toposort():
                  for s in u.src:
                    if s.op == Ops.CONST and isinstance(s.arg, int) and s.arg > 1:
                      ridx_stride = s.arg
              break

          if sample_idx is not None and ridx_stride is not None and lidx_special is not None:
            # COOPERATIVE STORE using ALL threads (lidx0 + lidx1*lidx0_range + ...)
            # Compute linear thread ID from all lidx dimensions
            lidx0_range = lidx_special.src[0].arg if lidx_special.src and lidx_special.src[0].op == Ops.CONST else 32
            linear_tid = lidx_special  # start with lidx0
            n_threads_val = lidx0_range
            # Add higher lidx dimensions: lidx1, lidx2, etc.
            for name in sorted(lidx_specials.keys()):
              if name == 'lidx0': continue
              lidx_u = lidx_specials[name]
              linear_tid = linear_tid + lidx_u * UOp.const(lidx_u.dtype, n_threads_val)
              lidx_range = lidx_u.src[0].arg if lidx_u.src and lidx_u.src[0].op == Ops.CONST else 1
              n_threads_val *= lidx_range
            # cp.async chunk size: each thread copies chunk_elems contiguous elements per iter.
            # cp.async requires chunk*itemsize ∈ {4, 8, 16} bytes. Pick the largest valid chunk
            # that evenly divides the per-thread work.
            use_async = bool(getenv("TC_SMEM_ASYNC", 0))
            chunk_elems = 1
            if use_async and tile_size % n_threads_val == 0:
              elems_per_thread = tile_size // n_threads_val
              for c in (16 // base.itemsize, 8 // base.itemsize, 4 // base.itemsize):
                if c >= 1 and elems_per_thread % c == 0:
                  chunk_elems = c
                  break
              if chunk_elems * base.itemsize < 4:
                use_async = False  # cp.async needs ≥4 bytes
            n_iters = max(tile_size // (n_threads_val * chunk_elems), 1)

            # Create cooperative store loop (unique counter per PARAM to avoid CFG sibling collision)
            coop_range = UOp.range(n_iters, next(coop_range_counter), AxisType.LOOP)
            # Per-iter coop_addr (in elements). Each thread's slot is chunk_elems wide.
            # Layout: thread t at iter i covers smem[(t + i*n_threads) * chunk_elems .. +chunk_elems-1]
            coop_addr_base = linear_tid + coop_range * UOp.const(linear_tid.dtype, n_threads_val)
            coop_addr = coop_addr_base if chunk_elems == 1 else coop_addr_base * UOp.const(linear_tid.dtype, chunk_elems)
            # tile_base:
            #   - load-once mode: just gidx*batch_stride (loaded once outside reduce loop)
            #   - K-tile mode: also Ridx0*ridx_stride (slice loaded each Ridx0 iter, smaller smem)
            global_addr = coop_addr
            if is_k_tile and k_ridx_stride is not None and ridx_range is not None:
              # Build K-tile offset using weakint dtype throughout to match pm_lower_index_dtype invariant
              global_addr = global_addr + ridx_range * UOp.const(ridx_range.dtype, k_ridx_stride)
            # Full-matrix mode: load the ENTIRE matrix into smem, no gidx offset on the store
            # (smem mirrors global layout exactly; reads keep their gidx offsets unchanged).
            if (not is_full_matrix) and gidx_zeros:
              # Get the gidx SPECIAL and its stride from the sample INDEX address
              for gidx_sp in gidx_zeros:
                # Find MUL(gidx, const) in sample address
                for u in sample_idx.src[1].toposort():
                  if u.op == Ops.MUL and gidx_sp in u.src[0].toposort():
                    for s in u.src:
                      if s.op == Ops.CONST and isinstance(s.arg, int):
                        global_addr = global_addr + gidx_sp * UOp.const(gidx_sp.dtype, s.arg)
                    break
            global_ptr = param_copy.index(global_addr)
            smem_ptr = smem.index(coop_addr)
            if use_async:
              # cp.async global→shared (no register round-trip, async)
              copy_async = UOp(Ops.COPY_ASYNC, dtypes.void, (smem_ptr, global_ptr), arg=chunk_elems * base.itemsize)
              stores.append(copy_async.end(coop_range))
            else:
              global_load = UOp(Ops.LOAD, base, (global_ptr,))
              smem_store = smem_ptr.store(global_load)
              stores.append(smem_store.end(coop_range))
            if DEBUG >= 2: print(f"TC_SMEM: cooperative store: {n_iters} iters × {n_threads_val} threads × {chunk_elems} elems = {n_iters*n_threads_val*chunk_elems} elements/tile{' [cp.async]' if use_async else ''}")
          else:
            # Fallback: per-thread stores (no cooperative loading)
            all_loads = {}
            for u in sink.toposort():
              if u.op == Ops.LOAD:
                load_idx = u.src[0]
                if load_idx.op == Ops.CAST: load_idx = load_idx.src[0]
                if load_idx.op == Ops.INDEX and load_idx.src[0] is param:
                  all_loads[u] = load_idx
            for load, load_idx in all_loads.items():
              tagged_src = load.src[0].replace(src=(param_copy,) + load.src[0].src[1:]) if load.src[0].op == Ops.INDEX else load.src[0]
              if load.src[0].op == Ops.CAST:
                tagged_src = load.src[0].replace(src=(load.src[0].src[0].replace(src=(param_copy,) + load.src[0].src[0].src[1:]),))
              tagged_load = load.replace(src=(tagged_src,) + load.src[1:])
              local_store_addr = load_idx.src[1]
              if gidx_zeros:
                local_store_addr = graph_rewrite(local_store_addr, _substitute, gidx_zeros, bottom_up=True, walk=True, name="zero_store_gidx")
              smem_ptr = smem.index(local_store_addr)
              if load.src[0].op == Ops.CAST:
                smem_ptr = smem_ptr.cast(load.src[0].dtype)
              stores.append(smem_ptr.store(tagged_load))
          # Group all stores; barrier deferred so we can coalesce barriers across all PARAMs
          group = UOp(Ops.GROUP, dtypes.void, tuple(stores)) if len(stores) > 1 else stores[0]
          per_param_groups.append(group)
          per_param_smems.append((param, smem))
      # Build a SINGLE coalesced barrier covering ALL per-PARAM cooperative stores.
      # Saves ~50 cycles per PARAM by avoiding back-to-back barriers.
      if per_param_groups:
        merged_group = (per_param_groups[0] if len(per_param_groups) == 1
                        else UOp(Ops.GROUP, dtypes.void, tuple(per_param_groups)))
        if getenv("TC_SMEM_ASYNC", 0):
          shared_commit = UOp(Ops.COMMIT_GROUP, dtypes.void, (merged_group,))
          shared_wait = UOp(Ops.WAIT_GROUP, dtypes.void, (shared_commit,), arg=0)
          shared_barrier = UOp(Ops.BARRIER, dtypes.void, (shared_wait,))
        else:
          shared_barrier = merged_group.barrier()
        for _p, _smem in per_param_smems:
          param_subs[_p] = _smem.after(shared_barrier)
      if param_subs:
        # Build combined substitution: PARAM→smem AND INDEX→INDEX(smem, local_addr)
        # Find all INDEX(PARAM, addr) BEFORE substitution and create local-addressed versions
        all_subs = {}
        n_zeroed = 0
        for param, smem_after in param_subs.items():
          # Find ALL INDEX ops using this PARAM
          for u in sink.toposort():
            if u.op == Ops.INDEX and u.src[0] is param:
              # Remove GLOBAL range (blockIdx) from address — smem is per-block
              local_addr = u.src[1]
              global_ranges = {r: UOp.const(r.dtype, 0) for r in local_addr.toposort()
                               if r.op == Ops.RANGE and isinstance(r.arg, tuple) and len(r.arg) >= 2
                               and r.arg[1] == AxisType.LOOP}  # LOOP = GLOBAL after gpudims
              # Full-matrix mode: smem mirrors global layout, so reads must KEEP gidx terms.
              # Other modes: zero the SPECIAL gidx (make address block-relative).
              if param in full_matrix_params:
                global_specials = {}
              else:
                global_specials = {r: UOp.const(r.dtype, 0) for r in local_addr.toposort()
                                   if r.op == Ops.SPECIAL and isinstance(r.arg, str) and r.arg.startswith('g')}
              zero_subs = {**global_ranges, **global_specials}
              if zero_subs:
                local_addr = graph_rewrite(local_addr, _substitute, zero_subs, bottom_up=True, walk=True, name="zero_gidx")
                n_zeroed += 1
              # K-tile mode: subtract Ridx0*ridx_stride from the read address
              # The smem store added this offset to the global addr; the read address has the same
              # term, so subtracting cancels it symbolically and leaves a tile-relative offset.
              # Stays all-weakint to preserve the pm_lower_index_dtype invariant.
              if param in k_tiled_params:
                _info = param_tile_info.get(param)
                if _info is not None:
                  _, _, _, _, _kstride = _info
                  if _kstride is not None:
                    # Find the reduce RANGE that's actually in this address
                    _ridx = None
                    for _u in local_addr.toposort():
                      if _u.op == Ops.RANGE and isinstance(_u.arg, tuple) and len(_u.arg) >= 2 and _u.arg[1] == AxisType.REDUCE:
                        _ridx = _u; break
                    if _ridx is not None:
                      # local_addr - Ridx0 * stride, all weakint
                      local_addr = local_addr - _ridx * UOp.const(_ridx.dtype, _kstride)
              all_subs[u] = u.replace(src=(smem_after, local_addr) + u.src[2:])
        if all_subs:
          sink = graph_rewrite(sink, _substitute, all_subs, bottom_up=True, walk=True, name="tc_smem")
          if DEBUG >= 2: print(f"TC_SMEM: replaced {len(all_subs)} INDEX ops, zeroed gidx in {n_zeroed}")

  # lower the index dtype to a concrete int
  sink = graph_rewrite(sink, pm_lower_index_dtype+load_store_indexing+gep_pushing, name="lower all index dtypes")
  sink = graph_rewrite(sink, symbolic, name="post index symbolic")

  # optional pre matcher
  if ren.pre_matcher is not None: sink = graph_rewrite(sink, ren.pre_matcher, name="pre_matcher")

  # decompositions
  supported_ops = tuple(ren.code_for_op.keys())
  pm_decomp = symbolic_simple+get_late_rewrite_patterns(supported_ops, bool(DISABLE_FAST_IDIV))
  pm_transcendental = symbolic_simple+get_transcendental_patterns(supported_ops, TRANSCENDENTAL>=2)
  sink = graph_rewrite(sink, pm_decomp, ctx=ren.device, name="decompositions")
  sink = graph_rewrite(sink, pm_dtype_decomps, ctx=(set(), ren.device, getattr(ren, "arch", "")), name="decomp dtypes")
  sink = graph_rewrite(sink, pm_transcendental, name="transcendental")

  # final rules for the renderer (without sym)
  extra_matcher = ren.extra_matcher if ren.extra_matcher is not None else PatternMatcher([])
  pm_final_rewrite = pm_decomp+pm_render+extra_matcher+pm_split_ends
  sink = graph_rewrite(sink, pm_final_rewrite, ctx=ren.device, name="final rewrite")

  # this was the linearizer
  sink = graph_rewrite(sink, pm_add_control_flow, ctx=CFGContext(sink), name="add control flow", bottom_up=True)

  # return the rewritten sink
  return sink

# async shared memory: replace STORE→shared(LOAD→global) with COPY_ASYNC
def _async_store_to_shared(dst:UOp, val:UOp) -> UOp|None:
  from tinygrad.dtype import AddrSpace
  # dst must be shared memory (LOCAL addrspace)
  if not (isinstance(dst.dtype, PtrDType) and dst.dtype.addrspace == AddrSpace.LOCAL): return None
  # val must be a LOAD from global memory
  if val.op != Ops.LOAD: return None
  src_idx = val.src[0]
  if not isinstance(getattr(src_idx, 'dtype', None), PtrDType): return None
  if src_idx.dtype.addrspace != AddrSpace.GLOBAL: return None
  # Replace synchronous STORE(dst, LOAD(src)) → COPY_ASYNC(dst, src, nbytes)
  return UOp(Ops.COPY_ASYNC, dtypes.void, src=(dst, src_idx), arg=val.dtype.itemsize)

pm_async_store_to_shared = PatternMatcher([
  (UPat(Ops.STORE, src=(UPat(Ops.INDEX, name="dst"), UPat(name="val"))), _async_store_to_shared),
])

# inject IF/ENDIF. only needed if device doesn't support gated stores
pm_linearize_cleanups = PatternMatcher([
  # if statements are not allowed in the graph
  (UPat((Ops.IF, Ops.ENDIF)), lambda: panic(RuntimeError, "if not allowed in graph")),
  # gated INDEX becomes IF-STORE-ENDIF. this is the only use of IF-ENDIF
  (UPat(Ops.STORE, name="u", src=(UPat(Ops.INDEX, src=(UPat(), UPat(), UPat(name="gate", dtype=dtypes.bool))).or_casted(), UPat())),
   lambda u, gate: (u, [mif:=UOp(Ops.IF, src=(gate, u.src[0])), u, UOp(Ops.ENDIF, src=(mif,))]))
])

# requires lst be toposorted. like graph rewrite, but for lines
def line_rewrite(lst:list[UOp], pm:PatternMatcher) -> list[UOp]:
  newlst = []
  replaced: dict[UOp, UOp] = {}
  for u in lst:
    nu = u.replace(src=tuple([replaced[x] for x in u.src]))
    ret: tuple[UOp, list[UOp]] = cast(tuple[UOp, list[UOp]]|None, pm.rewrite(nu)) or (nu, [nu])
    replaced[u] = ret[0]
    newlst.extend(ret[1])
  return newlst

def _tc_smem_tile(lst:list[UOp]) -> list[UOp]:
  """Post-linearize: insert __syncthreads() between global LOADs and WMMA calls.
  This proves the post-linearize insertion framework works.
  Full shared memory tiling requires Ops.COOPERATIVE_LOAD."""
  range_idx = first_wmma = None
  n_global_loads = 0
  for i, u in enumerate(lst):
    if u.op == Ops.RANGE and isinstance(u.arg, tuple):
      if any(lst[j].op == Ops.WMMA for j in range(i, min(i+600, len(lst)))):
        range_idx = i; first_wmma = None; n_global_loads = 0
    if range_idx is not None and u.op == Ops.LOAD:
      if any(p.op == Ops.PARAM for p in u.src[0].toposort()): n_global_loads += 1
    if range_idx is not None and u.op == Ops.WMMA and first_wmma is None: first_wmma = i
    if range_idx is not None and u.op == Ops.END: break
  if not (range_idx and first_wmma and n_global_loads > 0): return lst
  if DEBUG >= 2: print(f"TC_SMEM_TILE: barrier between {n_global_loads} global LOADs and WMMA")
  result = []
  for i, u in enumerate(lst):
    if i == first_wmma: result.append(UOp(Ops.BARRIER, dtypes.void, src=()))
    result.append(u)
  return result

def do_linearize(prg:UOp, sink:UOp) -> UOp:
  lst = line_rewrite(linearize(sink), pm_linearize_cleanups)
  if False and getenv("TC_SMEM", 0):
    lst = _tc_smem_tile(lst)
  if SPEC: type_verify(lst, program_spec)
  return prg.replace(src=prg.src + (UOp(Ops.LINEAR, src=tuple(lst)),))

def do_estimates(prg:UOp, sink:UOp, lin:UOp) -> UOp|None:
  if sink.arg.estimates is not None: return None
  return prg.replace(src=(sink.replace(arg=replace(sink.arg, estimates=Estimates.from_uops(lin.src, ignore_indexing=True))),)+prg.src[1:])

def do_render(ctx:Renderer, prg:UOp, lin:UOp) -> UOp:
  src = ctx.render(list(lin.src))
  return prg.replace(src=prg.src + (UOp(Ops.SOURCE, arg=src),), arg=ctx.aux(list(lin.src)) if ctx.has_aux else prg.arg)

def do_compile(ctx:Renderer, prg:UOp, source:UOp) -> UOp|None:
  lib = ctx.compiler.compile_cached(source.arg)
  return prg.replace(src=prg.src + (UOp(Ops.BINARY, arg=lib),))

pm_to_program = PatternMatcher([
  (UPat(Ops.PROGRAM, src=(UPat(Ops.SINK, name="sink"), UPat(Ops.DEVICE)), name="prg"), do_linearize),
  (UPat(Ops.PROGRAM, src=(UPat(Ops.SINK, name="sink"), UPat(Ops.DEVICE), UPat(Ops.LINEAR, name="lin")), name="prg"), do_estimates),
  (UPat(Ops.PROGRAM, src=(UPat(), UPat(Ops.DEVICE), UPat(Ops.LINEAR, src=UPat(Ops.INS), name="lin")), name="prg"), do_assemble_amd),
  (UPat(Ops.PROGRAM, src=(UPat(), UPat(Ops.DEVICE), UPat(Ops.LINEAR, name="lin")), name="prg"), do_render),
  (UPat(Ops.PROGRAM, src=(UPat(), UPat(Ops.DEVICE), UPat(Ops.LINEAR), UPat(Ops.SOURCE, name="source")), name="prg"), do_compile),
])

@Context(ALLOW_DEVICE_USAGE=0)
@track_rewrites(name=lambda ast,renderer,ret,**kwargs: TracingKey(ret.name, (ret.function_name, ast), ret=renderer), replay=True)
def get_program(ast:UOp, renderer:Renderer, opts:list[Opt]|None=None) -> ProgramSpec:
  """
  Transform an AST into a ProgramSpec. May trigger BEAM search.

  Args:
    ast: The Ops.SINK rooted AST
    renderer: The renderer used to generate the code

  Returns:
    The ProgramSpec of the program.
  """

  if ast.op is Ops.PROGRAM: prg = ast
  elif ast.op is Ops.SINK:
    # rewrite to prg
    assert isinstance(ast.arg, KernelInfo), "requires KernelInfo on arg to get_program"
    if opts is not None:
      # TODO: should this be here?
      assert ast.arg.opts_to_apply is None, "can't apply opts if there's already opts to apply"
      ast = ast.replace(arg=replace(ast.arg, opts_to_apply=tuple(opts)))
    full_sink = full_rewrite_to_sink(ast, renderer, optimize=ast.tag is None)
    prg = UOp(Ops.PROGRAM, src=(full_sink, UOp(Ops.DEVICE, arg=renderer.device)))
  else:
    raise RuntimeError(f"can't call get_program on {ast.op}")

  prg = graph_rewrite(prg, pm_to_program, ctx=renderer, name="linearize/render")
  if VIZ: graph_rewrite(prg, PatternMatcher([]), name="View Program")

  # create the ProgramSpec
  return ProgramSpec.from_uop(prg)
