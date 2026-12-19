from __future__ import annotations

import logging
import threading
from typing import Sequence

import torch

from sglang.srt.mem_cache.pool_host.base import HostKVCache, host_memory_budget_bytes
from sglang.srt.mem_cache.pool_host.common import (
    ALLOC_MEMORY_FUNCS,
    get_allocator_from_storage,
)
from sglang.srt.utils import is_cuda, is_hip

_is_cuda = is_cuda()
_is_hip = is_hip()
if _is_cuda or _is_hip:
    from sgl_kernel.kvcacheio import (
        transfer_kv_all_layer_direct_lf_pf,
        transfer_kv_all_layer_mla,
        transfer_kv_all_layer_mla_lf_pf,
        transfer_kv_direct,
        transfer_kv_per_layer_direct_pf_lf,
        transfer_kv_per_layer_mla,
        transfer_kv_per_layer_mla_pf_lf,
    )

logger = logging.getLogger(__name__)


class QSACompressedPoolHost(HostKVCache):
    """Host mirror for QSA's persistent compressed index-key cache.

    QSA addresses one compressed slot per ``compress_ratio`` full-KV slots.
    Target DCP pages hold half of each logical compressed page. Draft pages
    remain full and share the same serialized HiCache page.
    """

    def __init__(
        self,
        device_pool,
        anchor_host,
        layout: str,
        *,
        draft_device_pools: Sequence = (),
        pin_memory: bool = True,
        device: str = "cpu",
        allocator_type: str = "default",
    ):
        self.device_pool = device_pool
        self.mtp_draft_device_pools = tuple(draft_device_pools)
        # Host page IDs follow the widened virtual KV space.
        self.page_size = anchor_host.logical_page_size
        self.size = anchor_host.logical_size
        self.page_num = anchor_host.page_num
        self.layout = layout
        self.pin_memory = pin_memory
        self.device = device
        self.allocator = get_allocator_from_storage(allocator_type)
        self.dtype = device_pool.index_state_dtype
        self.target_layer_num = len(device_pool.qsa_compressed_k_buffer_pool)
        self.layer_num = self.target_layer_num + sum(
            len(pool.qsa_compressed_k_buffer_pool)
            for pool in self.mtp_draft_device_pools
        )
        self.qsa_dcp_size = int(getattr(device_pool, "qsa_dcp_size", 1))
        self.qsa_dcp_rank = int(getattr(device_pool, "qsa_dcp_rank", 0))
        self.compress_ratio = int(device_pool.qsa_compress_ratio)
        if self.page_size % self.compress_ratio != 0:
            raise ValueError(
                "QSA HiCache page size must be divisible by the compression "
                f"ratio: page_size={self.page_size}, ratio={self.compress_ratio}"
            )
        self.compressed_page_size = self.page_size // self.compress_ratio
        self.logical_compressed_page_size = int(
            getattr(
                device_pool,
                "qsa_compressed_logical_page_size",
                self.compressed_page_size,
            )
        )
        self.target_compressed_page_size = int(
            getattr(
                device_pool,
                "qsa_compressed_page_size",
                self.logical_compressed_page_size,
            )
        )
        self.kv_heads = int(device_pool.qsa_index_kv_heads)
        self.head_dim = int(device_pool.qsa_index_head_dim)
        self.page_stride_elements = (
            self.compressed_page_size * self.kv_heads * self.head_dim
        )
        self.page_stride_bytes = self.page_stride_elements * self.dtype.itemsize
        self.page_layout_bytes = self.layer_num * self.page_stride_bytes
        self.size_per_token = self.page_layout_bytes // self.page_size
        if self.qsa_dcp_size == 2:
            self.split_target_page_elements = (
                self.target_layer_num
                * self.target_compressed_page_size
                * self.kv_heads
                * self.head_dim
            )
            self.split_draft_layer_num = sum(
                len(pool.qsa_compressed_k_buffer_pool)
                for pool in self.mtp_draft_device_pools
            )
            self.split_draft_page_elements = (
                self.split_draft_layer_num
                * self.logical_compressed_page_size
                * self.kv_heads
                * self.head_dim
            )
            self.split_page_elements = (
                self.split_target_page_elements
                + self.split_draft_page_elements
            )
            self.page_stride_elements = self.split_page_elements
            self.page_stride_bytes = self.page_stride_elements * self.dtype.itemsize
            self.page_layout_bytes = self.page_stride_bytes
            self.size_per_token = self.page_layout_bytes // self.page_size
        self.can_use_jit = False
        self.can_use_write_back_jit = False

        requested_bytes = self.page_num * self.page_layout_bytes
        available_bytes = host_memory_budget_bytes()
        if requested_bytes > available_bytes:
            raise ValueError(
                "Not enough host memory for QSA compressed HiCache. "
                f"Requesting {requested_bytes / 1e9:.2f} GB but only have "
                f"{available_bytes / 1e9:.2f} GB free."
            )
        logger.info(
            "Allocating %.2f GB host memory for QSA compressed index keys "
            "(tokens=%d, layers=%d, ratio=%d, layout=%s).",
            requested_bytes / 1e9,
            self.size,
            self.layer_num,
            self.compress_ratio,
            self.layout,
        )

        self.kv_buffer = self.init_kv_buffer()
        self.fd = getattr(self.allocator, "fd", None)
        self.lock = threading.RLock()
        self.clear()

    @classmethod
    def bytes_per_full_token(cls, pools: Sequence) -> int:
        total = 0
        for pool in pools:
            total += (
                len(pool.qsa_compressed_k_buffer_pool)
                * int(pool.qsa_index_kv_heads)
                * int(pool.qsa_index_head_dim)
                * pool.index_state_dtype.itemsize
                // int(pool.qsa_compress_ratio)
            )
        return total

    def get_size_per_token(self):
        return self.size_per_token

    def get_ksize_per_token(self):
        return self.size_per_token

    def init_kv_buffer(self):
        if self.qsa_dcp_size == 2:
            # A target compressed page has half as many rows as its logical
            # virtual page. Draft compressed pages remain full. Pack the two
            # differently sized segments into each host page in one stable
            # byte layout so the existing QSA_COMPRESSED sidecar can serialize
            # and restore it as one page.
            alloc = ALLOC_MEMORY_FUNCS[self.device_pool.device]
            self.compressed_k_buffer = alloc(
                (self.page_num, 1, 1, self.split_page_elements),
                dtype=self.dtype,
                device=self.device,
                pin_memory=self.pin_memory,
                allocator=self.allocator,
            )
            self.packed_device_buffers = [
                buffer
                for pool in (self.device_pool, *self.mtp_draft_device_pools)
                for buffer in pool.qsa_compressed_k_buffer_pool
            ]
            self.device_page_refs = []
            for pool in (self.device_pool, *self.mtp_draft_device_pools):
                rows = (
                    self.target_compressed_page_size
                    if pool is self.device_pool
                    else self.logical_compressed_page_size
                )
                for buffer in pool.qsa_compressed_k_buffer_pool:
                    pages = buffer.shape[0] // rows
                    self.device_page_refs.append(
                        buffer[: pages * rows].view(pages, rows * self.kv_heads * self.head_dim)
                    )
            self.device_ptrs = torch.tensor(
                [buffer.data_ptr() for buffer in self.device_page_refs],
                dtype=torch.uint64,
                device=self.device_pool.device,
            )
            self.host_refs = []
            self.host_ptrs = None
            return [self.compressed_k_buffer]

        device_pools = (self.device_pool, *self.mtp_draft_device_pools)
        self.packed_device_buffers = [
            buffer
            for pool in device_pools
            for buffer in pool.qsa_compressed_k_buffer_pool
        ]
        self.device_page_refs = []
        for buffer in self.packed_device_buffers:
            page_count = buffer.shape[0] // self.compressed_page_size
            self.device_page_refs.append(
                buffer[: page_count * self.compressed_page_size].view(
                    page_count, self.page_stride_elements
                )
            )
        self.device_ptrs = torch.tensor(
            [buffer.data_ptr() for buffer in self.device_page_refs],
            dtype=torch.uint64,
            device=self.device_pool.device,
        )

        alloc = ALLOC_MEMORY_FUNCS[self.device_pool.device]
        if self.layout == "layer_first":
            self.compressed_k_buffer = alloc(
                (self.layer_num, self.page_num, self.page_stride_elements),
                dtype=self.dtype,
                device=self.device,
                pin_memory=self.pin_memory,
                allocator=self.allocator,
            )
            self.host_refs = [
                self.compressed_k_buffer[layer] for layer in range(self.layer_num)
            ]
            self.host_ptrs = torch.tensor(
                [buffer.data_ptr() for buffer in self.host_refs],
                dtype=torch.uint64,
                device=self.device_pool.device,
            )
        elif self.layout in ("page_first", "page_first_direct"):
            self.compressed_k_buffer = alloc(
                (self.page_num, self.layer_num, 1, self.page_stride_elements),
                dtype=self.dtype,
                device=self.device,
                pin_memory=self.pin_memory,
                allocator=self.allocator,
            )
            self.host_refs = []
            self.host_ptrs = None
        else:
            raise ValueError(f"Unsupported QSA HiCache layout: {self.layout}")
        return [self.compressed_k_buffer]

    def get_hybrid_pool_buffer(self):
        return [self.compressed_k_buffer]

    def _page_indices(self, host_indices, device_indices):
        if host_indices.numel() != device_indices.numel():
            raise ValueError(
                "QSA HiCache transfer index size mismatch: "
                f"host={host_indices.numel()}, device={device_indices.numel()}"
            )
        if host_indices.numel() % self.page_size != 0:
            raise ValueError("QSA HiCache transfers require complete KV pages.")
        host_pages = host_indices.reshape(-1, self.page_size)[:, 0] // self.page_size
        device_pages = (
            device_indices.reshape(-1, self.page_size)[:, 0] // self.page_size
        )
        return host_pages, device_pages

    def load_to_device_per_layer(
        self,
        device_pool,
        host_indices,
        device_indices,
        layer_id,
        io_backend,
        *,
        is_draft: bool = False,
    ):
        if self.qsa_dcp_size == 2:
            self._split_load_to_device(
                device_pool,
                host_indices,
                device_indices,
                layer_id,
                io_backend,
                is_draft=is_draft,
            )
            return
        # The pool entry's layer mapper has already converted the model layer
        # id to the dense QSA buffer index.  QSATokenToKVPool deliberately does
        # not expose the MHA pool's layer-sharding attributes; its compressed
        # buffers are already local and densely indexed on each rank.
        host_layer = layer_id
        device_layer = 0 if is_draft else layer_id
        host_pages, device_pages = self._page_indices(host_indices, device_indices)
        dst = device_pool.qsa_compressed_k_buffer_pool[device_layer]
        dst_slots = (
            dst.shape[0] // self.compressed_page_size
        ) * self.compressed_page_size
        dst = dst[:dst_slots]
        dst = dst.view(-1, self.page_stride_elements)

        if io_backend == "kernel":
            if self.layout == "layer_first":
                transfer_kv_per_layer_mla(
                    src=self.compressed_k_buffer[host_layer],
                    dst=dst,
                    src_indices=host_pages,
                    dst_indices=device_pages,
                    item_size=self.page_stride_bytes,
                )
            elif self.layout == "page_first":
                transfer_kv_per_layer_mla_pf_lf(
                    src=self.compressed_k_buffer,
                    dst=dst,
                    src_indices=host_pages,
                    dst_indices=device_pages,
                    layer_id=host_layer,
                    item_size=self.page_stride_bytes,
                    src_layout_dim=self.page_layout_bytes,
                )
            else:
                raise ValueError(f"Unsupported QSA HiCache layout: {self.layout}")
        elif io_backend == "direct":
            if self.layout == "layer_first":
                transfer_kv_direct(
                    src_layers=[self.compressed_k_buffer[host_layer]],
                    dst_layers=[dst],
                    src_indices=host_pages,
                    dst_indices=device_pages,
                    page_size=1,
                )
            elif self.layout == "page_first_direct":
                transfer_kv_per_layer_direct_pf_lf(
                    src_ptrs=[self.compressed_k_buffer],
                    dst_ptrs=[dst],
                    src_indices=host_pages,
                    dst_indices=device_pages,
                    layer_id=host_layer,
                    page_size=1,
                )
            else:
                raise ValueError(f"Unsupported QSA HiCache layout: {self.layout}")
        else:
            raise ValueError(f"Unsupported QSA HiCache I/O backend: {io_backend}")

    def backup_from_device_all_layer(
        self, device_pool, host_indices, device_indices, io_backend
    ):
        if self.qsa_dcp_size == 2:
            self._split_backup_from_device(
                device_pool, host_indices, device_indices, io_backend
            )
            return
        host_pages, device_pages = self._page_indices(host_indices, device_indices)
        if io_backend == "kernel":
            if self.layout == "layer_first":
                transfer_kv_all_layer_mla(
                    src_layers=self.device_ptrs,
                    dst_layers=self.host_ptrs,
                    src_indices=device_pages,
                    dst_indices=host_pages,
                    item_size=self.page_stride_bytes,
                    num_layers=self.layer_num,
                )
            elif self.layout == "page_first":
                transfer_kv_all_layer_mla_lf_pf(
                    src_layers=self.device_ptrs,
                    dst=self.compressed_k_buffer,
                    src_indices=device_pages,
                    dst_indices=host_pages,
                    item_size=self.page_stride_bytes,
                    dst_layout_dim=self.page_layout_bytes,
                    num_layers=self.layer_num,
                )
            else:
                raise ValueError(f"Unsupported QSA HiCache layout: {self.layout}")
        elif io_backend == "direct":
            if self.layout == "layer_first":
                transfer_kv_direct(
                    src_layers=self.device_page_refs,
                    dst_layers=self.host_refs,
                    src_indices=device_pages,
                    dst_indices=host_pages,
                    page_size=1,
                )
            elif self.layout == "page_first_direct":
                transfer_kv_all_layer_direct_lf_pf(
                    src_ptrs=self.device_page_refs,
                    dst_ptrs=[self.compressed_k_buffer],
                    src_indices=device_pages,
                    dst_indices=host_pages,
                    page_size=1,
                )
            else:
                raise ValueError(f"Unsupported QSA HiCache layout: {self.layout}")
        else:
            raise ValueError(f"Unsupported QSA HiCache I/O backend: {io_backend}")

    def _split_host_target_view(self):
        page_rows = self.target_compressed_page_size
        row_elements = self.kv_heads * self.head_dim
        return torch.as_strided(
            self.compressed_k_buffer,
            size=(self.page_num, self.target_layer_num, page_rows, self.kv_heads, self.head_dim),
            stride=(
                self.split_page_elements,
                page_rows * row_elements,
                row_elements,
                self.head_dim,
                1,
            ),
        )

    def _split_host_draft_view(self):
        if self.split_draft_page_elements == 0:
            return None
        page_rows = self.logical_compressed_page_size
        row_elements = self.kv_heads * self.head_dim
        return torch.as_strided(
            self.compressed_k_buffer,
            size=(self.page_num, self.split_draft_layer_num, page_rows, self.kv_heads, self.head_dim),
            stride=(
                self.split_page_elements,
                page_rows * row_elements,
                row_elements,
                self.head_dim,
                1,
            ),
            storage_offset=self.split_target_page_elements,
        )

    def _split_host_layer_base(self, is_draft: bool):
        if is_draft:
            return self.compressed_k_buffer.view(-1)[
                self.split_target_page_elements :
            ]
        return self.compressed_k_buffer

    @staticmethod
    def _split_row_indices(page_ids, page_rows):
        offsets = torch.arange(
            page_rows, dtype=page_ids.dtype, device=page_ids.device
        )
        return (page_ids[:, None] * page_rows + offsets[None, :]).reshape(-1)

    def _split_backup_from_device(
        self, device_pool, host_indices, device_indices, io_backend
    ):
        host_pages, device_pages = self._page_indices(host_indices, device_indices)
        is_draft = device_pool is not self.device_pool
        page_rows = self.logical_compressed_page_size if is_draft else self.target_compressed_page_size
        buffers = device_pool.qsa_compressed_k_buffer_pool
        item_size = page_rows * self.kv_heads * self.head_dim * self.dtype.itemsize
        if device_pool.device != "cpu" and io_backend == "kernel":
            pointers = torch.tensor(
                [buffer.data_ptr() for buffer in buffers],
                dtype=torch.uint64,
                device=device_pool.device,
            )
            transfer_kv_all_layer_mla_lf_pf(
                src_layers=pointers,
                dst=self._split_host_layer_base(is_draft),
                src_indices=device_pages,
                dst_indices=host_pages,
                item_size=item_size,
                dst_layout_dim=self.page_layout_bytes,
                num_layers=len(buffers),
            )
            return
        if device_pool.device != "cpu" and io_backend == "direct":
            host_view = self._split_host_draft_view() if is_draft else self._split_host_target_view()
            transfer_kv_all_layer_direct_lf_pf(
                src_ptrs=buffers,
                dst_ptrs=[host_view],
                src_indices=self._split_row_indices(device_pages, page_rows),
                dst_indices=self._split_row_indices(host_pages, page_rows),
                page_size=page_rows,
            )
            return

        # CPU reference path. GPU runs use one batched transfer operation.
        host_page_ids = host_pages.tolist()
        device_page_ids = device_pages.tolist()
        host_view = self._split_host_draft_view() if is_draft else self._split_host_target_view()
        for host_page, device_page in zip(host_page_ids, device_page_ids):
            start = device_page * page_rows
            for layer, source in enumerate(buffers):
                host_view[host_page, layer].copy_(
                    source[start : start + page_rows]
                )

    def _split_load_to_device(
        self, device_pool, host_indices, device_indices, layer_id, io_backend, *, is_draft
    ):
        host_pages, device_pages = self._page_indices(host_indices, device_indices)
        if is_draft:
            host_layer = layer_id - self.target_layer_num
            host_view = self._split_host_draft_view()
            page_rows = self.logical_compressed_page_size
            device_layer = 0
        else:
            host_layer = layer_id
            host_view = self._split_host_target_view()
            page_rows = self.target_compressed_page_size
            device_layer = layer_id
        if host_view is None or not 0 <= host_layer < host_view.shape[1]:
            raise ValueError(
                "Invalid QSA compressed HiCache layer mapping: "
                f"layer={layer_id}, draft={is_draft}"
            )
        destination = device_pool.qsa_compressed_k_buffer_pool[device_layer]
        item_size = page_rows * self.kv_heads * self.head_dim * self.dtype.itemsize
        if device_pool.device != "cpu" and io_backend == "kernel":
            transfer_kv_per_layer_mla_pf_lf(
                src=self._split_host_layer_base(is_draft),
                dst=destination,
                src_indices=host_pages,
                dst_indices=device_pages,
                layer_id=host_layer,
                item_size=item_size,
                src_layout_dim=self.page_layout_bytes,
            )
            return
        if device_pool.device != "cpu" and io_backend == "direct":
            transfer_kv_per_layer_direct_pf_lf(
                src_ptrs=[host_view],
                dst_ptrs=[destination],
                src_indices=self._split_row_indices(host_pages, page_rows),
                dst_indices=self._split_row_indices(device_pages, page_rows),
                layer_id=host_layer,
                page_size=page_rows,
            )
            return

        for host_page, device_page in zip(host_pages.tolist(), device_pages.tolist()):
            start = device_page * page_rows
            destination[start : start + page_rows].copy_(
                host_view[host_page, host_layer]
            )

    def get_data_page(self, index, flat: bool = True) -> torch.Tensor:
        page = int(index) // self.page_size
        # Split pages always use one packed page-first record, even when the
        # caller selected a layer-first transfer layout for the unsplit path.
        if self.qsa_dcp_size == 2:
            data = self.compressed_k_buffer[page : page + 1]
        elif self.layout == "layer_first":
            data = self.compressed_k_buffer[:, page : page + 1]
        else:
            data = self.compressed_k_buffer[page : page + 1]
        return data.flatten() if flat else data

    def get_dummy_flat_data_page(self) -> torch.Tensor:
        if self.qsa_dcp_size == 2:
            return torch.zeros(
                self.split_page_elements,
                dtype=self.dtype,
                device=self.device,
                pin_memory=self.pin_memory,
            )
        return torch.zeros(
            self.layer_num * self.page_stride_elements,
            dtype=self.dtype,
            device=self.device,
            pin_memory=self.pin_memory,
        )

    def set_from_flat_data_page(self, index: int, data_page: torch.Tensor) -> None:
        page = int(index) // self.page_size
        if self.qsa_dcp_size == 2:
            self.compressed_k_buffer[page : page + 1].copy_(
                data_page.reshape(1, 1, 1, self.split_page_elements)
            )
        elif self.layout == "layer_first":
            self.compressed_k_buffer[:, page : page + 1].copy_(
                data_page.reshape(self.layer_num, 1, self.page_stride_elements)
            )
        else:
            self.compressed_k_buffer[page : page + 1].copy_(
                data_page.reshape(1, self.layer_num, 1, self.page_stride_elements)
            )

    def get_page_buffer_meta(self, indices):
        if self.layout not in ("page_first", "page_first_direct"):
            raise ValueError(f"Unsupported QSA zero-copy layout: {self.layout}")
        if len(indices) % self.page_size != 0:
            raise ValueError("QSA storage transfer requires complete KV pages.")
        base = self.compressed_k_buffer.data_ptr()
        pages = indices.tolist()[:: self.page_size]
        ptrs = [
            base + (int(index) // self.page_size) * self.page_layout_bytes
            for index in pages
        ]
        return ptrs, [self.page_layout_bytes] * len(ptrs)

    def is_stride_page_aligned(self, page_size_bytes: int = 4096) -> bool:
        return (
            self.layout in ("page_first", "page_first_direct")
            and self.compressed_k_buffer.data_ptr() % page_size_bytes == 0
            and self.page_layout_bytes % page_size_bytes == 0
        )
