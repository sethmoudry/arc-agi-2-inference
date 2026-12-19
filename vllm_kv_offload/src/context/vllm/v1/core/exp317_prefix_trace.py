"""Optional local trace for the later GPU check. No model or transport code."""
from __future__ import annotations

import functools
import json
import os


def install(pool_class, manager_class, logger):
    """Wrap the real pool and KVCacheManager. Keep all cache choices unchanged."""
    if os.environ.get('EXP317_PREFIX_TRACE', '0') != '1':
        return
    if getattr(pool_class, '_exp317_trace_installed', False):
        return
    pool_class._exp317_trace_installed = True

    def emit(event, **values):
        logger.info('EXP317_PREFIX_TRACE %s', json.dumps(
            dict(event=event, **values), sort_keys=True, separators=(',', ':')))

    def tracked(pool):
        if not hasattr(pool, '_exp317_tracked'):
            pool._exp317_tracked = {}
        return pool._exp317_tracked

    original_partial = pool_class.cache_partial_block
    original_remove = pool_class._remove_cached_block_hashes
    original_free = pool_class.free_blocks
    original_move = pool_class.move_block_hashes
    original_lookup = manager_class.get_computed_blocks

    @functools.wraps(original_partial)
    def partial(self, request, block, num_tokens, kv_cache_group_id, block_size,
                replace_existing_hashes=False):
        result = original_partial(self, request, block, num_tokens,
            kv_cache_group_id, block_size, replace_existing_hashes)
        if 'exp307-prefix-' in request.request_id and result is not None:
            tracked(self)[block.block_id] = dict(request_id=request.request_id,
                position=num_tokens, group=kv_cache_group_id, key=bytes(result).hex())
            emit('register', block_id=block.block_id, ref_cnt=block.ref_cnt,
                 **tracked(self)[block.block_id])
        return result

    @functools.wraps(original_remove)
    def remove(self, block):
        marker = tracked(self).pop(block.block_id, None)
        removed = original_remove(self, block)
        if marker and removed:
            emit('remove_hashes', block_id=block.block_id, ref_cnt=block.ref_cnt,
                 removed_keys=[bytes(key).hex() for key in removed], **marker)
        return removed

    @functools.wraps(original_free)
    def free(self, ordered_blocks):
        blocks = list(ordered_blocks)
        observed = [(block, dict(tracked(self)[block.block_id])) for block in blocks
                    if block.block_id in tracked(self)]
        result = original_free(self, blocks)
        for block, marker in observed:
            emit('free_ref', block_id=block.block_id, ref_cnt=block.ref_cnt,
                 key_still_present=self.cached_block_hash_to_block.contain(
                     bytes.fromhex(marker['key']), block.block_id), **marker)
        return result

    @functools.wraps(original_move)
    def move(self, source, dest):
        marker = tracked(self).get(source.block_id)
        result = original_move(self, source, dest)
        if marker:
            tracked(self)[dest.block_id] = dict(marker)
            emit('move_hashes', source_id=source.block_id,
                 destination_id=dest.block_id, **marker)
        return result

    @functools.wraps(original_lookup)
    def lookup(self, request):
        if 'exp307-prefix-' not in request.request_id:
            return original_lookup(self, request)
        coordinator = self.coordinator
        independent = getattr(coordinator, 'find_longest_cache_hit_per_group', None)
        group_hits = []
        if independent is not None and self.prefix_cache_lookup_enabled(request):
            blocks, lengths = independent(request.block_hashes, request.num_tokens - 1)
            for gid, (found, length, manager) in enumerate(zip(
                blocks, lengths, coordinator.single_type_managers)):
                group_hits.append(dict(group=gid, manager=type(manager).__name__,
                    block_size=manager.block_size, hit_tokens=length,
                    alignment=manager.cache_hit_alignment_tokens,
                    block_ids=[block.block_id for block in found if not block.is_null]))
        result = original_lookup(self, request)
        emit('lookup', request_id=request.request_id,
             max_length=request.num_tokens-1, groups=group_hits, common_hit=result[1])
        return result

    pool_class.cache_partial_block = partial
    pool_class._remove_cached_block_hashes = remove
    pool_class.free_blocks = free
    pool_class.move_block_hashes = move
    manager_class.get_computed_blocks = lookup
