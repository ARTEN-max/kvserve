#include "kvserve/block_manager.hpp"

#include <algorithm>
#include <sstream>
#include <unordered_set>

namespace kvserve {

BlockManager::BlockManager(int64_t num_blocks, int64_t block_size)
    : num_blocks_(num_blocks), block_size_(block_size) {
  if (num_blocks_ <= 0) {
    throw std::invalid_argument("num_blocks must be positive");
  }
  if (block_size_ <= 0) {
    throw std::invalid_argument("block_size must be positive");
  }
  free_list_.reserve(static_cast<size_t>(num_blocks_));
  // Push high ids first so the first allocations come from low ids. This
  // makes traces easier to read in tests and interviews.
  for (int64_t i = num_blocks_ - 1; i >= 0; --i) {
    free_list_.push_back(static_cast<int32_t>(i));
  }
}

bool BlockManager::has_sequence(int64_t seq_id) const {
  return seqs_.find(seq_id) != seqs_.end();
}

int64_t BlockManager::seq_len(int64_t seq_id) const {
  return require_seq(seq_id).length;
}

std::vector<int32_t> BlockManager::block_table(int64_t seq_id) const {
  return require_seq(seq_id).blocks;
}

int64_t BlockManager::blocks_needed(int64_t num_tokens) const {
  if (num_tokens <= 0) {
    return 0;
  }
  return (num_tokens + block_size_ - 1) / block_size_;
}

bool BlockManager::can_allocate(int64_t num_tokens) const {
  return blocks_needed(num_tokens) <= num_free_blocks();
}

bool BlockManager::can_grow(int64_t seq_id, int64_t extra_tokens) const {
  const SeqState& seq = require_seq(seq_id);
  const int64_t new_len = seq.length + extra_tokens;
  const int64_t need = blocks_needed(new_len);
  const int64_t have = static_cast<int64_t>(seq.blocks.size());
  const int64_t extra_blocks = std::max<int64_t>(0, need - have);
  return extra_blocks <= num_free_blocks();
}

void BlockManager::allocate_sequence(int64_t seq_id) {
  if (has_sequence(seq_id)) {
    throw std::invalid_argument("sequence already allocated");
  }
  seqs_.emplace(seq_id, SeqState{});
}

void BlockManager::append_tokens(int64_t seq_id, int64_t num_tokens) {
  if (num_tokens < 0) {
    throw std::invalid_argument("num_tokens must be non-negative");
  }
  if (num_tokens == 0) {
    return;
  }
  SeqState& seq = require_seq(seq_id);
  const int64_t new_len = seq.length + num_tokens;
  const int64_t need = blocks_needed(new_len);
  const int64_t have = static_cast<int64_t>(seq.blocks.size());
  const int64_t extra_blocks = need - have;
  if (extra_blocks > num_free_blocks()) {
    std::ostringstream oss;
    oss << "KV block pool exhausted: need " << extra_blocks
        << " additional blocks, have " << num_free_blocks();
    throw BlockExhaustedError(oss.str());
  }
  for (int64_t i = 0; i < extra_blocks; ++i) {
    seq.blocks.push_back(pop_free_block());
  }
  seq.length = new_len;
  used_slots_ += num_tokens;
}

void BlockManager::free_sequence(int64_t seq_id) {
  auto it = seqs_.find(seq_id);
  if (it == seqs_.end()) {
    return;
  }
  used_slots_ -= it->second.length;
  release_blocks(it->second);
  seqs_.erase(it);
}

int64_t BlockManager::preempt(int64_t seq_id) {
  const int64_t length = seq_len(seq_id);
  free_sequence(seq_id);
  return length;
}

BlockManager::Stats BlockManager::stats() const {
  Stats s;
  s.num_blocks = num_blocks_;
  s.block_size = block_size_;
  s.free_blocks = num_free_blocks();
  s.allocated_blocks = num_blocks_ - s.free_blocks;
  s.num_sequences = num_sequences();
  s.used_slots = used_slots_;
  s.allocated_slots = s.allocated_blocks * block_size_;
  s.utilization = s.allocated_slots == 0
                      ? 0.0
                      : static_cast<double>(s.used_slots) /
                            static_cast<double>(s.allocated_slots);
  s.pool_occupancy = static_cast<double>(s.allocated_blocks) /
                     static_cast<double>(s.num_blocks);
  s.internal_fragmentation =
      s.allocated_slots == 0 ? 0.0 : 1.0 - s.utilization;
  return s;
}

void BlockManager::check_invariants() const {
  if (static_cast<int64_t>(free_list_.size()) > num_blocks_) {
    throw std::logic_error("free list larger than pool");
  }
  std::unordered_set<int32_t> seen;
  seen.reserve(static_cast<size_t>(num_blocks_));
  for (int32_t b : free_list_) {
    if (b < 0 || b >= num_blocks_) {
      throw std::logic_error("free list contains out-of-range block id");
    }
    if (!seen.insert(b).second) {
      throw std::logic_error("duplicate block id on free list");
    }
  }
  int64_t counted_used = 0;
  int64_t counted_blocks = 0;
  for (const auto& kv : seqs_) {
    const SeqState& seq = kv.second;
    if (seq.length < 0) {
      throw std::logic_error("negative sequence length");
    }
    const int64_t need = blocks_needed(seq.length);
    if (static_cast<int64_t>(seq.blocks.size()) != need) {
      throw std::logic_error("block table length does not match sequence length");
    }
    counted_used += seq.length;
    counted_blocks += static_cast<int64_t>(seq.blocks.size());
    for (int32_t b : seq.blocks) {
      if (b < 0 || b >= num_blocks_) {
        throw std::logic_error("sequence owns out-of-range block id");
      }
      if (!seen.insert(b).second) {
        throw std::logic_error("block id owned twice or also free");
      }
    }
  }
  if (counted_used != used_slots_) {
    throw std::logic_error("used_slots accounting mismatch");
  }
  if (static_cast<int64_t>(seen.size()) != num_blocks_) {
    throw std::logic_error("some block is neither free nor owned");
  }
  if (counted_blocks + static_cast<int64_t>(free_list_.size()) != num_blocks_) {
    throw std::logic_error("allocated + free != num_blocks");
  }
}

std::pair<int32_t, int32_t> BlockManager::locate(int64_t seq_id,
                                                 int64_t token_index) const {
  const SeqState& seq = require_seq(seq_id);
  if (token_index < 0 || token_index >= seq.length) {
    throw std::out_of_range("token_index out of range");
  }
  const int64_t logical_block = token_index / block_size_;
  const int32_t offset = static_cast<int32_t>(token_index % block_size_);
  return {seq.blocks[static_cast<size_t>(logical_block)], offset};
}

int32_t BlockManager::pop_free_block() {
  if (free_list_.empty()) {
    throw BlockExhaustedError("KV block pool exhausted");
  }
  const int32_t b = free_list_.back();
  free_list_.pop_back();
  return b;
}

void BlockManager::release_blocks(SeqState& seq) {
  for (int32_t b : seq.blocks) {
    free_list_.push_back(b);
  }
  seq.blocks.clear();
  seq.length = 0;
}

const BlockManager::SeqState& BlockManager::require_seq(int64_t seq_id) const {
  auto it = seqs_.find(seq_id);
  if (it == seqs_.end()) {
    throw std::invalid_argument("unknown sequence id");
  }
  return it->second;
}

BlockManager::SeqState& BlockManager::require_seq(int64_t seq_id) {
  auto it = seqs_.find(seq_id);
  if (it == seqs_.end()) {
    throw std::invalid_argument("unknown sequence id");
  }
  return it->second;
}

}  // namespace kvserve
