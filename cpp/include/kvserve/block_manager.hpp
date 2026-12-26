#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace kvserve {

// Physical KV-cache block pool with a free-list allocator and per-sequence
// logical-to-physical block tables. All blocks have a fixed token capacity
// (`block_size`). External fragmentation is structurally impossible because
// every free block is interchangeable; the remaining waste is internal
// fragmentation in the last partially filled block of each sequence.
class BlockManager {
 public:
  struct Stats {
    int64_t num_blocks = 0;
    int64_t block_size = 0;
    int64_t free_blocks = 0;
    int64_t allocated_blocks = 0;
    int64_t num_sequences = 0;
    int64_t used_slots = 0;
    int64_t allocated_slots = 0;
    double utilization = 0.0;              // used_slots / allocated_slots
    double pool_occupancy = 0.0;           // allocated_blocks / num_blocks
    double internal_fragmentation = 0.0;   // 1 - utilization
  };

  BlockManager(int64_t num_blocks, int64_t block_size);

  int64_t num_blocks() const { return num_blocks_; }
  int64_t block_size() const { return block_size_; }
  int64_t num_free_blocks() const { return static_cast<int64_t>(free_list_.size()); }
  int64_t num_sequences() const { return static_cast<int64_t>(seqs_.size()); }

  bool has_sequence(int64_t seq_id) const;
  int64_t seq_len(int64_t seq_id) const;
  std::vector<int32_t> block_table(int64_t seq_id) const;

  // Number of blocks required to hold `num_tokens` tokens.
  int64_t blocks_needed(int64_t num_tokens) const;

  // True iff `num_tokens` additional slots can be reserved for a new sequence
  // without exceeding the free list.
  bool can_allocate(int64_t num_tokens) const;

  // True iff sequence `seq_id` can grow by `extra_tokens` using currently free
  // blocks plus unused slots already owned by the sequence.
  bool can_grow(int64_t seq_id, int64_t extra_tokens) const;

  void allocate_sequence(int64_t seq_id);

  // Grow the sequence by `num_tokens` slots, allocating new physical blocks
  // from the free list as needed. Throws BlockExhaustedError if the pool
  // cannot satisfy the request; the sequence is left unchanged.
  void append_tokens(int64_t seq_id, int64_t num_tokens);

  // Drop a sequence and return its blocks to the free list. No-op if unknown.
  void free_sequence(int64_t seq_id);

  // Preempt: free the sequence and return the length it had. The caller is
  // responsible for recompute (re-prefill) if the request is later resumed.
  int64_t preempt(int64_t seq_id);

  Stats stats() const;

  // Throws std::logic_error if any allocator invariant is violated.
  void check_invariants() const;

  // Translate a logical token index into (physical_block, offset).
  std::pair<int32_t, int32_t> locate(int64_t seq_id, int64_t token_index) const;

 private:
  struct SeqState {
    std::vector<int32_t> blocks;
    int64_t length = 0;
  };

  int32_t pop_free_block();
  void release_blocks(SeqState& seq);
  const SeqState& require_seq(int64_t seq_id) const;
  SeqState& require_seq(int64_t seq_id);

  int64_t num_blocks_;
  int64_t block_size_;
  std::vector<int32_t> free_list_;
  std::unordered_map<int64_t, SeqState> seqs_;
  int64_t used_slots_ = 0;
};

class BlockExhaustedError : public std::runtime_error {
 public:
  explicit BlockExhaustedError(const std::string& msg) : std::runtime_error(msg) {}
};

}  // namespace kvserve
