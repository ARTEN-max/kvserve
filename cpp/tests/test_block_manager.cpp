#include "kvserve/block_manager.hpp"
#include "kvserve/quant.hpp"

#include <cmath>
#include <iostream>
#include <vector>

static int g_fails = 0;

#define CHECK(cond)                                                          \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::cerr << "CHECK failed: " #cond << " at " << __FILE__ << ":"       \
                << __LINE__ << "\n";                                         \
      ++g_fails;                                                             \
    }                                                                        \
  } while (0)

int main() {
  using kvserve::BlockManager;
  BlockManager mgr(8, 4);
  mgr.check_invariants();
  CHECK(mgr.num_free_blocks() == 8);

  mgr.allocate_sequence(1);
  mgr.append_tokens(1, 5);  // 2 blocks
  mgr.check_invariants();
  CHECK(mgr.seq_len(1) == 5);
  CHECK(mgr.block_table(1).size() == 2);
  CHECK(mgr.num_free_blocks() == 6);
  auto loc = mgr.locate(1, 4);
  CHECK(loc.second == 0);

  mgr.allocate_sequence(2);
  mgr.append_tokens(2, 4);
  mgr.check_invariants();

  bool exhausted = false;
  try {
    mgr.allocate_sequence(3);
    mgr.append_tokens(3, 4 * 6);  // needs 6 blocks, only 4 free
  } catch (const kvserve::BlockExhaustedError&) {
    exhausted = true;
    mgr.free_sequence(3);
  }
  CHECK(exhausted);
  mgr.check_invariants();

  mgr.free_sequence(1);
  mgr.check_invariants();
  CHECK(!mgr.has_sequence(1));
  CHECK(mgr.num_free_blocks() == 7);

  // INT8 round-trip error bound: |w - w_hat| <= scale/2 + tiny eps.
  std::vector<float> w = {0.0f, 0.5f, -1.0f, 0.25f, 2.0f, -2.0f, 0.1f, -0.1f};
  auto q = kvserve::quantize_int8_per_channel(w.data(), 2, 4);
  std::vector<float> hat(8);
  kvserve::dequantize_int8(q, hat.data());
  for (int o = 0; o < 2; ++o) {
    const float bound = q.scales[static_cast<size_t>(o)] * 0.5f + 1e-5f;
    for (int i = 0; i < 4; ++i) {
      CHECK(std::fabs(w[o * 4 + i] - hat[o * 4 + i]) <= bound);
    }
  }

  if (g_fails) {
    std::cerr << g_fails << " checks failed\n";
    return 1;
  }
  std::cout << "cpp tests passed\n";
  return 0;
}
