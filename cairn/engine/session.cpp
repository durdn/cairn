#include "session.hpp"
#include "basalt/models/qwen4exp/shape.hpp"
#include "basalt/models/qwen4exp/kernels/cairn.hpp"

namespace basalt::models::qwen4exp::serve {
using basalt::model::Result;
using basalt::model::Status;

Result Session::cairn_ready() {
    const auto& g = e_.g;
    if (b_ || shape_index() != kA3bShape || g.n_layers != 40 || g.n_head_kv != 2 ||
        g.head_dim != 256 || g.n_rot != 64 || g.idx_block != 4 || g.idx_key_dim != 128 ||
        !e_.stages.empty() || e_.mtp_on || e_.df_on || e_.dm_on || max_window() != 1)
        return {Status::Refused, "need single-stage Qwen4 A3B without a drafter"};
    auto& state = e_.slot_state(b_);
    if (state.qsa_alloc != 10 || state.qsa_ord0 || state.gdn_alloc != 30 || !state.qsa_states ||
        !state.qsa_states[0].cos_tab || !state.qsa_states[0].sin_tab)
        return {Status::Refused, "unexpected session layout"};
    for (int j = 0; j < 10; ++j) {
        const auto& q = state.qsa_states[j];
        if (!q.kv_int8 || q.kv_mode || q.kv_hybrid || q.kv_q4 || q.kv_k8v5 || q.kv_rot ||
            !q.k_q || !q.v_q || !q.k_scale || !q.v_scale || !q.idx_pooled || !q.idx_dead ||
            !q.idx_block_pos || q.page_mul < 1 || q.idx_pooled_stride < 128)
            return {Status::Refused, "need resident INT8 K/V and sparse index"};
    }
    return {};
}

Result Session::cairn_move(const basalt::model::cairn::Plan& plan, int64_t old) {
    auto ready = cairn_ready();
    if (!ready.ok()) return ready;
    std::string err;
    e_.solo_leave(err);
    if (!err.empty() || !e_.pipe_land(err) || !e_.commit_settle(err) || !e_.ver.wait_commit(err) ||
        !e_.cards_idle("before cache edit", err)) return {Status::Error, err};
    auto& state = e_.slot_state(b_);
    const auto backed = basalt::core::session_kv_cells(state);
    if (old > state.max_cells || (backed >= 0 && old > backed))
        return {Status::Refused, "KV extent is not mapped"};

    namespace gpu = basalt::kernels::cairn;
    gpu::Cache cache{};
    cache.cos = state.qsa_states[0].cos_tab;
    cache.sin = state.qsa_states[0].sin_tab;
    for (int j = 0; j < 10; ++j) {
        const auto& q = state.qsa_states[j];
        cache.layers[j] = {q.k_q, q.v_q, q.k_scale, q.v_scale, q.idx_pooled, q.idx_dead,
                           q.idx_block_pos, (int) q.page_mul, (int) q.idx_pooled_stride};
    }
    // A middle edit keeps the final recurrent summary, convolution window,
    // raw partial index block and PLE history. None can undo old influences.
    for (const auto& m : plan.moves)
        if (!gpu::move(cache, m.from, m.to, m.count))
            return {Status::Error, "KV move failed"};
    if (!gpu::finish(cache, (int) plan.ids.size())) return {Status::Error, "KV commit failed"};
    return set_history(plan.ids.data(), (int64_t) plan.ids.size());
}
}  // namespace basalt::models::qwen4exp::serve
