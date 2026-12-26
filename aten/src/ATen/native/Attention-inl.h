#pragma once

// Function bodies of Attention.h. Compiled once into the library (PT_PREBUILT_OPS), or included by
// that header in header-only builds.

#include "aten/src/ATen/native/Attention.h"

namespace at {

// Public at:: alias so user code can call at::scaled_dot_product_attention(q,k,v,...)
PT_OPS_API Tensor scaled_dot_product_attention(const Tensor& query, const Tensor& key, const Tensor& value, const Tensor& attn_mask, float dropout_p, bool is_causal, float scale)
{
    return native::scaled_dot_product_attention(
        query, key, value, attn_mask, dropout_p, is_causal, scale);
}
} // namespace at
