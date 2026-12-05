# MiniMax H3 Video VAE FIA quantization

This experimental configuration selects native H3 Video VAE decoder attention
independently of projection weights. Use floating FIA for latency-sensitive
decode on 910B4. The measured INT8 K/V path increased decode time.

```bash
vllm serve /path/to/MiniMax-H3 --omni --trust-remote-code --task-type t2va \
  --additional-config '{"video_vae_fused_infer_attention":true}' \
  --diffusion-quantization-config '{"video_vae_attention":{"method":"npu_fia"}}'
```

The `npu_fia` method chooses its format from the worker's NPU hardware:

| Hardware | Requested attention path | Input and output dtype |
| --- | --- | --- |
| Ascend 910B | Native FIA with dynamic INT8 K/V | FP16 measured on 910B4 |
| Ascend 950 | MindIE-SD MXFP8 FIA | FP16 or BF16 |

The 950 integration is a development path pending separate runtime validation.
Configuration and ownership tests do not establish its numerical correctness,
performance or full-video quality.

On 910B, query remains floating point. FP16 uses per-channel K/V scales and
the experimental BF16 branch uses separate per-token K/V scales. The tested
CANN runtime rejects this BF16 mode for query lengths above 16. Short-query
BF16 support is unverified. Floating BF16 FIA retains its original path.
INT8 describes K/V storage; it does not imply full INT8 Q/K/V computation.
Quantization and tensor packing run on every eligible call and must be included
when measuring decode latency. FP16 per-channel scales span the current tile
batch, so changing tile batching can change the quantization error.

On 950, the implementation reuses the existing MXFP8 attention backend and its
handling of unaligned stacked decoder tiles. It requires a compatible MindIE-SD
build exporting `mindiesd.quant_attention`.

Omit `video_vae_attention`, or set it to `null`, to retain floating-point FIA.
The original `video_vae_fused_infer_attention` boolean remains required and
defaults to false. Selecting quantization with this boolean false raises a
configuration error. Global quantization and component defaults do not select
decoder attention. `video_vae_attention.*` layer overrides are unsupported.

The `video_vae` component keeps its separate projection-quantization role.
For the existing Ascend 950 MXFP8 decoder feature, both components can be
selected through the same configuration:

```bash
--diffusion-quantization-config \
  '{"video_vae":{"method":"mxfp8"},"video_vae_attention":{"method":"npu_fia"}}'
```

With both selected, the existing MXFP8 converter handles projection weights and
FIA owns attention. Plain floating-point FIA combined with the full-decoder
MXFP8 feature remains an invalid combination. This change does not introduce
projection INT8 quantization.

Only the native decoder's nonempty, matching BSND Q/K/V in unmasked dense
inference are eligible. The encoder, audio VAE, DiT and replacement decoders
keep their existing paths. Training, gradient-tracked, packed, masked and
block-sparse calls use the original attention. Native execution errors
propagate rather than selecting another precision.

Quantization can change video pixels. Compare the same latent inputs and
record RGB PSNR, SSIM and baseline/quantized videos before making a quality or
speedup claim. Keep hardware-specific results separate.
