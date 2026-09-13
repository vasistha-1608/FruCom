"""Generate NumPy reference data for the RMSNorm kernel test.

Writes tests/data/rmsnorm_ref.bin, consumed by test_rmsnorm.cu.

The reference is computed on the *rounded* inputs -- i.e. the exact bit patterns
the GPU will see -- so any difference the test reports comes from the kernel,
not from the host-side conversion.

Usage:  python tests/gen_rmsnorm_ref.py
"""

import os
import struct

import numpy as np

DTYPE_F16 = 0
DTYPE_BF16 = 1

# (rows, cols). 3072 is Phi-3-mini's hidden_size; the small case keeps failures
# readable when something breaks.
CASES = [(2, 128), (4, 3072), (1, 3072)]
EPS = 1e-5
SEED = 0xC0FFEE


def to_bf16_bits(x: np.ndarray) -> np.ndarray:
    """float32 -> bfloat16 bit patterns, round-to-nearest-even."""
    u = x.astype(np.float32).view(np.uint32)
    # Round-to-nearest-even on the truncated 16 low bits.
    lsb = (u >> 16) & 1
    rounded = (u.astype(np.uint64) + 0x7FFF + lsb.astype(np.uint64)) >> 16
    return rounded.astype(np.uint16)


def from_bf16_bits(b: np.ndarray) -> np.ndarray:
    """bfloat16 bit patterns -> float32."""
    return (b.astype(np.uint32) << 16).view(np.float32)


def to_f16_bits(x: np.ndarray) -> np.ndarray:
    return x.astype(np.float16).view(np.uint16)


def from_f16_bits(b: np.ndarray) -> np.ndarray:
    return b.view(np.float16).astype(np.float32)


CONV = {
    DTYPE_F16: (to_f16_bits, from_f16_bits),
    DTYPE_BF16: (to_bf16_bits, from_bf16_bits),
}


def build_case(rng, rows, cols, dtype_id):
    to_bits, from_bits = CONV[dtype_id]

    # Scaled like real activations rather than unit normal, so the test would
    # catch an fp16-overflow bug in a wider kernel.
    x = (rng.standard_normal((rows, cols)) * 2.0).astype(np.float32)
    w = (rng.standard_normal(cols) * 0.5 + 1.0).astype(np.float32)

    x_bits = to_bits(x)
    w_bits = to_bits(w)

    # Round-trip: exactly what the kernel reads.
    xq = from_bits(x_bits).astype(np.float64).reshape(rows, cols)
    wq = from_bits(w_bits).astype(np.float64).reshape(cols)

    rms = 1.0 / np.sqrt((xq * xq).mean(axis=1) + EPS)
    expected = xq * rms[:, None] * wq[None, :]

    # The kernel stores its result in the half type, so the reference is rounded
    # the same way before comparison.
    expected = from_bits(to_bits(expected.astype(np.float32)))

    return x_bits, w_bits, expected.astype(np.float32).reshape(rows, cols)


def main():
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "rmsnorm_ref.bin")

    rng = np.random.default_rng(SEED)

    blobs = []
    for dtype_id in (DTYPE_F16, DTYPE_BF16):
        for rows, cols in CASES:
            x_bits, w_bits, expected = build_case(rng, rows, cols, dtype_id)
            blob = struct.pack("<iiif", dtype_id, rows, cols, EPS)
            blob += x_bits.tobytes()
            blob += w_bits.tobytes()
            blob += expected.tobytes()
            blobs.append(blob)

    with open(out_path, "wb") as f:
        f.write(b"RMSN")                      # magic
        f.write(struct.pack("<i", 1))         # format version
        f.write(struct.pack("<i", len(blobs)))
        for blob in blobs:
            f.write(blob)

    total = os.path.getsize(out_path)
    print(f"Wrote {len(blobs)} cases to {out_path} ({total} bytes)")


if __name__ == "__main__":
    main()
