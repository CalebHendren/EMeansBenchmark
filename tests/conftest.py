import os

# Pin explicitly so triton does not warn about an unset default (must precede any triton import).
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
