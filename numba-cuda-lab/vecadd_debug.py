from numba import cuda
import numpy as np 


@cuda.jit(debug=True, opt=False)
def vecadd_kernel(
    x,
    y,
    out,
) -> None:
    idx = cuda.grid(1)
    if idx < len(x):
        out[idx] = x[idx] + y[idx]


def validate_result(
    x,
    y,
    out,
) -> None:
    out_ref = x + y
    print(f"out{out.shape} = x{x.shape} + y{y.shape}")
    print("Max error:", np.max(np.abs(out_ref - out)))
    assert np.allclose(out_ref, out)


def run_vecadd(
    size,
    dtype=np.float32,
    seed=1234,
    validate=True,
) -> None:
    
    np.random.seed(seed)

    x = np.random.rand(size).astype(dtype)
    out_dev = cuda.device_array_like(x)

    threads = 256
    blocks = (len(x) + threads - 1) // threads

    x_dev = cuda.to_device(x)
    vecadd_kernel[blocks, threads](x_dev, x_dev, out_dev)
    out = out_dev.copy_to_host()

    if validate:
        validate_result(x, x, out)


if __name__ == "__main__":

    for _ in range(100):
        run_vecadd(10_000_000, validate=False)

