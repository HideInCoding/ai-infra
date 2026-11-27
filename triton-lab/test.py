import torch



BATCH_SIZE = 4
NUM_HEADS = 8
SEQ_LEN = 128
HEAD_DIM = 32
Q = (
    torch.empty(
        (BATCH_SIZE, NUM_HEADS, SEQ_LEN, HEAD_DIM), dtype=torch.float16, device="cuda"
    )
    .normal_(mean=0.0, std=0.5)
    .requires_grad_()
)

print(Q.stride())