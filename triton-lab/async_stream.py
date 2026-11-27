import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# 放大张量尺寸：单次传输大小提升到数十 MB 级别
inputs = torch.randn(50000, 2048)
targets = torch.randn(50000, 2048)
dataset = TensorDataset(inputs, targets)

dataloader = DataLoader(
    dataset, 
    batch_size=1024, # 增大 Batch Size
    shuffle=True, 
    pin_memory=True, 
    num_workers=2
)

device = torch.device("cuda")
# 放大模型规模，让计算量与传输量更加匹配
model = nn.Sequential(
    nn.Linear(2048, 2048),
    nn.ReLU(),
    nn.Linear(2048, 2048)
).to(device)

optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
criterion = nn.MSELoss()

model.train()
for epoch in range(3):
    for batch_inputs, batch_targets in dataloader:
        torch.cuda.nvtx.range_push("H2D_Transfer")
        batch_inputs = batch_inputs.to(device, non_blocking=True)
        batch_targets = batch_targets.to(device, non_blocking=True)
        torch.cuda.nvtx.range_pop()

        torch.cuda.nvtx.range_push("Model_Forward_Backward")
        optimizer.zero_grad()
        outputs = model(batch_inputs)
        loss = criterion(outputs, batch_targets)
        loss.backward()
        optimizer.step()
        torch.cuda.nvtx.range_pop()