# 1. data collection step
# since our data will be list of numbers from torch.arange(), data collection will be creation of the lists of x, y

import torch

weight = 0.1
bias = 0.005

X = torch.arange(0, 10, 0.5).unsqueeze(dim=1)
y = weight * X + bias

# 2. data preparation
# In this step we prepare our data for deep learning hence we  have to convert them to tensors

train_split = int(0.8 * len(X))
X_train, y_train = X[:train_split], y[:train_split]
X_test, y_test = X[train_split:], y[train_split:]

# 3. model architecture

from torch import nn

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.params = nn.Linear(in_features=1, out_features=5)
        self.params2 = nn.Linear(in_features=5, out_features=1)

    def forward(self, x : torch.Tensor) -> torch.Tensor :
        params = self.params(x)
        params2 = self.params2(params)
        return params2


model = Model()
model.state_dict()

SEED = 42
torch.manual_seed(SEED)

# 4. training pipeline

loss_func = nn.L1Loss()
optimizer = torch.optim.SGD(params=model.parameters(),
                            lr=0.01)

EPOCHS = 100
for EPOCH in range(EPOCHS):
    model.train()
    train_pred = model.forward(X_train)

    train_loss = loss_func(train_pred, y_train)

    optimizer.zero_grad()

    train_loss.backward()

    optimizer.step()

    model.eval()
    with torch.inference_mode():
            test_pred = model.forward(X_test)

            test_loss = loss_func(test_pred, y_test)

from pathlib import Path

MODEL_PATH = Path('Models')
MODEL_PATH.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "model.pth"
MODEL_SAVE_PATH = MODEL_PATH / MODEL_NAME

torch.save(obj=model.state_dict(),
           f=MODEL_SAVE_PATH)