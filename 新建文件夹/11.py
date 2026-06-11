import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

# 1. 构造数据：正弦时序
np.random.seed(42)
x = np.linspace(0, 100, 500)
y = np.sin(x)


# 构建序列样本
def create_seq(data, seq_len=20):
    X, Y = [], []
    for i in range(len(data) - seq_len):
        X.append(data[i:i + seq_len])
        Y.append(data[i + seq_len])
    return np.array(X), np.array(Y)


seq_len = 20
X, Y = create_seq(y, seq_len)
X = torch.tensor(X, dtype=torch.float32).unsqueeze(-1)  # (样本, 长度, 特征)
Y = torch.tensor(Y, dtype=torch.float32).unsqueeze(-1)


# 2. 定义RNN模型
class SimpleRNN(nn.Module):
    def __init__(self, input_size=1, hidden_size=32, output_size=1):
        super().__init__()
        self.rnn = nn.RNN(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, _ = self.rnn(x)
        out = self.fc(out[:, -1, :])  # 取最后时刻输出
        return out

# 3. 训练配置
model = SimpleRNN()
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
# 4. 训练
epochs = 100
for e in range(epochs):
    output = model(X)
    loss = criterion(output, Y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if e % 10 == 0:
        print(f"Epoch [{e}/{epochs}], Loss: {loss.item():.4f}")
# 5. 预测与绘图
pred = model(X).detach().numpy()
plt.plot(y[seq_len:], label='True')
plt.plot(pred, label='RNN Predict')
plt.legend()
plt.show()