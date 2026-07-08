"""
LSTM（长短期记忆网络）
手撕频率：⭐⭐⭐⭐（RNN 类最高频）

思路：
LSTM 有三个门和一个细胞状态：
1. 遗忘门 f = sigmoid(W_f * [h_{t-1}, x_t] + b_f)
2. 输入门 i = sigmoid(W_i * [h_{t-1}, x_t] + b_i)
3. 候选值 g = tanh(W_g * [h_{t-1}, x_t] + b_g)
4. 输出门 o = sigmoid(W_o * [h_{t-1}, x_t] + b_o)

细胞状态更新：
c_t = f * c_{t-1} + i * g

隐藏状态更新：
h_t = o * tanh(c_t)

关键点：
- 遗忘门控制保留多少旧信息
- 输入门控制接受多少新信息
- 输出门控制输出多少信息
- 细胞状态是信息高速公路，梯度可以沿着它传播
"""

import torch
import torch.nn as nn


class LSTMCell(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size

        # 四个门共享一个线性变换（更高效）
        self.W = nn.Linear(input_size + hidden_size, 4 * hidden_size)

    def forward(self, x_t, state=None):
        """
        Args:
            x_t: (batch, input_size) 当前时间步的输入
            state: (h_{t-1}, c_{t-1}) 上一个时间步的隐藏状态和细胞状态
        Returns:
            h_t, c_t: 当前时间步的隐藏状态和细胞状态
        """
        batch_size = x_t.size(0)

        if state is None:
            h_prev = torch.zeros(batch_size, self.hidden_size, device=x_t.device)
            c_prev = torch.zeros(batch_size, self.hidden_size, device=x_t.device)
        else:
            h_prev, c_prev = state

        # 拼接输入和上一个隐藏状态
        combined = torch.cat([x_t, h_prev], dim=1)  # (batch, input_size + hidden_size)

        # 一次性计算四个门
        gates = self.W(combined)  # (batch, 4 * hidden_size)
        f, i, g, o = gates.chunk(4, dim=1)

        f = torch.sigmoid(f)  # 遗忘门
        i = torch.sigmoid(i)  # 输入门
        g = torch.tanh(g)     # 候选值
        o = torch.sigmoid(o)  # 输出门

        # 更新细胞状态和隐藏状态
        c_t = f * c_prev + i * g
        h_t = o * torch.tanh(c_t)

        return h_t, c_t


class LSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.cells = nn.ModuleList()
        for layer in range(num_layers):
            in_size = input_size if layer == 0 else hidden_size
            self.cells.append(LSTMCell(in_size, hidden_size))

    def forward(self, x, state=None):
        """
        Args:
            x: (batch, seq_len, input_size)
            state: (h_0, c_0)，shape (num_layers, batch, hidden_size)
        Returns:
            output: (batch, seq_len, hidden_size)
            (h_n, c_n): 最后一个时间步的状态
        """
        batch, seq_len, _ = x.shape

        if state is None:
            h_0 = torch.zeros(self.num_layers, batch, self.hidden_size, device=x.device)
            c_0 = torch.zeros(self.num_layers, batch, self.hidden_size, device=x.device)
        else:
            h_0, c_0 = state

        h_n_list, c_n_list = [], []
        layer_input = x

        for layer, cell in enumerate(self.cells):
            h_t = h_0[layer]
            c_t = c_0[layer]
            outputs = []

            for t in range(seq_len):
                h_t, c_t = cell(layer_input[:, t, :], (h_t, c_t))
                outputs.append(h_t)

            layer_input = torch.stack(outputs, dim=1)  # (batch, seq_len, hidden_size)
            h_n_list.append(h_t)
            c_n_list.append(c_t)

        output = layer_input
        h_n = torch.stack(h_n_list, dim=0)
        c_n = torch.stack(c_n_list, dim=0)

        return output, (h_n, c_n)


# 测试
if __name__ == "__main__":
    batch, seq_len, input_size, hidden_size = 2, 10, 32, 64

    x = torch.randn(batch, seq_len, input_size)
    lstm = LSTM(input_size, hidden_size, num_layers=2)

    output, (h_n, c_n) = lstm(x)
    print(f"Input shape:   {x.shape}")
    print(f"Output shape:  {output.shape}")  # (2, 10, 64)
    print(f"h_n shape:     {h_n.shape}")    # (2, 2, 64)
    print(f"c_n shape:     {c_n.shape}")    # (2, 2, 64)
