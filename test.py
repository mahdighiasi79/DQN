from collections import deque
import numpy as np
import torch


if __name__ == '__main__':
    a = torch.tensor([[1, 2, 3], [4, 5, 6]])
    print(torch.max(a, 1).values)
