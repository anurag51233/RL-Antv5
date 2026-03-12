import torch
from torch.distributions import Categorical

from torch.distributions.normal import Normal

# Define probabilities for 3 classes (e.g., rolling a 6-sided dice but only 3 outcomes for simplicity)
# The probabilities are normalized automatically if they sum to a non-zero value
means = torch.tensor([[[0.25,0.1], [0.5,0.2], [0.4,0.7]],
                      [[0.15,0.1], [0.2,0.2], [0.24,0.2]]])

print(means.reshape(-1,2))
