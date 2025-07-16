import torch
import torch.nn as nn
import torch.nn.functional as F

# Config
num_blocks = 5
hidden_dim = 10
batch_size = 2
seq_len = 3
num_steps = 50
ignore_index = -100

# Dummy input
x = torch.randn(batch_size, seq_len, hidden_dim)
labels = torch.tensor([
    [0, 1, ignore_index],  # ignore the last token
    [0, ignore_index, ignore_index]
])

# Target class → get alpha table (simulate class_alphas)
class_labels = torch.tensor([0, 0])  # same class
class_alpha_table = torch.tensor([0.5])

# Simple router that outputs probabilities
class Router(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(hidden_dim, num_blocks)

    def forward(self, x):
        return F.softmax(self.linear(x), dim=-1)

# Dummy downstream module (like MoLoRALinear) that uses router weights
class DownstreamModule(nn.Module):
    def __init__(self, hidden_dim, num_blocks):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(hidden_dim, num_blocks))
        self.router_weights = None  # will be set externally

    def set_router_weights(self, weights):  # [batch, num_blocks]
        self.router_weights = weights

    def forward(self, x):
        out = torch.einsum("bsh,hk->bsk", x, self.weight)
        if self.router_weights is not None:
            out = out * self.router_weights.unsqueeze(1)  # [b,1,k]
        return out.sum(dim=-1)  # [b, s]

# Setup
router = Router()
downstream = DownstreamModule(hidden_dim, num_blocks)
optimizer = torch.optim.SGD(list(router.parameters()) + list(downstream.parameters()), lr=0.1)

class_alphas = class_alpha_table[class_labels]  # shape [2]

# Train loop
for step in range(num_steps):
    optimizer.zero_grad()

    probs = router(x)              # [b, s, k]
    downstream.set_router_weights(probs.squeeze(1))  # [b, k]

    _ = downstream(x)                   # not used here, but checks integration

    class_mask = ~torch.isnan(class_alphas)
    if not class_mask.any():
        continue

    valid_probs = probs[class_mask]
    valid_labels = labels[class_mask]
    valid_alphas = class_alphas[class_mask]

    # Create target distribution
    betas = ((1.0 - valid_alphas) / (num_blocks - 1)).unsqueeze(1)
    target_vectors = torch.cat([
        valid_alphas.unsqueeze(1), betas.expand(-1, num_blocks - 1)
    ], dim=1)
    target_vectors = target_vectors.unsqueeze(1).expand(-1, valid_probs.size(1), -1)

    # Use KL loss to train router
    eps = 1e-8
    log_probs = torch.clamp(valid_probs, min=eps).log()
    # KL loss (per token)
    kl = F.kl_div(
        input=log_probs,
        target=target_vectors,
        reduction="none"
    ).sum(dim=-1)  

    mask = (valid_labels != ignore_index).float()
    masked_loss = kl * mask
    total_elements = mask.sum()
    if total_elements == 0:
        loss = torch.tensor(0.0, requires_grad=True)
    else:
        loss = masked_loss.sum() / total_elements

    loss.backward()
    optimizer.step()

    with torch.no_grad():
        ex = probs[0, 0]  # first token
        print(f"Step {step:02d} | Loss: {loss.item():.4f} | P0: {ex.tolist()}")


