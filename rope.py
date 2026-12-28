import torch

def compute_frequencies(head_dim, base=10000):
    return base ** ((-2 * torch.arange(0, head_dim // 2)) / head_dim)

def compute_angles(seq_len, head_dim, base=10000):
    freqs = compute_frequencies(head_dim, base)
    positions = torch.arange(seq_len).to(torch.float32)
    
    positions, freqs = positions.unsqueeze(1), freqs.unsqueeze(0)
    
    return positions @ freqs

def apply_rotary_embedding(x, angles):
    # x:      (B, T, D)
    # angles: (T, D/2)

    x_even = x[:, :, ::2]  # Extract dimensions 0, 2, 4, ...
    x_odd = x[:, :, 1::2]   # Extract dimensions 1, 3, 5, ...

    cos = torch.cos(angles)
    sin = torch.sin(angles)

    rotated_even = x_even * cos - x_odd * sin
    rotated_odd = x_even * sin + x_odd * cos
    
    rotated_x = torch.stack([rotated_even, rotated_odd], dim=-1)
    
    rotated_x = torch.flatten(rotated_x, start_dim=-2, end_dim=-1)
    
    return rotated_x

if __name__ == "__main__":
    q = torch.randn(1, 1, 8)
    k = torch.randn(1, 1, 8)

    angles = compute_angles(8, 8)

    # Scenario 1: positions 1 and 4
    q1 = apply_rotary_embedding(q, angles[1:2])
    k1 = apply_rotary_embedding(k, angles[4:5])

    # Scenario 2: positions 3 and 6
    q2 = apply_rotary_embedding(q, angles[3:4])
    k2 = apply_rotary_embedding(k, angles[6:7])

    # Compute dot products
    score1 = q1 @ k1.transpose(-2, -1)
    score2 = q2 @ k2.transpose(-2, -1)

    assert torch.allclose(score1, score2, atol=1e-6)
