
import torch
import torch.nn as nn


class PrismGraphModel(nn.Module):

    def __init__(self, victim_dim, neighbor_dim,
                 hidden_dim=32):

        super().__init__()

        self.victim_encoder = nn.Sequential(
            nn.Linear(victim_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        self.neighbor_encoder = nn.Sequential(
            nn.Linear(neighbor_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        self.message_to_neighbor = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU()
        )

        self.message_to_victim = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU()
        )

        self.phi = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

        self.rho = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

        self.predictor = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, victim, neighbors):

        hv = self.victim_encoder(victim)
        hn = self.neighbor_encoder(neighbors)

        expanded_victim = hv.unsqueeze(1).expand(
            -1, hn.shape[1], -1
        )

        hn = hn + self.message_to_neighbor(
            torch.cat(
                [hn, expanded_victim],
                dim=-1
            )
        )

        aggregated = self.rho(
            self.phi(hn).sum(dim=1)
        )

        hv = hv + self.message_to_victim(
            torch.cat(
                [hv, aggregated],
                dim=-1
            )
        )

        return self.predictor(
            torch.cat([hv, aggregated], dim=-1)
        )
