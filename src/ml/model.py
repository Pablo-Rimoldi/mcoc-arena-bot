"""GRU action predictor working on pre-computed backbone features."""
import torch
import torch.nn as nn

from config.settings import config


class ActionPredictor(nn.Module):
    """(B, T, backbone_dim) [+ (B, T) previous actions] -> (B, num_classes).

    With `use_prev_actions=False` the model sees frames only, so nothing it
    predicts is ever fed back into it (no error accumulation in the game).
    """

    def __init__(self, backbone_dim=config.BACKBONE_DIM,
                 feature_dim=config.FEATURE_DIM, hidden_size=config.HIDDEN_SIZE,
                 num_layers=config.NUM_LAYERS, dropout_rate=config.DROPOUT_RATE,
                 num_classes=config.NUM_CLASSES, use_prev_actions=False,
                 input_dropout=config.INPUT_DROPOUT,
                 action_embedding_dim=config.ACTION_EMBEDDING_DIM):
        super().__init__()
        self.use_prev_actions = use_prev_actions
        self.proj = nn.Sequential(
            nn.Dropout(input_dropout), nn.Linear(backbone_dim, feature_dim), nn.ReLU(), nn.Dropout(dropout_rate))
        gru_in = feature_dim
        if use_prev_actions:
            # +1 for the START / "unknown action" token
            self.action_embedding = nn.Embedding(num_classes + 1, action_embedding_dim)
            gru_in += action_embedding_dim
        self.gru = nn.GRU(gru_in, hidden_size, num_layers=num_layers,
                          batch_first=True,
                          dropout=dropout_rate if num_layers > 1 else 0.0)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2), nn.ReLU(),
            nn.Dropout(dropout_rate), nn.Linear(hidden_size // 2, num_classes))

    def forward(self, feats: torch.Tensor, prev_actions: torch.Tensor = None):
        x = self.proj(feats)
        if self.use_prev_actions:
            x = torch.cat([x, self.action_embedding(prev_actions)], dim=-1)
        out, _ = self.gru(x)
        return self.classifier(out[:, -1])

    @classmethod
    def from_checkpoint(cls, ckpt: dict) -> "ActionPredictor":
        c = ckpt['config']
        model = cls(backbone_dim=c['BACKBONE_DIM'], feature_dim=c['FEATURE_DIM'],
                    hidden_size=c['HIDDEN_SIZE'], num_layers=c['NUM_LAYERS'],
                    dropout_rate=c['DROPOUT_RATE'], num_classes=c['NUM_CLASSES'],
                    use_prev_actions=c['USE_PREV_ACTIONS'],
                    input_dropout=c['INPUT_DROPOUT'],
                    action_embedding_dim=c['ACTION_EMBEDDING_DIM'])
        model.load_state_dict(ckpt['model_state_dict'])
        return model.eval()


def corrupt_actions(prev: torch.Tensor, p: float, num_classes: int,
                    start_token: int) -> torch.Tensor:
    """Training-time noise on the previous actions: with probability p each one
    is replaced by START (unknown) or a random class. Teaches the model not to
    trust its own feedback, like it will happen in free-running inference."""
    if p <= 0:
        return prev
    mask = torch.rand(prev.shape, device=prev.device) < p
    rand = torch.randint(0, num_classes, prev.shape, device=prev.device)
    use_start = torch.rand(prev.shape, device=prev.device) < 0.5
    repl = torch.where(use_start, torch.full_like(prev, start_token), rand)
    return torch.where(mask, repl, prev)


class EnsemblePredictor(nn.Module):
    """Seed ensemble + feature standardisation + temperature, as stored in best_model.pth.

    `forward(x)` takes raw per-frame features of a window, shape (B, T, D) where D is
    the size AFTER motion was added (see encoders.add_motion), and returns the
    calibrated class probabilities (B, num_classes).
    """

    def __init__(self, members, mu, sd, temperature: float, cfg: dict):
        super().__init__()
        self.members = nn.ModuleList(members)
        self.register_buffer('mu', mu)
        self.register_buffer('sd', sd)
        self.temperature = float(temperature)
        self.cfg = cfg

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.mu) / self.sd
        return torch.stack([m(x) for m in self.members]).mean(0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.logits(x) / self.temperature, dim=-1)

    @classmethod
    def from_checkpoint(cls, ckpt: dict) -> "EnsemblePredictor":
        members = []
        for state in ckpt['member_states']:
            m = ActionPredictor.from_checkpoint({
                'config': ckpt['config'],
                'model_state_dict': {k: v.float() for k, v in state.items()}})
            members.append(m)
        return cls(members, ckpt['mu'].float(), ckpt['sd'].float(),
                   ckpt['temperature'], ckpt['config']).eval()
