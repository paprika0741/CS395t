"""Forecasting models for the home Wi-Fi UNUM study.

Every model reads bucket IDs (uint8, 255 = missing) of a context window and returns,
for every future step, logits over the buckets of every target feature: per client
slot for client targets, once for AP-wide targets. All share one interface so the
trainer scores them identically.

  flat-unum    The satellite UNUM adaptation (scripts/models/train_unum_buckets.py,
               UnumBuckets): per-feature bucket embeddings summed into one token, causal
               Transformer encoder, learned future queries in a Transformer decoder, one
               head per (slot, feature). Applied to one client's features this is the
               original single-flow UNUM; applied to the flattened AP state it is the
               naive joint baseline (each client slot has its own parameters).
  mlp, lstm    The UNUM paper's MLP and LSTM comparison backbones (unum_baselines.py)
               on the same flattened input.
  wifi-unum    Ours: one embedding of the whole AP state. Each client is an entity whose
               feature embeddings are shared across slots; an AP entity carries the
               AP-wide features and acts as the summary token. Blocks alternate attention
               across entities (clients see each other and the AP at each step) with
               causal attention across time. Future queries decode every entity; one
               more entity-attention layer lets future predictions of different clients
               condition on each other. No slot-position parameters: the model is
               permutation-equivariant over clients and runs on unseen client counts.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

MISSING = 255


@dataclass(frozen=True)
class Trial:
    name: str
    width: int
    heads: int
    encoder_layers: int
    decoder_layers: int
    feedforward: int
    dropout: float
    learning_rate: float
    ordinal_weight: float


# The first four match train_unum_buckets.TRIALS of the satellite study.
TRIALS = {t.name: t for t in (
    Trial('compact', 64, 4, 2, 2, 128, .1, 2e-4, .1),
    Trial('balanced', 96, 4, 3, 2, 192, .1, 1e-4, .2),
    Trial('wide', 128, 8, 3, 3, 256, .1, 1e-4, .2),
    Trial('w256', 256, 8, 3, 2, 512, .1, 5e-4, .1),
    # Wi-Fi UNUM default: entity attention multiplies work by the entity count.
    Trial('joint128', 128, 4, 2, 2, 256, .1, 3e-4, .1),
)}


class IdEmbed(nn.Module):
    """Sum of one embedding per categorical feature; missing gets its own vector."""

    def __init__(self, classes: list[int], width: int):
        super().__init__()
        self.count = len(classes)
        self.register_buffer('classes', torch.tensor(classes, dtype=torch.long))
        offsets = np.concatenate([[0], np.cumsum(np.asarray(classes) + 1)[:-1]]) if classes else []
        self.register_buffer('offsets', torch.tensor(offsets, dtype=torch.long))
        self.table = nn.EmbeddingBag(int(sum(classes) + len(classes)) or 1, width, mode='sum')

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """ids (..., F) integer bucket IDs -> (..., width)."""
        shape = ids.shape[:-1]
        if self.count == 0:
            return torch.zeros(*shape, self.table.embedding_dim, device=ids.device)
        ids = ids.long()
        ids = torch.where(ids >= self.classes, self.classes, ids.clamp_min(0)) + self.offsets
        out = self.table(ids.reshape(-1, self.count)).reshape(*shape, -1)
        return out / math.sqrt(self.count)


def to_absolute(piece: torch.Tensor, last: torch.Tensor, classes: int) -> torch.Tensor:
    """Delta logits (..., H, 2c-1) over offsets from ``last`` (...) -> absolute (..., H, c)."""
    shift = torch.arange(classes, device=piece.device) - last.clamp(0, classes - 1)[..., None] + classes - 1
    shift = shift.unsqueeze(-2).expand(*piece.shape[:-1], classes)
    return piece.gather(-1, shift)


class Heads(nn.Module):
    """Target heads for one entity kind (client or AP)."""

    def __init__(self, width: int, targets: list[int], delta: bool, copies: int | None = None):
        super().__init__()
        # copies = number of client slots read out of one flat state (flat models);
        # None = the states already have their entity axis (joint model, AP heads).
        self.targets, self.delta, self.copies = targets, delta, copies
        self.sizes = [(2 * c - 1 if delta else c) for c in targets]
        self.target = nn.Linear(width, (copies or 1) * sum(self.sizes)) if targets else None

    def forward(self, states: torch.Tensor, last: torch.Tensor | None):
        """states (..., H, width) -> list of target logits.

        Flat models pass (B, H, width) with copies = slots and get (B, C, H, classes);
        the joint model passes client states (B, C, H, width) with copies = 1. AP heads
        give (B, H, classes). ``last`` holds the last context bucket per target, shaped
        like the logits without H and classes.
        """
        def split(layer, sizes):
            out = layer(states)
            if self.copies is not None:
                out = out.reshape(*out.shape[:-1], self.copies, -1).transpose(-2, -3)  # (B, copies, H, *)
            return list(out.split(sizes, dim=-1))
        targets = []
        if self.target is not None:
            pieces = split(self.target, self.sizes)
            for j, (piece, classes) in enumerate(zip(pieces, self.targets)):
                targets.append(to_absolute(piece, last[..., j], classes) if self.delta else piece)
        return targets


def _causal(n: int, device) -> torch.Tensor:
    return torch.triu(torch.ones(n, n, device=device, dtype=torch.bool), 1)


class FlatInput(nn.Module):
    """Flattened AP state: one embedding table per (slot, feature), as in UnumBuckets."""

    def __init__(self, schema, context: int, width: int):
        super().__init__()
        self.slots = schema.slots
        client = [f.classes for f in schema.client_inputs] * schema.slots
        ap = [f.classes for f in schema.ap_inputs]
        device = [schema.devices] * schema.slots if schema.device else []
        self.use_device = schema.device
        self.embed = IdEmbed(client + ap + device, width)
        self.norm = nn.LayerNorm(width)
        self.position = nn.Parameter(torch.randn(context, width) * .02)

    def forward(self, batch) -> torch.Tensor:
        client, ap = batch['client'], batch['ap']
        b, length = client.shape[:2]
        parts = [client.reshape(b, length, -1), ap]
        if self.use_device:
            # Absent slots get an out-of-range ID, i.e. the missing embedding.
            device = torch.where(batch['exists'], batch['device'], torch.full_like(batch['device'], MISSING))
            parts.append(device[:, None, :].expand(b, length, -1))
        return self.norm(self.embed(torch.cat(parts, -1)) + self.position[:length])


class FlatUnum(nn.Module):
    kind = 'flat-unum'

    def __init__(self, schema, context, horizon, trial: Trial, delta: bool):
        super().__init__()
        self.context, self.horizon = context, horizon
        width = trial.width
        self.input = FlatInput(schema, context, width)
        encoder = nn.TransformerEncoderLayer(width, trial.heads, trial.feedforward, trial.dropout,
                                             batch_first=True, norm_first=True)
        decoder = nn.TransformerDecoderLayer(width, trial.heads, trial.feedforward, trial.dropout,
                                             batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(encoder, trial.encoder_layers, enable_nested_tensor=False)
        self.decoder = nn.TransformerDecoder(decoder, trial.decoder_layers)
        self.future = nn.Parameter(torch.randn(horizon, width) * .02)
        self.client_heads = Heads(width, [f.classes for f in schema.client_targets], delta,
                                  copies=schema.slots)
        self.ap_heads = Heads(width, [f.classes for f in schema.ap_targets], delta)

    def encode(self, batch):
        x = self.input(batch)
        return self.encoder(x, mask=_causal(x.shape[1], x.device))

    def forward(self, batch):
        memory = self.encode(batch)
        queries = self.future.unsqueeze(0).expand(memory.shape[0], -1, -1)
        decoded = self.decoder(queries, memory, tgt_mask=_causal(self.horizon, memory.device))
        client = self.client_heads(decoded, batch.get('last_client'))
        ap = self.ap_heads(decoded, batch.get('last_ap'))
        return dict(client=client, ap=ap)

    def embed(self, batch):
        return dict(global_=self.encode(batch)[:, -1])


class FlatMLP(nn.Module):
    """Four 896-unit ReLU layers over the whole context (unum_baselines.MLPBuckets)."""
    kind = 'mlp'

    def __init__(self, schema, context, horizon, trial, delta):
        super().__init__()
        width, hidden = trial.width, 896
        self.horizon = horizon
        self.input = FlatInput(schema, context, width)
        layers = [nn.Linear(context * width, hidden), nn.ReLU(), nn.Dropout(trial.dropout)]
        for _ in range(3):
            layers += [nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(trial.dropout)]
        self.body = nn.Sequential(*layers)
        self.out = nn.Linear(hidden, horizon * width)
        self.client_heads = Heads(width, [f.classes for f in schema.client_targets], delta,
                                  copies=schema.slots)
        self.ap_heads = Heads(width, [f.classes for f in schema.ap_targets], delta)

    def hidden(self, batch):
        x = self.input(batch)
        return self.body(x.reshape(x.shape[0], -1))

    def forward(self, batch):
        h = self.hidden(batch)
        decoded = self.out(h).reshape(h.shape[0], self.horizon, -1)
        client = self.client_heads(decoded, batch.get('last_client'))
        ap = self.ap_heads(decoded, batch.get('last_ap'))
        return dict(client=client, ap=ap)

    def embed(self, batch):
        return dict(global_=self.hidden(batch))


class FlatLSTM(nn.Module):
    """Two-layer 128-unit LSTM encoder/decoder (unum_baselines.LSTMBuckets)."""
    kind = 'lstm'

    def __init__(self, schema, context, horizon, trial, delta):
        super().__init__()
        self.input = FlatInput(schema, context, trial.width)
        self.encoder = nn.LSTM(trial.width, 128, num_layers=2, batch_first=True)
        self.decoder = nn.LSTM(128, 128, num_layers=2, batch_first=True)
        self.future = nn.Parameter(torch.randn(horizon, 128) * .02)
        self.readout = nn.Sequential(nn.Linear(128, 1280), nn.ReLU(), nn.Dropout(trial.dropout),
                                     nn.Linear(1280, 256))
        self.client_heads = Heads(256, [f.classes for f in schema.client_targets], delta,
                                  copies=schema.slots)
        self.ap_heads = Heads(256, [f.classes for f in schema.ap_targets], delta)

    def forward(self, batch):
        _, state = self.encoder(self.input(batch))
        queries = self.future.unsqueeze(0).expand(state[0].shape[1], -1, -1)
        decoded = self.readout(self.decoder(queries, state)[0])
        client = self.client_heads(decoded, batch.get('last_client'))
        ap = self.ap_heads(decoded, batch.get('last_ap'))
        return dict(client=client, ap=ap)

    def embed(self, batch):
        _, (hidden, _) = self.encoder(self.input(batch))
        return dict(global_=hidden[-1])


class AxialBlock(nn.Module):
    """Attention across entities at each step, then causal attention across time."""

    def __init__(self, trial: Trial):
        super().__init__()
        make = lambda: nn.TransformerEncoderLayer(trial.width, trial.heads, trial.feedforward, trial.dropout,
                                                  batch_first=True, norm_first=True)
        self.entities, self.time = make(), make()

    def forward(self, x, padding):
        b, length, e, d = x.shape
        y = self.entities(x.reshape(b * length, e, d),
                          src_key_padding_mask=padding[:, None, :].expand(b, length, e).reshape(b * length, e))
        y = y.reshape(b, length, e, d).transpose(1, 2).reshape(b * e, length, d)
        y = self.time(y, src_mask=_causal(length, x.device))
        return y.reshape(b, e, length, d).transpose(1, 2)


class WifiUnum(nn.Module):
    kind = 'wifi-unum'

    def __init__(self, schema, context, horizon, trial: Trial, delta: bool):
        super().__init__()
        width = trial.width
        self.horizon = horizon
        self.client_embed = IdEmbed([f.classes for f in schema.client_inputs], width)
        self.ap_embed = IdEmbed([f.classes for f in schema.ap_inputs], width)
        self.use_device = schema.device
        self.device_embed = nn.Embedding(schema.devices, width)
        self.entity_type = nn.Parameter(torch.randn(2, width) * .02)  # 0 = AP, 1 = client
        self.position = nn.Parameter(torch.randn(context, width) * .02)
        self.norm = nn.LayerNorm(width)
        self.blocks = nn.ModuleList(AxialBlock(trial) for _ in range(trial.encoder_layers))
        decoder = nn.TransformerDecoderLayer(width, trial.heads, trial.feedforward, trial.dropout,
                                             batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(decoder, trial.decoder_layers)
        self.future = nn.Parameter(torch.randn(horizon, width) * .02)
        self.future_entities = nn.TransformerEncoderLayer(width, trial.heads, trial.feedforward, trial.dropout,
                                                          batch_first=True, norm_first=True)
        self.client_heads = Heads(width, [f.classes for f in schema.client_targets], delta)
        self.ap_heads = Heads(width, [f.classes for f in schema.ap_targets], delta)

    def encode(self, batch):
        client, ap, exists = batch['client'], batch['ap'], batch['exists']
        b, length, slots = client.shape[:3]
        c = self.client_embed(client) + self.entity_type[1]
        if self.use_device:
            c = c + self.device_embed(batch['device'])[:, None]
        a = (self.ap_embed(ap) + self.entity_type[0]).unsqueeze(2)
        x = self.norm(torch.cat([a, c], 2) + self.position[:length, None, :])
        padding = torch.cat([torch.zeros(b, 1, dtype=torch.bool, device=x.device), ~exists], 1)
        for block in self.blocks:
            x = block(x, padding)
        return x, padding  # (B, L, 1 + C, d)

    def forward(self, batch):
        memory, padding = self.encode(batch)
        b, length, e, d = memory.shape
        per_entity = memory.transpose(1, 2).reshape(b * e, length, d)
        types = torch.cat([self.entity_type[:1], self.entity_type[1:].expand(e - 1, -1)])  # (E, d)
        queries = (self.future[None, None] + types[None, :, None]).expand(b, -1, -1, -1).reshape(b * e, self.horizon, d)
        decoded = self.decoder(queries, per_entity, tgt_mask=_causal(self.horizon, memory.device))
        decoded = decoded.reshape(b, e, self.horizon, d).transpose(1, 2).reshape(b * self.horizon, e, d)
        decoded = self.future_entities(decoded, src_key_padding_mask=padding.repeat_interleave(self.horizon, 0))
        decoded = decoded.reshape(b, self.horizon, e, d)
        clients = decoded[:, :, 1:].transpose(1, 2)              # (B, C, H, d)
        client = self.client_heads(clients, batch.get('last_client'))
        ap = self.ap_heads(decoded[:, :, 0], batch.get('last_ap'))
        return dict(client=client, ap=ap)

    def embed(self, batch):
        memory, _ = self.encode(batch)
        return dict(global_=memory[:, -1, 0], clients=memory[:, -1, 1:])


ARCHITECTURES = {'flat-unum': FlatUnum, 'mlp': FlatMLP, 'lstm': FlatLSTM, 'wifi-unum': WifiUnum}


def build(architecture, schema, context, horizon, trial, delta):
    return ARCHITECTURES[architecture](schema, context, horizon, trial, delta)
