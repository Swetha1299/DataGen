"""TVAE (Tabular Variational Autoencoder) with DP-SGD via Opacus.

Architecture:
  Encoder: input_dim → [256, 128] → (mu, log_sigma²) of latent dim=128
  Decoder: latent_dim → [128, 256] → output_dim
  Loss: ELBO = reconstruction + KL divergence
  Reconstruction: MSE for continuous/discrete; cross-entropy for categorical/boolean

DP-SGD wraps the FULL model (both encoder and decoder touch real data).
Opacus requires GroupNorm instead of BatchNorm.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Self

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from opacus import PrivacyEngine
from torch.utils.data import DataLoader, TensorDataset

from synthforge.core.config import PrivacyConfig
from synthforge.core.exceptions import GeneratorNotFittedError
from synthforge.core.schema import SchemaProfile
from synthforge.generators.base import BaseGenerator
from synthforge.generators.preprocessing import DPPreprocessing, Preprocessor
from synthforge.privacy.accountant import DPAccountant, compute_delta, compute_noise_multiplier
from synthforge.privacy.pii import SurrogateColumn, direct_identifier_columns, surrogate_values

# ---------------------------------------------------------------------------
# Architecture constants
# ---------------------------------------------------------------------------

_LATENT_DIM: int = 128
_HIDDEN_DIMS: tuple[int, ...] = (256, 128)
_DEFAULT_BATCH_SIZE: int = 500
_DEFAULT_EPOCHS: int = 300
_DEFAULT_LR: float = 1e-3


# ---------------------------------------------------------------------------
# Network modules
# ---------------------------------------------------------------------------


class _Encoder(nn.Module):
    """Maps encoded input → (mu, log_var) of latent space."""

    def __init__(self, input_dim: int, hidden_dims: tuple[int, ...], latent_dim: int) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = input_dim
        for h in hidden_dims:
            layers += [nn.Linear(in_dim, h), nn.GroupNorm(1, h), nn.ReLU()]
            in_dim = h
        self.body = nn.Sequential(*layers)
        self.fc_mu = nn.Linear(in_dim, latent_dim)
        self.fc_logvar = nn.Linear(in_dim, latent_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.body(x)
        return self.fc_mu(h), self.fc_logvar(h)


class _Decoder(nn.Module):
    """Maps latent vector → reconstructed encoded input."""

    def __init__(self, latent_dim: int, hidden_dims: tuple[int, ...], output_dim: int) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = latent_dim
        for h in reversed(hidden_dims):
            layers += [nn.Linear(in_dim, h), nn.GroupNorm(1, h), nn.ReLU()]
            in_dim = h
        layers.append(nn.Linear(in_dim, output_dim))
        self.body = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.body(z)  # type: ignore[no-any-return]


class _TVAE(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int, hidden_dims: tuple[int, ...]) -> None:
        super().__init__()
        self.encoder = _Encoder(input_dim, hidden_dims, latent_dim)
        self.decoder = _Decoder(latent_dim, hidden_dims, input_dim)
        self.latent_dim = latent_dim

    def reparametrize(
        self, mu: torch.Tensor, logvar: torch.Tensor
    ) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encoder(x)
        z = self.reparametrize(mu, logvar)
        recon = self.decoder(z)
        return recon, mu, logvar

    def sample(self, n: int, device: torch.device) -> torch.Tensor:
        z = torch.randn(n, self.latent_dim, device=device)
        with torch.no_grad():
            return self.decoder(z)  # type: ignore[no-any-return]


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------


def _elbo_loss(
    recon: torch.Tensor,
    x: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
) -> torch.Tensor:
    """Evidence Lower BOund loss: MSE reconstruction + KL divergence."""
    recon_loss = nn.functional.mse_loss(recon, x, reduction="sum")
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return (recon_loss + kl) / x.size(0)


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class TVAEGenerator(BaseGenerator):
    """TVAE with DP-SGD training via Opacus.

    The Preprocessor is fitted alongside the model so that inverse_transform
    can be applied to generated samples automatically.

    Parameters
    ----------
    latent_dim:   Dimension of the VAE latent space.
    hidden_dims:  Width of each hidden layer (encoder and decoder mirror each other).
    batch_size:   Training batch size (larger → less relative noise for same DP budget).
    epochs:       Training epochs.
    lr:           Adam learning rate.
    seed:         Seed for weight initialisation, batch order and DP-SGD noise
                  during fit(). The pipeline passes GenerationConfig.seed.
                  Sampling uses the seed given to sample().
    """

    def __init__(
        self,
        latent_dim: int = _LATENT_DIM,
        hidden_dims: tuple[int, ...] = _HIDDEN_DIMS,
        batch_size: int = _DEFAULT_BATCH_SIZE,
        epochs: int = _DEFAULT_EPOCHS,
        lr: float = _DEFAULT_LR,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self._seed = seed
        self._latent_dim = latent_dim
        self._hidden_dims = hidden_dims
        self._batch_size = batch_size
        self._epochs = epochs
        self._lr = lr

        self._model: _TVAE | None = None
        self._preprocessor: Preprocessor | None = None
        self._accountant: DPAccountant | None = None
        self._privacy_config: PrivacyConfig | None = None
        self._delta: float | None = None
        self._train_delta: float | None = None
        self._pre_epsilon: float = 0.0
        self._privacy_engine: PrivacyEngine | None = None
        self._noise_multiplier: float | None = None
        self._surrogates: list[SurrogateColumn] = []
        self._output_columns: list[str] = []
        self._device = torch.device("cpu")

    # ------------------------------------------------------------------
    # BaseGenerator interface
    # ------------------------------------------------------------------

    def fit(
        self,
        data: pd.DataFrame,
        schema: SchemaProfile,
        privacy: PrivacyConfig,
    ) -> None:
        """Fit the TVAE on *data* under the given *privacy* config."""
        _set_seed(self._seed)

        # 1. Split the privacy budget and validate it before reading any values.
        #    DP-SGD gets (1 - f)·ε and δ/2; preprocessing statistics get f·ε and δ/2.
        #    Basic composition: total spent = preprocessing + training.
        n = len(data)
        delta = privacy.delta if privacy.delta is not None else compute_delta(n)
        accountant = DPAccountant()
        use_dp = privacy.mechanism == "dp_sgd"
        train_privacy = privacy
        dp_pre: DPPreprocessing | None = None

        if use_dp:
            eps_pre = privacy.epsilon * privacy.preprocessing_epsilon_fraction
            train_privacy = privacy.model_copy(
                update={"epsilon": privacy.epsilon - eps_pre, "delta": delta / 2.0}
            )
            dp_pre = DPPreprocessing(
                epsilon=eps_pre,
                delta=delta / 2.0,
                public_bounds=privacy.public_bounds,
                public_categories=privacy.public_categories,
            )
        if privacy.mechanism != "none":
            accountant.validate_budget(
                train_privacy, dataset_size=n, batch_size=self._batch_size, epochs=self._epochs
            )

        # 2. Leave direct identifiers out of training (output gets placeholders)
        surrogates = (
            direct_identifier_columns(data, schema)
            if privacy.pii_handling == "surrogate"
            else []
        )
        output_columns = list(data.columns)
        if surrogates:
            data = data.drop(columns=[c.name for c in surrogates])

        # 3. Preprocess (differentially private when DP-SGD is on)
        preprocessor = Preprocessor()
        encoded = preprocessor.fit_transform(data, schema, dp=dp_pre)
        input_dim = encoded.shape[1]

        # 4. Build model — keep raw_model reference for sampling after Opacus wrapping
        raw_model = _TVAE(input_dim, self._latent_dim, self._hidden_dims).to(self._device)
        optimizer = torch.optim.Adam(raw_model.parameters(), lr=self._lr)
        model: nn.Module = raw_model

        # 5. DataLoader
        tensor = torch.tensor(encoded.values.astype("float32"), dtype=torch.float32)
        loader = DataLoader(
            TensorDataset(tensor),
            batch_size=self._batch_size,
            shuffle=True,
            drop_last=True,
        )

        # 6. Opacus DP-SGD wrapping (only when DP is enabled)
        privacy_engine: PrivacyEngine | None = None
        nm: float | None = None
        if use_dp:
            nm = (
                train_privacy.noise_multiplier
                if train_privacy.noise_multiplier is not None
                else compute_noise_multiplier(
                    train_privacy, dataset_size=n, batch_size=self._batch_size,
                    epochs=self._epochs,
                )
            )
            # RDP accountant: the same one used to pick the noise multiplier.
            privacy_engine = PrivacyEngine(accountant="rdp")
            model, optimizer, loader = privacy_engine.make_private(
                module=model,
                optimizer=optimizer,
                data_loader=loader,
                noise_multiplier=nm,
                max_grad_norm=privacy.max_grad_norm,
            )

        # 7. Training loop
        model.train()

        for _epoch in range(self._epochs):
            epoch_loss = 0.0
            for (batch,) in loader:
                batch = batch.to(self._device)
                optimizer.zero_grad()
                recon, mu, logvar = model(batch)
                loss = _elbo_loss(recon, batch, mu, logvar)
                loss.backward()  # type: ignore[no-untyped-call]
                optimizer.step()
                epoch_loss += loss.item()

        # 8. Persist state — always store the raw _TVAE (weights are shared with GradSampleModule)
        self._model = raw_model
        self._preprocessor = preprocessor
        self._accountant = accountant
        self._privacy_config = privacy
        self._delta = delta
        self._train_delta = train_privacy.delta if use_dp else delta
        self._pre_epsilon = preprocessor.dp_epsilon_spent
        self._privacy_engine = privacy_engine
        self._noise_multiplier = nm
        self._surrogates = surrogates
        self._output_columns = output_columns
        self._mark_fitted()

    def sample(self, n: int, seed: int) -> pd.DataFrame:
        """Generate *n* synthetic rows."""
        if not self.is_fitted or self._model is None or self._preprocessor is None:
            raise GeneratorNotFittedError("Call fit() before sample()")

        _set_seed(seed)
        self._model.eval()

        raw = self._model.sample(n, self._device)
        raw_np = raw.detach().cpu().numpy()
        cols = self._preprocessor.encoded_columns
        encoded_df = pd.DataFrame(raw_np, columns=cols)
        out = self._preprocessor.inverse_transform(encoded_df)
        for col in self._surrogates:
            out[col.name] = surrogate_values(col, n)
        return out[self._output_columns] if self._output_columns else out

    def save(self, path: Path) -> None:
        """Serialise the fitted generator to *path*."""
        if not self.is_fitted or self._model is None:
            raise GeneratorNotFittedError("Call fit() before save()")
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self._model.state_dict(), path / "model.pt")
        self._preprocessor.save(path / "preprocessor.pkl")  # type: ignore[union-attr]

        import json

        meta: dict[str, Any] = {
            "latent_dim": self._latent_dim,
            "hidden_dims": list(self._hidden_dims),
            "input_dim": self._preprocessor.encoded_dim,  # type: ignore[union-attr]
            "delta": self._delta,
            "surrogates": [[c.name, c.pd_dtype] for c in self._surrogates],
            "output_columns": self._output_columns,
        }
        (path / "meta.json").write_text(json.dumps(meta))

    @classmethod
    def load(cls, path: Path) -> Self:
        import json

        meta: dict[str, Any] = json.loads((path / "meta.json").read_text())
        gen = cls(
            latent_dim=int(meta["latent_dim"]),
            hidden_dims=tuple(int(d) for d in meta["hidden_dims"]),
        )
        gen._preprocessor = Preprocessor.load(path / "preprocessor.pkl")
        model = _TVAE(
            input_dim=int(meta["input_dim"]),
            latent_dim=int(meta["latent_dim"]),
            hidden_dims=tuple(int(d) for d in meta["hidden_dims"]),
        )
        model.load_state_dict(torch.load(path / "model.pt", map_location="cpu"))
        gen._model = model
        gen._delta = float(meta["delta"]) if meta["delta"] is not None else None
        gen._surrogates = [SurrogateColumn(n, d) for n, d in meta.get("surrogates", [])]
        gen._output_columns = list(meta.get("output_columns", []))
        gen._mark_fitted()
        return gen

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def epsilon_spent(self) -> float | None:
        """Total ε consumed (preprocessing + DP-SGD training), or None if not fitted.

        It is paired with the total δ (``self._delta``): half for preprocessing,
        half for training.
        """
        if not self.is_fitted or self._train_delta is None:
            return None
        if self._privacy_engine is None:
            return self._pre_epsilon  # no DP-SGD: nothing spent on training
        # Ask Opacus's own accountant: it recorded the real sample rate and steps.
        train_eps = float(self._privacy_engine.get_epsilon(self._train_delta))
        return self._pre_epsilon + train_eps
