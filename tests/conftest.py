import pytest
import torch

from mini_inference.config import ModelConfig
from mini_inference.model import Decoder


@pytest.fixture
def cfg():
    return ModelConfig(vocab_size=50, max_len=64, n_layer=2, n_head=4, d_model=32)


@pytest.fixture
def model(cfg):
    torch.manual_seed(0)
    return Decoder(cfg).eval()


@pytest.fixture
def tokens(cfg):
    g = torch.Generator().manual_seed(1)
    return torch.randint(cfg.vocab_size, (2, cfg.max_len), generator=g)
