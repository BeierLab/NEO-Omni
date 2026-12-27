import unittest
from types import SimpleNamespace

import numpy as np
import torch

from neo_omni.media import frame_indices
from neo_omni.model import Decoder, attention_mask


class InferenceTests(unittest.TestCase):
    def test_sampling(self):
        times = np.arange(9000) / 30
        indices, fps = frame_indices(times, 300, 1, 256)
        self.assertEqual(len(set(indices)), 256)
        self.assertEqual((indices[0], indices[-1]), (0, 8999))
        self.assertAlmostEqual(fps, 256 / 300)
        np.testing.assert_array_equal(frame_indices(times[:90], 3, 1, 256)[0], [0, 30, 60])

    def test_image_attention(self):
        mask = attention_mask(torch.tensor([0, 1, 1, 0, 2, 2]))
        self.assertTrue(mask[1, 2])
        self.assertFalse(mask[1, 4])
        self.assertFalse(mask[0, 1])
        self.assertTrue(mask[4, :].all())

    @torch.inference_mode()
    def test_cached_decoding(self):
        cfg = SimpleNamespace(vocab_size=32, hidden_size=16, head_dim=8, num_attention_heads=2,
                              num_key_value_heads=1, num_hidden_layers=2, intermediate_size=32,
                              rms_norm_eps=1e-6, rope_theta=10000, rope_theta_hw=1000)
        torch.manual_seed(0)
        decoder = Decoder(cfg)
        x = decoder.embed_tokens(torch.arange(5))
        pos = torch.tensor([[0, 0, 0], [1, 0, 0], [1, 0, 1], [2, 0, 0], [3, 0, 0]])
        mask = attention_mask(torch.tensor([0, 1, 1, 0, 0]))
        full = decoder(x, pos, mask, [None, None])
        cache = [None, None]
        decoder(x[:-1], pos[:-1], mask[:-1, :-1], cache)
        torch.testing.assert_close(decoder(x[-1:], pos[-1:], None, cache), full)
