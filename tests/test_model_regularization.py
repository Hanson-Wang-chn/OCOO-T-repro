from pathlib import Path
import runpy
from unittest.mock import patch

import pytest
import torch

from ocoot.model import ModelConfig, OCOOT


def make_model(config_class=ModelConfig, model_class=OCOOT, **choices):
    options = dict(dim=32, depth=4, heads=4, value_hidden=32, time_dim=16,
                   context_tokens=2, context_start=1, grad_checkpoint=False)
    options.update(choices)
    torch.manual_seed(19)
    model = model_class(config_class(**options), torch.randn(9, 16), torch.arange(8), 2, 3)
    with torch.no_grad():
        for block in model.blocks:
            block.ada[-1].weight.normal_(std=.02)
        model.output.weight.normal_(std=.02)
    return model


def inputs(n=8, device='cpu'):
    return (torch.randn(n, 8, device=device), torch.full((n,), .3, device=device),
            torch.arange(n, device=device) % 9, torch.arange(n, device=device) % 2,
            torch.arange(n, device=device) % 3)


def test_dropout_defaults_match_legacy_training_and_state():
    legacy = runpy.run_path(str(Path(__file__).with_name('model_before_batch_retention.py')))
    old = make_model(legacy['ModelConfig'], legacy['OCOOT'])
    new = make_model()
    assert set(old.state_dict()) == set(new.state_dict())
    new.load_state_dict(old.state_dict(), strict=True)
    values = inputs()
    torch.manual_seed(57)
    expected = old(*values)
    torch.manual_seed(57)
    torch.testing.assert_close(new(*values), expected, atol=0, rtol=0)


def test_jit_middle_dropout_is_disabled_at_eval():
    regularized = make_model(depth=12, attn_drop=.1, proj_drop=.15)
    plain = make_model(depth=12)
    assert [b.attn.attn_drop for b in regularized.blocks] == [0.] * 3 + [.1] * 6 + [0.] * 3
    assert [b.attn.proj_drop.p for b in regularized.blocks] == [0.] * 3 + [.15] * 6 + [0.] * 3
    assert [b.ffn.ffn_dropout.p for b in regularized.blocks] == [0.] * 3 + [.15] * 6 + [0.] * 3
    x = torch.randn(4, 8, 32)
    ffn = regularized.blocks[4].ffn.train()
    torch.manual_seed(101); a = ffn(x)
    torch.manual_seed(202); b = ffn(x)
    assert not torch.equal(a, b)
    ffn.eval()
    torch.testing.assert_close(ffn(x), ffn(x), atol=0, rtol=0)
    values = inputs()
    expected = plain.eval()(*values)
    torch.testing.assert_close(regularized.eval()(*values), expected, atol=0, rtol=0)
    torch.testing.assert_close(regularized(*values), expected, atol=0, rtol=0)
    all_layers = make_model(proj_drop=.1, dropout_layer_policy='all')
    assert all(b.attn.proj_drop.p == .1 and b.ffn.ffn_dropout.p == .1 for b in all_layers.blocks)


@pytest.mark.parametrize('pert_projection', ['shared', 'separate'])
def test_pert_drop_regularizes_training_only_and_is_exact_at_eval(pert_projection):
    plain = make_model(pert_projection=pert_projection, pert_drop=0.0)
    dropped = make_model(pert_projection=pert_projection, pert_drop=0.15)
    assert set(plain.state_dict()) == set(dropped.state_dict())
    dropped.load_state_dict(plain.state_dict(), strict=True)
    values = inputs()
    off = torch.zeros(8, dtype=torch.bool)
    torch.testing.assert_close(dropped.eval()(*values, off, off), plain.eval()(*values, off, off), atol=0, rtol=0)
    dropped.train()
    torch.manual_seed(11); out1 = dropped(*values, off, off)
    torch.manual_seed(22); out2 = dropped(*values, off, off)
    assert not torch.equal(out1, out2)
    out1.square().mean().backward()
    assert dropped.gene_proj.weight.grad is not None and torch.isfinite(dropped.gene_proj.weight.grad).all()
    if pert_projection == 'separate':
        assert dropped.pert_proj.weight.grad is not None and dropped.pert_proj.weight.grad.abs().sum() > 0
        assert not dropped.esm.requires_grad and dropped.esm.grad is None


def test_balanced_condition_dropout_frequencies_and_explicit_masks():
    model = make_model(depth=0, condition_dropout_mode='balanced_3mode')
    values = inputs(16384)
    with patch('ocoot.model.torch.where', wraps=torch.where) as where:
        model(*values)
    drop_pert, drop_cell = [call.args[0].flatten() for call in where.call_args_list]
    for mask, probability in ((drop_pert & drop_cell, .06), (~drop_pert & drop_cell, .08),
                              (drop_pert & ~drop_cell, .08), (~drop_pert & ~drop_cell, .78)):
        assert abs(mask.float().mean().item() - probability) < .01
    with patch('ocoot.model.torch.rand', side_effect=AssertionError('unexpected random sampling')):
        model(*values, drop_pert, drop_cell)
        model.eval()(*values)


@pytest.mark.parametrize('options', [dict(attn_drop=1.), dict(proj_drop=-.1), dict(pert_drop=-.1), dict(pert_drop=1.),
                                     dict(dropout_layer_policy='other'),
                                     dict(condition_dropout_mode='other'),
                                     dict(condition_dropout_mode='balanced_3mode', drop_both_prob=.9)])
def test_invalid_dropout_config_is_rejected(options):
    with pytest.raises(ValueError):
        make_model(**options)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA compiler integration')
def test_dropout_compiles_with_fullgraph_on_cuda():
    model = make_model(
        attn_drop=.1, proj_drop=.15, pert_drop=.15, pert_projection='separate',
        value_input_init='kaiming', time_scale=100.0, batch_condition=False,
        condition_dropout_mode='balanced_3mode',
    ).cuda().train()
    compiled = torch.compile(model, fullgraph=True)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        output = compiled(*inputs(device='cuda'))
    output.float().square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA BF16 precision check')
def test_condition_addition_uses_float32_under_bf16_autocast():
    model = make_model(depth=1, batch_condition=False, time_scale=100.0).cuda().eval()
    with torch.no_grad():
        model.time[-1].bias.fill_(64.0)
        model.cell.weight[0].fill_(0.0)
        model.cell.weight[1].fill_(0.02)
    captured = []
    hook = model.blocks[0].ada.register_forward_pre_hook(lambda _, args: captured.append(args[0].detach().clone()))
    try:
        z = torch.zeros(2, 8, device='cuda')
        t = torch.tensor([0.5, 0.5], device='cuda')
        pert = torch.tensor([0, 0], device='cuda')
        cell = torch.tensor([0, 1], device='cuda')
        batch = torch.tensor([0, 0], device='cuda')
        with torch.autocast('cuda', dtype=torch.bfloat16):
            model(z, t, pert, cell, batch)
    finally:
        hook.remove()
    cond = captured[0]
    assert cond.dtype == torch.float32
    torch.testing.assert_close(cond[1] - cond[0], torch.full((32,), 0.02, device='cuda'), atol=1e-5, rtol=1e-4)
