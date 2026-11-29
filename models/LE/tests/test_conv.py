# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GCU equations, channel routing, initialization, layouts and compilation."""
import itertools
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from little_engine_core.conv import GatedConvUnit
from little_engine_core.params import get_metadata, Projection, ConvGrouped, ConvDepthwise


def reference_conv(layer, x):
    kernel = layer.kernel_size
    pad = tuple(v for k in reversed(kernel) for v in ((k - 1) // 2, k // 2))
    padded = F.pad(x, pad)
    outputs = []
    for position in itertools.product(*(range(s) for s in x.shape[2:])):
        region = padded[(slice(None), slice(None), *(slice(p, p+k) for p,k in zip(position,kernel)))]
        groups = []
        for g in range(layer.groups):
            ci, co = layer.in_channels // layer.groups, layer.out_channels // layer.groups
            patch = region[:, g*ci:(g+1)*ci].flatten(1)
            weight = layer.weight[g*co:(g+1)*co].flatten(1)
            groups.append(patch @ weight.T)
        outputs.append(torch.cat(groups, dim=1))
    return torch.stack(outputs, dim=-1).reshape(x.shape[0], layer.out_channels, *x.shape[2:])


def reference(model, x):
    def project(layer, v):
        return v if isinstance(layer, nn.Identity) else torch.einsum('oi,ni...->no...', layer.weight, v)
    selected = x if model.in_slice is None else x[:, model.in_slice]
    fused = project(model.in_proj, selected)
    mix, gate = fused[:, :model.d_mix], fused[:, model.d_mix:]
    mix = reference_conv(model.stage_1, mix)
    if model.stage_2 is not None:
        mix = reference_conv(model.stage_2, mix)
    mix = model.mixer_activation(project(model.adapter, mix))
    if model.gate_mode == 'bilinear':
        width = model.n_heads * model.head_dim
        gate = torch.stack([(gate[:, h*model.head_dim:(h+1)*model.head_dim] *
                             gate[:, width+h*model.head_dim:width+(h+1)*model.head_dim]).sum(1)
                            for h in range(model.n_heads)], dim=1)
    gate = model.gate_activation(gate).repeat_interleave(model.d_gate // model.n_heads, dim=1)
    out = project(model.out_proj, model.norm(mix * gate))
    if model.pad_out:
        zeros = out.new_zeros(x.shape[0], model.d_model-model.d_out, *x.shape[2:])
        out = torch.cat((out, zeros), dim=1)
    return out


class GcuTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(731)
        torch.set_num_threads(2)

    def test_equations_and_all_gradients(self):
        for rank, mode in itertools.product((1,2,3), ('linear','bilinear')):
            with self.subTest(rank=rank, mode=mode):
                model = GatedConvUnit(6, kernel_stage_1_shape=(2,)*rank,
                    d_mix=4, d_mid=8, d_gate=4, d_out=3, n_heads=2, groups=2,
                    in_slice=slice(1,6,2), kernel_stage_2_shape=(3,)*rank,
                    mixer_activation=nn.Tanh(), gate_activation=nn.Sigmoid(),
                    norm=nn.GroupNorm(2,4,dtype=torch.float64), pad_out=True, project_out=True,
                    gate_mode=mode, head_dim=3 if mode=='bilinear' else None,
                    dtype=torch.float64)
                x = torch.randn(2,6,*((3,)*rank),dtype=torch.float64,requires_grad=True)
                got, want = model(x), reference(model,x)
                torch.testing.assert_close(got,want)
                u = torch.randn_like(got)
                variables = (x,*model.parameters())
                for a,b in zip(torch.autograd.grad(got,variables,u),torch.autograd.grad(want,variables,u)):
                    torch.testing.assert_close(a,b)
                self.assertEqual(torch.count_nonzero(got[:,3:]),0)

    def test_dirac_extension_and_identity_projections(self):
        for rank,k in itertools.product((1,2,3),(2,3)):
            model = GatedConvUnit(4,kernel_stage_1_shape=(1,)*rank,
                kernel_stage_2_shape=(k,)*rank,groups=4,
                project_adapter=False,project_out=False,gate_activation=None)
            x=torch.randn(2,4,*((4,)*rank))
            torch.testing.assert_close(model.stage_2(x),x)
            self.assertIsInstance(model.adapter,nn.Identity)
            self.assertIsInstance(model.out_proj,nn.Identity)
            self.assertIsInstance(model.gate_activation,nn.Identity)
            self.assertEqual(get_metadata(model.in_proj.weight).role,Projection)
            self.assertEqual(get_metadata(model.stage_1.weight).role,ConvDepthwise)
            self.assertEqual(get_metadata(model.stage_2.weight).conv_groups,4)
            model.stage_2.weight.data.zero_()
            model.reset_parameters()
            torch.testing.assert_close(model.stage_2(x),x)

    def test_layouts_slice_and_canvas(self):
        from little_engine_core.canvas import pixel_grid, conv_grid, Rearrange
        pixels=(4,3,2,1,1)
        for axes,rank in (('yx',2),('zyx',3)):
            layout=conv_grid(pixels,axes=axes)
            x=Rearrange(pixel_grid(pixels),layout)(torch.randn(2,6,1,2,3,4,1))
            fmt=torch.channels_last if rank==2 else torch.channels_last_3d
            model=GatedConvUnit(6,kernel_stage_1_shape=(3,)*rank,in_slice=slice(2,4),d_gate=12,project_out=True)
            y=model(x)
            self.assertEqual(y.shape,x.shape)
            self.assertTrue(y.is_contiguous(memory_format=fmt))
            changed=x.clone(); changed[:,:2]+=100; changed[:,4:]-=100
            torch.testing.assert_close(y,model(changed))
            plain=x.contiguous()
            torch.testing.assert_close(y,model(plain))
            self.assertTrue(model(plain).is_contiguous())
            torch.testing.assert_close(model(x.transpose(-1,-2)),reference(model,x.transpose(-1,-2)))

    def test_modules_initialization_and_compile(self):
        for mode in ('linear','bilinear'):
            norm=nn.GroupNorm(2,4)
            model=GatedConvUnit(4,kernel_stage_1_shape=(3,3),groups=2,n_heads=2,
                               gate_mode=mode,head_dim=2 if mode=='bilinear' else None,norm=norm)
            self.assertIs(model.norm,norm)
            self.assertIsInstance(model.gate_activation,nn.SiLU)
            self.assertEqual(get_metadata(model.stage_1.weight).role,ConvGrouped)
            compiled=torch.compile(model,backend='aot_eager',fullgraph=True)
            x=torch.randn(2,4,4,5,requires_grad=True)
            a,b=compiled(x),model(x)
            torch.testing.assert_close(a,b)
            u=torch.randn_like(a)
            for ga,gb in zip(torch.autograd.grad(a,(x,*model.parameters()),u),torch.autograd.grad(b,(x,*model.parameters()),u)):
                torch.testing.assert_close(ga,gb)
        quiet=GatedConvUnit(4,kernel_stage_1_shape=(3,3),out_init_scale=0,project_out=True)
        self.assertEqual(torch.count_nonzero(quiet(torch.randn(1,4,3,3))),0)

    def test_lightweight_defaults(self):
        for width, expected in ((1,1),(32,32),(63,63),(64,64),(65,64),
                                (127,64),(128,64),(129,128),(192,128),
                                (256,128),(257,192),(768,384)):
            with self.subTest(width=width):
                model=GatedConvUnit(width)
                self.assertEqual((model.d_mix,model.d_mid,model.d_gate,model.n_heads,model.d_out),
                                 (expected,)*5)
                self.assertIsInstance(model.out_proj,nn.Identity)
                self.assertIsInstance(model.norm,nn.InstanceNorm2d)
                self.assertFalse(model.norm.affine)
                self.assertFalse(model.norm.track_running_stats)
                self.assertEqual(model.gate_mode,'linear')
                self.assertEqual(model.stage_1.kernel_size,(3,3))
                self.assertIsNone(model.stage_2)
                self.assertIsNone(model.in_slice)
                x=torch.randn(2,width,3,4).contiguous(memory_format=torch.channels_last).requires_grad_()
                y=model(x)
                self.assertEqual(y.shape,x.shape)
                self.assertTrue(y.is_contiguous(memory_format=torch.channels_last))
                self.assertEqual(torch.count_nonzero(y[:,expected:]),0)
                torch.testing.assert_close(y[:,:expected].mean((2,3)),
                                           torch.zeros(2,expected),atol=2e-6,rtol=0)
                model.eval()
                torch.testing.assert_close(model(x),y)
                y.square().mean().backward()
                self.assertTrue(torch.isfinite(x.grad).all())
                self.assertFalse(any(name.startswith('out_proj.') for name,_ in model.named_parameters()))
        for rank,cls in ((1,nn.InstanceNorm1d),(2,nn.InstanceNorm2d),(3,nn.InstanceNorm3d)):
            model=GatedConvUnit(4,kernel_stage_1_shape=(3,)*rank)
            self.assertIsInstance(model.norm,cls)
            x=torch.randn(2,4,*((3,)*rank),requires_grad=True)
            got,want=model(x),reference(model,x)
            torch.testing.assert_close(got,want)
            u=torch.randn_like(got)
            for a,b in zip(torch.autograd.grad(got,(x,*model.parameters()),u),
                           torch.autograd.grad(want,(x,*model.parameters()),u)):
                torch.testing.assert_close(a,b,atol=2e-5,rtol=2e-4)
        self.assertIsInstance(GatedConvUnit(4,norm=None).norm,nn.Identity)
        projected=GatedConvUnit(192,project_out=True)
        self.assertEqual(projected.d_out,192)
        self.assertIsInstance(projected.out_proj,nn.Linear)
        narrow=GatedConvUnit(192,pad_out=False)
        self.assertEqual(narrow(torch.randn(1,192,3,4)).shape,(1,128,3,4))

    def test_invalid(self):
        invalid=[dict(d_model=0),dict(d_gate=5,n_heads=4),dict(groups=3),dict(d_mix=4,d_mid=5,groups=2),
                 dict(kernel_stage_1_shape=(0,3)),dict(kernel_stage_2_shape=(3,)),
                 dict(in_slice=slice(2,2)),dict(in_slice=slice(None,None,-1)),
                 dict(in_slice=[0,1]),dict(gate_mode='bad'),dict(gate_mode='bilinear'),
                 dict(head_dim=2),dict(project_adapter=False,d_mid=5),
                 dict(project_out=False,d_out=3),dict(pad_out=True,d_out=5),
                 dict(gate_activation=nn.SiLU),dict(norm='group'),dict(out_init_scale=float('nan'))]
        for options in invalid:
            with self.subTest(options=options),self.assertRaises((ValueError,TypeError)):
                GatedConvUnit(**(dict(d_model=4,kernel_stage_1_shape=(3,3))|options))
        model=GatedConvUnit(4,kernel_stage_1_shape=(3,3))
        for x in (torch.randn(1,3,4,4),torch.randn(1,4,4),torch.randn(1,4,0,4)):
            with self.assertRaises(ValueError): model(x)


if __name__=='__main__':
    unittest.main()
