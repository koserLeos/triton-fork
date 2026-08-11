"""A `tl.const` pointer argument is placed in the AMDGPU constant address space
(addrspace 4) on the HIP backend, so uniform loads through it select scalar
s_load. A non-const pointer stays in global (addrspace 1), and other backends are
unaffected.
"""
import re

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


@triton.jit
def _copy_kernel(In, Out, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    tl.store(Out + offs, tl.load(In + offs, mask=mask), mask=mask)


def _compile(in_sig, arch="gfx1250"):
    src = ASTSource(fn=_copy_kernel, signature={"In": in_sig, "Out": "*fp32", "N": "i32", "BLOCK": "constexpr"},
                    constexprs={"BLOCK": 128})
    return triton.compile(src, target=GPUTarget("hip", arch, 32))


def _in_arg_addrspace(compiled):
    # First kernel arg (`In`) address space on the LLVM define line.
    define = next(l for l in compiled.asm["llir"].splitlines() if l.startswith("define"))
    return re.search(r"ptr addrspace\((\d+)\)", define).group(1)


def test_const_ptr_arg_is_constant_addrspace():
    # `*k` marks a const pointer -> constant address space (4) on HIP.
    assert _in_arg_addrspace(_compile("*kfp32")) == "4"


def test_non_const_ptr_arg_is_global_addrspace():
    # A plain pointer stays global (1).
    assert _in_arg_addrspace(_compile("*fp32")) == "1"


def test_const_load_not_lowered_to_buffer_op():
    # A const load matches the buffer-op pattern (splat base + tensor offset) but
    # must not be lowered to a buffer op, since buffer resources need a global base.
    compiled = _compile("*kfp32")
    assert "buffer_load" not in compiled.asm["ttgir"]
    assert "buffer_load" not in compiled.asm["amdgcn"]
