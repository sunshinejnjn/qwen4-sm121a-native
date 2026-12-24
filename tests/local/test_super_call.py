"""Call-level regression test for the bare-super() injection bug.

The real 215 deploy failed at model construction with
``RuntimeError: super(): __class__ cell not found`` (File "<string>") because
``_replace_method`` exec's dedented method source, which loses the ``__class__``
closure cell that zero-arg ``super()`` needs at call time. Install-only checks
never caught this; this test *invokes* the injected method.

Runs under system python3 (no torch/vllm/GPU needed):
    python3 /tmp/qsa-fp16/test_super_call.py
"""
import sys

sys.path.insert(0, "/home/jnjn/models/qwen4-sm75-sm121a-native/plugin")

from qwen4_sm75_dflashvocatrimj.qsa_fp16 import (
    _replace_method,
    _rewrite_bare_super,
    _SUPER_OWNER_VAR,
)

FAILS = []


def check(name, cond, detail=""):
    FAILS.append(name) if not cond else None
    print(("PASS " if cond else "FAIL ") + name + ((" | " + detail) if detail and not cond else ""))


class Base:
    def __init__(self):
        self.base_called = True


class Derived(Base):
    def __init__(self, x):
        super().__init__()
        self.x = x
        self.marker = "orig"


def test_no_super_unchanged():
    src = "def f(self):\n    return 1\n"
    check("rewrite: source without super() is unchanged", _rewrite_bare_super(src, "t") == src)


def test_super_rewritten_two_arg():
    src = "def f(self):\n    super().__init__()\n"
    out = _rewrite_bare_super(src, "t")
    check(
        "rewrite: bare super() -> super(owner, self)",
        f"super({_SUPER_OWNER_VAR}, self)" in out,
        repr(out),
    )


def test_comment_and_string_untouched():
    # A comment and a string literal both containing "super()" must NOT be
    # rewritten -- only real Call nodes are targeted.
    src = 'def f(self):\n    s = "super()"\n    # super() here too\n    super().__init__()\n'
    out = _rewrite_bare_super(src, "t")
    check("rewrite: string literal 'super()' untouched", 's = "super()"' in out, repr(out))
    check("rewrite: comment '# super()' untouched", "# super() here too" in out, repr(out))
    check(
        "rewrite: real super() still rewritten",
        f"super({_SUPER_OWNER_VAR}, self)" in out,
        repr(out),
    )


def test_invoke_after_replace():
    """Core of the bug fix: install a spliced __init__ then CALL it.

    Before the fix this raised RuntimeError: super(): __class__ cell not found.
    Anchor uses an indentation-free unique fragment so it survives dedent.
    """
    transforms = [('self.marker = "orig"', 'self.marker = "injected"')]
    undo = _replace_method(Derived, "__init__", transforms, "test-invoke")
    try:
        d = Derived(42)
        check("invoke: Base.__init__ ran via super()", getattr(d, "base_called", False) is True)
        check("invoke: self.x set", d.x == 42)
        check("invoke: splice applied", d.marker == "injected", repr(d.marker))
    except RuntimeError as e:
        check("invoke: no RuntimeError on call", False, str(e))
    finally:
        undo()


def test_owner_mro_resolution():
    """The owner binding must be the real class so super() resolves its MRO."""

    class A:
        def hi(self):
            return "A"

    class B(A):
        def hi(self):
            base = super().hi()
            return base + "B"

    undo = _replace_method(B, "hi", [('return base + "B"', 'return base + "B-inj"')], "test-mro")
    try:
        check("invoke: super() resolves owner MRO", B().hi() == "AB-inj", repr(B().hi()))
    except RuntimeError as e:
        check("invoke: no RuntimeError on call (mro)", False, str(e))
    finally:
        undo()


if __name__ == "__main__":
    test_no_super_unchanged()
    test_super_rewritten_two_arg()
    test_comment_and_string_untouched()
    test_invoke_after_replace()
    test_owner_mro_resolution()
    n = 9  # total checks
    print(f"\n== super-call test: {n - len(FAILS)}/{n} passed ==")
    sys.exit(1 if FAILS else 0)