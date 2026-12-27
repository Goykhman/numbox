"""Tests for ``numbox.utils.fingerprint``, the texts that describe functions and values the same way in every process.

The tests check that ``_canon_value`` gives different texts to values that numba compiles into different code, such
as structured arrays with the same bytes, two C symbols, ctypes pointers whose ``argtypes`` differ and two kinds of
function value. They check that it raises ``_Unfingerprintable`` for a value with no text that means the same thing in
another process.
Other tests check that a fingerprint folds the globals and the module attributes that a function reads, and not a
module global that only shares an attribute's name. ``co_names`` holds both kinds of name, so ``_loaded_global_names``
reads the opcodes. Folding such a global would change the fingerprint when only the global changes, and a global
without a fingerprint would make the fingerprint fail, so the work builder would compile the derive without a cache.
An ``@intrinsic`` has no fingerprint, and the best-effort fingerprint folds a user's intrinsic by its definition
function and its options. Four rules apply with ``fold_named``. A module attribute that holds a function or a class is
folded by its content or by its name, and one that holds an ``@intrinsic`` of the user's leaves its reader without a
fingerprint. A module attribute that holds a numba type or a dtype object is folded by the identity of the type. A
helper without a fingerprint leaves its caller without one. The text of a dispatcher holds the types that it was
declared with. The tests state each rule, and that the text without ``fold_named`` does not change. With
``fold_module_attrs``, the best-effort fingerprint folds module attributes as well, with a placeholder for a value
without a fingerprint. Other tests cover a name of a library that a program assigns to, as in ``math.sin = math.cos``,
a name that Python finds in ``builtins``, and a submodule that a library loads later. The last tests cover
``_opaque_values_match`` and the ``@proxy`` aliases that a collision retires. The tests that need a C math library skip
if ``open_libm`` finds none.
"""
import abc
import builtins
import cmath
import collections
import ctypes
import enum
import functools
import hashlib
import heapq
import importlib.util
import math
import random
import struct
import sys
import textwrap
import time
import types

import numba
import numpy as np
import pytest
from numba import deferred_type, float32, float64, guvectorize, njit, stencil, vectorize
from numba.core.compiler import Compiler
from numba.core.types import ExternalFunction
from numba.extending import intrinsic

from numbox.utils import clock, fingerprint, lowlevel
from numbox.utils.fingerprint import (
    _ABSENT_ALIASES, _FOLD_NAMED_FOR_ALIAS, _FROZEN_ARRAY_BYTES, _MAX_REPR_INT_BITS, _Path, _Unfingerprintable,
    _canon_value, _fingerprint_function, _fingerprint_function_best_effort, _fingerprint_module_attrs, _identity_text,
    _loaded_global_names, _named_value_text, _opaque_values_match, _read_by_address, _read_through_builtins,
    _referenced_global_names,
)
from test.auxiliary_utils import open_libm


def _make(src, **globs):
    """Return the function ``f`` that the source ``src`` defines, compiled with ``globs`` as its module globals."""
    ns = dict(globs)
    exec(textwrap.dedent(src), ns)  # nosec B102 - test helper compiling a fixed snippet
    return ns["f"]


def test_canon_value_structured_dtype_preserves_layout():
    # dtype.str is |V<itemsize> for every structured dtype and drops the fields, so arrays with the same bytes and
    # different layouts would have one text. _dtype_key folds the dtype's str, descr and itemsize.
    raw = (1).to_bytes(4, "little") + (2).to_bytes(4, "little")
    two_i4 = np.frombuffer(raw, dtype=np.dtype([("a", "<i4"), ("b", "<i4")])).copy()
    two_f4 = np.frombuffer(raw, dtype=np.dtype([("a", "<f4"), ("b", "<f4")])).copy()
    one_i8 = np.frombuffer(raw, dtype=np.dtype([("x", "<i8")])).copy()

    assert two_i4.tobytes() == two_f4.tobytes() == one_i8.tobytes()
    canons = {_canon_value(a, set()) for a in (two_i4, two_f4, one_i8)}
    assert len(canons) == 3, "structured-dtype arrays with identical bytes collided"


def test_canon_value_plain_dtype_unchanged():
    canon = _canon_value(np.arange(3, dtype=np.float64), set())
    assert canon.startswith("ndarray(<f8;")


def test_canon_value_separates_the_field_orders_of_a_reordered_structured_array():
    # NumPy defines no descr for the dtype of base[["b", "a"]], whose fields are not in the order of their offsets.
    # The dtype's str lists the offsets, so the text tells that view from the views with other fields or another order.
    base = np.zeros(2, dtype=[("a", "<f8"), ("b", "<f8"), ("c", "<f8")])

    canons = {_canon_value(base[names], set()) for names in (["b", "a"], ["a", "b"], ["c", "a"])}
    assert len(canons) == 3
    assert _canon_value(base[["b", "a"]][0], set()) != _canon_value(base[["c", "a"]][0], set())


def test_canon_value_writes_an_int_the_same_way_under_every_digit_limit():
    # repr raises for an int of more decimal digits than the interpreter's limit, and a process can change the limit.
    # An int above the bound is written with hex, which has no limit. An int at the bound has no more digits than the
    # lowest limit that a process can set, so repr accepts it in every process.
    huge = 7 ** 6000

    assert _canon_value(huge, set()) == hex(huge)
    assert len({_canon_value(value, set()) for value in (huge, huge + 1, -huge)}) == 3
    assert _canon_value([huge], set()) == _hashed(f"list[{hex(huge)}]")

    bound = 2 ** _MAX_REPR_INT_BITS - 1
    assert _canon_value(bound, set()) == repr(bound)
    assert len(repr(bound)) <= sys.int_info.str_digits_check_threshold


def test_named_value_text_names_a_ufunc_or_a_builtin_function_that_its_module_holds():
    # numpy holds sin under the ufunc's own name, and math holds sqrt, so the module and the name identify each of them
    # in every process. np.abs is a second name for the ufunc absolute, and the text holds the ufunc's own name.
    assert _named_value_text(np.sin) == "ufunc(numpy.sin)"
    assert _named_value_text(np.abs) == "ufunc(numpy.absolute)"
    assert _named_value_text(math.sqrt) == "builtin(math.sqrt)"
    assert _named_value_text(len) == "builtin(builtins.len)"
    # The strict walk does not use the name: a value that _canon_value has no text for makes the code that reads it
    # compile without a cache, and that stays so for these functions.
    for value in (np.sin, math.sqrt, len):
        with pytest.raises(_Unfingerprintable):
            _canon_value(value, set())


def test_named_value_text_is_none_for_a_function_that_no_module_holds_by_name(monkeypatch):
    # The text names a function by its module and its name, so it must not be given to another function of that name.
    # A ufunc that the user built and named sin is not the one that numpy holds. The parallel target of vectorize
    # returns a NumPy ufunc. A method of an object records no module. A function that was replaced in its module is
    # no longer found there, and the function that replaced it is named as its own module holds it.
    @vectorize([float64(float64)], target="parallel")
    def sin(x):
        return x + 1.0

    assert isinstance(sin, np.ufunc) and sin.__name__ == "sin"
    replaced = math.sqrt
    monkeypatch.setattr(math, "sqrt", math.sin)
    # A builtin function accepts any object as its __module__. One whose __module__ is not a string has no name.
    monkeypatch.setattr(math.fsum, "__module__", ["math"])

    for value in (sin, [].append, replaced, math.fsum, float64, 2.0, test_canon_value_structured_dtype_preserves_layout):
        assert _named_value_text(value) is None
    assert _named_value_text(math.sqrt) == "builtin(math.sin)"


def test_named_value_text_reads_only_a_loaded_module(tmp_path, monkeypatch):
    # A builtin function accepts any string as its __module__, and sys.modules can hold anything under that string.
    # Reading the __dict__ of a module that importlib.util.LazyLoader has not loaded yet runs the module, so the lookup
    # must leave such an entry alone, and an entry that is no module as well.
    source = tmp_path / "lazy_home.py"
    source.write_text("raise RuntimeError('the lookup ran a lazy module')\n", encoding="utf-8")
    spec = importlib.util.spec_from_file_location("lazy_home", source)
    spec.loader = importlib.util.LazyLoader(spec.loader)
    lazy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lazy)
    monkeypatch.setitem(sys.modules, "lazy_home", lazy)
    monkeypatch.setitem(sys.modules, "no_module", types.SimpleNamespace(fsum=math.fsum))

    for home in ("lazy_home", "no_module"):
        monkeypatch.setattr(math.fsum, "__module__", home)
        assert _named_value_text(math.fsum) is None
    assert type(lazy) is not types.ModuleType, "the lookup loaded the lazy module"


def test_named_value_text_does_not_ask_an_impostor_for_its_name():
    # An object can report any class as its __class__, and isinstance believes it. Such an object is not a ufunc or a
    # builtin function, and reading its __name__ can run arbitrary code.
    class Impostor:
        def __init__(self, reported):
            self._reported = reported

        @property
        def __class__(self):
            return self._reported

        @property
        def __name__(self):
            raise RuntimeError("the lookup read the name of an impostor")

    helpers = types.ModuleType("helpers")
    for reported in (np.ufunc, type(len)):
        impostor = Impostor(reported)
        assert isinstance(impostor, reported)
        assert _named_value_text(impostor) is None
        helpers.op = impostor
        assert _fingerprint_module_attrs({"op"}, {"helpers": helpers}, set(), True) == ""


def test_the_fold_runs_no_code_of_a_str_subclass_or_of_an_odd_module(monkeypatch):
    # A module's __name__ and a builtin function's __module__ can be instances of a subclass of str, whose methods
    # are user code. A subclass of the module type can provide a __dict__ that is not a dict. The fold reads such a
    # __dict__ only by membership and by item, as the walk over data attributes does.
    class Loud(str):
        def partition(self, sep):
            raise RuntimeError("the fold called a method of a str subclass")

        def __hash__(self):
            raise RuntimeError("the fold hashed a str subclass")

        def __eq__(self, other):
            raise RuntimeError("the fold compared a str subclass")

    helpers = types.ModuleType("helpers")
    helpers.__dict__["__name__"] = Loud("numpy.lookalike")
    helpers.op = np.sin
    assert _fingerprint_module_attrs({"op"}, {"helpers": helpers}, set(), True) == (
        ";module_attrs=[helpers.op=ufunc(numpy.sin)]"
    )

    class NoGet:
        def __init__(self, items):
            self._items = items

        def __contains__(self, key):
            return key in self._items

        def __getitem__(self, key):
            return self._items[key]

    class OddModule(types.ModuleType):
        @property
        def __dict__(self):
            return NoGet({"__name__": "odd", "op": np.cos})

    assert _fingerprint_module_attrs({"op"}, {"odd": OddModule("odd")}, set(), True) == (
        ";module_attrs=[odd.op=ufunc(numpy.cos)]"
    )

    # The name of a module that an attribute holds is read in the same way, and a name of a str subclass is not folded.
    helpers.lib = types.ModuleType("held")
    helpers.lib.__dict__["__name__"] = Loud("held")
    assert _fingerprint_module_attrs({"lib"}, {"helpers": helpers}, set(), True) == ""
    helpers.lib = OddModule("a_name_that_only_getattr_returns")
    assert _fingerprint_module_attrs({"lib"}, {"helpers": helpers}, set(), True) == (
        ";module_attrs=[helpers.lib=module(odd)]"
    )

    monkeypatch.setattr(math.fsum, "__module__", Loud("math"))
    assert _named_value_text(math.fsum) is None

    # A value that is data must keep the entry that it has as data. The fold must not take it for a ufunc because
    # its class has a metaclass whose __eq__ agrees with any operand, or because it reports another __class__.
    class AgreesWithAll(type):
        def __eq__(cls, other):
            return True

        def __hash__(cls):
            return 0

    class Scale(float, metaclass=AgreesWithAll):
        pass

    class Disguised(float):
        @property
        def __class__(self):
            return np.ufunc

    plain = types.ModuleType("plain")
    for value in (Scale(2.0), Disguised(2.0)):
        plain.SCALE = value
        folded = _fingerprint_module_attrs({"SCALE"}, {"plain": plain}, set(), True)
        assert folded == _fingerprint_module_attrs({"SCALE"}, {"plain": plain}, set()) == ";module_attrs=[plain.SCALE=2.0]"


def test_a_function_of_the_main_script_has_one_module_name_in_the_program_and_in_its_workers():
    """``_module_name`` gives ``__main__`` for a function of ``__mp_main__``, and ``__module__`` for any other.

    A worker that ``multiprocessing`` starts with ``spawn`` imports the main script as ``__mp_main__``. Both
    fingerprints of a function of the script hold the name of its module, and each is the same text in the program
    and in the worker. A program that imports the script as a module computes another text.
    """
    from numbox.core.cache_key import _module_name

    def defined_in(name):
        return _make("def f(x):\n    return x + 1.0\n", __name__=name)

    names = ("__main__", "__mp_main__", "tool")
    assert [_module_name(defined_in(name)) for name in names] == ["__main__", "__main__", "tool"]
    for text_of in (lambda f: _fingerprint_function(f, set()), fingerprint._fingerprint_function_best_effort):
        script, worker, importer = [text_of(defined_in(name)) for name in names]
        assert script == worker != importer
        assert "(__main__:f;" in script and "(tool:f;" in importer


@pytest.mark.parametrize("fold_named", [True, _FOLD_NAMED_FOR_ALIAS])
def test_a_function_that_reads_the_main_script_as_a_value_has_one_text_in_the_program_and_in_its_workers(fold_named):
    """A function of the main script that reads the script's own module has one text in the program and in a worker.

    The global ``THIS`` of the script holds the module of the script, which a ``spawn`` worker names ``__mp_main__``.
    numbox reads the name of that module in three places, and it uses ``__main__`` for the worker in each. The first
    is the text of the global. The other two decide whether the text holds the attribute ``THIS`` of the module: the
    name of the module that holds the attribute and the name of the module that the attribute holds. The attribute
    holds its own module, so the text leaves it out in the program, and it must leave it out in the worker too. A
    program that imports the script as the module ``tool`` computes another text.
    """
    texts = []
    for name in ("__main__", "__mp_main__", "tool"):
        module = types.ModuleType(name)
        module.THIS, module.TEN = module, 10.0
        exec("def f(x):\n    return x + THIS.TEN\n", vars(module))  # nosec B102 - a fixed snippet
        texts.append(_fingerprint_function(module.f, set(), fold_named))
    script, worker, importer = texts
    assert script == worker != importer
    assert ";globals=[THIS=module(__main__)];module_attrs=[THIS.TEN=10.0])" in script
    assert ";globals=[THIS=module(tool)];module_attrs=[THIS.TEN=10.0])" in importer


@pytest.mark.parametrize("named", [
    lambda script: (float64(float64), {"cache": True, "pipeline_class": script.Pipeline}),
    lambda script: (float64(float64, numba.types.Omitted(script)), None),
    lambda script: (float64(float64, numba.types.Omitted(script.Pipeline)), None),
], ids=["a class in a jit option", "the module in the signature", "a class in the signature"])
def test_a_function_whose_signature_or_jit_options_name_the_main_script_has_one_alias_in_its_workers(named):
    """The alias does not depend on the name of the main script's module in the signature or in the jit options.

    A worker that ``multiprocessing`` starts with ``spawn`` imports the main script as ``__mp_main__``. numba's text of
    the signature names the module for ``Omitted`` over the module or over a class of the script. Python's text of the
    jit options names it for a ``pipeline_class`` that the script defines. numbox hashes both texts into the alias, so
    it puts ``__main__`` in place of ``__mp_main__`` in each. A program that imports the script as the module ``tool``
    computes another alias.
    """
    from numbox.core.proxy.proxy import _stable_cfunc_alias

    source = "class Pipeline:\n    pass\n\n\ndef f(x):\n    return x + 1.0\n"
    aliases = []
    for name in ("__main__", "__mp_main__", "tool"):
        script = types.ModuleType(name)
        exec(source, vars(script))  # nosec B102 - a fixed snippet
        aliases.append(_stable_cfunc_alias(script.f, *named(script)))
    in_the_program, in_a_worker, in_an_importer = aliases
    assert in_the_program == in_a_worker != in_an_importer


def test_the_attribute_paths_are_what_the_code_reads_on_a_global_or_a_closure_variable():
    """``_attribute_paths`` returns the dotted paths that follow the load of a global or of a closure variable.

    An attribute that the code reads on a local variable or on a parameter is not in the result. A path in a nested code
    object, here a generator expression, is in the result. The last function reads 300 other attributes first, so that
    CPython puts an ``EXTENDED_ARG`` between the load of the global and the load of its attribute.
    """
    from numbox.utils.fingerprint import _attribute_paths

    outer = types.ModuleType("outer")

    def reads(x, items):
        local = np
        return (np.linalg.norm(x) + math.sqrt(x) + local.pi + x.real + outer.deep.value
                + sum(math.e for _ in items))

    assert _attribute_paths(reads.__code__) == {
        "np.linalg", "np.linalg.norm", "math.sqrt", "outer.deep", "outer.deep.value", "math.e"}
    wide = _make("def f(v):\n    return " + " + ".join(f"v.a{n}" for n in range(300)) + " + np.far.away\n", np=np)
    assert _attribute_paths(wide.__code__) == {"np.far", "np.far.away"}


def test_a_module_attribute_behind_a_module_level_getattr_is_folded_as_the_code_reads_it():
    """In a module that has a ``__getattr__``, each fingerprint reads what the code reads directly on the module.

    The module stores ``LATER`` at the first access. The fold reads it as numba does when it compiles the code, so
    the text is the same before and after the module holds the attribute. The fold does not call the ``__getattr__``
    with a name that is only in ``co_names``. It leaves out an attribute that the code does not read on the module,
    although the module holds it.
    """
    asked = []

    def store_and_return(name):
        asked.append(name)
        setattr(lazy, name, 3.0)
        return 3.0

    lazy = types.ModuleType("lazy")
    lazy.EAGER, lazy.OTHER = 2.0, 5.0
    lazy.__getattr__ = store_and_return
    names, paths = {"EAGER", "LATER", "OTHER", "real"}, {"lazy.EAGER", "lazy.LATER"}
    for moment in ("before the module holds the attribute", "after it"):
        assert _fingerprint_module_attrs(names, {"lazy": lazy}, set(), True, paths=paths) == (
            ";module_attrs=[lazy.EAGER=2.0;lazy.LATER=3.0]"), moment
    assert asked == ["LATER"]
    assert _fingerprint_module_attrs(names, {"lazy": lazy}, set(), True) == ""

    def provide(name):
        setattr(scales, name, 4.0)
        return 4.0

    scales = types.ModuleType("scales")
    scales.__getattr__ = provide

    def reader(x):
        return scales.SCALE * x

    first = _fingerprint_function(reader, set(), True)
    assert ";module_attrs=[scales.SCALE=4.0]" in first and _fingerprint_function(reader, set(), True) == first
    # The weaker fingerprint, which an alias falls back to, reads the module in the same way.
    weaker = fingerprint._fingerprint_function_best_effort(reader, fold_module_attrs=True)
    assert ";module_attrs=[scales.SCALE=4.0]" in weaker


def test_a_function_that_reads_a_named_function_by_a_bare_name_has_no_fingerprint():
    # After "from math import sqrt", a function reads sqrt as a global. Such a function has no fingerprint, so code
    # that is cached by the fingerprint compiles without a cache for it. The best-effort text, which names a @proxy
    # function, holds a placeholder for sqrt and hands the function to the caller. @proxy compares the values handed
    # over, and that comparison is what tells two bodies with equal texts apart.
    src = """
        def f(x):
            return op(x)
    """
    for op in (math.sqrt, np.sin):
        f = _make(src, op=op)
        with pytest.raises(_Unfingerprintable):
            _fingerprint_function(f, set())
        opaque = []
        assert f"op=<opaque:{type(op).__name__}>" in _fingerprint_function_best_effort(f, opaque)
        assert opaque == [op]


def test_a_module_attribute_that_holds_a_ufunc_or_a_builtin_function_is_folded_by_its_name():
    # helpers.op can hold numpy.sin in one process and numpy.cos in the next. The code of f names only op, so the
    # fingerprint folds the name of the function that the attribute holds.
    helpers = types.ModuleType("helpers")
    f = _make("""
        def f(x):
            return helpers.op(x)
    """, helpers=helpers)

    texts, plain = [], []
    for op in (np.sin, np.cos, math.sqrt):
        helpers.op = op
        texts.append(_fingerprint_function(f, set(), fold_named=True))
        plain.append(_fingerprint_function(f, set()))
    assert len(set(texts)) == 3
    assert "helpers.op=ufunc(numpy.sin)" in texts[0]
    assert "helpers.op=builtin(math.sqrt)" in texts[2]
    # Without fold_named the text is the one that @proxy and cres hash into an alias. It leaves the attribute out, so
    # that an alias does not change with it.
    assert len(set(plain)) == 1 and "module_attrs" not in plain[0]
    # Another module that holds a function under the function's own name can hold another function in the next
    # process too, so that attribute is folded as well.
    helpers.sin = np.sin
    assert _fingerprint_module_attrs({"sin"}, {"helpers": helpers}, set(), True) == (
        ";module_attrs=[helpers.sin=ufunc(numpy.sin)]"
    )
    assert _fingerprint_module_attrs({"sin"}, {"helpers": helpers}, set()) == ""


def test_a_module_that_a_module_attribute_holds_is_folded_by_its_name():
    # helpers.lib can hold math in one process and cmath in the next. Each provides sqrt as its own function, which
    # is not folded, so the fingerprint folds the name of the module that the attribute holds.
    helpers = types.ModuleType("helpers")
    f = _make("""
        def f(x):
            return helpers.lib.sqrt(x)
    """, helpers=helpers)

    texts, plain = [], []
    for lib in (math, cmath):
        helpers.lib = lib
        texts.append(_fingerprint_function(f, set(), fold_named=True))
        plain.append(_fingerprint_function(f, set()))
    assert texts[0].endswith(";module_attrs=[helpers.lib=module(math)])")
    assert texts[1].endswith(";module_attrs=[helpers.lib=module(cmath)])")
    # @proxy and cres hash the text without fold_named into an alias. That text leaves the module out.
    assert plain[0] == plain[1] and "module_attrs" not in plain[0]
    # A submodule that its own package holds is not folded, as numpy.linalg is not. A package holds a submodule only
    # in a process that has loaded it, so folding it would make the text depend on which submodules are loaded. The
    # walk still reaches its attributes.
    package = types.ModuleType("package")
    package.sub = types.ModuleType("package.sub")
    package.sub.SCALE = 3.0
    assert _fingerprint_module_attrs({"sub", "SCALE"}, {"package": package}, set(), True) == (
        ";module_attrs=[package.sub.SCALE=3.0]"
    )
    # A module of another package whose name starts with the holder's name is not a submodule of the holder.
    package.sub = types.ModuleType("package_extras.sub")
    assert _fingerprint_module_attrs({"sub"}, {"package": package}, set(), True) == (
        ";module_attrs=[package.sub=module(package_extras.sub)]"
    )


@pytest.mark.parametrize("kind", [
    "global", "closure", "default", "keyword default", "tuple", "set", "dict key", "dict value", "dispatcher",
    "vectorize", "cres", "module attribute",
])
def test_fold_named_reaches_a_function_that_the_fingerprinted_function_calls(kind):
    # The attribute helpers.op is read by a helper. The fingerprinted function reaches the helper in one of the ways
    # that the walk follows, and the walk must fold the attribute on each of them.
    from numbox.utils.highlevel import cres

    helpers = types.ModuleType("helpers")
    helpers.op = np.sin
    helper = _make("""
        def f(x):
            return helpers.op(x)
    """, helpers=helpers)
    call_global = """
        def f(x):
            return helper(x)
    """
    if kind == "global":
        caller = _make(call_global, helper=helper)
    elif kind == "closure":
        def caller(x):
            return helper(x)
    elif kind == "default":
        caller = _make("""
            def f(x, g=helper):
                return g(x)
        """, helper=helper)
    elif kind == "keyword default":
        caller = _make("""
            def f(x, *, g=helper):
                return g(x)
        """, helper=helper)
    elif kind == "module attribute":
        outer = types.ModuleType("outer")
        outer.inner = njit(helper)
        caller = _make("""
            def f(x):
                return outer.inner(x)
        """, outer=outer)
    else:
        held = {
            "tuple": lambda: (helper,), "set": lambda: frozenset({helper}), "dict key": lambda: {helper: 1.0},
            "dict value": lambda: {"k": helper}, "dispatcher": lambda: njit(helper),
            "vectorize": lambda: vectorize(helper), "cres": lambda: cres(float64(float64))(helper),
        }[kind]()
        caller = _make(call_global, helper=held)

    texts, plain = [], []
    for op in (np.sin, np.cos):
        helpers.op = op
        texts.append(_fingerprint_function(caller, set(), fold_named=True))
        plain.append(_fingerprint_function(caller, set()))
    assert texts[0] != texts[1]
    assert plain[0] == plain[1]


def test_a_named_function_that_its_own_module_holds_under_its_own_name_is_not_folded():
    # numpy.add and math.sqrt are the same functions in every process, and numpy and math hold them under their own
    # names. They add nothing to the fingerprint of a function that calls them through their modules. numpy.abs holds
    # numpy.absolute, a function with another name, so the walk folds the name of the function that it holds. A
    # submodule of numpy that holds add as well, under that name or another, is loaded in some processes and not in
    # others. numpy.strings.add and numpy.ma.core.narray are such attributes. The walk reaches them by their names
    # alone and does not fold them, so the fingerprint does not depend on which submodules are loaded.
    # The two modules are read by two functions. NumPy before 1.25 holds the module math as numpy.math, so a function
    # that names both modules would fold that attribute.
    through_numpy = _make("""
        def f(x):
            return np.abs(np.add(x, 1.0))
    """, np=np)
    through_math = _make("""
        def f(x):
            return math.sqrt(x)
    """, math=math)
    assert _fingerprint_function(through_numpy, set(), fold_named=True).endswith(
        ";module_attrs=[np.abs=ufunc(numpy.absolute)])")
    assert "module_attrs" not in _fingerprint_function(through_math, set(), fold_named=True)

    submodule = types.ModuleType("numpy.a_submodule")
    submodule.add = np.add
    submodule.narray = np.array
    assert _fingerprint_module_attrs({"add", "narray"}, {"sub": submodule}, set(), True) == ""
    # A module of another package whose name starts with "numpy" is not a module of numpy.
    lookalike = types.ModuleType("numpy_extras.ops")
    lookalike.add = np.add
    assert _fingerprint_module_attrs({"add"}, {"sub": lookalike}, set(), True) == (
        ";module_attrs=[sub.add=ufunc(numpy.add)]"
    )


def test_an_attribute_read_directly_on_a_library_module_adds_nothing_only_while_it_names_its_value(monkeypatch):
    """A program can assign another function of a library to a name of that library, as in ``math.erf = math.erfc``.

    numba compiles the function that the name holds when it compiles the code. The walk leaves out ``math.erf`` read as
    ``math.erf(x)`` only while ``math`` holds the function whose own name is ``erf``. It folds the name of any other
    function that the attribute holds, in each mode that folds a function. The rule is for an attribute that the code
    reads directly on the module. An attribute that the code reads after it has stored the module in a local variable
    is left out in either case, and so is an attribute whose name the code uses only on another object.
    """
    direct = _make("def f(x):\n    return math.erf(x) + np.sin(x)\n", math=math, np=np)
    through_a_local = _make("def f(x):\n    m = math\n    return m.erf(x)\n", math=math)
    by_name_only = _make("def f(x, other):\n    return math.pi * other.erf(x)\n", math=math)
    modes = (True, _FOLD_NAMED_FOR_ALIAS)
    plain = _fingerprint_function(direct, set())
    for mode in modes:
        assert "module_attrs" not in _fingerprint_function(direct, set(), mode)

    monkeypatch.setattr(math, "erf", math.erfc)
    monkeypatch.setattr(np, "sin", np.cos)
    for mode in modes:
        assert _fingerprint_function(direct, set(), mode).endswith(
            ";module_attrs=[math.erf=builtin(math.erfc);np.sin=ufunc(numpy.cos)])")
        assert "module_attrs" not in _fingerprint_function(through_a_local, set(), mode)
        assert "math.erf" not in _fingerprint_function(by_name_only, set(), mode)
    assert _fingerprint_function_best_effort(direct, [], fold_module_attrs=True, for_alias=True).endswith(
        ";module_attrs=[math.erf=builtin(math.erfc);np.sin=ufunc(numpy.cos)])")
    # Without fold_named, the walk folds no function that a module attribute holds.
    assert _fingerprint_function(direct, set()) == plain


def test_a_jitted_function_of_a_library_read_directly_adds_nothing_only_while_it_names_its_value(monkeypatch):
    """The rule for ``math.erf`` also applies to a jitted function or an ``@intrinsic`` that a library supplies.

    ``numbox.utils.clock.monotonic_ns`` is an ``@intrinsic`` and ``numbox.utils.lowlevel.array_data_p`` calls one, so
    neither has a fingerprint, and each is named after its module. ``clock.monotonic_ns()`` adds nothing to the
    fingerprint of a struct method while ``clock`` holds that intrinsic under its own name. The walk folds the name of
    ``array_data_p`` after a program has assigned that function to ``clock.monotonic_ns``.
    """
    f = _make("def f():\n    return clock.monotonic_ns()\n", clock=clock)
    assert "module_attrs" not in _fingerprint_function(f, set(), True)
    monkeypatch.setattr(clock, "monotonic_ns", lowlevel.array_data_p)
    assert _fingerprint_function(f, set(), True).endswith(
        ";module_attrs=[clock.monotonic_ns=named(numbox.utils.lowlevel.array_data_p)])")


def test_a_function_that_numpy_compiles_with_cython_has_a_name(monkeypatch):
    """``numpy.random.seed`` and ``numpy.random.default_rng`` are functions that NumPy compiles with Cython.

    numba compiles a call of such a function by the function's identity, from an implementation of its own, as it does
    for ``numpy.sum``. The walk therefore folds the module and name of one that a module attribute holds. Without the
    name, ``helpers.op`` gives one text while it holds ``seed`` and while it holds ``default_rng``, and a later run
    loads the code that an earlier run compiled for the other function. NumPy holds each function under the function's
    own name, so a direct read adds nothing until a program assigns to the name.
    """
    seed, default_rng, ranf = np.random.seed, np.random.default_rng, np.random.ranf
    assert type(seed) is type(default_rng) and type(seed) not in (types.FunctionType, types.BuiltinFunctionType)
    assert _named_value_text(seed) == "named(numpy.random.seed)"
    assert _named_value_text(default_rng) == "named(numpy.random.default_rng)"
    helpers = types.ModuleType("helpers")
    through_module = _make("def f(n):\n    return helpers.op(n)\n", helpers=helpers)
    direct = _make("def f(n):\n    return np.random.seed(n)\n", np=np)
    for mode in (True, _FOLD_NAMED_FOR_ALIAS):
        for op in (seed, default_rng):
            helpers.op = op
            assert _fingerprint_function(through_module, set(), mode).endswith(
                f";module_attrs=[helpers.op=named(numpy.random.{op.__name__})])")
        assert "module_attrs" not in _fingerprint_function(direct, set(), mode)
        with monkeypatch.context() as patched:
            patched.setattr(np.random, "seed", ranf)
            assert _fingerprint_function(direct, set(), mode).endswith(
                ";module_attrs=[np.random.seed=named(numpy.random.ranf)])")
    # For an alias, such a function in a global has a name as well.
    for op in (seed, default_rng):
        by_name = _make("def f(n):\n    return op(n)\n", op=op)
        assert f"op=named(numpy.random.{op.__name__})" in _fingerprint_function(by_name, set(), _FOLD_NAMED_FOR_ALIAS)
    # A function of this type has a name only while its own module holds it under its own name.
    with monkeypatch.context() as patched:
        patched.setattr(np.random, "seed", ranf)
        assert _named_value_text(seed) is None


def test_a_library_function_without_a_name_that_the_code_reads_directly_has_no_fingerprint(monkeypatch):
    """After ``math.erf, math.erfc = math.erfc, math.erf`` neither function has a name.

    A function of a library has a name only while its own module holds it under its own name. numba compiles
    ``math.erf(x)`` to a call of the function that the name holds, which is now the other function, and the walk has no
    text that identifies it. A function that reads the name directly therefore has no fingerprint with ``fold_named``,
    for an alias included. A struct method, a formula or a derive then compiles without a cache. The weaker
    fingerprint holds the name of the value's type in place of the value and records the function. An alias and a
    digest therefore differ from those before the exchange. The same holds for two ufuncs and for two classes of
    NumPy. A function that uses the name only on another object keeps its fingerprint, and so does a walk without
    ``fold_named``.
    """
    modes = (True, _FOLD_NAMED_FOR_ALIAS)
    for module, name, first, second in ((math, "math", "erf", "erfc"), (np, "np", "sin", "cos"),
                                        (np, "np", "int8", "int16")):
        direct = _make(f"def f(x):\n    return {name}.{first}(x)\n", **{name: module})
        by_name_only = _make(f"def f(x, other):\n    return {name}.pi * other.{first}(x)\n", **{name: module})
        plain = _fingerprint_function(direct, set())
        before = [_fingerprint_function(direct, set(), mode) for mode in modes]
        assert all("module_attrs" not in text for text in before)
        one, two = getattr(module, first), getattr(module, second)
        with monkeypatch.context() as patched:
            patched.setattr(module, first, two)
            patched.setattr(module, second, one)
            assert _named_value_text(one) is None and _named_value_text(two) is None
            for mode in modes:
                with pytest.raises(_Unfingerprintable):
                    _fingerprint_function(direct, set(), mode)
                assert f"{name}.{first}" not in _fingerprint_function(by_name_only, set(), mode)
            assert _fingerprint_function(direct, set()) == plain
            for for_alias in (False, True):
                opaque = []
                weaker = _fingerprint_function_best_effort(direct, opaque, fold_module_attrs=True, for_alias=for_alias)
                assert f";module_attrs=[{name}.{first}=<opaque:{type(two).__name__}>]" in weaker
                assert opaque == [two]
        assert [_fingerprint_function(direct, set(), mode) for mode in modes] == before


def test_a_submodule_read_directly_on_its_package_adds_nothing_only_under_its_own_name(monkeypatch):
    """``numpy.linalg`` read as ``np.linalg`` adds nothing, and another module that the attribute holds is folded.

    ``numba.types`` holds the module ``numba.core.types``, so the walk folds that name in every process.
    """
    f = _make("def f(x):\n    return np.linalg.norm(x) + nb.types.float64(x)\n", np=np, nb=numba)
    text = _fingerprint_function(f, set(), fold_named=True)
    assert "nb.types=module(numba.core.types)" in text and "np.linalg" not in text

    monkeypatch.setattr(np, "linalg", np.fft)
    g = _make("def f(x):\n    return np.linalg.fft(x)\n", np=np)
    assert _fingerprint_function(g, set(), fold_named=True).endswith(";module_attrs=[np.linalg=module(numpy.fft)])")
    # The walk reaches the attribute by its name alone here, so it leaves the module out, as before the assignment.
    assert _fingerprint_module_attrs({"linalg"}, {"np": types.SimpleNamespace()}, set(), True) == ""
    package = types.ModuleType("package")
    package.sub = types.ModuleType("package.other")
    assert _fingerprint_module_attrs({"sub"}, {"package": package}, set(), True) == ""
    assert _fingerprint_module_attrs({"sub"}, {"package": package}, set(), True, paths=["package.sub"]) == (
        ";module_attrs=[package.sub=module(package.other)]"
    )


def test_the_walk_follows_a_library_into_a_module_only_under_a_name_that_the_code_uses_as_an_attribute():
    """The text does not change when a library loads a submodule under a name that the code only loads as a global.

    A package holds a submodule only in a process that has loaded it. ``package.np`` stands for ``numba.np``, whose
    submodule ``linalg`` numba loads when it first compiles a function, and that submodule holds NumPy as ``np``. The
    body loads ``np`` as a global and reads no attribute of that name, so it cannot read ``package.np``. The walk does
    not enter that module, in any mode. It does enter a module under a name that the code uses as an attribute name:
    numba compiles ``m.lazy.K`` into the code after the code has stored the package in a local variable. The name of a
    parameter is not an attribute name, and neither is a string among the constants. A module of the user's is not a
    library: the walk follows any name from it into a module, as before.
    """
    package = types.ModuleType("numba.fake_package")
    package.SCALE = 2.0
    f = _make("def f(x):\n    return package.SCALE * np.linalg.norm(x)\n", package=package, np=np)
    local = _make("def f(x):\n    m = package\n    return m.lazy.K * x\n", package=package)
    direct = _make("def f(x):\n    return package.lazy.K * x\n", package=package)
    nested = _make("def f(x):\n    m = package\n    return (lambda y: m.lazy.K * y)(x)\n", package=package)
    parameter = _make("def f(x, lazy=1.0):\n    return package.SCALE * x * lazy\n", package=package)
    constant = _make("def f(x):\n    return package.SCALE * np.linalg.norm(x) if x.name == 'np' else 0.0\n",
                     package=package, np=np)
    modes = (False, True, _FOLD_NAMED_FOR_ALIAS)
    before = [_fingerprint_function(f, set(), mode) for mode in modes]
    assert all(text.endswith(";module_attrs=[package.SCALE=2.0])") for text in before)
    before_parameter = [_fingerprint_function(parameter, set(), mode) for mode in modes]
    before_constant = [_fingerprint_function(constant, set(), mode) for mode in modes]
    weaker_before = [_fingerprint_function_best_effort(f, [], fold_module_attrs=True, for_alias=for_alias)
                     for for_alias in (False, True)]
    assert all(text.endswith(";module_attrs=[package.SCALE=2.0])") for text in weaker_before)
    assert all("module_attrs" not in _fingerprint_function(local, set(), mode) for mode in modes)

    package.np = types.ModuleType("numba.fake_package.np")
    package.np.linalg = types.ModuleType("numba.fake_package.np.linalg")
    package.np.linalg.np, package.np.linalg.SCALE = np, 5.0
    package.lazy = types.ModuleType("numba.fake_package.lazy")
    package.lazy.K, package.lazy.SCALE = 3.0, 7.0
    assert [_fingerprint_function(f, set(), mode) for mode in modes] == before
    assert [_fingerprint_function(parameter, set(), mode) for mode in modes] == before_parameter
    assert [_fingerprint_function(constant, set(), mode) for mode in modes] == before_constant
    assert [_fingerprint_function_best_effort(f, [], fold_module_attrs=True, for_alias=for_alias)
            for for_alias in (False, True)] == weaker_before
    for mode in modes:
        assert _fingerprint_function(local, set(), mode).endswith(";module_attrs=[package.lazy.K=3.0])")
        assert _fingerprint_function(direct, set(), mode).endswith(";module_attrs=[package.lazy.K=3.0])")
        assert _fingerprint_function(nested, set(), mode).endswith(";module_attrs=[package.lazy.K=3.0])")
    # The walk follows every name if the caller does not pass the names that the code uses as attribute names. It then
    # treats a library as a module of the user's.
    assert ";package.np.linalg.SCALE=5.0;" in _fingerprint_module_attrs(
        {"SCALE", "np", "linalg"}, {"package": package}, set(), True)
    assert _fingerprint_module_attrs({"SCALE", "np", "linalg"}, {"package": package}, set(), True,
                                     attribute_names={"SCALE", "linalg"}) == ";module_attrs=[package.SCALE=2.0]"

    own = types.ModuleType("helpers")
    own.SCALE, own.np = 2.0, package.np
    g = _make("def f(x):\n    return own.SCALE * np.linalg.norm(x)\n", own=own, np=np)
    assert ";own.np.linalg.SCALE=5.0;" in _fingerprint_function(g, set(), True)


def test_the_walk_folds_data_that_a_module_of_a_library_holds_under_a_name_that_the_code_uses(monkeypatch):
    """Data on a module of a library is folded when the code reads it through a local variable or a default argument.

    numba compiles ``m.timezone`` into the code as a constant, even after the code has stored ``time`` in a local
    variable. ``time.timezone`` follows the ``TZ`` variable of the environment, so two processes can hold two values
    although no program assigns to the name. The walk cannot follow a local variable. It therefore folds the data that a
    module of a library holds under each attribute name in the code, as it does for a module of the user's. The cost is
    a name that the code uses only on another object. A function that reads ``sys.maxsize`` and the ``flags`` of an
    array has ``sys.flags`` in its text, so the text changes with the flags of the interpreter.
    """
    modes = (False, True, _FOLD_NAMED_FOR_ALIAS)
    local = _make("def f(x):\n    m = time\n    return x + m.timezone\n", time=time)
    default = _make("def f(x, m=time):\n    return x + m.timezone\n", time=time)
    for mode in modes:
        before = _fingerprint_function(local, set(), mode)
        assert before.endswith(f";module_attrs=[time.timezone={time.timezone}])")
        # The walk reads a module in a default argument only in a mode that folds a function.
        if mode:
            assert f";module_attrs=[m.timezone={time.timezone}]" in _fingerprint_function(default, set(), mode)
        with monkeypatch.context() as patched:
            patched.setattr(time, "timezone", time.timezone + 3600)
            assert _fingerprint_function(local, set(), mode) != before
            if mode:
                assert f";module_attrs=[m.timezone={time.timezone}]" in _fingerprint_function(default, set(), mode)
        assert _fingerprint_function(local, set(), mode) == before
        by_name = _make("def f(a):\n    return sys.maxsize if a.flags.c_contiguous else 0\n", sys=sys)
        assert ";module_attrs=[sys.flags=" in _fingerprint_function(by_name, set(), mode)


def test_the_walk_follows_a_module_of_the_standard_library_as_it_follows_any_other_library(monkeypatch):
    """The text does not change when the standard library loads a submodule whose name the body loads as a global.

    A package of the standard library holds a submodule only in a process that has imported it, as ``logging`` holds
    ``handlers``. ``time.lazy`` stands for such a submodule. The body reads ``time.timezone`` and loads two globals of
    its own, named ``lazy`` and ``K``. It reads no attribute named ``lazy``, so it cannot read ``time.lazy``, and the
    walk does not enter that module. The walk enters it for a body that reads ``m.lazy.K`` after it has stored ``time``
    in a local variable.
    """
    f = _make("def f(x):\n    return x + time.timezone + lazy + K\n", time=time, lazy=1.0, K=2.0)
    local = _make("def f(x):\n    m = time\n    return m.lazy.K * x\n", time=time)
    modes = (False, True, _FOLD_NAMED_FOR_ALIAS)
    before = [_fingerprint_function(f, set(), mode) for mode in modes]
    assert all(text.endswith(f";module_attrs=[time.timezone={time.timezone}])") for text in before)
    lazy = types.ModuleType("time.lazy")
    lazy.K = 5.0
    with monkeypatch.context() as patched:
        patched.setattr(time, "lazy", lazy, raising=False)
        assert [_fingerprint_function(f, set(), mode) for mode in modes] == before
        for mode in modes:
            assert _fingerprint_function(local, set(), mode).endswith(";module_attrs=[time.lazy.K=5.0])")


def test_the_walk_folds_a_numba_type_that_a_module_of_the_user_holds_under_a_name_that_the_code_uses():
    """A numba type on a module of the user's is folded when the code reads it through a local variable or a default.

    numba compiles ``m.kind(y)`` with the type that ``helpers.kind`` holds, even after the code has stored the module in
    a local variable. A module of the user's can hold another type under the name in the next process. The walk
    therefore folds such a type under each name that the code uses. The walk folds a type on a module of a library only
    if the code reads it directly.
    """
    helpers = types.ModuleType("helpers")
    local = _make("def f(y):\n    m = helpers\n    return m.kind(y)\n", helpers=helpers)
    default = _make("def f(y, m=helpers):\n    return m.kind(y)\n", helpers=helpers)
    for mode in (True, _FOLD_NAMED_FOR_ALIAS):
        texts = []
        for kind in (float32, float64):
            helpers.kind = kind
            texts.append((_fingerprint_function(local, set(), mode), _fingerprint_function(default, set(), mode)))
            assert ";module_attrs=[helpers.kind=numbatype(" in texts[-1][0]
            assert ";module_attrs=[m.kind=numbatype(" in texts[-1][1]
        assert texts[0][0] != texts[1][0] and texts[0][1] != texts[1][1]


def test_read_through_builtins_returns_what_builtins_holds_under_a_name_that_the_globals_lack():
    f = _make("def f(x):\n    return abs(x) + K + undefined_anywhere\n", K=1.0)
    assert _read_through_builtins(f, _loaded_global_names(f.__code__)) == {"abs": abs}
    hidden = _make("def f(x):\n    return abs(x)\n", abs=math.fabs)
    assert _read_through_builtins(hidden, _loaded_global_names(hidden.__code__)) == {}


def test_a_name_that_the_code_uses_only_as_an_attribute_is_not_read_on_builtins():
    """``fh.open()`` reads ``open`` on ``fh``, so the walk reads nothing on ``builtins`` for it.

    ``builtins`` holds a function of the ``io`` machinery as ``open``, and the walk folds the name of that function for
    code that calls ``open`` itself. A function that only uses the name on another object has no such entry, in the
    strict fingerprint and in the weaker fingerprint.
    """
    called = _make("def f(path):\n    return open(path)\n")
    as_an_attribute = _make("def f(fh, path):\n    return fh.open(path)\n")
    entry = f";module_attrs=[<builtins>.open={_named_value_text(open)}]"
    assert entry.startswith(";module_attrs=[<builtins>.open=builtin(")
    for mode in (True, _FOLD_NAMED_FOR_ALIAS):
        assert _fingerprint_function(called, set(), mode).endswith(entry + ")")
        assert "module_attrs" not in _fingerprint_function(as_an_attribute, set(), mode)
    for for_alias in (False, True):
        assert entry in _fingerprint_function_best_effort(called, [], fold_module_attrs=True, for_alias=for_alias)
        assert "module_attrs" not in _fingerprint_function_best_effort(
            as_an_attribute, [], fold_module_attrs=True, for_alias=for_alias)


def test_a_name_that_python_finds_in_builtins_is_folded_as_an_attribute_of_that_module(monkeypatch):
    """numba reads a name that a function's globals lack on the ``builtins`` module, as ``abs`` in ``abs(x)``.

    The walk treats such a name as an attribute that the code reads directly on ``builtins``. A function or a class
    that ``builtins`` holds under its own name adds nothing, so a function that calls ``len`` keeps its fingerprint in
    every mode. ``IOError`` holds the class ``OSError``, and the walk folds that name. The walk folds the value that a
    program has assigned to ``builtins.abs``. It folds a function of a library by its name and a function of the
    program by its content. It folds data in every mode. A global of the function hides the name in ``builtins``.
    """
    f = _make("def f(x):\n    if len(x) == 0:\n        raise IOError('empty')\n    return abs(x[0]) + float(len(x))\n")
    modes = (True, _FOLD_NAMED_FOR_ALIAS)
    plain = _fingerprint_function(f, set())
    assert "module_attrs" not in plain
    for mode in modes:
        assert _fingerprint_function(f, set(), mode).endswith(
            ";module_attrs=[<builtins>.IOError=class(builtins.OSError)])")

    for held, text in ((math.sin, "builtin(math.sin)"), (float, "class(builtins.float)"), (np.sin, "ufunc(numpy.sin)"),
                       (float64, "numbatype(")):
        with monkeypatch.context() as patched:
            patched.setattr(builtins, "abs", held)
            texts = [_fingerprint_function(f, set(), mode) for mode in modes]
            weaker = _fingerprint_function_best_effort(f, [], fold_module_attrs=True, for_alias=True)
            unchanged = _fingerprint_function(f, set())
        for folded in (*texts, weaker):
            assert f";module_attrs=[<builtins>.IOError=class(builtins.OSError);<builtins>.abs={text}" in folded
        assert unchanged == plain

    own = _make("def f(x):\n    return -x\n")
    with monkeypatch.context() as patched:
        patched.setattr(builtins, "abs", own)
        folded = _fingerprint_function(f, set(), fold_named=True)
    assert "<builtins>.abs=function(func(" in folded

    reads_data = _make("def f(x):\n    return x * NUMBOX_TEST_SCALE\n")
    for scale in (2.0, 3.0):
        with monkeypatch.context() as patched:
            patched.setattr(builtins, "NUMBOX_TEST_SCALE", scale, raising=False)
            for mode in (False, *modes):
                assert _fingerprint_function(reads_data, set(), mode).endswith(
                    f";module_attrs=[<builtins>.NUMBOX_TEST_SCALE={scale!r}])")

    hidden = _make("def f(x):\n    return abs(x)\n", abs=math.fabs)
    with monkeypatch.context() as patched:
        patched.setattr(builtins, "abs", math.sin)
        text = _fingerprint_function(hidden, set(), _FOLD_NAMED_FOR_ALIAS)
    assert "globals=[abs=builtin(math.fabs)]" in text and "<builtins>" not in text


def test_a_module_that_python_finds_in_builtins_is_walked_as_a_module_in_a_global_is(monkeypatch):
    """A module that Python finds in ``builtins`` is walked like a module in a global.

    A program can add a name to ``builtins``. The walk folds the name of a module under such a name, and the attribute
    that the code reads on it. For an alias, a class of the user's own that the code reads directly on the module has
    no text. The function then has no fingerprint, as with a module in a global.
    """
    helpers = types.ModuleType("helpers")
    helpers.K = 2.0
    helpers.Pair = collections.namedtuple("Pair", "a b")
    monkeypatch.setattr(builtins, "numbox_test_helpers", helpers, raising=False)
    f = _make("def f(x):\n    return x * numbox_test_helpers.K\n")
    assert _fingerprint_function(f, set(), fold_named=True).endswith(
        ";module_attrs=[<builtins>.numbox_test_helpers.K=2.0;<builtins>.numbox_test_helpers=module(helpers)])")
    g = _make("def f(x):\n    return numbox_test_helpers.Pair(x, x).a\n")
    with pytest.raises(_Unfingerprintable):
        _fingerprint_function(g, set(), _FOLD_NAMED_FOR_ALIAS)


def test_for_an_alias_a_value_without_a_text_that_builtins_holds_under_a_read_name_is_compared(monkeypatch):
    """For an alias, a value without a text that code reads through ``builtins`` gets a placeholder and is recorded.

    ``@proxy`` and ``cres`` compare the recorded values of two bodies with one alias. A named tuple class that a
    program has assigned to ``builtins.abs`` is such a value. In every other mode the walk leaves it out.
    """
    pair = collections.namedtuple("Pair", "a b")
    f = _make("def f(x):\n    return abs(x, x).a\n")
    monkeypatch.setattr(builtins, "abs", pair)
    with pytest.raises(_Unfingerprintable):
        _fingerprint_function(f, set(), _FOLD_NAMED_FOR_ALIAS)
    opaque = []
    weaker = _fingerprint_function_best_effort(f, opaque, fold_module_attrs=True, for_alias=True)
    assert weaker.endswith(";module_attrs=[<builtins>.abs=<opaque:type>])") and opaque == [pair]
    assert "module_attrs" not in _fingerprint_function(f, set(), fold_named=True)


def test_named_value_text_names_a_function_or_a_class_that_numba_compiles_from_its_own_implementation():
    # numba compiles a call of numpy.sum, heapq.nlargest, numpy.float32 or float from an implementation of its own,
    # so the module and the name identify each of them in every process. numpy.sum is not a ufunc, heapq.nlargest is
    # a plain Python function, and the last two are classes. A jitted function of numbox is named after its Python
    # function.
    assert _named_value_text(np.sum) == "named(numpy.sum)"
    assert _named_value_text(heapq.nlargest) == "named(heapq.nlargest)"
    # collections is a package of the standard library, and abc is frozen into the interpreter from Python 3.11 on.
    assert _named_value_text(collections.namedtuple) == "named(collections.namedtuple)"
    assert _named_value_text(abc.abstractmethod) == "named(abc.abstractmethod)"
    assert _named_value_text(np.float32) == "class(numpy.float32)"
    assert _named_value_text(float) == "class(builtins.float)"
    assert _named_value_text(lowlevel.array_data_p) == "named(numbox.utils.lowlevel.array_data_p)"


def test_named_value_text_is_none_for_a_function_or_a_class_of_any_other_package(monkeypatch):
    # numba compiles a function of the user from the function's own body, and the name does not identify the body.
    # A class of the user, an enum, whose metaclass is not type, and a numba type have no name either. A function that
    # was replaced in its module is no longer found there.
    class Mine:
        pass

    class Color(enum.Enum):
        RED = 1

    replaced = heapq.nlargest
    monkeypatch.setattr(heapq, "nlargest", heapq.nsmallest)

    user_function = test_canon_value_plain_dtype_unchanged
    for value in (user_function, njit(user_function), Mine, Color, enum.Enum, float64, replaced):
        assert _named_value_text(value) is None
    # heapq now holds nsmallest under two names. Its name is the one that it has itself.
    assert _named_value_text(heapq.nlargest) == "named(heapq.nsmallest)"


def test_a_module_attribute_that_holds_a_function_or_a_class_of_numpy_is_folded_by_its_name():
    # helpers.op can hold numpy.sum in one process and numpy.prod in the next, and helpers.T can hold numpy.float32 or
    # numpy.float64. The code of f names only the attribute, so the fingerprint folds the name of the value.
    helpers = types.ModuleType("helpers")
    f = _make("""
        def f(x):
            return helpers.op(x)
    """, helpers=helpers)

    texts, plain = [], []
    for op in (np.sum, np.prod, np.float32, np.float64, float, heapq.nlargest):
        helpers.op = op
        texts.append(_fingerprint_function(f, set(), fold_named=True))
        plain.append(_fingerprint_function(f, set()))
    assert len(set(texts)) == 6
    assert "helpers.op=named(numpy.sum)" in texts[0]
    assert "helpers.op=class(numpy.float32)" in texts[2]
    assert "helpers.op=class(builtins.float)" in texts[4]
    assert "helpers.op=named(heapq.nlargest)" in texts[5]
    # The text that @proxy and cres hash into an alias leaves the attribute out.
    assert len(set(plain)) == 1 and "module_attrs" not in plain[0]

    # numpy holds its own functions and classes in the same way in every process, so they add nothing to the
    # fingerprint of a function that reaches them through numpy.
    g = _make("""
        def f(x):
            return np.sum(np.ones(3) * np.float32(x)) + heapq.nlargest(1, [x])[0]
    """, np=np, heapq=heapq)
    assert "module_attrs" not in _fingerprint_function(g, set(), fold_named=True)


def test_named_value_text_names_a_function_that_is_a_method_of_a_generator_of_its_module():
    # numpy.random.normal and random.gauss are methods bound to a generator object that the module creates.
    # random.random is a builtin method of that object and records no module. The module of the object's class holds
    # each of them under the function's own name. A method of a generator that the user created is not the object
    # that the module holds, so it has no name.
    assert _named_value_text(np.random.normal) in (
        "named(numpy.random.mtrand.normal)", "builtin(numpy.random.mtrand.normal)")
    assert _named_value_text(random.gauss) == "named(random.gauss)"
    assert _named_value_text(random.random) == "builtin(random.random)"
    assert _named_value_text(np.random.RandomState(1).normal) is None
    assert _named_value_text(random.Random(1).gauss) is None

    # The lookup reads the module of the object's class only if the metaclass is type.
    class Meta(type):
        @property
        def __module__(cls):
            raise AssertionError("the lookup ran code of a metaclass")

    class Odd(metaclass=Meta):
        def method(self):
            return None

    assert _named_value_text(Odd().method) is None


def test_a_module_attribute_that_holds_a_function_of_numpy_random_or_of_random_is_folded_by_its_name():
    # helpers.draw can hold numpy.random.normal in one process and numpy.random.uniform in the next. The code of f
    # names only the attribute, so the fingerprint folds the name of the function.
    helpers = types.ModuleType("helpers")
    f = _make("""
        def f(x):
            return helpers.draw(x, x)
    """, helpers=helpers)

    texts = []
    for draw in (np.random.normal, np.random.uniform, random.gauss, random.uniform):
        helpers.draw = draw
        texts.append(_fingerprint_function(f, set(), fold_named=True))
    assert len(set(texts)) == 4
    assert "helpers.draw=named(random.gauss)" in texts[2]

    # random holds its own functions under their own names, so they add nothing. numpy.random holds a function of
    # numpy.random.mtrand, and the walk folds the name of the function that it holds.
    g = _make("""
        def f(x):
            return np.random.normal(x, x) + random.gauss(x, x) + random.random()
    """, np=np, random=random)
    assert _fingerprint_function(g, set(), fold_named=True).endswith(
        ";module_attrs=[np.random.normal=named(numpy.random.mtrand.normal)])")


def test_a_module_of_the_user_with_the_name_of_a_standard_library_module_is_folded_by_its_content(
        tmp_path, monkeypatch):
    # A user's module named colorsys replaces the standard library's module in sys.modules. Its file is not in the
    # standard-library directory. numba compiles its functions from their own content, so the fingerprint folds that
    # content, and it folds a numba type that the module holds.
    texts = []
    for factor in ("2.0", "3.0"):
        source = tmp_path / factor / "colorsys.py"
        source.parent.mkdir()
        source.write_text(
            f"from numba import float32\n\nT = float32\n\n\ndef step(x):\n    return {factor} * x\n", encoding="utf-8")
        spec = importlib.util.spec_from_file_location("colorsys", source)
        mine = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mine)
        monkeypatch.setitem(sys.modules, "colorsys", mine)
        assert mine.step.__module__ == "colorsys" and _named_value_text(mine.step) is None
        f = _make("""
            def f(x):
                return colorsys.step(colorsys.T(x))
        """, colorsys=mine)
        text = _fingerprint_function(f, set(), fold_named=True)
        assert "colorsys.step=function(" in text and "colorsys.T=" in text
        texts.append(text)
    assert texts[0] != texts[1]


def test_a_module_attribute_that_holds_a_function_of_the_user_is_folded_by_its_content():
    # numba compiles a @register_jitable function, a cres function, an ExternalFunction and a ctypes function pointer
    # from the value's own content. helpers.step can hold another one in the next process, or the same function after
    # an edit, so the fingerprint folds the text that the value has when it is read as a global.
    from numbox.utils.highlevel import cres

    helpers = types.ModuleType("helpers")
    f = _make("""
        def f(x):
            return helpers.step(x)
    """, helpers=helpers)
    # The two bodies have one name and differ in a constant, as a function does before and after an edit.
    double = _make("def f(x):\n    return 2.0 * x\n")
    triple = _make("def f(x):\n    return 3.0 * x\n")
    steps = [
        double, triple, cres(float64(float64))(double), cres(float64(float64))(triple),
        ExternalFunction("sin", float64(float64)), ExternalFunction("cos", float64(float64)),
    ]
    libm = open_libm()
    if libm is not None:
        steps += [libm.sin, libm.cos]

    texts, plain = [], []
    for step in steps:
        helpers.step = step
        texts.append(_fingerprint_function(f, set(), fold_named=True))
        plain.append(_fingerprint_function(f, set()))
    assert len(set(texts)) == len(steps)
    for step, text in zip(steps, texts):
        assert text.endswith(f";module_attrs=[helpers.step={_canon_value(step, set(), True)}])")
    # The text that @proxy and cres hash into an alias leaves the attribute out.
    assert len(set(plain)) == 1 and "module_attrs" not in plain[0]


def test_a_helper_without_a_fingerprint_behind_a_module_attribute_leaves_its_caller_without_one():
    # A function, a dispatcher or a @vectorize function that reads math.sqrt as a global has no fingerprint. A caller
    # that reads it as a global has none either, and the code that numbox names by the fingerprint compiles without a
    # cache. The same holds when the caller reads the helper through a module, so that numba never loads code that
    # was compiled for another body of the helper.
    opaque = _make("def f(x):\n    return sqrt(x)\n", sqrt=math.sqrt)
    helpers = types.ModuleType("helpers")
    f = _make("""
        def f(x):
            return helpers.step(x)
    """, helpers=helpers)
    # A @guvectorize function and a @stencil function never have a fingerprint, regardless of what they read.
    gufunc = guvectorize("(n)->(n)")(_make("def f(a, out):\n    out[:] = 2.0 * a\n"))
    window = stencil(_make("def f(a):\n    return 2.0 * a[0]\n"))
    for step in (opaque, njit(opaque), vectorize(opaque), gufunc, window):
        with pytest.raises(_Unfingerprintable):
            _canon_value(step, set(), True)
        helpers.step = step
        with pytest.raises(_Unfingerprintable):
            _fingerprint_function(f, set(), fold_named=True)
        # The text that @proxy and cres hash into an alias leaves the attribute out.
        assert "module_attrs" not in _fingerprint_function(f, set())

    # The walk matches names and does not check which attributes the code reads. g calls the method sum of an array,
    # and helpers holds a function under the same name, so that function is folded too, and g has no fingerprint
    # while that function has none.
    g = _make("""
        def f(x):
            return helpers.SCALE * x.sum()
    """, helpers=helpers)
    helpers.SCALE = 2.0
    helpers.sum = opaque
    with pytest.raises(_Unfingerprintable):
        _fingerprint_function(g, set(), fold_named=True)
    helpers.sum = _make("def f(x):\n    return 2.0 * x\n")
    assert "helpers.SCALE=2.0" in _fingerprint_function(g, set(), fold_named=True)


def test_data_that_holds_a_caller_of_a_helper_without_a_fingerprint_leaves_its_reader_without_one():
    # helpers.OPS is a tuple that holds a dispatcher, and the dispatcher calls low.raw, which has no fingerprint,
    # through a module. The dispatcher has a text without fold_named and none with it, and so does the tuple. A reader
    # of helpers.OPS then has no fingerprint, as a reader of an attribute that holds the dispatcher itself has none.
    # If the walk left the tuple out, an edit to the dispatcher would not change the reader's fingerprint. The same
    # holds for a list and a dict.
    low = types.ModuleType("low")
    low.raw = njit(_make("def f(x):\n    return sqrt(x)\n", sqrt=math.sqrt))
    op = njit(_make("def f(x):\n    return 2.0 * low.raw(x)\n", low=low))
    helpers = types.ModuleType("helpers")
    f = _make("""
        def f(x):
            return helpers.OPS[0](x)
    """, helpers=helpers)
    for ops in ((op,), [op], {"first": op}):
        helpers.OPS = ops
        with pytest.raises(_Unfingerprintable):
            _fingerprint_function(f, set(), fold_named=True)
        assert "helpers.OPS=" in _fingerprint_function(f, set())

    # A tuple or an enum without a text in either mode leaves its reader without a fingerprint as well, if it holds a
    # function. numba compiles a call of a function that the code takes from a tuple or an enum. Here the function reads
    # a numba type by a bare name, or the tuple holds a numba type beside the function. If the walk left such data out,
    # an edit to the function would not change the reader's fingerprint. The function can be a plain function, and the
    # data can be a named tuple, an enum class, an enum member or a tuple in a tuple.
    typed_py = _make("def f(x):\n    return float64(x)\n", float64=float64)
    typed = njit(typed_py)
    ops_class = enum.Enum("Ops", {"FIRST": (typed, 1.0)})
    pair = collections.namedtuple("Pair", "a b")
    for ops in ((float64, op), (typed,), (typed_py,), pair(typed, 1.0), ops_class, ops_class.FIRST, (1.0, ((typed,),))):
        helpers.OPS = ops
        with pytest.raises(_Unfingerprintable):
            _fingerprint_function(f, set(), fold_named=True)
        assert "module_attrs" not in _fingerprint_function(f, set())

    # The search finds every kind of function that numba compiles a call of. Each tuple here holds a numba type and one
    # function of one kind. The numba type leaves the tuple without a text in either mode.
    from numbox.utils.highlevel import cres

    kinds = {
        "a plain function": typed_py,
        "a jitted function": typed,
        "an @intrinsic": intrinsic(_make("def f(typingctx, x):\n    return None\n")),
        "a @vectorize function": vectorize(typed_py),
        "a @guvectorize function": guvectorize("(n)->(n)")(_make("def f(a, out):\n    out[:] = 2.0 * a\n")),
        "a @stencil function": stencil(_make("def f(a):\n    return 2.0 * a[0]\n")),
        "a cres function": cres(float64(float64))(_make("def f(x):\n    return 2.0 * x\n")),
        "an ExternalFunction": ExternalFunction("sin", float64(float64)),
        "a C function": open_libm().sin,
    }
    for kind, function in kinds.items():
        helpers.OPS = (float64, function)
        with pytest.raises(_Unfingerprintable):
            _fingerprint_function(f, set(), fold_named=True)
        assert "module_attrs" not in _fingerprint_function(f, set()), kind

    # A list, a set or a dict without a text in either mode is left out, even if it holds a function, and its reader
    # keeps its fingerprint. numba compiles no read of one of them. The definition of an @intrinsic of the user's can
    # read such a container, but a function that calls the intrinsic has no fingerprint. Data without a text that holds
    # no function, such as a tuple of numba types, is left out too. The last value is a tuple of numba types that many
    # tuples share. The search for a function walks each of them once, so it ends.
    shared = (float64,)
    for _ in range(60):
        shared = (shared, shared)
    for ops in ([typed], {typed}, frozenset([typed]), {"first": typed}, {typed: "first"}, (1.0, [(typed,)]),
                (float64, 1.0), enum.Enum("Kinds", {"FIRST": (float64, 1.0)}), shared):
        helpers.OPS = ops
        assert "module_attrs" not in _fingerprint_function(f, set(), fold_named=True)
        assert "module_attrs" not in _fingerprint_function(f, set())


def test_a_jitted_function_of_numbox_without_a_fingerprint_keeps_its_caller_cacheable():
    # array_data_p calls an @intrinsic, so it has no fingerprint. numbox supplies it, and numbox's version is part of
    # the key of every entry that numbox caches, so a caller that reaches it through its module keeps its fingerprint.
    # When a module of another package holds it in an attribute, it is folded by its name.
    with pytest.raises(_Unfingerprintable):
        _canon_value(lowlevel.array_data_p, set(), True)
    f = _make("""
        def f(a):
            return lowlevel.array_data_p(a)
    """, lowlevel=lowlevel)
    assert "module_attrs" not in _fingerprint_function(f, set(), fold_named=True)

    helpers = types.ModuleType("helpers")
    g = _make("""
        def f(a):
            return helpers.address(a)
    """, helpers=helpers)
    texts = []
    for address in (lowlevel.array_data_p, lowlevel.get_unicode_data_p):
        helpers.address = address
        texts.append(_fingerprint_function(g, set(), fold_named=True))
    assert texts[0].endswith(";module_attrs=[helpers.address=named(numbox.utils.lowlevel.array_data_p)])")
    assert texts[0] != texts[1]


def test_a_dtype_object_is_folded_by_its_layout():
    # numba compiles in the type that a dtype object stands for, as in np.zeros(n, dtype=DT). Two structured dtypes of
    # one size and different fields get different texts, and two equal dtypes get one text. A function that reads a
    # dtype object as a global therefore has a fingerprint, which changes with the layout.
    first = np.dtype([("a", "<i4"), ("b", "<f4")])
    texts = [_canon_value(dt, set()) for dt in (first, np.dtype([("a", "<f4"), ("b", "<i4")]), np.dtype(first.descr))]
    assert texts[0].startswith("npdtype(struct(") and texts[0] != texts[1] and texts[0] == texts[2]
    assert _canon_value(np.dtype("float32"), set()) != _canon_value(np.dtype("float64"), set())

    f = _make("""
        def f(n):
            return np.zeros(n, dtype=DT)
    """, np=np, DT=first)
    before = _fingerprint_function(f, set())
    f.__globals__["DT"] = np.dtype([("a", "<i8")])
    assert _fingerprint_function(f, set()) != before


def _make_scale(k):
    """Return an ``@intrinsic`` that multiplies a ``float64`` by ``k``, as a factory over a constant makes one."""
    @intrinsic
    def scale(typingctx, x):
        def codegen(context, builder, sig, args):
            return builder.fmul(args[0], context.get_constant(numba.types.float64, k))
        return numba.types.float64(numba.types.float64), codegen
    return scale


def _make_cast():
    """Return an ``@intrinsic`` whose definition function reads the numba type ``float64`` as a global."""
    return intrinsic(_make("""
        def f(typingctx, x):
            return float64(x), lambda context, builder, sig, args: args[0]
    """, float64=float64))


def test_an_intrinsic_has_no_fingerprint_and_its_best_effort_text_follows_its_definition():
    # numba compiles a call of an @intrinsic with the code that its definition function generates, and that code can
    # read any object through a module, so an intrinsic has no fingerprint, also one written with numba.types. The
    # best-effort walk folds its definition: two that one factory makes over different constants get different texts,
    # and two that it makes over equal constants get one text, though they are different objects.
    from numba.experimental import structref

    for scale in (_make_scale(2.0), _make_bare_scale(2.0), structref.new):
        with pytest.raises(_Unfingerprintable):
            _canon_value(scale, set())
    reader = """
        def f(x):
            return op(x)
    """
    two, three, two_again = (_make(reader, op=_make_scale(k)) for k in (2.0, 3.0, 2.0))
    texts = [_fingerprint_function_best_effort(g) for g in (two, three, two_again)]
    assert "op=intrinsic-besteffort(" in texts[0] and texts[0] != texts[1] and texts[0] == texts[2]


def test_functions_that_a_factory_makes_over_two_intrinsics_have_different_best_effort_fingerprints():
    # A factory makes the step of a SQLite aggregate over an @intrinsic, and digest names the generated code after the
    # step's fingerprint. The step has none, because the intrinsic has none, so digest uses the best-effort fingerprint,
    # which folds the closure value through the intrinsic's definition.
    def make_step(scale):
        def step(x):
            return scale(x)
        return step

    for make in (_make_scale, _make_bare_scale):
        steps = [make_step(make(k)) for k in (2.0, 3.0)]
        with pytest.raises(_Unfingerprintable):
            _fingerprint_function(steps[0], set())
        assert _fingerprint_function_best_effort(steps[0]) != _fingerprint_function_best_effort(steps[1])


def test_a_module_attribute_that_holds_an_intrinsic_of_the_user_leaves_its_reader_without_a_fingerprint():
    # helpers.scale can hold an intrinsic over 2.0 in one process and over 3.0 in the next, and the intrinsic has no
    # fingerprint. With fold_named the walk raises, as it does for a function without one, so a struct method, a
    # formula or a derive that calls it compiles without a cache. Without fold_named it is left out, as a function is.
    helpers = types.ModuleType("helpers")
    f = _make("""
        def f(x):
            return helpers.scale(x)
    """, helpers=helpers)
    for make in (_make_scale, _make_bare_scale):
        helpers.scale = make(2.0)
        with pytest.raises(_Unfingerprintable):
            _fingerprint_function(f, set(), fold_named=True)
        assert "module_attrs" not in _fingerprint_function(f, set())


def test_an_object_that_passes_for_an_intrinsic_without_a_definition_has_no_fingerprint_and_a_placeholder():
    # isinstance accepts a mock made with spec=_Intrinsic, which has no _defn. The best-effort walk never raises, so it
    # gives such an object the placeholder of its type, and digest names a callback that holds it. The strict walk with
    # fold_named raises _Unfingerprintable for it behind a module attribute, as it does for any value without a
    # fingerprint, and digest then computes the best-effort fingerprint.
    from unittest import mock

    from numba.core.extending import _Intrinsic

    from numbox.utils.digest import digest

    spoof = mock.Mock(spec=_Intrinsic)

    def held(x):
        return spoof(x)

    assert "<opaque:Mock>" in _fingerprint_function_best_effort(held)
    assert len(digest("subject", [held])) == 16
    helpers = types.ModuleType("helpers")
    helpers.op = spoof
    f = _make("""
        def f(x):
            return helpers.op(x)
    """, helpers=helpers)
    with pytest.raises(_Unfingerprintable):
        _fingerprint_function(f, set(), fold_named=True)
    assert len(digest("subject", [f])) == 16


def test_the_best_effort_walk_tests_the_type_of_a_value_before_it_reads_an_attribute():
    # The walk meets every global that a function reads. A config dict whose keys read as attributes raises KeyError for
    # a key it lacks, and a module whose __getattr__ imports on access raises ModuleNotFoundError, so reading _defn from
    # either before testing the type made digest and @proxy raise.
    from numbox.utils.digest import digest

    class AttrDict(dict):
        __getattr__ = dict.__getitem__

    lazy = types.ModuleType("lazy_helpers_for_the_walk")

    def lazy_getattr(name):
        raise ModuleNotFoundError(f"No module named 'lazy_helpers_for_the_walk.{name}'")

    lazy.__getattr__ = lazy_getattr
    f = _make("""
        def f(x):
            return CFG.k * x + lazy.offset
    """, CFG=AttrDict(k=3.0), lazy=lazy)
    assert "CFG=" in _fingerprint_function_best_effort(f)
    assert len(digest("subject", [f])) == 16


def test_the_best_effort_walk_folds_each_keyword_only_default():
    # Two functions whose keyword-only default is one of two intrinsics that one factory makes over different constants
    # get two texts. A keyword-only default with a text keeps the text that the dict of the defaults had.
    def make_scale(k):
        @intrinsic
        def scale(typingctx, x):
            def codegen(context, builder, sig, args):
                return builder.fmul(args[0], context.get_constant(float64, k))
            return float64(float64), codegen
        return scale

    texts = []
    for k in (2.0, 3.0):
        f = _make("""
            def f(x, *, sc):
                return sc(x)
        """)
        f.__kwdefaults__ = {"sc": make_scale(k)}
        texts.append(_fingerprint_function_best_effort(f))
    assert texts[0] != texts[1]
    g = _make("""
        def f(x, *, k=2.0, j=1):
            return x * k + j
    """)
    assert f"kwdefaults={_canon_value(g.__kwdefaults__, set())};" in _fingerprint_function_best_effort(g)


def _chain_of_intrinsics(top_constant, length=400):
    """Return a reader of the last of ``length`` intrinsics, each of whose definitions reads the one before it.

    The definition of the last one also holds ``top_constant``, so two chains that differ in it differ only at the end
    that the reader reads, far above the depth at which the walk reaches the recursion limit.
    """
    previous = None
    for i in range(length):
        ns = {"float64": float64, "previous": previous, "K": top_constant if i == length - 1 else 0.0}
        if previous is None:
            exec("def d(typingctx, x):\n    return float64(x), K\n", ns)  # nosec B102 - a fixed test snippet
        else:
            exec("def d(typingctx, x):\n    return float64(previous(x)[0]), K\n", ns)  # nosec B102 - a fixed test snippet
        previous = intrinsic(ns["d"])
    return _make("""
        def f(x):
            return deepest(x)
    """, deepest=previous)


def test_the_best_effort_walk_of_a_long_chain_of_intrinsics_keeps_the_text_above_the_cut():
    # Each definition in the chain reads the next intrinsic as a global, so the walk recurses through all of them. The
    # walk exceeds the recursion limit at a few hundred, and the intrinsic at which it does gets a placeholder. The walk
    # itself returns, the intrinsics above the cut keep their texts, and two chains that differ only at the reader's end
    # get two texts. digest returns as well.
    from numbox.utils.digest import digest

    texts = [_fingerprint_function_best_effort(_chain_of_intrinsics(k)) for k in (2.0, 3.0)]
    for text in texts:
        assert text.count("intrinsic-besteffort(") > 10, text[:300]
        assert "<opaque:_Intrinsic>" in text
    assert texts[0] != texts[1]
    assert len(digest("subject", [_chain_of_intrinsics(2.0)])) == 16


def test_an_intrinsic_of_numbox_keeps_its_caller_cacheable():
    # An intrinsic has no fingerprint, and monotonic_ns is one. numbox supplies it, so a caller that reaches it through
    # its module keeps its fingerprint, as a caller of array_data_p does. When a module of another package holds it in
    # an attribute, it is folded by its name.
    with pytest.raises(_Unfingerprintable):
        _canon_value(clock.monotonic_ns, set(), True)
    f = _make("""
        def f():
            return clock.monotonic_ns()
    """, clock=clock)
    assert "module_attrs" not in _fingerprint_function(f, set(), fold_named=True)

    helpers = types.ModuleType("helpers")
    helpers.now = clock.monotonic_ns
    g = _make("""
        def f():
            return helpers.now()
    """, helpers=helpers)
    assert _fingerprint_function(g, set(), fold_named=True).endswith(
        ";module_attrs=[helpers.now=named(numbox.utils.clock.monotonic_ns)])")


def test_a_proxy_function_whose_alias_is_retired_has_no_fingerprint():
    # A retired alias identifies nothing, so _canon_value walks the wrapper of the @proxy function instead. The wrapper
    # calls an @intrinsic whose definition function holds the alias and reads the function's signature, which has no
    # fingerprint. The walk must raise, and not fold an alias that names another body in another process.
    from numbox.core.bindings.sqlite.value import sqlite3_value_int64

    alias = sqlite3_value_int64._numbox_proxy_alias
    assert alias not in _ABSENT_ALIASES
    _ABSENT_ALIASES.add(alias)
    try:
        for fold_named in (False, True):
            with pytest.raises(_Unfingerprintable):
                _canon_value(sqlite3_value_int64, set(), fold_named)
    finally:
        _ABSENT_ALIASES.discard(alias)


def test_a_subarray_dtype_object_is_folded_by_its_elements_and_its_shape():
    # Every subarray dtype of one size has the str |V<itemsize>, and numba types np.dtype((np.float64, (2,))) and
    # np.dtype((np.int32, (4,))) as two nested arrays. Both get their own text, as a global and as a module attribute.
    two_f8, four_i4 = np.dtype((np.float64, (2,))), np.dtype((np.int32, (4,)))
    assert two_f8.str == four_i4.str
    assert _canon_value(two_f8, set()) != _canon_value(four_i4, set())
    assert _canon_value(two_f8, set()) == _canon_value(np.dtype((np.float64, (2,))), set())
    # The text holds both parts: one element type in two shapes, and one shape of two element types.
    assert _canon_value(two_f8, set()) != _canon_value(np.dtype((np.float64, (3,))), set())
    assert _canon_value(two_f8, set()) != _canon_value(np.dtype((np.int64, (2,))), set())
    # Two structured elements of one size with different fields give two texts as well.
    rec_a = np.dtype([("a", np.int32), ("b", np.float32)])
    rec_b = np.dtype([("a", np.float32), ("b", np.int32)])
    assert rec_a.str == rec_b.str
    assert _canon_value(np.dtype((rec_a, (2,))), set()) != _canon_value(np.dtype((rec_b, (2,))), set())
    helpers = types.ModuleType("helpers")
    f = _make("""
        def f(x):
            return helpers.DT
    """, helpers=helpers)
    texts = []
    for dt in (two_f8, four_i4):
        helpers.DT = dt
        texts.append(_fingerprint_function(f, set(), fold_named=True))
    assert texts[0] != texts[1]


def test_the_best_effort_text_of_an_intrinsic_holds_the_names_of_its_parameters():
    # numba binds a keyword call of an intrinsic by the names of its definition's parameters, so sub(a=x, b=y) computes
    # another thing when the definition names them (typingctx, b, a). The two definitions below have the same bytecode,
    # constants and names.
    texts = []
    for params in ("a, b", "b, a"):
        texts.append(_fingerprint_function_best_effort(_bare_reader(f"""
            def f(typingctx, {params}):
                return float64(float64, float64), None
        """)))
    assert texts[0] != texts[1]


def test_an_intrinsic_whose_definition_is_not_a_function_has_no_fingerprint():
    # numba accepts a callable object as the definition of an intrinsic. The object has no code to read, so the
    # intrinsic has no text, and the best-effort fingerprint of a function that reads it puts a placeholder there.
    class Definition:
        def __call__(self, typingctx, x):
            return numba.types.float64(numba.types.float64), None

    ident = intrinsic(Definition())
    with pytest.raises(_Unfingerprintable):
        _canon_value(ident, set())
    f = _make("""
        def f(x):
            return ident(x)
    """, ident=ident)
    assert "=<opaque:_Intrinsic>" in _fingerprint_function_best_effort(f)


def _make_bare_scale(k):
    """Return an ``@intrinsic`` over ``k`` whose definition function reads the numba type ``float64`` by name."""
    make = _make("""
        def f(k):
            @intrinsic
            def scale(typingctx, x):
                def codegen(context, builder, sig, args):
                    return builder.fmul(args[0], context.get_constant(float64, k))
                return float64(float64), codegen
            return scale
    """, intrinsic=intrinsic, float64=float64)
    return make(k)


def test_the_best_effort_fingerprint_walks_an_intrinsic_of_the_user():
    # An intrinsic has no fingerprint. numba's documentation writes one with numba types imported by name, which have
    # none either. The best-effort fingerprint walks its definition function with placeholders, so two intrinsics that
    # one factory makes over 2.0 and 3.0 still give a step that reads one of them two fingerprints.
    def make_step(scale):
        def step(x):
            return scale(x)
        return step

    with pytest.raises(_Unfingerprintable):
        _canon_value(_make_bare_scale(2.0), set())
    opaque = []
    texts = [_fingerprint_function_best_effort(make_step(_make_bare_scale(k)), opaque if k == 2.0 else None)
             for k in (2.0, 3.0, 2.0)]
    assert "scale=intrinsic-besteffort(" in texts[0]
    assert texts[0] != texts[1] and texts[0] == texts[2]
    # The values without a text are float64, inside the definition, and the intrinsics themselves, which
    # _opaque_values_match compares as other such values.
    assert {type(value).__name__ for value in opaque} == {"Float", "_Intrinsic"}

    # An intrinsic of numbox gets the placeholder, so the alias of a binding does not depend on numbox's code.
    from numbox.core.bindings.call import _call_lib_func

    reader = _make("""
        def f(x):
            return _call_lib_func("cos", (x,))
    """, _call_lib_func=_call_lib_func)
    opaque = []
    assert "_call_lib_func=<opaque:_Intrinsic>" in _fingerprint_function_best_effort(reader, opaque)
    assert opaque == [_call_lib_func]

    # The intrinsic that @proxy generates for the wrapper of a function of the user's holds the body's alias, so it
    # gets the placeholder as well.
    from numbox.core.proxy.proxy import proxy

    @proxy(float64(float64), jit_options={"cache": False})
    def plus_one(x):
        return x + 1.0

    wrapper_text = _fingerprint_function_best_effort(plus_one.py_func)
    assert "=<opaque:_Intrinsic>" in wrapper_text and "intrinsic-besteffort" not in wrapper_text

    # An intrinsic whose definition reads the intrinsic itself is walked once; the second time it is a reference.
    defn = _make("""
        def f(typingctx, x):
            return float64(x), SELF
    """, float64=float64)
    defn.__globals__["SELF"] = recursive = intrinsic(defn)
    text = _fingerprint_function_best_effort(make_step(recursive))
    assert text.count("intrinsic-besteffort(") == 1 and "SELF=intrinsic-ref(0)" in text


def _bare_reader(defn_src, decorate=intrinsic):
    """Return a function that calls an ``@intrinsic`` made from ``defn_src``, which reads ``float64`` by name."""
    defn = _make(defn_src, float64=float64)
    return _make("""
        def f(x):
            return op(x)
    """, op=decorate(defn))


def test_the_best_effort_text_folds_each_default_value():
    # A factory can bind the intrinsic as a default, as in "def step(x, sc=scale)". The defaults tuple then has no text,
    # so the walk folds each default on its own, and the two steps over 2.0 and 3.0 get two texts. A tuple of defaults
    # that all have a text gives the text of the tuple, as before.
    def make_step(scale):
        def step(x, sc=scale):
            return float64(sc(x))
        return step

    texts = [_fingerprint_function_best_effort(make_step(_make_bare_scale(k))) for k in (2.0, 3.0)]
    assert "defaults=tuple[intrinsic-besteffort(" in texts[0] and texts[0] != texts[1]
    plain = _make("""
        def f(x, k=2.0, name="a"):
            return float64(x * k)
    """, float64=float64)
    assert "defaults=tuple[2.0,'a'];" in _fingerprint_function_best_effort(plain)


def test_the_best_effort_text_of_an_intrinsic_holds_its_options():
    # prefer_literal changes how numba types a call of an intrinsic, so two intrinsics made from one definition with
    # and without it get two best-effort texts, and a callback that calls either gets a digest of its own.
    src = """
        def f(typingctx, x):
            return float64(float64), None
    """
    plain = _fingerprint_function_best_effort(_bare_reader(src))
    literal = _fingerprint_function_best_effort(_bare_reader(src, intrinsic(prefer_literal=True)))
    assert "prefer_literal':False" in plain and plain != literal


def test_the_best_effort_text_holds_the_names_that_a_nested_function_uses():
    # The codegen function of an intrinsic is a nested function. Two codegens that call builder.fadd and builder.fsub
    # have the same bytecode and constants and differ in their names, and numba compiles them to different code. A
    # lambda in a function without a fingerprint is folded the same way.
    texts = []
    for op in ("fadd", "fsub"):
        texts.append(_fingerprint_function_best_effort(_bare_reader(f"""
            def f(typingctx, x):
                def codegen(context, builder, sig, args):
                    return builder.{op}(args[0], args[0])
                return float64(float64), codegen
        """)))
    assert texts[0] != texts[1]
    lambdas = [_make(f"""
        def f(a):
            return float64((lambda: a.{attr})())
    """, float64=float64) for attr in ("x", "y")]
    assert _fingerprint_function_best_effort(lambdas[0]) != _fingerprint_function_best_effort(lambdas[1])


def test_the_best_effort_text_of_nested_code_holds_its_argument_counts_flags_and_constants():
    # Each pair of lambdas has the same bytecode, constants and names and differs in one part only: the flags (*a
    # against **a), the number of arguments, or the number of keyword-only arguments. numba binds a call of the two
    # differently. Two codegens that multiply by 2.0 and by 3.0 differ only in a constant of the nested code.
    for one, other in (("lambda *a: a", "lambda **a: a"), ("lambda a, b: a", "lambda a: a"),
                       ("lambda a, *, b: a", "lambda a: a")):
        texts = [_fingerprint_function_best_effort(_make(f"""
            def f(x):
                g = {lam}
                return float64(x)
        """, float64=float64)) for lam in (one, other)]
        assert texts[0] != texts[1], (one, other)
    literals = [_fingerprint_function_best_effort(_bare_reader(f"""
        def f(typingctx, x):
            def codegen(context, builder, sig, args):
                return builder.fmul(args[0], context.get_constant(float64, {literal}))
            return float64(float64), codegen
    """)) for literal in ("2.0", "3.0")]
    assert literals[0] != literals[1]


def test_two_nested_functions_that_read_different_parameters_of_their_enclosing_function_have_two_fingerprints():
    # The two lambdas below have the same bytecode, and so do the two codegens. The functions that define them have the
    # same bytecode on Python 3.10 as well, because 3.10 fills a cell from the argument of the same name. They differ
    # there only in which argument fills the cell. The defining functions have different bytecode on Python 3.11 and
    # later, so on those versions the test passes without that part of the text. The codegens read float64, which has no
    # fingerprint, so the test compares the weaker fingerprints of the two readers.
    lambdas = [_make(f"""
        def f(a, b):
            return (lambda: {name})()
    """) for name in ("a", "b")]
    assert _fingerprint_function(lambdas[0], set()) != _fingerprint_function(lambdas[1], set())
    defns = [_make(f"""
        def f(typingctx, a, b):
            def codegen(context, builder, sig, args):
                return context.get_constant(float64, {name}.literal_value)
            return float64(float64, float64), codegen
    """, float64=float64) for name in ("a", "b")]
    readers = [_make("""
        def f(x):
            return op(x, x)
    """, op=intrinsic(prefer_literal=True)(defn)) for defn in defns]
    assert _fingerprint_function_best_effort(readers[0]) != _fingerprint_function_best_effort(readers[1])


def test_two_functions_whose_nested_code_reads_swapped_parameters_have_two_fingerprints():
    # Python 3.10 fills a cell variable from the argument of the same name when a call starts, so the two functions
    # below have the same bytecode there, and their lambdas read the same names. f(2, 3) returns -1 for the first
    # function and 1 for the second. The fingerprint distinguishes them by the names of the parameters and by the
    # argument that fills each cell.
    funcs = [_make(f"""
        def f({params}):
            return (lambda: a - b)()
    """) for params in ("a, b", "b, a")]
    assert (funcs[0](2, 3), funcs[1](2, 3)) == (-1, 1)
    assert _fingerprint_function(funcs[0], set()) != _fingerprint_function(funcs[1], set())
    assert _fingerprint_function_best_effort(funcs[0]) != _fingerprint_function_best_effort(funcs[1])


def test_two_functions_whose_parameters_are_renamed_have_two_fingerprints():
    # Each pair below has the same bytecode on every Python version, and a call by keyword binds its two functions
    # differently. The names of the parameters, or the number of positional-only ones, are the only part of the text
    # that distinguishes the two functions of a pair.
    pairs = [
        ("def f(a, b):\n    return a - b\n", "def f(b, a):\n    return b - a\n", lambda g: g(a=2, b=3)),
        ("def f(*, a, b):\n    return a - b\n", "def f(*, b, a):\n    return b - a\n", lambda g: g(a=2, b=3)),
        ("def f(a, *b):\n    return a\n", "def f(b, *a):\n    return b\n", lambda g: g(a=1)),
        ("def f(a, **b):\n    return a\n", "def f(b, **a):\n    return b\n", lambda g: g(1, a=2)),
        ("def f(a, b):\n    return a - b\n", "def f(a, b, /):\n    return a - b\n", lambda g: g(a=2, b=3)),
    ]
    for one, other, call in pairs:
        funcs = [_make(one), _make(other)]
        outcomes = []
        for func in funcs:
            try:
                outcomes.append(call(func))
            except TypeError:
                outcomes.append("TypeError")
        assert outcomes[0] != outcomes[1], (one, other)
        assert funcs[0].__code__.co_code == funcs[1].__code__.co_code, (one, other)
        assert _fingerprint_function(funcs[0], set()) != _fingerprint_function(funcs[1], set()), (one, other)
        assert _fingerprint_function_best_effort(funcs[0]) != _fingerprint_function_best_effort(funcs[1]), (one, other)


def test_a_renamed_variable_of_a_dispatcher_declared_with_locals_changes_the_fingerprint():
    # numba gives the type of a locals entry to the variable of that name. After a rename to y_, y_ has no declared
    # type, and numba types it as int64. A caller compiled before the rename therefore computes with int8, and one
    # compiled after it computes with int64. The helpers of each pair have the same bytecode and the same locals. The
    # names of their variables are the only part of the text that distinguishes the two callers. A lambda reads the
    # variable in the second pair, so there the variable is a cell variable.
    for src in ("""
        def f(v):
            {name} = v
            return {name}
    """, """
        def f(v):
            {name} = v
            return (lambda: {name})()
    """):
        helpers = [njit(locals={"x": numba.int8})(_make(src.format(name=name))) for name in ("x", "y_")]
        assert helpers[0].py_func.__code__.co_code == helpers[1].py_func.__code__.co_code
        callers = [_make("""
            def f(v):
                return helper(v)
        """, helper=helper) for helper in helpers]
        texts = [_fingerprint_function(caller, set(), fold_named=True) for caller in callers]
        assert texts[0] != texts[1]
        assert _fingerprint_function_best_effort(callers[0]) != _fingerprint_function_best_effort(callers[1])


def test_the_text_of_a_dispatcher_declared_with_locals_is_the_same_before_and_after_it_compiles():
    # numba's SSA pass adds names such as acc.1 to the helper's own locals when it compiles the loop below. The text
    # omits those names, so the alias or the anchor that a caller gets does not depend on whether the helper ran earlier
    # in the process.
    helper = njit(locals={"acc": float64})(_make("""
        def f(n):
            acc = 0.0
            for i in range(n):
                acc += i
            return acc
    """))
    reader = _make("""
        def f(x):
            return helper(x)
    """, helper=helper)
    before = (_fingerprint_function(reader, set(), fold_named=True), _fingerprint_function_best_effort(reader))
    assert helper(3) == 3.0
    assert set(helper.locals) != {"acc"}
    assert (_fingerprint_function(reader, set(), fold_named=True), _fingerprint_function_best_effort(reader)) == before


def test_a_dispatcher_with_a_declared_type_without_a_text_keeps_its_text_in_the_weaker_fingerprint():
    # A jitclass instance type has no text that is the same in every process, so the declared types of the helpers below
    # have none either. The weaker fingerprint then folds each helper by its Python function and its options, and the
    # two helpers, which multiply by 2.0 and by 3.0, still produce two distinct texts.
    from numba.experimental import jitclass

    @jitclass([("v", float64)])
    class Box:
        def __init__(self, v):
            self.v = v

    helpers = [njit(locals={"b": Box.class_type.instance_type})(_make(f"""
        def f(v):
            return v * {k}
    """)) for k in ("2.0", "3.0")]
    readers = [_make("""
        def f(x):
            return helper(x)
    """, helper=helper) for helper in helpers]
    texts = [_fingerprint_function_best_effort(reader) for reader in readers]
    assert "<opaque:" not in texts[0] and texts[0] != texts[1]


def test_a_reference_in_the_best_effort_text_names_the_intrinsic_that_it_stands_for():
    # a(x) + b(x) + c(x) computes 7 x with c = a and 8 x with c = b. The third intrinsic is a reference in both, and its
    # number is the only part of the text that tells the two apart.
    two, three = _make_bare_scale(2.0), _make_bare_scale(3.0)
    src = """
        def f(x):
            return a(x) + b(x) + c(x)
    """
    texts = [_fingerprint_function_best_effort(_make(src, a=two, b=three, c=c)) for c in (two, three)]
    assert "c=intrinsic-ref(0)" in texts[0] and "c=intrinsic-ref(1)" in texts[1]


def test_the_best_effort_walk_enters_the_definition_of_each_intrinsic_of_the_user_once(monkeypatch):
    # Six intrinsics whose definitions read all six would make a walk that follows every path enter 1957 definitions.
    # The walk folds an intrinsic that it has met as a reference, so it enters each definition once and holds each text
    # once.
    names = [f"I{i}" for i in range(6)]
    ns = {"float64": float64}
    exec("".join(f"def d{i}(typingctx, x):\n    return float64(x), ({', '.join(names)},)\n"
                 for i in range(6)), ns)  # nosec B102 - a fixed test snippet
    for i, name in enumerate(names):
        ns[name] = intrinsic(ns[f"d{i}"])
    reader = _make("""
        def f(x):
            return (I0, I1, I2, I3, I4, I5)
    """, **{name: ns[name] for name in names})

    entered = collections.Counter()
    original = fingerprint._fingerprint_function_best_effort

    def counting(func, opaque=None, walked=None, **options):
        entered[func.__name__] += 1
        return original(func, opaque, walked, **options)

    monkeypatch.setattr(fingerprint, "_fingerprint_function_best_effort", counting)
    text = counting(reader)
    assert entered == collections.Counter({"f": 1, **{f"d{i}": 1 for i in range(6)}})
    assert text.count("intrinsic-besteffort(") == 6 and "I0=intrinsic-ref(0)" in text


def test_the_definition_of_an_intrinsic_of_numba_or_numbox_is_never_walked(monkeypatch):
    # 167 of numbox's 173 bindings read _call_lib_func, whose definition takes about a millisecond to walk. An intrinsic
    # has no fingerprint, so neither the strict nor the best-effort fingerprint walks the definition of one of numba or
    # numbox: the strict one raises at once and the best-effort one puts the placeholder in its place.
    from numba.experimental import structref

    from numbox.core.bindings.call import _call_lib_func

    walked = []
    strict, best_effort = fingerprint._fingerprint_function, fingerprint._fingerprint_function_best_effort

    def counting_strict(func, seen, fold_named=False):
        walked.append(func)
        return strict(func, seen, fold_named)

    def counting_best_effort(func, opaque=None, walked_intrinsics=None):
        walked.append(func)
        return best_effort(func, opaque, walked_intrinsics)

    monkeypatch.setattr(fingerprint, "_fingerprint_function", counting_strict)
    monkeypatch.setattr(fingerprint, "_fingerprint_function_best_effort", counting_best_effort)
    reader = _make("""
        def f(x):
            return _call_lib_func("cos", (x,)) + new(x)
    """, _call_lib_func=_call_lib_func, new=structref.new)
    for value in (_call_lib_func, structref.new):
        with pytest.raises(_Unfingerprintable):
            _canon_value(value, set(), True)
    text = fingerprint._fingerprint_function_best_effort(reader)
    assert "_call_lib_func=<opaque:_Intrinsic>" in text and "new=<opaque:_Intrinsic>" in text
    assert _call_lib_func._defn not in walked and structref.new._defn not in walked


def test_for_an_alias_a_function_that_reads_a_value_without_a_text_directly_on_a_module_has_no_fingerprint(
        monkeypatch):
    """For an alias, a function has no fingerprint if it reads a value without a text as ``helpers.op``.

    The values are a class of the user's own that is not an enum, a named tuple class, and a function of the standard
    library that no module holds under its own name. numba compiles such a value into code that reads it. ``@proxy`` and
    ``cres`` compare the values of two bodies with one alias, so the fingerprint for an alias, which they compute with
    ``_FOLD_NAMED_FOR_ALIAS``, does not leave such a value out. The caller then computes the weaker fingerprint, which
    records the value. A tuple that holds a numba type has a text with ``_FOLD_NAMED_FOR_ALIAS``.

    The walk leaves a class of the user's own out in every other mode, and the function keeps its fingerprint. A struct
    method, a formula or a derive that reads such a class through a module therefore stays cached. The function of the
    standard library is different. numba compiles a call of such a function by its identity, so the function that reads
    it directly has no fingerprint with ``fold_named=True`` either. For
    an alias, the walk also leaves a value out if the code uses the attribute's name only on another object. It does not
    detect that the code reads the value there. The rule is the same for a module of the standard library.
    ``ctypes.c_double`` has a metaclass of its own, so it has no name, and a program can assign another class to the
    attribute. The weaker fingerprint records the class, so two bodies that differ only in that class do not match.
    """
    class Mine:
        pass

    unnamed = types.FunctionType(heapq.nlargest.__code__, heapq.nlargest.__globals__)
    assert unnamed.__module__ == "heapq" and _named_value_text(unnamed) is None
    with pytest.raises(_Unfingerprintable):
        _canon_value(unnamed, set(), True)

    helpers = types.ModuleType("helpers")
    helpers.SCALE = 2.0
    direct = _make("def f(x):\n    return helpers.op(x)\n", helpers=helpers)
    by_name_only = _make("def f(x, other):\n    return helpers.SCALE * other.op(x)\n", helpers=helpers)
    for op in (Mine, collections.namedtuple("Pair", "a b"), unnamed):
        helpers.op = op
        with pytest.raises(_Unfingerprintable):
            _fingerprint_function(direct, set(), _FOLD_NAMED_FOR_ALIAS)
        for fold_named in (True, _FOLD_NAMED_FOR_ALIAS):
            assert ";module_attrs=[helpers.SCALE=2.0]" in _fingerprint_function(by_name_only, set(), fold_named)
        assert "module_attrs" not in _fingerprint_function(direct, set())
        if op is not unnamed:
            assert "module_attrs" not in _fingerprint_function(direct, set(), True)
        else:
            with pytest.raises(_Unfingerprintable):
                _fingerprint_function(direct, set(), True)

    helpers.op = (float64, 1)
    assert "module_attrs" not in _fingerprint_function(direct, set(), True)
    held = _hashed(f"tuple[{_canon_value(float64, set(), _FOLD_NAMED_FOR_ALIAS)},1]")
    assert held.startswith("sha256(")
    assert f";module_attrs=[helpers.op={held}]" in _fingerprint_function(direct, set(), _FOLD_NAMED_FOR_ALIAS)

    supplied = _make("def f(x):\n    return ctypes.c_double\n", ctypes=ctypes)
    supplied_by_name_only = _make("def f(x, other):\n    return ctypes.pythonapi, other.c_double\n", ctypes=ctypes)
    assert _named_value_text(ctypes.c_double) is None
    with pytest.raises(_Unfingerprintable):
        _fingerprint_function(supplied, set(), _FOLD_NAMED_FOR_ALIAS)
    opaque = []
    weaker = _fingerprint_function_best_effort(supplied, opaque, fold_module_attrs=True, for_alias=True)
    assert ";module_attrs=[ctypes.c_double=<opaque:PyCSimpleType>]" in weaker and opaque == [ctypes.c_double]
    assert "module_attrs" not in _fingerprint_function(supplied, set(), True)
    assert "ctypes.c_double" not in _fingerprint_function_best_effort(
        supplied_by_name_only, [], fold_module_attrs=True, for_alias=True)
    monkeypatch.setattr(ctypes, "c_double", ctypes.c_float)
    after = []
    assert _fingerprint_function_best_effort(supplied, after, fold_module_attrs=True, for_alias=True) == weaker
    assert after == [ctypes.c_float] and not _opaque_values_match(opaque, after)


def test_the_weaker_fingerprint_holds_what_it_can_of_a_module_attribute_without_a_full_fingerprint(monkeypatch):
    """The weaker fingerprint keeps every module attribute of a function that ``fold_named=True`` raises for.

    ``digest`` computes it with ``fold_module_attrs`` for a callback without a full fingerprint. The walk enters a
    function without a text that an attribute holds, as it enters the callback. ``helpers.piped`` was declared with a
    pipeline that is not a class, and ``helpers.step`` calls a numba type by a bare name. The text holds the body of
    each, and an edit to the body changes it. The same holds for a tuple that holds such a function. The numba type that
    ``helpers.step`` reads gets the name of its type, and so does a numba type that names an object of the process by
    its address. The walk enters the definition of an ``@intrinsic`` of the user's. Each of these holds whether the code
    reads the attribute directly or after it has stored the module in a local variable. The text also holds the builtin
    function in ``helpers.op``, the data in ``helpers.SCALE``, and the name of the type of the value that ``math.sin``
    holds after a program has exchanged ``math.sin`` and ``math.cos``.
    """
    helpers = types.ModuleType("helpers")
    helpers.op, helpers.SCALE, helpers.T = math.tan, 2.0, deferred_type()

    def weaker(source):
        f = _make(f"def f(x):\n{source}", helpers=helpers, math=math)
        with pytest.raises(_Unfingerprintable):
            _fingerprint_function(f, set(), True)
        return _fingerprint_function_best_effort(f, fold_module_attrs=True)

    def attrs(source):
        return weaker(source).partition(";module_attrs=[")[2]

    reads = {"directly": "    return helpers.{}(x)\n",
             "through a local variable": "    m = helpers\n    return m.{}(x)\n"}
    for how, read in reads.items():
        texts = {}
        for constant in (1.0, 2.0):
            body = _make(f"def f(x):\n    return x + {constant}\n")
            helpers.piped = njit(pipeline_class=functools.partial(Compiler))(body)
            helpers.OPS = (helpers.piped,)
            helpers.step = njit(_make(f"def f(x):\n    return {constant} * float64(x)\n", float64=float64))
            helpers.scale = _make_scale(constant)
            for name in ("piped", "OPS", "step", "scale"):
                source = read.format(name).replace("OPS(x)", "OPS[0](x)")
                texts.setdefault(name, []).append(attrs(source))
        for name, start in (("piped", "dispatcher-besteffort("), ("OPS", "tuple[dispatcher-besteffort("),
                            ("step", "dispatcher-besteffort("), ("scale", "intrinsic-besteffort(")):
            assert texts[name][0].startswith(f"helpers.{name}={start}") and texts[name][0] != texts[name][1], (how, name)
        assert "globals=[float64=<opaque:Float>]" in texts["step"][0], how
        assert attrs(read.format("T")) == "helpers.T=<opaque:DeferredType>])", how

    beside = "    return helpers.step(x) * helpers.SCALE + helpers.op(x) + math.sin(x)\n"
    assert attrs(beside).startswith("helpers.SCALE=2.0;helpers.op=builtin(math.tan);helpers.step=dispatcher-besteffort(")
    helpers.op = math.atan
    assert ";helpers.op=builtin(math.atan);" in weaker(beside)
    sin, cos = math.sin, math.cos
    with monkeypatch.context() as patched:
        patched.setattr(math, "sin", cos)
        patched.setattr(math, "cos", sin)
        exchanged = weaker(beside)
    assert ";helpers.step=dispatcher-besteffort(" in exchanged
    assert exchanged.endswith(";math.sin=<opaque:builtin_function_or_method>])")


def test_the_weaker_fingerprint_holds_a_placeholder_for_a_class_that_a_function_reads_directly_on_a_module():
    """With ``for_alias``, a class of the user's own that ``helpers.K`` holds gets a placeholder.

    The class is also appended to ``opaque``. ``@proxy`` compares the values in ``opaque`` to distinguish a second body
    from the same body registered twice. Two bodies that differ only in the class have equal fingerprints. If the class
    were left out, their lists would be equal too, and ``@proxy`` would give both bodies one name. The same holds for
    the class that a submodule holds. A class whose name the code uses only on another object gets no placeholder.
    Without ``for_alias``, the class is left out, as it is in the fingerprint of a struct method.
    """
    left, right = collections.namedtuple("Left", "a b"), collections.namedtuple("Right", "b a")
    helpers = types.ModuleType("helpers")
    helpers.sub = types.ModuleType("helpers.sub")
    f = _make("def f(x):\n    return helpers.K(x, x).a + helpers.sub.K(x, x).a\n", helpers=helpers)
    by_name_only = _make("def f(x, other):\n    return helpers.sub.SCALE * other.K(x)\n", helpers=helpers)
    helpers.sub.SCALE = 2.0
    texts = []
    for first, second in ((left, right), (right, left)):
        helpers.K, helpers.sub.K = first, second
        opaque = []
        texts.append(_fingerprint_function_best_effort(f, opaque, fold_module_attrs=True, for_alias=True))
        assert opaque == [first, second]
        for reader, options in ((by_name_only, {"for_alias": True}), (f, {})):
            opaque = []
            assert "<opaque" not in _fingerprint_function_best_effort(reader, opaque, fold_module_attrs=True, **options)
            assert opaque == []
    assert texts[0] == texts[1]
    assert ";module_attrs=[helpers.K=<opaque:type>;helpers.sub.K=<opaque:type>]" in texts[0]
    assert "module_attrs" not in _fingerprint_function_best_effort(f, [])


def test_for_an_alias_the_weaker_fingerprint_walks_a_helper_without_a_text():
    """With ``for_alias``, a helper without a text is walked as the function itself is, and gets no placeholder.

    The helper reads ``math.sin`` and a class of the user's own, each by a bare name, and a second class as
    ``helpers.K``. The text of the body holds ``math.sin``, so two bodies whose helpers differ only in that function
    have two texts. ``opaque`` holds the two classes and not the helper. Two bodies whose helpers are different objects
    with the same code and the same classes therefore match, as the two bodies of a reloaded module do. The helper is a
    plain function, a jitted function, an element of a tuple, of a list or of a dict, a ``@vectorize`` function or a
    ``cres`` function. Without ``fold_module_attrs`` and ``for_alias``, the helper gets one placeholder, and the helper
    itself is appended to ``opaque``.

    The text of a jitted helper also holds the helper's options and the signatures that it was declared with. A set or a
    frozen set that holds a helper gets one placeholder, because a set has no order that is the same in every process. A
    helper that the body reaches through a module, as in ``tools.step(x)`` or ``tools.TABLE[0](x)``, is walked in the
    same way.
    """
    from numbox.utils.highlevel import cres

    pair = collections.namedtuple("Pair", "a b")
    helpers = types.ModuleType("helpers")
    helpers.K = collections.namedtuple("Other", "a b")

    def bodies(op):
        plain = _make("def f(x):\n    return P(OP(x), x).a + helpers.K(x, x).a\n", OP=op, P=pair, helpers=helpers)
        return [
            _make("def f(x):\n    return helper(x)\n", helper=plain),
            _make("def f(x):\n    return helper(x)\n", helper=njit(plain)),
            _make("def f(x):\n    return TABLE[0](x)\n", TABLE=(njit(plain),)),
            _make("def f(x):\n    return TABLE[0](x)\n", TABLE=[njit(plain)]),
            _make("def f(x):\n    return TABLE['step'](x)\n", TABLE={"step": njit(plain)}),
            _make("def f(x):\n    return helper(x)\n", helper=vectorize(plain)),
            _make("def f(x):\n    return helper(x)\n", helper=cres(float64(float64))(plain)),
        ]

    for one, again, other in zip(bodies(math.sin), bodies(math.sin), bodies(math.cos)):
        texts, left_out = [], []
        for body in (one, again, other):
            opaque = []
            texts.append(_fingerprint_function_best_effort(body, opaque, fold_module_attrs=True, for_alias=True))
            left_out.append(opaque)
        assert "OP=builtin(math.sin)" in texts[0] and "helpers.K=<opaque:type>" in texts[0]
        assert texts[0] == texts[1] != texts[2]
        assert left_out == [[pair, helpers.K]] * 3
        assert _opaque_values_match(left_out[0], left_out[1])

        opaque = []
        weaker = _fingerprint_function_best_effort(one, opaque)
        assert "builtin(math.sin)" not in weaker and len(opaque) == 1 and opaque[0] is not pair

    def text_of(helper):
        body = _make("def f(x):\n    return helper(x)\n", helper=helper)
        return _fingerprint_function_best_effort(body, [], fold_module_attrs=True, for_alias=True)

    plain = _make("def f(x):\n    return P(x, x).a\n", P=pair)
    texts = [text_of(njit(plain)), text_of(njit(fastmath=True)(plain)), text_of(njit(float64(float64))(plain))]
    assert len(set(texts)) == 3 and "signatures=[" in texts[2]

    for table in ({njit(plain)}, frozenset([njit(plain)])):
        opaque = []
        body = _make("def f(x):\n    return len(TABLE) + x\n", TABLE=table)
        text = _fingerprint_function_best_effort(body, opaque, fold_module_attrs=True, for_alias=True)
        assert f"TABLE=<opaque:{type(table).__name__}>" in text and len(opaque) == 1 and opaque[0] is table

    def through_a_module(op):
        tools = types.ModuleType("tools")
        tools.step = njit(_make("def f(x):\n    return P(OP(x), x).a\n", OP=op, P=pair))
        tools.TABLE = (tools.step,)
        return [_make(source, tools=tools) for source in (
            "def f(x):\n    return tools.step(x)\n", "def f(x):\n    return tools.TABLE[0](x)\n")]

    for one, other in zip(through_a_module(math.sin), through_a_module(math.cos)):
        opaque = []
        texts = [_fingerprint_function_best_effort(body, opaque, fold_module_attrs=True, for_alias=True)
                 for body in (one, other)]
        assert "OP=builtin(math.sin)" in texts[0] and texts[0] != texts[1] and opaque == [pair, pair]


def test_for_an_alias_the_weaker_fingerprint_ends_the_walk_of_two_helpers_that_call_each_other():
    """Two helpers without a text that call each other are each walked once.

    The helper that the walk meets again has the number of its first meeting in place of its body. ``opaque`` holds
    the class that the first helper reads once.
    """
    pair = collections.namedtuple("Pair", "a b")
    ns = {"P": pair}
    exec("def a(x):\n    return b(x) if x > 0 else P(x, x).a\n\n\ndef b(x):\n    return a(x - 1.0)\n", ns)  # nosec B102
    body = _make("def f(x):\n    return helper(x)\n", helper=ns["a"])
    opaque = []
    text = _fingerprint_function_best_effort(body, opaque, fold_module_attrs=True, for_alias=True)
    assert "function-besteffort(ref(0))" in text and text.count("function-besteffort(") == 3
    assert opaque == [pair]


def test_for_an_alias_a_plain_helper_is_described_by_its_registration():
    """The text of a plain helper holds the options of ``@register_jitable``, or numbox compares the helper.

    numba compiles a call of a plain function with the options that ``@register_jitable`` was given. The text holds
    them, so two helpers with the same code and the same options match, and ``opaque`` does not hold the helper. A
    helper with an ``@overload`` of the user's own is appended to ``opaque`` after the class that it reads, because no
    text describes the implementation. Two bodies with two such helpers do not match. The helper is appended at every
    meeting. It is therefore also appended where the walk met its code before, as the Python function of a jitted
    helper.
    """
    from numba.extending import overload, register_jitable

    pair = collections.namedtuple("Pair", "a b")
    source = "def f(x):\n    return 1.0 / P(x, x).a\n"

    def text_of(helper, calls="helper(x)"):
        body = _make(f"def f(x):\n    return {calls}\n", helper=helper, again=helper)
        opaque = []
        return _fingerprint_function_best_effort(body, opaque, fold_module_attrs=True, for_alias=True), opaque

    plain = text_of(_make(source, P=pair))
    assert plain == text_of(register_jitable(_make(source, P=pair))) and plain[1] == [pair]
    assert ";jitable=" not in plain[0] and ";inline=" not in plain[0]
    numpy_model = text_of(register_jitable(error_model="numpy")(_make(source, P=pair)))
    inlined = text_of(register_jitable(inline="always")(_make(source, P=pair)))
    assert ";jitable=dict['error_model':'numpy'])" in numpy_model[0] and ";inline=always)" in inlined[0]
    typed = text_of(register_jitable(locals={"x": float32})(_make(source, P=pair)))
    retyped = text_of(register_jitable(locals={"x": float64})(_make(source, P=pair)))
    assert ";locals=[x:" in typed[0] and typed[0] != retyped[0]
    assert numpy_model[1] == inlined[1] == typed[1] == [pair]

    def stub():
        function = _make(source, P=pair)
        overload(function)(lambda x: lambda x: x)
        return function

    first, second = stub(), stub()
    (one, left_out), (other, also_left_out) = text_of(first), text_of(second)
    assert one == other == plain[0] and left_out == [pair, first] and also_left_out == [pair, second]
    assert not _opaque_values_match(left_out, also_left_out)
    assert text_of(first, "again(x) + helper(x)")[1] == [pair, first, first]
    jitted_first = _make("def f(x):\n    return a_jitted(x) + helper(x)\n", a_jitted=njit(first), helper=first)
    opaque = []
    text = _fingerprint_function_best_effort(jitted_first, opaque, fold_module_attrs=True, for_alias=True)
    assert opaque == [pair, first] and "function-besteffort(ref(0))" in text
    registered_twice = register_jitable(error_model="numpy")(_make(source, P=pair))
    overload(registered_twice)(lambda x: lambda x: x)
    assert text_of(registered_twice) == (plain[0], [pair, registered_twice])


def test_for_an_alias_a_helper_keeps_what_numba_compiled_it_with_where_the_walk_meets_its_function_again():
    """A jitted helper without a text has the options and the types that it was declared with in its text.

    Each variant below compiles one Python function to different code: a declared signature, an option, ``locals``,
    and a ``cres`` function with another signature, option or ``locals``. The texts of the variants all differ where
    the body calls one helper. They also all differ where the body first calls another helper over the same Python
    function. The walk then gives the second helper a number in place of the body of the function, and the text keeps
    the rest.

    The number names the Python function. Two bodies that differ only in which of two helpers a third name holds have
    two texts, although the two helpers have the same code and the bodies leave out the same classes.

    A helper that was declared with a type without a text, such as a deferred type, is appended to ``opaque``. So is a
    helper that compiles with a pipeline that is not a class. Two bodies whose helpers differ only in such a type or
    in such a pipeline have one text, and their values in ``opaque`` do not match.
    """
    import functools

    from numbox.utils.highlevel import cres

    def step(pair):
        return _make("def f(x):\n    t = x\n    return P(t, x).a\n", P=pair)

    def text_of(*helpers):
        names = [f"h{i}" for i in range(len(helpers))]
        source = "def f(x):\n    return " + " + ".join(f"{name}(x)" for name in names) + "\n"
        body = _make(source, **dict(zip(names, helpers)))
        opaque = []
        return _fingerprint_function_best_effort(body, opaque, fold_module_attrs=True, for_alias=True), opaque

    variants = [
        njit, njit(float32(float32)), njit(float64(float64)), njit(error_model="numpy"), njit(locals={"t": float32}),
        njit(pipeline_class=type("Own", (Compiler,), {})),
        cres(float32(float32)), cres(float64(float64)), cres(float64(float64), error_model="numpy"),
        cres(float64(float64), locals={"t": float32}),
    ]
    plain = step(collections.namedtuple("Pair", "a b"))
    alone = [text_of(variant(plain))[0] for variant in variants]
    again = [text_of(njit(plain), variant(plain))[0] for variant in variants]
    assert len(set(alone)) == len(variants) and len(set(again)) == len(variants)
    assert all(text.count("-besteffort(ref(0)") == 1 for text in again)

    first, second = (njit(step(collections.namedtuple("Pair", "a b"))) for _ in range(2))
    (one, left_out), (other, also_left_out) = text_of(first, second, first), text_of(first, second, second)
    assert "dispatcher-besteffort(ref(0);" in one and "dispatcher-besteffort(ref(1);" in other
    assert _opaque_values_match(left_out, also_left_out) and one != other

    pair = collections.namedtuple("Pair", "a b")
    for variant in (lambda: njit(locals={"t": deferred_type()}), lambda: njit(pipeline_class=functools.partial(Compiler))):
        helpers = [variant()(step(pair)) for _ in range(2)]
        (one, left_out), (other, also_left_out) = text_of(helpers[0]), text_of(helpers[1])
        assert one == other and left_out == [pair, helpers[0]] and also_left_out == [pair, helpers[1]]
        assert not _opaque_values_match(left_out, also_left_out)


def test_for_an_alias_a_helper_that_the_definition_of_an_intrinsic_reads_first_keeps_its_module_attributes():
    """A helper without a text is walked with the module attributes that it reads wherever the walk meets it first.

    The body calls an intrinsic and a helper, and the definition of the intrinsic reads the same helper. The walk
    reaches the helper in the definition first, and it folds ``cfg.K`` for the helper there. Two bodies whose helpers
    differ only in ``cfg.K`` have two texts.
    """
    pair = collections.namedtuple("Pair", "a b")

    def body(scale):
        cfg = types.ModuleType("cfg")
        cfg.K = scale
        helper = njit(_make("def f(x):\n    return P(x, x).a * cfg.K\n", P=pair, cfg=cfg))
        ns = {"helper": helper}
        exec("def d(typingctx, x):\n    return helper.nopython_signatures[0], None\n", ns)  # nosec B102
        return _make("def f(x):\n    return a_first(x) + helper(x)\n", a_first=intrinsic(ns["d"]), helper=helper)

    texts = [_fingerprint_function_best_effort(body(k), [], fold_module_attrs=True, for_alias=True) for k in (2.0, 3.0)]
    assert "cfg.K=2.0" in texts[0] and "dispatcher-besteffort(ref(" in texts[0] and texts[0] != texts[1]


@pytest.mark.parametrize("for_alias", [False, True])
def test_the_weaker_fingerprint_folds_the_module_attributes_that_the_definition_of_an_intrinsic_reads(for_alias):
    """With ``fold_module_attrs``, the text of an ``@intrinsic`` holds the module attributes that its definition reads.

    The definition reads ``cfg.K`` when numba compiles a caller of the intrinsic, so two callers that numba compiles
    with two values of ``cfg.K`` run different code. ``digest`` passes ``fold_module_attrs``, and ``@proxy`` and
    ``cres`` pass ``for_alias`` as well. Without ``fold_module_attrs``, the text leaves the attribute out, as it does
    for an attribute that the function itself reads.
    """
    cfg = types.ModuleType("cfg")
    ns = {"cfg": cfg}
    exec("def d(typingctx, x):\n"  # nosec B102 - a fixed test snippet
         "    def codegen(context, builder, sig, args):\n"
         "        return context.get_constant(sig.return_type, cfg.K)\n"
         "    return x(x), codegen\n", ns)
    body = _make("def f(x):\n    return scale(x)\n", scale=intrinsic(ns["d"]))
    texts = []
    for value in (2.0, 3.0):
        cfg.K = value
        texts.append(_fingerprint_function_best_effort(body, [], fold_module_attrs=True, for_alias=for_alias))
    assert "cfg.K=2.0" in texts[0] and "cfg.K=3.0" in texts[1]
    assert "cfg.K" not in _fingerprint_function_best_effort(body, [], for_alias=for_alias)


def test_for_an_alias_a_chain_of_helpers_deeper_than_the_recursion_limit_ends_in_a_placeholder():
    """The walk of a chain of several hundred helpers without a text returns, as the walk of a chain of intrinsics does.

    Each helper calls the next, and the last one reads a class of the user's own, so no helper has a text. The helper
    at which the walk exceeds the recursion limit gets the placeholder of its type and is appended to ``opaque``. The
    walk can also fail at that depth for another value that the helper reads. That value then gets a placeholder too.
    """
    ns = {"P": collections.namedtuple("Pair", "a b")}
    source = "".join(f"def h{i}(x):\n    return h{i + 1}(x)\n\n\n" for i in range(400))
    exec(source + "def h400(x):\n    return P(x, x).a\n", ns)  # nosec B102 - a fixed test snippet
    body = _make("def f(x):\n    return helper(x)\n", helper=ns["h0"])
    opaque = []
    text = _fingerprint_function_best_effort(body, opaque, fold_module_attrs=True, for_alias=True)
    assert text.count("function-besteffort(") > 10 and "<opaque:function>" in text
    assert [value.__name__ for value in opaque if type(value) is types.FunctionType][0].startswith("h")


_LINKED_PAIR = collections.namedtuple("Pair", "a b")


def _linked(kind, op, offset=0.0, rows=None):
    """Return a ``@guvectorize`` function, a ``@stencil`` function or a jitclass whose code calls ``op``.

    The code also reads a named tuple class, which has no text, and adds ``offset``. The jitclass calls ``op`` in a
    static method and reads the class in a method, so a walk that enters only its first function does not reach ``op``.
    ``rows`` replaces the Python function of the ``@guvectorize`` function.
    """
    from numba.experimental import jitclass

    names = {"OP": op, "P": _LINKED_PAIR}
    if kind == "guvectorize":
        return guvectorize("(n)->(n)")(rows or _make(f"def f(x, out):\n    out[0] = P(OP(x[0]), x[0]).a + {offset}\n",
                                                     **names))
    if kind == "stencil":
        return stencil(_make(f"def f(a):\n    return P(OP(a[0]), a[0]).a + {offset}\n", **names))
    exec(textwrap.dedent(f"""
        class Op:
            def __init__(self):
                pass

            def apply(self, x):
                return P(x, x).a

            @staticmethod
            def static(x):
                return OP(x) + {offset}
    """), names)  # nosec B102 - a fixed test snippet
    return jitclass([])(names["Op"])


def test_for_a_digest_the_weaker_fingerprint_walks_a_helper_without_a_text():
    """With ``fold_module_attrs`` alone, as ``digest`` passes it, a helper without a text is walked as the callback is.

    The helper calls a numba type by a bare name, so it has no text. It also calls ``helpers.op``. The text of the
    callback holds the body of the helper and the builtin function in ``helpers.op``, so it changes with each of them.
    The helper is a plain function, a jitted function, a ``@vectorize`` function or a ``cres`` function. The callback
    reads a jitted helper by a bare name, in a tuple, as a module attribute, or in a tuple that a module holds. numba
    compiles a callback that reads the helper in each of these places, so the weaker fingerprint enters each of them.
    Two builds of one source have one text.
    """
    from numbox.utils.highlevel import cres

    helpers, tools = types.ModuleType("helpers"), types.ModuleType("tools")
    call = "def f(x):\n    return helper(x)\n"

    def texts(constant, op):
        helpers.op = op
        plain = _make(f"def f(x):\n    return float64(x) * {constant} + helpers.op(x)\n", float64=float64,
                      helpers=helpers)
        jitted = njit(plain)
        tools.step, tools.TABLE = jitted, (jitted,)
        bodies = {
            "a plain function": _make(call, helper=plain),
            "a jitted function": _make(call, helper=jitted),
            "a @vectorize function": _make(call, helper=vectorize(plain)),
            "a cres function": _make(call, helper=cres(float64(float64))(plain)),
            "a tuple": _make("def f(x):\n    return TABLE[0](x)\n", TABLE=(jitted,)),
            "a module attribute": _make("def f(x):\n    return tools.step(x)\n", tools=tools),
            "a tuple on a module": _make("def f(x):\n    return tools.TABLE[0](x)\n", tools=tools),
        }
        return {how: _fingerprint_function_best_effort(body, fold_module_attrs=True) for how, body in bodies.items()}

    first, again = texts(1.0, math.tan), texts(1.0, math.tan)
    edited, other = texts(2.0, math.tan), texts(1.0, math.atan)
    for how, text in first.items():
        assert "helpers.op=builtin(math.tan)" in text and "float64=<opaque:Float>" in text, how
        assert "<opaque:CPUDispatcher>" not in text and "<opaque:function>" not in text, how
        assert text == again[how] and text != edited[how] and text != other[how], how


def test_the_weaker_fingerprint_gives_a_set_and_a_dict_that_it_cannot_sort_one_placeholder():
    """A set, a frozen set and a dict whose keys the walk cannot sort get the name of their type.

    Each of them holds a helper without a text. A set has no order that is the same in every process, so the weaker
    fingerprint does not enter one, for a digest and for an alias alike. It enters a dict only if each key has a text
    and no two keys have the same text. It therefore does not enter a dict whose keys are numba types or classes of the
    user's own, or a dict with two keys that are functions with the same code. The text is the same after an edit to
    the helper, and ``opaque`` holds the container. A function that reads one of them under two names has the
    placeholder for each name, and ``opaque`` holds the container twice. Two such dicts that a program filled in two
    orders have the same text. A container whose values all have a text keeps its full text.
    """
    marker = collections.namedtuple("Marker", "a")
    twins = [_make("def f(x):\n    return x\n") for _ in range(2)]

    def text_of(held, opaque=None, for_alias=False):
        body = _make("def f(x):\n    return len(HS) + x\n", HS=held)
        return _fingerprint_function_best_effort(body, opaque, fold_module_attrs=True, for_alias=for_alias)

    def helper(constant):
        return njit(_make(f"def f(x):\n    return M(x).a * {constant}\n", M=marker))

    makers = (lambda h: {h}, lambda h: frozenset([h]), lambda h: {marker: h}, lambda h: {float64: h, float32: 1.0},
              lambda h: {twins[0]: h, twins[1]: 1.0})
    for make in makers:
        held = make(helper(1.0))
        placeholder = f"HS=<opaque:{type(held).__name__}>"
        for for_alias in (False, True):
            left_out = []
            assert placeholder in text_of(held, left_out, for_alias), (placeholder, for_alias)
            assert len(left_out) == 1 and left_out[0] is held, (placeholder, for_alias)
            assert text_of(held, for_alias=for_alias) == text_of(make(helper(2.0)), for_alias=for_alias)
    for make in makers:
        held = make(helper(1.0))
        placeholder = f"<opaque:{type(held).__name__}>"
        twice = _make("def f(x):\n    return len(A) + len(B) + x\n", A=held, B=held)
        for for_alias in (False, True):
            left_out = []
            text = _fingerprint_function_best_effort(twice, left_out, fold_module_attrs=True, for_alias=for_alias)
            assert text.count(placeholder) == 2 and "container-ref(" not in text, (placeholder, for_alias)
            assert [value is held for value in left_out] == [True, True], (placeholder, for_alias)
    shared = helper(1.0)
    for for_alias in (False, True):
        one = text_of({float64: shared, float32: 1.0}, for_alias=for_alias)
        assert one == text_of({float32: 1.0, float64: shared}, for_alias=for_alias), for_alias
    for held in ([1.0, 2.0], {1.0}, frozenset([1.0]), {"step": 1.0}):
        assert "<opaque:" not in text_of(held), type(held).__name__


def test_the_weaker_fingerprint_walks_a_helper_that_a_list_or_a_dict_holds():
    """The weaker fingerprint enters a list that holds a helper without a text, and a dict whose keys it can sort.

    The walk enters them for a digest and for an alias. numba compiles no read of a list or a dict. The definition of an
    ``@intrinsic`` can take a function from either while numba compiles and compile it into the caller, so the text
    changes with an edit to the helper. ``opaque`` holds the class that the helper reads and not the container. The walk
    enters a subclass of ``dict`` as it enters a dict. The text of a dict holds each key with its value. The walk takes
    the items in the order of the texts of their keys, so two dicts that a program filled in two orders have the same
    text. It computes those texts without ``fold_named``. A key can therefore be a function that has a text only in that
    mode.
    """
    marker = collections.namedtuple("Marker", "a")

    def text_of(held, opaque=None, for_alias=False):
        body = _make("def f(x):\n    return len(HS) + x\n", HS=held)
        return _fingerprint_function_best_effort(body, opaque, fold_module_attrs=True, for_alias=for_alias)

    def helper(constant):
        return njit(_make(f"def f(x):\n    return M(x).a * {constant}\n", M=marker))

    makers = (lambda h: [h], lambda h: {"step": h}, lambda h: [(1.0, {"step": [h]})],
              lambda h: collections.OrderedDict(step=h), lambda h: collections.defaultdict(int, step=h))
    for make in makers:
        for for_alias in (False, True):
            left_out = []
            text = text_of(make(helper(1.0)), left_out, for_alias)
            assert not any(f"<opaque:{name}>" in text for name in ("list", "dict", "OrderedDict", "defaultdict"))
            assert left_out and all(value is marker for value in left_out), for_alias
            assert text == text_of(make(helper(1.0)), for_alias=for_alias), for_alias
            assert text != text_of(make(helper(2.0)), for_alias=for_alias), for_alias

    first, second = helper(1.0), helper(2.0)
    one, other = {"a": first, "b": second}, {"b": second, "a": first}
    assert list(one) != list(other) and text_of(one) == text_of(other) != text_of({"a": second, "b": first})
    # The text holds the key of each item, so the same helper under another key gives another text.
    assert text_of({"a": first}) != text_of({"b": first})

    # Each key calls a helper without a text through a module, so it has a text only without fold_named.
    lib = types.ModuleType("lib")
    lib.step = first
    keys = [_make(f"def f(x):\n    return lib.step(x) + {constant}\n", lib=lib) for constant in (1, 2)]
    one, other = {keys[0]: 1.0, keys[1]: 2.0}, {keys[1]: 2.0, keys[0]: 1.0}
    assert "<opaque:dict>" not in text_of(one) and text_of(one) == text_of(other)
    assert text_of(one) != text_of({keys[0]: 2.0, keys[1]: 1.0})


def test_the_weaker_fingerprint_enters_a_container_once(monkeypatch):
    """The walk enters a container without a text once and folds a later meeting as a reference.

    A list or a dict can hold itself. A member of an enum class can hold the class if a program assigns to the member's
    ``_value_``. A tuple can hold another container twice. The walk numbers the values that it enters in the order in
    which it meets them, and a container that it meets again has ``container-ref(<that number>)`` in place of its
    content. The walk therefore ends for a container that holds itself. For sixteen tuples, each of which holds the one
    before it twice, the walk enters seventeen tuples rather than 2**16. The text still holds the helper in the
    container, so it changes with an edit to the helper. ``opaque`` holds the class that the helper reads and no
    container.

    One record covers the whole walk. A function that the walk enters folds a container that the walk entered before
    as a reference, and the walk asks for no text of that container again. The record holds each container, so Python
    cannot give the id of one to another object during the walk.
    """
    marker = collections.namedtuple("Marker", "a")

    def text_of(held, for_alias=False, opaque=None):
        body = _make("def f(x):\n    return len(HS) + x\n", HS=held)
        return _fingerprint_function_best_effort(body, opaque, fold_module_attrs=True, for_alias=for_alias)

    def make_helper(constant):
        return njit(_make(f"def f(x):\n    return M(x).a * {constant}\n", M=marker))

    def looped(kind, constant):
        helper = make_helper(constant)
        if kind == "list":
            held = [helper]
            held.append(held)
        elif kind == "dict":
            held = {"step": helper}
            held["self"] = held
        else:
            held = enum.Enum("Op", {"ADD": 1, "SUB": 2})
            held.ADD._value_, held.SUB._value_ = (held, held, helper), (held, helper)
        return held

    # The walk enters a list once, even if a tuple holds it twice. The tuple has the number 0 and the list has the
    # number 1.
    shared, other = [make_helper(1.0)], [make_helper(2.0)]
    text = text_of((shared, shared))
    assert text.count("list[") == 1 and text.count("container-ref(1)") == 1
    # The number names the container, so two tuples that hold the same two lists in two orders have different texts.
    assert text_of((shared, other, shared, other)) != text_of((shared, other, other, shared))
    # A function that the walk enters reads the list as well. The walk folds the list as a reference at the second
    # meeting, whether that meeting is in the function or after it. In the second tuple the function has the number 1
    # and the list has the number 2.
    reader = _make("def f(x):\n    return len(S) + x\n", S=shared)
    text = text_of((shared, reader))
    assert text.count("list[") == 1 and text.count("container-ref(1)") == 1
    text = text_of((reader, shared))
    assert text.count("list[") == 1 and text.count("container-ref(2)") == 1

    nested = (marker,)
    for _ in range(16):
        nested = (nested, nested)
    assert text_of(nested).count("tuple[") - text_of((marker,)).count("tuple[") == 16

    # The first member of the enum holds the class twice and the second holds it once.
    for kind, references in (("list", 1), ("dict", 1), ("enum", 3)):
        for for_alias in (False, True):
            held, left_out = looped(kind, 1.0), []
            text = text_of(held, for_alias, left_out)
            assert text.count("container-ref(0)") == references, (kind, for_alias)
            assert f"<opaque:{type(held).__name__}>" not in text, (kind, for_alias)
            assert left_out and not any(value is held for value in left_out), (kind, for_alias)
            assert text == text_of(looped(kind, 1.0), for_alias), (kind, for_alias)
            assert text != text_of(looped(kind, 2.0), for_alias), (kind, for_alias)

    # Each iteration of these two lists makes a new list or a new dict, and only the record still holds the one
    # before it. Python therefore cannot give its id to a later one, and the walk does not mistake any of them for a
    # container that it has entered.
    class FreshLists(list):
        def __iter__(self):
            return ([float64, number + 0.5] for number in range(8))

    class FreshDicts(list):
        def __iter__(self):
            return ({"type": float64, "number": number + 0.5} for number in range(8))

    text = text_of(FreshLists())
    assert "container-ref(" not in text and all(f",{number + 0.5}]" in text for number in range(8))
    text = text_of(FreshDicts())
    assert "container-ref(" not in text and all(f"'number':{number + 0.5}," in text for number in range(8))

    # Ten functions each read the list that holds them all. The walk enters the list once and asks for its text once.
    table = []
    for _ in range(10):
        table.append(_make("def f(x):\n    return M(x).a + len(TABLE)\n", M=marker, TABLE=table))
    asked, canon_value = [], fingerprint._canon_value
    monkeypatch.setattr(fingerprint, "_canon_value",
                        lambda value, *rest, **named: asked.append(value) or canon_value(value, *rest, **named))
    assert text_of(table).count("container-ref(0)") == 10
    assert sum(value is table for value in asked) == 1


def test_the_weaker_fingerprint_walks_a_helper_that_an_enum_holds():
    """A helper without a text in the value of an enum member is walked, for a digest and for an alias.

    numba compiles ``Op.ADD.value[0](x)`` to a call of the helper in the tuple, so the code of the caller depends on the
    body of the helper. The helper reads a class of the user's own and has no text, so the enum class has none. The walk
    enters the class and the member, as the full fingerprint does. It takes the members in the order of their names, so
    a class that defines the same members in another order has the same text. The text changes with the body of the
    helper and with the builtin function that the helper reads through a module. The caller reads the class by a bare
    name, the member by a bare name, or the class on a module. ``opaque`` holds the user's class and not the enum.
    """
    marker = collections.namedtuple("Marker", "a")
    helpers, tools = types.ModuleType("helpers"), types.ModuleType("tools")

    def texts(constant, op, for_alias, reverse=False):
        helpers.op = op
        jitted = njit(_make(f"def f(x):\n    return M(x).a * {constant} + helpers.op(x)\n", M=marker, helpers=helpers))
        members = {"ADD": (jitted, 1.0), "SUB": 2.0}
        tools.Op = ops = enum.Enum("Op", dict(reversed(members.items())) if reverse else members)
        bodies = {
            "the class": _make("def f(x):\n    return Op.ADD.value[0](x)\n", Op=ops),
            "the member": _make("def f(x):\n    return ADD.value[0](x)\n", ADD=ops.ADD),
            "the class on a module": _make("def f(x):\n    return tools.Op.ADD.value[0](x)\n", tools=tools),
        }
        found = {}
        for how, body in bodies.items():
            left_out = []
            text = _fingerprint_function_best_effort(body, left_out, fold_module_attrs=True, for_alias=for_alias)
            found[how] = (text, left_out)
        return found

    for for_alias in (False, True):
        first, again = texts(1.0, math.tan, for_alias), texts(1.0, math.tan, for_alias, reverse=True)
        edited, other = texts(2.0, math.tan, for_alias), texts(1.0, math.atan, for_alias)
        for how, (text, left_out) in first.items():
            entered = "enummember(Op.ADD=tuple[" if how == "the member" else "enumclass(Op;ADD=tuple["
            assert entered + "dispatcher-besteffort(" in text, (how, for_alias)
            assert left_out == [marker], (how, for_alias)
            assert text == again[how][0] and text != edited[how][0] and text != other[how][0], (how, for_alias)


def test_the_weaker_fingerprint_keeps_each_declaration_of_a_helper_that_has_a_text():
    """A helper that was declared with ``locals`` and with a pipeline that is not a class keeps its ``locals``.

    No text describes such a pipeline, so the helper has no text with ``fold_named``. The weaker fingerprint walks the
    helper and holds each declaration that has a text. Two helpers that differ only in the type of a local variable,
    or only in the name of that variable, therefore have two texts. For an alias, the helper is appended to ``opaque``,
    because one of its declarations has no text. A helper whose ``locals`` name a type without a text keeps the name of
    its pipeline class in the same way.
    """
    def text_of(source="def f(x):\n    y = x\n    return y\n", opaque=None, pipeline=functools.partial(Compiler),
                **declared):
        helper = njit(pipeline_class=pipeline, **declared)(_make(source))
        body = _make("def f(x):\n    return helper(x)\n", helper=helper)
        return _fingerprint_function_best_effort(body, opaque, fold_module_attrs=True, for_alias=opaque is not None)

    single = text_of(locals={"y": float32})
    assert ";locals=[y:" in single and ";variables=[x,y]" in single
    assert single == text_of(locals={"y": float32})
    assert single != text_of(locals={"y": float64})
    assert single != text_of("def f(x):\n    z = x\n    return z\n", locals={"y": float32})
    left_out = []
    assert ";locals=[y:" in text_of(opaque=left_out, locals={"y": float32})
    assert len(left_out) == 1 and left_out[0].locals == {"y": float32}

    class Pipeline(Compiler):
        pass

    with_a_class = text_of(pipeline=Pipeline, locals={"y": deferred_type()})
    assert ";pipeline=" in with_a_class and "Pipeline" in with_a_class and ";locals=[" not in with_a_class


@pytest.mark.parametrize("kind, name", [("guvectorize", "gufunc"), ("stencil", "stencil"), ("jitclass", "jitclass")])
def test_for_an_alias_the_weaker_fingerprint_walks_each_function_that_numba_links_into_the_caller(kind, name):
    """With ``for_alias``, the text holds what the code of a ``@guvectorize`` function, a ``@stencil`` function or a
    jitclass reads.

    numba compiles the kernel of a ``@guvectorize`` or ``@stencil`` function and each method of a jitclass, and links
    the code into the body that calls it. The walk enters each of these functions as it enters the body. Two bodies
    whose linked functions differ only in ``math.sin`` and ``math.cos``, or only in a constant, therefore have two
    texts. No text describes how numba compiles the value itself, so ``opaque`` holds the value, and after it the class
    that the linked function reads. Two bodies that call the same value match. Two bodies that call two values with the
    same code have one text and do not match. A value that the body reads twice is walked once, and so is a value that
    the body reaches through a module. With ``fold_module_attrs`` alone, as ``digest`` passes it, the walk enters the
    value too, and ``math.sin`` read by a bare name gets the name of its type. Without both, the value gets one
    placeholder.
    """
    def text_of(value, source="def f(x):\n    return helper(x)\n", **options):
        tools = types.ModuleType("tools")
        tools.linked = value
        body = _make(source, helper=value, again=value, tools=tools)
        opaque = []
        return _fingerprint_function_best_effort(body, opaque, fold_module_attrs=True, **options), opaque

    sine = _linked(kind, math.sin)
    placeholder = f"<opaque:{type(sine).__name__}>"
    (text, left_out), (same, also_left_out) = text_of(sine, for_alias=True), text_of(sine, for_alias=True)
    assert f"helper={name}-besteffort(" in text and "OP=builtin(math.sin)" in text and placeholder not in text
    assert text == same and left_out == [sine, _LINKED_PAIR] and _opaque_values_match(left_out, also_left_out)

    twin, twin_left_out = text_of(_linked(kind, math.sin), for_alias=True)
    assert twin == text and not _opaque_values_match(left_out, twin_left_out)
    assert text_of(_linked(kind, math.cos), for_alias=True)[0] != text
    assert text_of(_linked(kind, math.sin, 1.0), for_alias=True)[0] != text

    twice, twice_left_out = text_of(sine, "def f(x):\n    return again(x) + helper(x)\n", for_alias=True)
    assert f"again={name}-besteffort(" in twice and f"helper={name}-ref(0)" in twice
    assert twice_left_out == [sine, _LINKED_PAIR]
    through_a_module, module_left_out = text_of(sine, "def f(x):\n    return tools.linked(x)\n", for_alias=True)
    assert f"tools.linked={name}-besteffort(" in through_a_module and "OP=builtin(math.sin)" in through_a_module
    assert module_left_out == [sine, _LINKED_PAIR]

    for_a_digest, _ = text_of(sine)
    assert f"helper={name}-besteffort(" in for_a_digest and placeholder not in for_a_digest
    assert "OP=<opaque:builtin_function_or_method>" in for_a_digest
    assert text_of(_linked(kind, math.sin, 1.0))[0] != for_a_digest

    weaker_left_out = []
    weaker = _fingerprint_function_best_effort(_make("def f(x):\n    return helper(x)\n", helper=sine), weaker_left_out)
    assert f"helper={placeholder}" in weaker and "builtin(math.sin)" not in weaker and weaker_left_out == [sine]


def _linked_reader(kind, scale, op):
    """Return a ``@guvectorize`` function, a ``@stencil`` function or a jitclass whose code reads ``cfg.SCALE``.

    ``cfg`` is a module that holds ``scale``. The code also calls a jitted helper that calls ``op`` and reads a named
    tuple class, so the helper has no text.
    """
    from numba.experimental import jitclass

    cfg = types.ModuleType("cfg")
    cfg.SCALE = scale
    names = {"cfg": cfg, "step": njit(_make("def f(x):\n    return P(OP(x), x).a\n", OP=op, P=_LINKED_PAIR))}
    if kind == "guvectorize":
        return guvectorize("(n)->(n)")(_make("def f(x, out):\n    out[0] = step(x[0]) * cfg.SCALE\n", **names))
    if kind == "stencil":
        return stencil(_make("def f(a):\n    return step(a[0]) * cfg.SCALE\n", **names))
    exec(textwrap.dedent("""
        class Op:
            def __init__(self):
                pass

            def apply(self, x):
                return step(x) * cfg.SCALE
    """), names)  # nosec B102 - a fixed test snippet
    return jitclass([])(names["Op"])


@pytest.mark.parametrize("kind", ["guvectorize", "stencil", "jitclass"])
def test_for_an_alias_a_linked_function_keeps_its_module_attributes_and_its_helpers(kind):
    """With ``for_alias``, the text holds what a linked function reads through a module and what its helper reads.

    The kernel of a ``@guvectorize`` or ``@stencil`` function, or the method of a jitclass, reads ``cfg.SCALE`` and
    calls a jitted helper without a text. The walk enters the linked function as it enters the body: it folds the
    attributes that the function reads on a module, and it enters the helpers of the function. Two bodies whose linked
    functions differ only in the value of ``cfg.SCALE`` therefore have two texts. Two bodies whose linked functions
    differ only in the function that the helper calls have two texts as well.
    """
    def text_of(scale, op):
        body = _make("def f(x):\n    return helper(x)\n", helper=_linked_reader(kind, scale, op))
        return _fingerprint_function_best_effort(body, [], fold_module_attrs=True, for_alias=True)

    text = text_of(1.0, math.sin)
    assert "cfg.SCALE=" in text and "OP=builtin(math.sin)" in text
    assert text == text_of(1.0, math.sin)
    assert text != text_of(3.0, math.sin) and text != text_of(1.0, math.cos)


@pytest.mark.parametrize("source", [
    pytest.param("def f(x):\n    return helpers.op().apply(x)\n", id="directly"),
    pytest.param("def f(x):\n    h = helpers\n    return h.op().apply(x)\n", id="local variable"),
    pytest.param("def f(x, h=helpers):\n    return h.op().apply(x)\n", id="default argument"),
])
def test_for_an_alias_the_walk_enters_a_jitclass_on_a_module_however_the_code_reaches_the_module(source):
    """For an alias, the text holds the code of each method of a jitclass that a module holds.

    The code reads the class directly on the module, on the module in a local variable, or on the module in a default
    argument. numba links the methods into the code in all three cases. For an alias, the function therefore has no
    fingerprint, and the weaker fingerprint holds what each method reads. Two bodies whose classes differ only in the
    function that a static method calls have two texts. The walk leaves the class out in every other mode, and the
    function keeps its fingerprint.
    """
    def body_over(op):
        helpers = types.ModuleType("helpers")
        helpers.op = _linked("jitclass", op)
        return _make(source, helpers=helpers), helpers.op

    body, klass = body_over(math.sin)
    with pytest.raises(_Unfingerprintable):
        _fingerprint_function(body, set(), _FOLD_NAMED_FOR_ALIAS)
    opaque = []
    text = _fingerprint_function_best_effort(body, opaque, fold_module_attrs=True, for_alias=True)
    assert "op=jitclass-besteffort(" in text and "OP=builtin(math.sin)" in text and opaque == [klass, _LINKED_PAIR]
    assert text != _fingerprint_function_best_effort(body_over(math.cos)[0], [], fold_module_attrs=True, for_alias=True)
    for fold_named in (False, True):
        assert "module_attrs" not in _fingerprint_function(body, set(), fold_named)


def test_for_an_alias_a_linked_function_that_the_walk_meets_twice_is_walked_once():
    """The Python function of a ``@guvectorize`` function and of a jitted helper is walked once if it is one function.

    The body calls a jitted function and a ``@guvectorize`` function that were built from one Python function. The
    walk takes the globals in the order of their names. The value that it meets second holds the number of the first
    meeting in place of the code, whichever of the two the walk meets first.
    """
    rows = _make("def f(x, out):\n    out[0] = P(x[0], x[0]).a\n", P=_LINKED_PAIR)
    linked = _linked("guvectorize", None, rows=rows)

    def text_of(source):
        body = _make(source, a_jitted=njit(rows), helper=linked, z_jitted=njit(rows))
        opaque = []
        return _fingerprint_function_best_effort(body, opaque, fold_module_attrs=True, for_alias=True), opaque

    text, opaque = text_of("def f(x):\n    return a_jitted(x) + helper(x)\n")
    assert "a_jitted=dispatcher-besteffort(besteffort(" in text and "helper=gufunc-besteffort(ref(0))" in text
    assert opaque == [_LINKED_PAIR, linked]
    text, opaque = text_of("def f(x):\n    return helper(x) + z_jitted(x)\n")
    assert "helper=gufunc-besteffort(besteffort(" in text and "z_jitted=dispatcher-besteffort(ref(1);" in text
    assert opaque == [linked, _LINKED_PAIR]


def test_for_an_alias_the_walk_ends_for_jitclasses_whose_methods_read_the_classes():
    """Two jitclasses whose methods read each other are each walked once, and so is one whose method reads itself.

    A method reads its class through the global that holds the class, so the walk meets the class again inside one of
    its own methods. The class then has the number of its first meeting in place of its methods, and ``opaque`` holds
    each class once.
    """
    from numba.experimental import jitclass

    names = {}
    exec(textwrap.dedent("""
        class First:
            def __init__(self):
                pass

            def other(self):
                return Second()


        class Second:
            def __init__(self):
                pass

            def other(self):
                return First()

            def same(self):
                return Second()
    """), names)  # nosec B102 - a fixed test snippet
    first = names["First"] = jitclass([])(names["First"])
    second = names["Second"] = jitclass([])(names["Second"])
    body = _make("def f():\n    return helper()\n", helper=first)
    opaque = []
    text = _fingerprint_function_best_effort(body, opaque, fold_module_attrs=True, for_alias=True)
    assert text.count("jitclass-besteffort(") == 2 and "First=jitclass-ref(0)" in text
    assert "Second=jitclass-ref(3)" in text and opaque == [first, second]


def test_for_an_alias_a_linked_function_that_numba_keeps_under_another_name_leaves_one_placeholder():
    """A ``@stencil`` function whose kernel numbox cannot find gets one placeholder, as it does without ``for_alias``.

    ``_compiled_functions`` returns ``None`` for a function that the installed version of numba keeps under a name
    that numbox does not know. The walk then has no code to enter. The value gets the placeholder of its type and is
    appended to ``opaque`` once, so numbox still compares two bodies that call two such values.
    """
    window = _linked("stencil", math.sin)
    window.kernel_ir = None
    body = _make("def f(x):\n    return helper(x)\n", helper=window)
    opaque = []
    text = _fingerprint_function_best_effort(body, opaque, fold_module_attrs=True, for_alias=True)
    assert "helper=<opaque:StencilFunc>" in text and "builtin(math.sin)" not in text and opaque == [window]


def test_for_an_alias_a_jitclass_with_one_method_that_numbox_cannot_find_leaves_one_placeholder():
    """A jitclass gets one placeholder if numbox cannot find the function of one of its methods.

    ``_compiled_functions`` returns ``None`` for the method ``apply`` here, and a function for each other method of
    the class. The walk then enters none of them, so the text does not hold ``math.sin``, which the static method
    calls. The class gets the placeholder of its type and is appended to ``opaque`` once.
    """
    klass = _linked("jitclass", math.sin)
    klass.class_type.jit_methods["apply"] = object()
    body = _make("def f(x):\n    return helper().apply(x)\n", helper=klass)
    opaque = []
    text = _fingerprint_function_best_effort(body, opaque, fold_module_attrs=True, for_alias=True)
    assert "helper=<opaque:JitClassType>" in text and "builtin(math.sin)" not in text and opaque == [klass]


@pytest.mark.parametrize("fold_named", [False, True, _FOLD_NAMED_FOR_ALIAS])
def test_the_text_of_a_named_tuple_holds_the_names_of_its_fields(fold_named):
    """Two named tuples with the same elements have two texts if their classes order the fields differently.

    numba compiles ``cfg.a`` to a read of the element at the position of ``a``. The two classes have one name, so only
    the names of the fields separate the texts. A function that reads such a tuple by a bare name, as a module
    attribute or in its closure, gets another fingerprint with the other class. A tuple and a list keep the text that
    they had. For an alias, the same holds for a named tuple without a text, which the weaker fingerprint walks.
    """
    first, second = collections.namedtuple("Pair", "a b"), collections.namedtuple("Pair", "b a")
    assert _canon_value(first(1.0, 2.0), set(), fold_named) == "Pair(a,b)[1.0,2.0]"
    assert _canon_value(second(1.0, 2.0), set(), fold_named) == "Pair(b,a)[1.0,2.0]"
    assert _canon_value((1.0, [2.0]), set(), fold_named) == "tuple[1.0,list[2.0]]"

    def readers(cfg):
        helpers = types.ModuleType("helpers")
        helpers.CFG = cfg
        return [
            _make("def f(x):\n    return x + CFG.a\n", CFG=cfg),
            _make("def f(x):\n    return x + helpers.CFG.a\n", helpers=helpers),
            _make("def make(cfg):\n    def f(x):\n        return x + cfg.a\n    return f\n\n\nf = make(CFG)\n", CFG=cfg),
        ]

    for one, other in zip(readers(first(1.0, 2.0)), readers(second(1.0, 2.0))):
        texts = [_fingerprint_function(f, set(), fold_named) for f in (one, other)]
        assert "Pair(a,b)[1.0,2.0]" in texts[0] and "Pair(b,a)[1.0,2.0]" in texts[1]

    if fold_named == _FOLD_NAMED_FOR_ALIAS:
        helper = njit(_make("def f(x):\n    return P(x, x).a\n", P=first))
        texts = [_fingerprint_function_best_effort(
            _make("def f(x):\n    return TABLE.a(x)\n", TABLE=cls(helper, helper)), [], fold_module_attrs=True,
            for_alias=True) for cls in (first, second)]
        assert "TABLE=Pair(a,b)[dispatcher-besteffort(" in texts[0] and "TABLE=Pair(b,a)[" in texts[1]


@pytest.mark.parametrize("fold_named", [False, True, _FOLD_NAMED_FOR_ALIAS])
def test_the_text_of_a_cres_function_holds_the_options_and_the_locals_that_it_was_compiled_with(fold_named):
    """Two ``cres`` functions over one Python function have two texts if an option or ``locals`` differs.

    numba compiles different code for another option or for other ``locals``, as it does for another signature.
    Without ``fold_named``, the text leaves ``locals`` out, as the text of a dispatcher does.
    """
    from numbox.utils.highlevel import cres

    plain = _make("def f(x):\n    t = x\n    return t / x\n")
    variants = [
        cres(float64(float64)), cres(float32(float32)), cres(float64(float64), error_model="numpy"),
        cres(float64(float64), locals={"t": float32}),
    ]
    texts = [_canon_value(variant(plain), set(), fold_named) for variant in variants]
    assert all(text.startswith("cresfunc(") for text in texts)
    assert len(set(texts[:3])) == 3 and "'error_model':'numpy'" in texts[2]
    assert (texts[3] != texts[0]) == bool(fold_named) and (";locals=[t:" in texts[3]) == bool(fold_named)
    assert _canon_value(variants[2](plain), set(), fold_named) == texts[2]


@pytest.mark.parametrize("fold_named", [False, True, _FOLD_NAMED_FOR_ALIAS])
def test_the_text_of_a_plain_function_holds_the_options_that_register_jitable_was_given(fold_named):
    """Two plain functions with the same code have two texts if ``@register_jitable`` was given other options for one.

    numba compiles a call of such a function with the options and with the ``inline`` setting. The options can hold
    ``locals`` and a ``pipeline_class``. The text holds the types in ``locals`` and the name of the class, as the text
    of a jitted function does. A function that ``@register_jitable`` registered without options keeps the text of a
    function without a registration. So does a function with an ``@overload`` of the user's own or with an option
    without a text, because no text describes the implementation of the overload or the option.
    """
    import functools

    from numba.core.typing.templates import AbstractTemplate, builtin_registry
    from numba.extending import overload, register_jitable

    from numbox.utils.fingerprint import _jitable_text, _type_identity

    source = "def f(x):\n    return 1.0 / x\n"
    plain, default, stub, both = _make(source), register_jitable(_make(source)), _make(source), _make(source)
    overload(stub)(lambda x: lambda x: x)
    register_jitable(both)
    overload(both)(lambda x: lambda x: x)
    costed = register_jitable(inline=lambda *args: True)(_make(source))
    without_a_text = register_jitable(locals={"y": deferred_type()})(_make(source))
    typed_by_hand = _make(source)
    builtin_registry.register_global(typed_by_hand, typing_key="typed_by_hand")(AbstractTemplate)
    numpy_model = register_jitable(error_model="numpy")(_make(source))
    inlined = register_jitable(inline="always")(_make(source))
    not_a_class = register_jitable(pipeline_class=functools.partial(Compiler))(_make(source))
    as_the_default = register_jitable(locals={}, pipeline_class=Compiler)(_make(source))
    unchanged = (plain, default, as_the_default, stub, both, costed, without_a_text, typed_by_hand, not_a_class)
    texts = [_canon_value(function, set(), fold_named) for function in unchanged]
    assert len(set(texts)) == 1 and ";jitable=" not in texts[0] and ";inline=" not in texts[0]
    assert _canon_value(numpy_model, set(), fold_named) == texts[0][:-1] + ";jitable=dict['error_model':'numpy'])"
    assert _canon_value(inlined, set(), fold_named) == texts[0][:-1] + ";inline=always)"
    own = type("Own", (Compiler,), {})
    typed, typed_again, retyped = (register_jitable(locals={"x": ty})(_make(source)) for ty in (float32, float32, float64))
    locals_text = f";locals=[x:{_type_identity(float32)[0]}];variables=[x]"
    typed_texts = [_canon_value(function, set(), fold_named) for function in (typed, typed_again)]
    assert typed_texts == [texts[0][:-1] + locals_text + ")"] * 2
    assert _jitable_text(retyped) not in ("", None, locals_text)
    pipeline_text = f";pipeline={own.__module__}.Own"
    assert _jitable_text(register_jitable(pipeline_class=own)(_make(source))) == pipeline_text
    all_given = register_jitable(
        inline="always", error_model="numpy", nopython=True, locals={"x": float32}, pipeline_class=own)(_make(source))
    assert _jitable_text(all_given) == f";jitable=dict['error_model':'numpy']{locals_text}{pipeline_text};inline=always"
    assert [_jitable_text(function) for function in unchanged] == ["", "", "", None, None, None, None, None, None]


def test_a_registered_function_has_no_registration_text_if_numba_names_the_wrapper_differently(monkeypatch):
    """Without the code of numba's wrapper, no registered function has a text for its registration.

    numbox finds the ``@overload`` function of ``@register_jitable`` by its name inside numba. If a version of numba
    names it differently, numbox cannot distinguish ``@register_jitable`` from another ``@overload``. The text of a
    registered function then stays the text of its code, and the alias walk compares the function itself.
    """
    from numba.extending import register_jitable

    from numbox.utils.fingerprint import _jitable_text

    assert fingerprint._JITABLE_OVERLOAD_CODE is not None
    registered = register_jitable(error_model="numpy")(_make("def f(x):\n    return 1.0 / x\n"))
    assert _jitable_text(registered) == ";jitable=dict['error_model':'numpy']"
    monkeypatch.setattr(fingerprint, "_JITABLE_OVERLOAD_CODE", None)
    assert _jitable_text(registered) is None and _jitable_text(_make("def f(x):\n    return x\n")) == ""


@pytest.mark.parametrize("fold_named", [False, True, _FOLD_NAMED_FOR_ALIAS])
def test_the_text_of_a_vectorize_function_holds_its_identity(fold_named):
    """Two ``@vectorize`` functions over one Python function have two texts if their identities differ.

    numba compiles the identity into a caller of ``reduce``, which uses the identity as the initial value of the
    result. A function without an identity keeps the text that it had. Without ``fold_named``, the text leaves the
    identity out, as it leaves out the declared loops.
    """
    plain = _make("def f(a, b):\n    return a + b\n")
    makers = (vectorize, vectorize(identity=0), vectorize(identity=1), vectorize(identity="reorderable"),
              vectorize([float64(float64, float64)], identity=1))
    texts = [_canon_value(make(plain), set(), fold_named) for make in makers]
    assert all(text.startswith("dufunc(") for text in texts)
    assert texts[3] == texts[0] and ";identity=" not in texts[0]
    assert (len(set(texts[:3])) == 3) == bool(fold_named)
    assert texts[2].endswith(";identity=1)") == bool(fold_named)
    assert texts[4].endswith(";loops=[dd->d];identity=1)") == bool(fold_named)


@pytest.mark.parametrize("fold_named", [False, True, _FOLD_NAMED_FOR_ALIAS])
def test_the_text_of_a_jitted_function_names_a_pipeline_class_of_its_own(fold_named):
    """The text of a dispatcher or a ``cres`` function names the ``pipeline_class`` that the function compiles with.

    The pipeline is code that determines what numba compiles, so two such functions over one Python function can compile
    to different code. The text holds the name of the class and of its module. A function that compiles with numba's
    default pipeline keeps its text. A pipeline that is not a class has no text. Without ``fold_named``, the text
    leaves the pipeline out, as it leaves out the ``locals``. A class of the main script has the module ``__mp_main__``
    in a ``spawn`` worker. The text names its module ``__main__`` in the script and in the worker, as an alias does.
    """
    import functools

    from numbox.utils.highlevel import cres

    own, other = type("Own", (Compiler,), {}), type("Other", (Compiler,), {})
    plain = _make("def f(x):\n    return x + 1.0\n")
    for decorate in (njit, functools.partial(cres, float64(float64))):
        default, named, renamed, not_a_class = (decorate(**options)(plain) for options in (
            {}, {"pipeline_class": own}, {"pipeline_class": other}, {"pipeline_class": functools.partial(Compiler)}))
        text = _canon_value(default, set(), fold_named)
        if fold_named:
            assert _canon_value(named, set(), fold_named) == f"{text[:-1]};pipeline={own.__module__}.Own)"
            assert _canon_value(renamed, set(), fold_named) == f"{text[:-1]};pipeline={own.__module__}.Other)"
            with pytest.raises(_Unfingerprintable):
                _canon_value(not_a_class, set(), fold_named)
        else:
            assert [_canon_value(jitted, set(), fold_named) for jitted in (named, renamed, not_a_class)] == [text] * 3
    with_the_default = njit(pipeline_class=Compiler)(plain)
    assert _canon_value(with_the_default, set(), fold_named) == _canon_value(njit(plain), set(), fold_named)
    of_the_script = [type("Own", (Compiler,), {"__module__": module}) for module in ("__main__", "__mp_main__")]
    in_the_script, in_a_worker = (_canon_value(njit(pipeline_class=cls)(plain), set(), fold_named) for cls in of_the_script)
    assert in_the_script == in_a_worker and (";pipeline=__main__.Own)" in in_the_script) == bool(fold_named)


def test_an_enum_class_has_the_text_of_the_names_and_values_of_its_members():
    """``_canon_value`` describes an enum class by its members, and a member of an enum by its name and value.

    numba compiles the value of a member into the code that names the member. Two classes with one name therefore
    have different texts if a member has another value, and the same text if only the order of the members differs.
    A second name for a member is in the text, because the code can use either name. The text of a member that is
    also an int holds that int as well, after the value. It holds the qualified name of the class, as the text of
    any other member does. Two classes with one ``__name__`` that two other classes hold therefore have two texts.
    ``_canon_value`` writes the value in the mode of the walk. A class has no text if the value of a member has none.
    """
    first = enum.Enum("Color", {"RED": 1, "GREEN": 2})
    reordered = enum.Enum("Color", {"GREEN": 2, "RED": 1})
    changed = enum.Enum("Color", {"RED": 1, "GREEN": 3})
    renamed = enum.Enum("Color", {"RED": 1, "LIME": 2})
    assert _canon_value(first, set()) == "enumclass(Color;GREEN=2,RED=1)"
    assert _canon_value(reordered, set()) == _canon_value(first, set())
    assert _canon_value(changed, set()) == "enumclass(Color;GREEN=3,RED=1)"
    assert _canon_value(renamed, set()) == "enumclass(Color;LIME=2,RED=1)"
    assert _canon_value(enum.Enum("Color", {"RED": 1, "ROSE": 1}), set()) == "enumclass(Color;RED=1,ROSE=1)"
    assert _canon_value(enum.Enum("Shade", {"DARK": (0.5, "d")}), set()) == "enumclass(Shade;DARK=tuple[0.5,'d'])"

    assert _canon_value(first.GREEN, set()) == "enummember(Color.GREEN=2)"
    assert _canon_value(changed.GREEN, set()) == "enummember(Color.GREEN=3)"
    level = enum.IntEnum("Level", {"LOW": 1})
    assert _canon_value(level, set()) == "enumclass(Level;LOW=1)"
    assert _canon_value(level.LOW, set()) == "enummember(Level.LOW=1;int=0x1)"

    class First:
        class Scale(enum.IntEnum):
            HIGH = 3

    class Second:
        class Scale(enum.IntEnum):
            HIGH = 3

    here = First.__qualname__[:-len("First")]
    assert repr(First.Scale.HIGH) == repr(Second.Scale.HIGH)
    assert _canon_value(First.Scale.HIGH, set()) == f"enummember({here}First.Scale.HIGH=3;int=0x3)"
    assert _canon_value(Second.Scale.HIGH, set()) == f"enummember({here}Second.Scale.HIGH=3;int=0x3)"

    class Coin(int, enum.Enum):
        def __new__(cls, cents, label):
            member = int.__new__(cls, cents)
            member._value_ = (cents, label)
            return member

        DIME = (10, "dime")
        SINE = (1, math.sin)
        ODD = (5, object())

    assert _canon_value(Coin.DIME, set()) == f"enummember({here}Coin.DIME=tuple[10,'dime'];int=0xa)"
    with pytest.raises(_Unfingerprintable):
        _canon_value(Coin.SINE, set())
    assert _canon_value(Coin.SINE, set(), _FOLD_NAMED_FOR_ALIAS) == (
        f"enummember({here}Coin.SINE=tuple[1,builtin(math.sin)];int=0x1)"
    )
    # The value of this member has no text in any mode. The weaker fingerprint enters the member, and the text that
    # it writes also holds the int that the member is.
    reader = _make("def f(x):\n    return x + HELD\n", HELD=Coin.ODD)
    for for_alias in (False, True):
        weaker = _fingerprint_function_best_effort(reader, [], fold_module_attrs=True, for_alias=for_alias)
        assert f"HELD=enummember({here}Coin.ODD=tuple[5,<opaque:object>];int=0x5)" in weaker

    class Perm(enum.IntFlag):
        R = 4
        W = 2

    # The text of a value of a flag class that has no name holds None as the name.
    assert _canon_value(Perm(0), set()) == f"enummember({here}Perm.None=0;int=0x0)"

    odd = enum.Enum("Odd", {"A": object()})
    for value in (odd, odd.A):
        with pytest.raises(_Unfingerprintable):
            _canon_value(value, set())


_STORES_ANOTHER_VALUE = (
    "    def __new__(cls, content, stored):\n        member = {base}.__new__(cls, content)\n"
    "        member._value_ = stored\n        return member\n\n"
)
_NAME_AS_REPR = "\n    def __repr__(self):\n        return self.name\n"
_ENUMS_WHOSE_REPR_LEAVES_OUT_WHAT_NUMBA_COMPILES = {
    "an IntEnum that defines __repr__": "class K(enum.IntEnum):\n    A = {number}\n" + _NAME_AS_REPR,
    "an IntFlag that defines __repr__": "class K(enum.IntFlag):\n    A = {number}\n" + _NAME_AS_REPR,
    "an enum with str that defines __repr__": "class K(str, enum.Enum):\n    A = 'a' * {number}\n" + _NAME_AS_REPR,
    "an enum with float that defines __repr__": "class K(float, enum.Enum):\n    A = {number}.5\n" + _NAME_AS_REPR,
    "an enum with complex that defines __repr__":
        "class K(complex, enum.Enum):\n    A = {number} + 2j\n" + _NAME_AS_REPR,
    "an enum with bytes that defines __repr__": "class K(bytes, enum.Enum):\n    A = b'a' * {number}\n" + _NAME_AS_REPR,
    "an IntEnum with global_enum": "@enum.global_enum\nclass K(enum.IntEnum):\n    A = {number}\n",
    "an IntFlag with global_enum": "@enum.global_enum\nclass K(enum.IntFlag):\n    A = {number}\n",
    "a StrEnum with global_enum": "@enum.global_enum\nclass K(enum.StrEnum):\n    A = 'a' * {number}\n",
    "an enum with float that stores another value":
        "class K(float, enum.Enum):\n" + _STORES_ANOTHER_VALUE.format(base="float") + "    A = ({number}.5, 0.25)\n",
    "an enum with str that stores another value":
        "class K(str, enum.Enum):\n" + _STORES_ANOTHER_VALUE.format(base="str") + "    A = ('a' * {number}, 's')\n",
    "an IntEnum that stores another value and defines __repr__":
        "class K(enum.IntEnum):\n" + _STORES_ANOTHER_VALUE.format(base="int") + "    A = (7, {number})\n"
        + _NAME_AS_REPR,
    "an IntEnum of more than 2048 bits that stores another value and defines __repr__":
        "class K(enum.IntEnum):\n" + _STORES_ANOTHER_VALUE.format(base="int") + "    A = (1 << 3000, {number})\n"
        + _NAME_AS_REPR,
    "an IntEnum whose value is a property":
        "class K(enum.IntEnum):\n    A = 7\n\n    @property\n    def value(self):\n        return {number}\n",
}


@pytest.mark.parametrize("fold_named", [False, True, _FOLD_NAMED_FOR_ALIAS])
@pytest.mark.parametrize("kind", sorted(_ENUMS_WHOSE_REPR_LEAVES_OUT_WHAT_NUMBA_COMPILES))
def test_the_text_of_an_enum_member_holds_what_numba_compiles_if_its_repr_does_not(monkeypatch, kind, fold_named):
    """The fingerprint of a function changes with an enum member whose repr does not hold what numba compiles.

    numba compiles a member of an ``IntEnum`` by the value of the member. It compiles a member of a ``StrEnum`` or of
    an enum with ``float`` as the str or the float that the member is. On Python 3.11 and later it compiles a member
    of an ``IntFlag`` as the int that the member is. The repr of such a member is the module and the name of the
    member if the class has ``enum.global_enum``, and what ``__repr__`` returns if the class defines one. A class can
    also store a value in ``__new__`` that differs from the number or the string that the member is, and the repr
    then holds only that value. The text of the member therefore holds the value and the number or the string, each
    written without the repr of the member. It holds an int by ``hex``, which also writes an int of more than 2048
    bits. It holds the value that the ``value`` attribute returns, which is what numba reads. The function reads the
    member in a global, in a default, in a tuple and as a module attribute.
    """
    if "global_enum" in kind and not hasattr(enum, "global_enum"):
        pytest.skip("enum.global_enum and enum.StrEnum are new in Python 3.11")

    def member_and_texts(number):
        module = types.ModuleType("enum_member_probe")
        monkeypatch.setitem(sys.modules, "enum_member_probe", module)
        source = "import enum\n\n\n" + _ENUMS_WHOSE_REPR_LEAVES_OUT_WHAT_NUMBA_COMPILES[kind].format(number=number)
        exec(source, module.__dict__)  # nosec B102 - a test compiling a fixed snippet
        member = module.K.A
        helpers = types.ModuleType("helpers")
        helpers.MEMBER = member
        readers = [
            _make("def f(x):\n    return x, MEMBER\n", MEMBER=member),
            _make("def f(x, member=MEMBER):\n    return x, member\n", MEMBER=member),
            _make("def f(x):\n    return x, HELD[0]\n", HELD=(member, 1.0)),
            _make("def f(x):\n    return x, helpers.MEMBER\n", helpers=helpers),
        ]
        return member, [_fingerprint_function(f, set(), fold_named) for f in readers]

    (one, texts_of_one), (two, texts_of_two) = member_and_texts(1), member_and_texts(2)
    assert repr(one) == repr(two), "the repr holds what numba compiles, so the case tests nothing"
    base = next(base for base in (int, float, complex, str, bytes) if isinstance(one, base))
    for member in (one, two):
        content = hex(member) if base is int else base.__repr__(member)
        expected = f"enummember(K.A={member.value!r};{base.__name__}={content})"
        assert _canon_value(member, set(), fold_named) == expected
    for first, second in zip(texts_of_one, texts_of_two):
        assert first != second


def _nan(negative, payload=0):
    """Return a NaN with the sign and the payload that the arguments give."""
    bits = 0x7FF8000000000000 | payload | (0x8000000000000000 if negative else 0)
    return struct.unpack(">d", struct.pack(">Q", bits))[0]


class _OwnFloat(float):
    pass


class _FloatThatConvertsToOne(float):
    def __float__(self):
        return 1.0


class _ComplexWithOtherParts(complex):
    real = imag = 1.0


_ONE = struct.pack(">d", 1.0).hex()
_VALUES_WITH_A_NAN = {
    "a float": (lambda nan: nan, "{bits}"),
    "a numpy.float64": (np.float64, "{bits}"),
    "a complex with the NaN as its real part": (lambda nan: complex(nan, 1.0), "{bits}" + _ONE),
    "a complex with the NaN as its imaginary part": (lambda nan: complex(1.0, nan), _ONE + "{bits}"),
    "a numpy.complex128": (lambda nan: np.complex128(complex(1.0, nan)), _ONE + "{bits}"),
    "an instance of a class that inherits from float": (_OwnFloat, "{bits}"),
    "an instance of a class that replaces __float__": (_FloatThatConvertsToOne, "{bits}"),
    "an instance of a class that replaces real and imag": (
        lambda nan: _ComplexWithOtherParts(complex(nan, 1.0)), "{bits}" + _ONE),
}


@pytest.mark.parametrize("fold_named", [False, True, _FOLD_NAMED_FOR_ALIAS])
@pytest.mark.parametrize("kind", sorted(_VALUES_WITH_A_NAN))
def test_the_text_of_a_nan_holds_its_sign_and_its_payload(kind, fold_named):
    """The fingerprint of a function changes with the sign or the payload of a NaN that the function reads.

    ``repr`` writes every NaN as ``nan``, and numba compiles the bits of the NaN into the code. The text of a float
    or a complex that holds a NaN is therefore its repr and its bits. The text of a value whose NaN has the bits of
    ``float("nan")`` is the repr alone, so the rule does not change the fingerprint of a function that reads that
    NaN. ``_canon_value`` reads the bits of an instance of a class that inherits from ``float`` or ``complex`` with
    the methods of the base type. The function reads the value in a global and in a tuple.
    """
    build, bits = _VALUES_WITH_A_NAN[kind]
    nan, negative, with_payload = build(_nan(False)), build(_nan(True)), build(_nan(False, 5))
    assert repr(nan) == repr(negative) == repr(with_payload)
    assert _canon_value(nan, set(), fold_named) == repr(nan)
    assert _canon_value(negative, set(), fold_named) == repr(nan) + ";bits=" + bits.format(bits="fff8000000000000")
    assert _canon_value(with_payload, set(), fold_named) == repr(nan) + ";bits=" + bits.format(bits="7ff8000000000005")

    def texts(held):
        readers = [_make("def f(x):\n    return x, HELD\n", HELD=value) for value in (held, (held, 1.0))]
        return [_fingerprint_function(f, set(), fold_named) for f in readers]

    for first, second, third in zip(texts(nan), texts(negative), texts(with_payload)):
        assert len({first, second, third}) == 3


def test_the_text_of_a_nan_is_computed_from_the_type_of_the_value_and_for_the_content_of_an_enum_member():
    """A member of an enum that is a NaN has its bits in its text, and a value that only reports ``float`` has no bits.

    The class of the member stores a ``value`` that is not the float that the member is, so only the part of the
    text for that float can hold the bits. A ``complex`` whose two parts are the NaN of ``float("nan")`` and a value
    without a NaN have the text of the repr. An instance of a class that inherits from ``str`` and reports the class
    ``float`` or the class ``complex`` is neither. ``_canon_value`` writes it by its repr and does not read it as a
    number.
    """
    def member(nan):
        class Rate(float, enum.Enum):
            def __new__(cls, content, stored):
                made = float.__new__(cls, content)
                made._value_ = stored
                return made

            A = (nan, 1)

        return Rate.A

    name = type(member(1.0)).__qualname__
    assert _canon_value(member(_nan(False)), set()) == f"enummember({name}.A=1;float=nan)"
    assert _canon_value(member(_nan(True)), set()) == f"enummember({name}.A=1;float=nan;bits=fff8000000000000)"

    assert _canon_value(complex(_nan(False), _nan(False)), set()) == "(nan+nanj)"
    assert _canon_value(complex(1.0, -0.0), set()) == "(1-0j)"
    assert _canon_value(-0.0, set()) == "-0.0"
    assert _canon_value(float("inf"), set()) == "inf"

    def reports(reported):
        class Reports(str):
            @property
            def __class__(self):
                return reported

        return Reports("ab")

    for reported in (float, complex):
        assert isinstance(reports(reported), reported)
        assert _canon_value(reports(reported), set()) == "'ab'"


_ARRAYS_WITH_OTHER_STRIDES = {
    "a Fortran-ordered copy": (lambda: np.asfortranarray(np.arange(6.0).reshape(2, 3)), (8, 16)),
    "a transposed array": (lambda: np.arange(6.0).reshape(3, 2).T, (8, 16)),
    "a slice with a step": (lambda: np.arange(12.0).reshape(2, 6)[:, ::2], (48, 16)),
    "a reversed array": (lambda: np.arange(6.0)[::-1], (-8,)),
    "a view with a new first dimension": (lambda: np.arange(6.0)[None, :], (0, 8)),
    "a view with a new last dimension": (lambda: np.arange(6.0)[:, None], (8, 0)),
    "a broadcast array": (lambda: np.broadcast_to(np.arange(3.0), (2, 3)), (0, 8)),
}


@pytest.mark.parametrize("fold_named", [False, True, _FOLD_NAMED_FOR_ALIAS])
@pytest.mark.parametrize("kind", sorted(_ARRAYS_WITH_OTHER_STRIDES))
def test_the_text_of_an_array_holds_strides_that_are_not_those_of_c_order(kind, fold_named):
    """The fingerprint of a function changes with the strides of an array that the function reads.

    numba compiles the strides and the memory order of a global array into the code. Each array of the test has the
    values and the shape of its C-ordered copy, but different strides. The text of the copy is its dtype, its shape
    and the hash of its values. The text of the array also holds the strides. The function reads the array in a
    global and in a tuple.
    """
    build, strides = _ARRAYS_WITH_OTHER_STRIDES[kind]
    other = build()
    plain = other.copy()
    assert other.strides == strides
    assert plain.strides != strides
    assert plain.shape == other.shape and np.array_equal(plain, other)
    text = f"ndarray(<f8;{plain.shape};{hashlib.sha256(plain.tobytes()).hexdigest()}"
    assert _canon_value(plain, set(), fold_named) == text + ")"
    assert _canon_value(other, set(), fold_named) == text + f";strides={strides})"

    def texts(held):
        readers = [_make("def f(x):\n    return x, HELD\n", HELD=value) for value in (held, (held, 1.0))]
        return [_fingerprint_function(f, set(), fold_named) for f in readers]

    for of_the_copy, of_the_array in zip(texts(plain), texts(other)):
        assert of_the_copy != of_the_array


@pytest.mark.parametrize("dtype", ["<f8", "<i4", "<c16", "S3", [("a", "<f8"), ("b", "<i2")]])
def test_the_text_of_an_array_with_the_strides_of_c_order_holds_no_strides(dtype):
    """The text of an array with the strides of C order is its dtype, its shape and the hash of its values.

    A C-ordered array that NumPy creates has those strides, unless it has no elements. The strides follow from the
    shape and from the size of an element, which differs between the dtypes of the test. An array without elements
    has no values that could distinguish two arrays. Two such arrays with the same shape and different strides
    still have two texts.
    """
    for shape in [(), (1,), (5,), (2, 3), (1, 6), (6, 1), (2, 1, 3), (4, 3, 2, 2)]:
        created = np.zeros(shape, dtype)
        assert _canon_value(created, set()).endswith(f";{shape};{hashlib.sha256(created.tobytes()).hexdigest()})")

    wide, narrow = np.zeros((2, 6), dtype)[:, :0], np.zeros((2, 3), dtype)[:, :0]
    assert wide.shape == narrow.shape == (2, 0)
    assert wide.strides != narrow.strides
    assert _canon_value(wide, set()) != _canon_value(narrow, set())


_ARRAYS_READ_BY_ADDRESS = {
    "an array above the limit": lambda: np.zeros(_FROZEN_ARRAY_BYTES // 8 + 1),
    "a slice with a step": lambda: np.zeros(16)[::2],
    "a reversed array": lambda: np.zeros(8)[::-1],
}
_ARRAYS_READ_BY_VALUE = {
    "an array at the limit": lambda: np.zeros(_FROZEN_ARRAY_BYTES // 8),
    "a C-ordered array": lambda: np.zeros((2, 3)),
    "a Fortran-ordered array": lambda: np.zeros((2, 3), order="F"),
    "a view with a new dimension": lambda: np.zeros(6)[None, :],
}


@pytest.mark.parametrize("kind", sorted(_ARRAYS_READ_BY_ADDRESS) + sorted(_ARRAYS_READ_BY_VALUE))
def test_read_by_address_says_whether_numba_compiles_the_address_of_an_array(kind):
    """``_read_by_address`` is true for an array whose address numba compiles, and false for any other array.

    numba writes the values of an array that a function reads in a global into the code if the array is C- or
    Fortran-contiguous and has at most ``_FROZEN_ARRAY_BYTES`` bytes. A function that reads any other array holds the
    address of the array. The test compiles a function that sums the array and then changes one element of the array.
    The function returns the new sum if it holds the address, and the old sum if it holds the values. The test fails
    if a numba version applies another rule.
    """
    by_address = kind in _ARRAYS_READ_BY_ADDRESS
    array = (_ARRAYS_READ_BY_ADDRESS if by_address else _ARRAYS_READ_BY_VALUE)[kind]()
    assert _read_by_address(array) is by_address
    total = njit(_make("def f():\n    return X.sum()\n", X=array))
    assert total() == 0.0
    array[(0,) * array.ndim] = 7.0
    assert total() == (7.0 if by_address else 0.0)


@pytest.mark.parametrize("kind", sorted(_ARRAYS_READ_BY_ADDRESS))
def test_the_walk_for_an_alias_records_each_array_whose_address_numba_compiles(kind):
    """``_canon_value`` appends each array whose address numba compiles to the list in ``_ENUM_CLASSES_MET``.

    The text of an array holds its values and no address, so two such arrays with equal values have one text.
    ``@proxy`` and ``cres`` therefore compare the arrays that the walks of two bodies met. ``P`` and ``Q`` hold two
    arrays with equal values, and ``R`` is the array of ``P`` in one function and the array of ``Q`` in the other. The
    two functions have one text and two lists. The list holds an array once for each place that holds it, even if the
    place is a tuple that the walk meets twice. A walk that is not for an alias records nothing, and no walk records
    an array whose values numba writes into the code.
    """
    from numbox.utils.fingerprint import _ENUM_CLASSES_MET

    first, second = _ARRAYS_READ_BY_ADDRESS[kind](), _ARRAYS_READ_BY_ADDRESS[kind]()
    source = "def f(x):\n    return len(P) + len(Q) + len(R) + x\n"

    def walk(function, fold_named=_FOLD_NAMED_FOR_ALIAS):
        met = []
        token = _ENUM_CLASSES_MET.set(met)
        try:
            return _fingerprint_function(function, set(), fold_named), [id(array) for array in met]
        finally:
            _ENUM_CLASSES_MET.reset(token)

    for wrap in (lambda held: held, lambda held: (held, 0.0)):
        p, q = wrap(first), wrap(second)
        text, met = walk(_make(source, P=p, Q=q, R=p))
        other_text, other_met = walk(_make(source, P=p, Q=q, R=q))
        assert text == other_text
        assert met == [id(first), id(second), id(first)] and other_met == [id(first), id(second), id(second)]
        for fold_named in (False, True):
            assert walk(_make(source, P=p, Q=q, R=p), fold_named)[1] == []
    for make in _ARRAYS_READ_BY_VALUE.values():
        frozen = make()
        assert walk(_make(source, P=frozen, Q=frozen, R=frozen))[1] == []


def test_two_arrays_are_one_value_only_if_they_are_one_array():
    """``_opaque_values_match`` treats two arrays as one value only if they are one object.

    numba can compile the address of an array, and two arrays with equal values are then two values. ``==`` compares
    two arrays element by element. Its result for two arrays of one element is true or false, so the comparison by
    ``==`` would treat two equal arrays of one element as one value. An array also matches no value of another kind,
    on either side of the comparison. The test uses a value whose ``__eq__`` returns True for every operand.
    """
    class EqualsAll:
        def __eq__(self, other):
            return True

    first, second = np.zeros(1), np.zeros(1)
    assert _opaque_values_match([first], [first])
    assert not _opaque_values_match([first], [second])
    assert not _opaque_values_match([first], [EqualsAll()])
    assert not _opaque_values_match([EqualsAll()], [first])
    assert _opaque_values_match([EqualsAll()], [EqualsAll()])


@pytest.mark.parametrize("fold_named", [False, True, _FOLD_NAMED_FOR_ALIAS])
def test_the_fingerprint_of_a_function_follows_the_members_of_an_enum_class_that_it_reads(fold_named):
    """A function that reads an enum class gets another fingerprint when a member of the class has another value.

    The function reads the class by a bare name, as a module attribute, or as a member that a module attribute holds.
    The two classes have one name, so only the value of the member separates the texts. A class whose member has a value
    without a text is treated as other data without a text. It is left out of the module attributes. For an alias, its
    reader has no fingerprint.
    """
    def texts(scale):
        helpers = types.ModuleType("helpers")
        helpers.K, helpers.MEMBER = scale, scale.A
        by_name = _make("def f(x):\n    return x * K.A.value\n", K=scale)
        by_module = _make("def f(x):\n    return x * helpers.K.A.value\n", helpers=helpers)
        by_member = _make("def f(x):\n    return x * helpers.MEMBER.value\n", helpers=helpers)
        return [_fingerprint_function(f, set(), fold_named) for f in (by_name, by_module, by_member)]

    two, three = texts(enum.Enum("Scale", {"A": 2.0})), texts(enum.Enum("Scale", {"A": 3.0}))
    assert "globals=[K=enumclass(Scale;A=2.0)]" in two[0] and "globals=[K=enumclass(Scale;A=3.0)]" in three[0]
    assert ";module_attrs=[helpers.K=enumclass(Scale;A=2.0)]" in two[1]
    assert ";module_attrs=[helpers.K=enumclass(Scale;A=3.0)]" in three[1]
    assert ";module_attrs=[helpers.MEMBER=enummember(Scale.A=2.0)]" in two[2]
    assert ";module_attrs=[helpers.MEMBER=enummember(Scale.A=3.0)]" in three[2]

    helpers = types.ModuleType("helpers")
    helpers.K = enum.Enum("Odd", {"A": object()})
    reads_odd = _make("def f(x):\n    return x * helpers.K.A.value\n", helpers=helpers)
    if fold_named == _FOLD_NAMED_FOR_ALIAS:
        with pytest.raises(_Unfingerprintable):
            _fingerprint_function(reads_odd, set(), fold_named)
    else:
        assert "module_attrs" not in _fingerprint_function(reads_odd, set(), fold_named)


def test_the_walk_for_an_alias_records_each_enum_class_that_it_meets():
    """``_canon_value`` appends each enum class that it meets to the list in ``_ENUM_CLASSES_MET``, if one is set.

    Two enum classes with one qualified name and the same members have one text, and numba compiles them as two types.
    ``@proxy`` and ``cres`` therefore compare the classes that the walks of two bodies met. The list holds the class of
    a member too, also of a member that is an int and has the text of its repr. Two functions that differ only in
    which of two such classes a global holds have one text and two lists. Without a list, the walk records nothing.
    A walk that is not for an alias records nothing either, because it can run inside the walk for an alias.
    """
    from numbox.utils.fingerprint import _ENUM_CLASSES_MET

    fixed, other = enum.Enum("Scale", {"A": 1}), enum.Enum("Scale", {"A": 1})
    level = enum.IntEnum("Level", {"LOW": 1})
    helpers = types.ModuleType("helpers")
    helpers.MEMBER = fixed.A
    source = "def f(x):\n    return x if K.A is FIXED.A else x + helpers.MEMBER.value + LOW\n"

    def walk(scale):
        reads = _make(source, K=scale, FIXED=fixed, LOW=level.LOW, helpers=helpers)
        met = []
        token = _ENUM_CLASSES_MET.set(met)
        try:
            return _fingerprint_function(reads, set(), _FOLD_NAMED_FOR_ALIAS), met
        finally:
            _ENUM_CLASSES_MET.reset(token)

    (text, met), (text_again, met_again), (text_of_other, met_of_other) = walk(fixed), walk(fixed), walk(other)
    assert text == text_again == text_of_other
    assert met == met_again and set(met) == {fixed, level}
    assert len(met_of_other) == len(met) and set(met_of_other) == {fixed, other, level}
    assert _ENUM_CLASSES_MET.get() is None
    _fingerprint_function(_make(source, K=other, FIXED=fixed, LOW=level.LOW, helpers=helpers), set(), _FOLD_NAMED_FOR_ALIAS)
    assert _ENUM_CLASSES_MET.get() is None
    met = []
    token = _ENUM_CLASSES_MET.set(met)
    try:
        for fold_named in (False, True):
            _canon_value((fixed, fixed.A, level.LOW), set(), fold_named)
    finally:
        _ENUM_CLASSES_MET.reset(token)
    assert met == [], "a walk that is not for an alias recorded its classes in the list of the walk around it"


@pytest.mark.parametrize("first, second, text", [
    (math.sin, math.cos, "builtin(math.sin)"),
    (np.sin, np.cos, "ufunc(numpy.sin)"),
    (np.sum, np.prod, "named(numpy.sum)"),
    (np.float32, np.float64, "class(numpy.float32)"),
    (float32, float64, "numbatype("),
    (lowlevel._load_at, lowlevel._store_at, "named(numbox.utils.lowlevel._load_at)"),
])
def test_for_an_alias_a_value_that_numba_compiles_by_its_identity_has_a_text_wherever_a_function_reads_it(
        first, second, text):
    """With ``_FOLD_NAMED_FOR_ALIAS``, two functions that differ only in such a value have two fingerprints.

    The function reads the value in a global, in its closure, as a default or in a tuple. It can also read the value
    through a helper that it calls, which is a plain function or a jitted one. The value is a builtin function, a ufunc,
    a function or a class of NumPy, a numba type or an ``@intrinsic`` of numbox. With ``fold_named`` alone, the function
    has no fingerprint, so a struct method, a formula or a derive that reads the value by a bare name still compiles
    without a cache.
    """
    def readers(value):
        helper = _make("def f(x):\n    return K(x)\n", K=value)
        return [
            _make("def f(x):\n    return K(x)\n", K=value),
            _make("def make(k):\n    def f(x):\n        return k(x)\n    return f\n\n\nf = make(K)\n", K=value),
            _make("def f(x, k=K):\n    return k(x)\n", K=value),
            _make("def f(x):\n    return K[0](x)\n", K=(value,)),
            _make("def f(x):\n    return helper(x)\n", helper=helper),
            _make("def f(x):\n    return helper(x)\n", helper=njit(helper)),
        ]

    # A tuple that holds the value can have a text of more than 72 characters, which the fingerprint holds as a hash.
    assert _canon_value(first, set(), _FOLD_NAMED_FOR_ALIAS).startswith(text)
    for one, other in zip(readers(first), readers(second)):
        with pytest.raises(_Unfingerprintable):
            _fingerprint_function(one, set(), True)
        texts = [_fingerprint_function(f, set(), _FOLD_NAMED_FOR_ALIAS) for f in (one, other)]
        assert texts[0] != texts[1]


def test_for_an_alias_a_value_without_a_name_or_a_type_of_every_process_still_has_no_fingerprint(monkeypatch):
    """``_identity_text`` describes no value that another process could not identify by the text.

    These are a class of the user's own, a ufunc that the user built, and a builtin function that its module no longer
    holds under the function's name. A numba type that names an object of the process by its address is another such
    value.
    """
    pair = collections.namedtuple("Pair", ["a", "b"])
    replaced = math.sqrt
    monkeypatch.setattr(math, "sqrt", math.sin)
    for value in (pair, np.frompyfunc(abs, 1, 1), replaced, deferred_type()):
        assert _identity_text(value) is None
        with pytest.raises(_Unfingerprintable):
            _canon_value(value, set(), _FOLD_NAMED_FOR_ALIAS)


def test_for_an_alias_the_weaker_fingerprint_names_such_a_value_and_keeps_a_placeholder_for_any_other():
    """With ``for_alias``, the weaker fingerprint holds the name of a builtin function and no placeholder for it.

    The function also reads a class of the user's own, which has no fingerprint, so only the weaker fingerprint
    describes the function. Without ``for_alias``, both values get a placeholder and both are appended to ``opaque``.
    With it, only the class is appended.
    """
    pair = collections.namedtuple("Pair", ["a", "b"])
    f = _make("def f(x):\n    return K(x) + P(x, x).a\n", K=math.sin, P=pair)

    opaque = []
    text = _fingerprint_function_best_effort(f, opaque, fold_module_attrs=True)
    assert "K=<opaque:builtin_function_or_method>;P=<opaque:type>" in text
    assert opaque == [math.sin, pair]

    opaque = []
    text = _fingerprint_function_best_effort(f, opaque, fold_module_attrs=True, for_alias=True)
    assert "K=builtin(math.sin);P=<opaque:type>" in text
    assert opaque == [pair]


def test_for_an_alias_the_definition_of_an_intrinsic_of_the_user_holds_a_numba_type_that_it_reads():
    """With ``for_alias``, two intrinsics whose definitions differ only in a numba type have two texts.

    Without ``for_alias`` they have one text. The definition reads the type by a bare name. The weaker fingerprint walks
    the definition function, and without ``for_alias`` the type gets a placeholder there.
    """
    def reader(ty):
        ns = {"T": ty}
        exec("def d(typingctx, x):\n    return T(x), None\n", ns)  # nosec B102 - a fixed test snippet
        return _make("def f(x):\n    return I(x)\n", I=intrinsic(ns["d"]))

    weaker = [_fingerprint_function_best_effort(reader(ty), fold_module_attrs=True) for ty in (float32, float64)]
    for_alias = [_fingerprint_function_best_effort(reader(ty), fold_module_attrs=True, for_alias=True)
                 for ty in (float32, float64)]
    assert weaker[0] == weaker[1] and "T=<opaque:Float>" in weaker[0]
    assert for_alias[0] != for_alias[1] and "T=numbatype(" in for_alias[0]


def test_a_module_attribute_that_holds_a_numba_type_or_a_dtype_object_is_folded_by_the_identity_of_the_type(
        monkeypatch):
    # helpers.T can hold numba's float32 in one process and float64 in the next, or two dtype objects. numba compiles
    # in the type that the value stands for, and the code of f names only the attribute.
    structured = (np.dtype([("a", "<i4"), ("b", "<f4")]), np.dtype([("a", "<f4"), ("b", "<i4")]))
    helpers = types.ModuleType("helpers")
    f = _make("""
        def f(x):
            return helpers.T(x)
    """, helpers=helpers)

    texts, plain = [], []
    for held in (float32, float64, np.dtype("float32"), np.dtype("float64"), *structured):
        helpers.T = held
        texts.append(_fingerprint_function(f, set(), fold_named=True))
        plain.append(_fingerprint_function(f, set()))
    assert len(set(texts)) == 6
    assert "helpers.T=numbatype(" in texts[0] and "helpers.T=npdtype(<f4)" in texts[2]
    # The text that @proxy and cres hash into an alias leaves the attribute out.
    assert len(set(plain)) == 1 and "module_attrs" not in plain[0]

    # numba holds its own types under the same names in every process, unless a program assigns another type to one
    # of the names. The walk folds a type that the code reads directly on a module of numba, so the fingerprint
    # changes with such an assignment. It leaves out a type of numba that it reaches by the name alone, because the
    # code may use that name on another object.
    through_numba = _make("""
        def f(x):
            return nb.float32(x) + nb.types.float64(x)
    """, nb=numba)
    by_name_only = _make("""
        def f(x, other):
            return nb.typeof(x), other.float32
    """, nb=numba)
    as_numba_is = _fingerprint_function(through_numba, set(), fold_named=True)
    assert "nb.float32=numbatype(" in as_numba_is and "nb.types.float64=numbatype(" in as_numba_is
    assert "nb.float32" not in _fingerprint_function(by_name_only, set(), fold_named=True)
    with monkeypatch.context() as patched:
        patched.setattr(numba, "float32", float64)
        assert _fingerprint_function(through_numba, set(), fold_named=True) != as_numba_is
        assert "nb.float32" not in _fingerprint_function(by_name_only, set(), fold_named=True)
    assert _fingerprint_function(through_numba, set(), fold_named=True) == as_numba_is
    helpers.float32, helpers.types = float32, numba.types
    through_helpers = _make("""
        def f(x):
            return nb.float32(x) + nb.types.float64(x)
    """, nb=helpers)
    assert "nb.float32=numbatype(" in _fingerprint_function(through_helpers, set(), fold_named=True)
    # A module whose __dict__ holds no __name__ belongs to no package, so a type that it holds is folded as well.
    helpers.inner = types.ModuleType("inner")
    helpers.inner.float32 = float32
    del helpers.inner.__dict__["__name__"]
    through_inner = _make("""
        def f(x):
            return nb.inner.float32(x)
    """, nb=helpers)
    assert "nb.inner.float32=numbatype(" in _fingerprint_function(through_inner, set(), fold_named=True)


def test_a_numba_type_whose_text_names_an_address_leaves_the_function_without_a_fingerprint():
    # numba's text for a deferred type, as for the type of a jitclass instance, holds an address of this process. A
    # digest of that text would name code that no other process finds, so the function has no fingerprint, and its
    # caller compiles without a cache.
    unstable = deferred_type()
    assert "DeferredType#" in str(unstable)
    helpers = types.ModuleType("helpers")
    helpers.T = unstable
    f = _make("""
        def f(x):
            return helpers.T(x)
    """, helpers=helpers)
    with pytest.raises(_Unfingerprintable):
        _fingerprint_function(f, set(), fold_named=True)
    assert "module_attrs" not in _fingerprint_function(f, set())

    @njit(locals={"t": unstable})
    def with_locals(x):
        t = x
        return t

    # The type of a dispatcher is another such type: numba's text for it holds the address of the Python function.
    declared = njit(float64(numba.typeof(with_locals)))(lambda g: 1.0)
    assert " at 0x" in str(declared.nopython_signatures[0])
    for dispatcher in (with_locals, declared):
        with pytest.raises(_Unfingerprintable):
            _canon_value(dispatcher, set(), True)
        assert _canon_value(dispatcher, set()).startswith("dispatcher(")


@pytest.mark.parametrize("src", [
    "def f(y, m=helpers):\n    return y * m.SCALE + m.step(y)\n",
    "def f(y, *, m=helpers):\n    return y * m.SCALE + m.step(y)\n",
    "def f(y, /, z=1.0, m=helpers):\n    return y * m.SCALE + m.step(z)\n",
])
def test_the_attributes_of_a_module_taken_as_a_default_argument_are_folded(src):
    # The function reads SCALE and step through the parameter m, whose default value is the module. The module is
    # neither a global nor a closure variable of the function.
    helpers = types.ModuleType("helpers")
    helpers.step = _make("def f(x):\n    return 2.0 * x\n")
    f = _make(src, helpers=helpers)

    texts, plain = [], []
    for scale, constant in ((2.0, "2.0"), (3.0, "2.0"), (3.0, "3.0")):
        helpers.SCALE = scale
        helpers.step = _make(f"def f(x):\n    return {constant} * x\n")
        texts.append(_fingerprint_function(f, set(), fold_named=True))
        plain.append(_fingerprint_function(f, set()))
    assert len(set(texts)) == 3
    assert "m.SCALE=2.0" in texts[0] and "m.step=function(" in texts[0]
    # The text that @proxy and cres hash into an alias does not walk the module.
    assert len(set(plain)) == 1 and "module_attrs" not in plain[0]


def test_a_parameter_hides_a_global_of_the_same_name_in_the_walk():
    # The parameter cfg hides the global cfg inside the function, so the module that the default holds is the one
    # that the function reads, and the walk folds the attributes of that module. The function also reads an
    # attribute named cfg, which puts the name among those that the walk looks up in the function's globals.
    shown, hidden = types.ModuleType("shown"), types.ModuleType("hidden")
    shown.SCALE, hidden.SCALE = 5.0, 2.0
    ns = {"cfg": hidden, "shown": shown}
    exec("def f(y, cfg=shown):\n    return y.cfg * cfg.SCALE\n\n\ndef g(y):\n    return y * cfg.SCALE\n", ns)  # nosec B102
    text = _fingerprint_function(ns["f"], set(), fold_named=True)
    assert text.endswith(";module_attrs=[cfg.SCALE=5.0])")
    hidden.SCALE = 3.0
    assert _fingerprint_function(ns["f"], set(), fold_named=True) == text
    # g has no such parameter and reads the global.
    assert _fingerprint_function(ns["g"], set(), fold_named=True).endswith(";module_attrs=[cfg.SCALE=3.0])")


def test_the_text_of_a_dispatcher_holds_its_locals_and_its_declared_signatures():
    # The locals option and a declared signature change the code of a dispatcher, and of a caller that numba links it
    # into, without changing the Python function. The text under fold_named therefore holds them.
    def body(x):
        t = x / 3.0
        return t * 1.0

    with_locals = [njit(locals={"t": ty})(body) for ty in (float32, float64)]
    texts = [_canon_value(disp, set(), True) for disp in with_locals]
    assert texts[0] != texts[1] and ";locals=[t:" in texts[0]

    declared = [njit(sig)(body) for sig in ("float64(float32)", "float64(float64)")]
    texts = [_canon_value(disp, set(), True) for disp in declared]
    assert texts[0] != texts[1] and ";signatures=[" in texts[0] and ";locals=" not in texts[0]

    loops = [vectorize([sig])(body) for sig in ("float32(float64)", "float64(float64)")]
    texts = [_canon_value(ufunc, set(), True) for ufunc in loops]
    assert texts[0].endswith(";loops=[d->f])") and texts[1].endswith(";loops=[d->d])")

    # A tuple of dispatchers that a module attribute holds is data, and the text of each dispatcher in it holds the
    # declared types as well. The fingerprint holds the tuple as the hash of that text.
    helpers = types.ModuleType("helpers")
    f = _make("""
        def f(x):
            return helpers.steps[0](x)
    """, helpers=helpers)
    texts = []
    for disp in with_locals:
        helpers.steps = (disp,)
        texts.append(_fingerprint_function(f, set(), fold_named=True))
    assert texts[0] != texts[1] and "helpers.steps=sha256(" in texts[0]

    # The text that @proxy and cres hash into the alias of a body with a full fingerprint holds none of them, so no
    # such alias changes.
    for group in (with_locals, declared, loops):
        assert len({_canon_value(value, set()) for value in group}) == 1


def test_the_text_of_a_dispatcher_that_compiles_on_demand_does_not_depend_on_the_calls_made():
    # A dispatcher or a @vectorize function without declared signatures compiles a signature at each call with new
    # argument types. Those signatures differ from process to process, so the text holds none of them, and it is the
    # text that the dispatcher has without fold_named.
    def body(x):
        return x / 3.0

    for lazy in (njit(body), vectorize(body)):
        before = _canon_value(lazy, set(), True)
        assert before == _canon_value(lazy, set())
        lazy(1.0)
        lazy(np.float32(1.0))
        assert _canon_value(lazy, set(), True) == before


def test_proxy_binding_callback_fingerprints_cleanly_and_distinctly():
    # A @proxy function is folded as proxy(<alias>), so the walk does not reach the @intrinsic that its wrapper calls,
    # which has no fingerprint. A callback that calls a binding therefore has a fingerprint, and callbacks that call
    # different bindings have different fingerprints.
    from numbox.core.bindings.sqlite.value import sqlite3_value_int64, sqlite3_value_double

    def cb_int(v):
        return sqlite3_value_int64(v)

    def cb_dbl(v):
        return sqlite3_value_double(v)

    fp_int = _fingerprint_function(cb_int, set())   # must not raise
    fp_dbl = _fingerprint_function(cb_dbl, set())
    assert "proxy(numbox_pxy_" in fp_int
    assert fp_int != fp_dbl


def test_proxy_binding_canon_does_not_recurse_into_intrinsic():
    from numbox.core.bindings.sqlite.value import sqlite3_value_int64

    canon = _canon_value(sqlite3_value_int64, set())
    assert canon.startswith("proxy(numbox_pxy_sqlite3_value_int64_")


def test_unfingerprintable_value_still_raises_for_strict_walker():
    # _fingerprint_function raises for a value without a fingerprint, so the callers that compile such code without a
    # cache detect it. Only _fingerprint_function_best_effort puts a placeholder in place of the value.
    class Opaque:
        pass

    def cb():
        return Opaque()

    # cb2 captures an instance of Opaque in its closure, and the fingerprint folds closure values.
    marker = Opaque()

    def cb2():
        return marker

    try:
        _fingerprint_function(cb2, set())
    except _Unfingerprintable:
        pass
    else:
        raise AssertionError("expected _Unfingerprintable for an opaque closure value")


def test_loaded_global_names_distinguishes_globals_from_attributes():
    """``_loaded_global_names`` returns the names that a function reads as globals, also in a comprehension.

    ``co_names``, which ``_referenced_global_names`` reads, also holds the name of an attribute that the function reads,
    and ``_loaded_global_names`` leaves that name out.
    """
    attr = _make("def f(a):\n    return a.c1\n")
    assert _referenced_global_names(attr.__code__) == {"c1"}, "co_names should pool the attribute name"
    assert _loaded_global_names(attr.__code__) == set(), "an attribute access names no global"

    glob = _make("def f(x):\n    return x + K\n", K=5)
    assert "K" in _loaded_global_names(glob.__code__)

    nested = _make("def f(xs):\n    return [y + K for y in xs]\n", K=5)
    assert "K" in _loaded_global_names(nested.__code__), "a global read inside a comprehension counts"


def test_fingerprint_ignores_a_global_shadowed_by_an_attribute_name():
    """The fingerprint of a function that reads the attribute ``a.c1`` does not fold a module global named ``c1``.

    Folding it would change the fingerprint when only the global changes, and a global without a fingerprint would make
    the fingerprint fail.
    """
    canon = _make("def f(a):\n    return a.c1\n", c1=3)
    assert "c1=" not in _fingerprint_function(canon, set()), "folded a global the body only accesses as an attribute"

    uncanon = _make("def f(a):\n    return a.c1\n", c1=np.array([object()], dtype=object))
    # The global c1 has no fingerprint, and the fingerprint of f must not raise.
    fp = _fingerprint_function(uncanon, set())
    assert "c1=" not in fp

    # The attribute's name is still in co_names, which the fingerprint folds, so a function that reads another
    # attribute has another fingerprint.
    other = _make("def f(a):\n    return a.c2\n", c1=3)
    assert _fingerprint_function(canon, set()) != _fingerprint_function(other, set())


def test_fingerprint_still_folds_a_genuine_global_read():
    """The fingerprint folds the value of a global that the function reads, so a new value gives a new fingerprint."""
    f = _make("def f(x):\n    return x * K\n", K=2)
    assert "K=" in _fingerprint_function(f, set())
    g = _make("def f(x):\n    return x * K\n", K=9)
    assert _fingerprint_function(f, set()) != _fingerprint_function(g, set())

    # A global that the function reads and that has no fingerprint makes _fingerprint_function raise.
    bad = _make("def f(x):\n    return x * K\n", K=np.array([object()], dtype=object))
    try:
        _fingerprint_function(bad, set())
    except _Unfingerprintable:
        pass
    else:
        raise AssertionError("an un-canonicalizable genuine global read should still be _Unfingerprintable")


def test_module_attribute_read_still_rekeys(tmp_path):
    """The fingerprint folds a module attribute that the function reads, such as ``cfg.SCALE``, not one it never reads.

    The walk of module attributes takes every name in ``co_names``, so it receives the attribute names that
    ``_loaded_global_names`` leaves out.
    """
    import types

    cfg = types.ModuleType("cfgfake")
    cfg.SCALE = 2.0
    cfg.OFFSET = 9.0
    f = _make("def f(x):\n    return x * cfg.SCALE\n", cfg=cfg)

    before = _fingerprint_function(f, set())
    cfg.OFFSET = 99.0
    assert _fingerprint_function(f, set()) == before, "an unread module attribute must not re-key"
    cfg.SCALE = 3.0
    assert _fingerprint_function(f, set()) != before, "a read module attribute must re-key"


def test_an_external_function_is_canonicalized_by_symbol_and_signature():
    """``_canon_value`` gives an ``ExternalFunction`` a text of its symbol and signature, so two C symbols differ.

    The text is numba's own key for the type, and both parts mean the same thing in the next process. Without that
    case, the best-effort fingerprint that names a ``@proxy`` body would give every ``ExternalFunction`` one
    placeholder.
    """
    from numba.core.types import ExternalFunction, float64

    sin = _canon_value(ExternalFunction("sin", float64(float64)), set())
    cos = _canon_value(ExternalFunction("cos", float64(float64)), set())
    assert sin != cos, "two C symbols collapsed onto one canonical form"
    assert "sin" in sin and "cos" in cos
    assert _canon_value(ExternalFunction("sin", float64(float64)), set()) == sin, (
        "the canonical form has to be the same for an equal value, or it is not a fingerprint"
    )


def test_a_library_bound_ctypes_pointer_is_canonicalized_by_library_and_symbol():
    """A ctypes pointer taken from a loaded library has a text of the library's name and the symbol.

    Two symbols of one library have different texts, and two handles opened with one string give one text. The text
    holds the string that opened the library, so one library opened under a soname and under a path gives two texts.
    The difference can cause a recompile but never a wrong result.
    """
    libm = open_libm()
    if libm is None:
        pytest.skip("No math library discoverable to take two symbols from")
    floor = _canon_value(libm.floor, set())
    ceil = _canon_value(libm.ceil, set())
    assert floor != ceil, "two C functions from one library collapsed onto one canonical form"
    assert _canon_value(open_libm().floor, set()) == floor, (
        "the canonical form followed the handle object rather than what it names"
    )


def test_a_ctypes_pointer_built_from_an_address_stays_unfingerprintable():
    """``_canon_value`` raises ``_Unfingerprintable`` from its ctypes case for a pointer built from a raw address.

    Only the address separates two such pointers, and ASLR changes it in every process, so the caller must decide how
    to treat the pointer. The final ``raise`` of ``_canon_value`` gives the type name as its message, so the test
    requires another message, the one from the ctypes case.
    """
    import ctypes

    libm = open_libm()
    if libm is None:
        pytest.skip("No math library discoverable to take a symbol address from")
    proto = ctypes.CFUNCTYPE(ctypes.c_double, ctypes.c_double)
    fp = proto(ctypes.cast(libm.floor, ctypes.c_void_p).value)
    with pytest.raises(_Unfingerprintable) as refusal:
        _canon_value(fp, set())
    assert str(refusal.value) != type(fp).__name__, (
        "the refusal is the walker's terminal type-name raise, so the ctypes branch was never "
        "reached and this passes against a walker that cannot fingerprint any pointer at all"
    )


def test_a_proxied_binding_and_a_cres_are_not_canonicalized_alike_as_function_values():
    """The ``.as_func`` of a ``@proxy`` function and a ``cres`` value with the same body have different texts.

    A function value holds only an address and a mangled name with a per-process counter, so numbox tags the two kinds
    of value that it creates. ``_canon_value`` folds the alias of the ``@proxy`` function for the first, and the body's
    fingerprint with the signature for the second. If the two had one text, two bodies that differ only in which of the
    values they capture would compute one alias. The collision would retire it, and neither body would be cached across
    processes.
    """
    from numba import float64

    from numbox.core.proxy.proxy import proxy
    from numbox.utils.highlevel import cres

    @proxy(float64(float64))
    def binding(x):
        return x + 1.0

    @cres(float64(float64))
    def compiled(x):
        return x + 1.0

    as_func = _canon_value(binding.as_func, set())
    derive = _canon_value(compiled, set())
    assert as_func != derive, "a proxied binding and a cres folded onto one canonical form"
    assert binding._numbox_proxy_alias in as_func, (
        "the binding's function value is not keyed by the alias that identifies its body"
    )
    assert _canon_value(binding.as_func, set()) == as_func, (
        "the canonical form has to be the same for an equal value, or it is not a fingerprint"
    )
    assert _canon_value(binding, set()) != as_func, (
        "the dispatcher and its function value fold alike, though they call differently"
    )


def test_a_function_value_numbox_did_not_mint_stays_unfingerprintable():
    """``_canon_value`` raises ``_Unfingerprintable`` for an untagged ``CompileResultWAP`` built with numba directly.

    Its compile result identifies the body only by an address and by a mangled name whose abi tag is a per-process
    counter. The test also checks that a ``cres`` value has a text, so the refusal comes from the missing tag and not
    from the type.
    """
    from numba import float64, njit
    from numba.core.types.function_type import CompileResultWAP

    from numbox.utils.highlevel import cres

    compiled = njit(float64(float64))(lambda x: x + 1.0)
    foreign = CompileResultWAP(compiled.get_compile_result(compiled.nopython_signatures[0]))

    @cres(float64(float64))
    def minted(x):
        return x + 1.0

    assert _canon_value(minted, set()), (
        "numbox's own function value is unfingerprintable too, so the refusal below is not "
        "about the missing tag and rules nothing out"
    )
    with pytest.raises(_Unfingerprintable):
        _canon_value(foreign, set())


def test_two_python_callbacks_sharing_a_name_are_not_canonicalized_alike():
    """``_canon_value`` raises ``_Unfingerprintable`` for a ctypes callback built from a Python function.

    For such a callback, ``_objects["0"]`` holds a ``CThunkObject``, which has no ``_name``, instead of a library. A
    text that folded the missing name would be the same for two callbacks with one ``__name__``, such as two callbacks
    to which a decorator copies the same name.
    """
    import ctypes

    proto = ctypes.CFUNCTYPE(ctypes.c_double, ctypes.c_double)
    one = proto(lambda x: x + 1.0)
    two = proto(lambda x: x + 2.0)
    one.__name__ = two.__name__ = "cb"

    assert one(1.0) != two(1.0), "the two callbacks are not distinguishable to begin with"
    for cb in (one, two):
        with pytest.raises(_Unfingerprintable):
            _canon_value(cb, set())


def test_unset_and_empty_argtypes_are_canonicalized_apart():
    """A ctypes pointer whose ``argtypes`` is unset and one whose ``argtypes`` is empty have different texts.

    numba refuses a call through the first and accepts a call through the second, so one text for both would pair a
    caller with a body that it cannot call. A text that read ``argtypes or ()`` would give both pointers one text,
    because they differ in nothing else.
    """
    libm = open_libm()
    if libm is None:
        pytest.skip("No math library discoverable to take a symbol from")
    # The pointers come from two handles, because CDLL.__getattr__ stores the pointer that it builds on the handle.
    # One handle would return one object twice, and setting argtypes on it would set it for both. open_libm opens a new
    # handle on each call, which test_open_libm_hands_back_a_usable_handle in test/core/test_proxy.py checks.
    unset = open_libm().floor
    assert unset.argtypes is None, "ctypes stopped leaving argtypes unset by default"
    empty = open_libm().floor
    assert unset is not empty, "both pointers came off one handle, so setting argtypes sets both"
    empty.argtypes = ()
    assert _canon_value(unset, set()) != _canon_value(empty, set()), (
        "an unset argtypes and an empty one collapsed onto one canonical form"
    )


def test_two_prototypes_over_one_address_are_not_read_as_one_value():
    """``_opaque_values_match`` treats two ctypes pointers over one address as one value only if their prototypes match.

    numba types and lowers a call from the pointer's ``restype``, ``argtypes`` and calling convention, so two prototypes
    over one symbol describe two calls. If the two pointers counted as one value, the second body would receive the
    alias of the first, and no collision would be reported.
    """
    import ctypes

    libm = open_libm()
    if libm is None:
        pytest.skip("No math library discoverable to take a symbol address from")
    # A raw-address pointer reaches _opaque_values_match because _ctypes_func_key finds no library and symbol for it.
    # The three pointers that must not match as_double differ from it in the return type, in the arguments and in both,
    # so a comparison of only one part of the prototype fails the test. again must match as_double, or every module
    # reload and every factory called twice would count as a collision and retire the alias. again is a second object,
    # because the comparison accepts an object compared with itself before it reaches the ctypes case.
    addr = ctypes.cast(libm.floor, ctypes.c_void_p).value
    as_double = ctypes.CFUNCTYPE(ctypes.c_double, ctypes.c_double)(addr)
    other_restype = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_double)(addr)
    other_argtypes = ctypes.CFUNCTYPE(ctypes.c_double, ctypes.c_double, ctypes.c_double)(addr)
    as_float = ctypes.CFUNCTYPE(ctypes.c_float, ctypes.c_float)(addr)
    again = ctypes.CFUNCTYPE(ctypes.c_double, ctypes.c_double)(addr)

    assert as_double is not again, (
        "one object compared with itself is answered by the identity test, not by the pointer branch"
    )
    for other in (other_restype, other_argtypes, as_float, again):
        assert ctypes.cast(other, ctypes.c_void_p).value == addr, (
            "the pointers do not share an address, so nothing here reaches the comparison it is about"
        )
    for differing, part in ((other_restype, "return type"), (other_argtypes, "arguments"),
                            (as_float, "return type and arguments")):
        assert not _opaque_values_match([as_double], [differing]), (
            f"two prototypes differing in the {part} over one address read as one body"
        )
    assert _opaque_values_match([as_double], [again]), (
        "one prototype over one address read as two bodies, so a module reload and a factory "
        "called twice both turn into collisions"
    )


def test_a_retired_alias_is_not_folded_into_a_body_that_captured_it():
    """A ``@proxy`` function and its ``.as_func`` have no text once a collision has retired their alias.

    A process gives the shared alias to the colliding body that it builds first. A body that captured one of them and
    folded the alias could therefore mean the other body in another process. The comment above ``_ABSENT_ALIASES`` in
    ``numbox/utils/fingerprint.py`` describes how the walk treats such a body.
    """
    import ctypes

    from numba import float64

    from numbox.core.proxy.proxy import AliasCollisionWarning, proxy, _ABSENT_ALIASES

    libm = open_libm()
    if libm is None:
        pytest.skip("No math library discoverable to take two distinct symbol addresses from")
    proto = ctypes.CFUNCTYPE(ctypes.c_double, ctypes.c_double)

    # Each body captures a ctypes pointer built from a raw address, which has no fingerprint, so the two bodies compute
    # one alias and collide.
    def make(symbol):
        fp = proto(ctypes.cast(getattr(libm, symbol), ctypes.c_void_p).value)

        @proxy(float64(float64))
        def body(x):
            return fp(x)
        return body

    winner = make("floor")
    with pytest.warns(AliasCollisionWarning):
        loser = make("ceil")

    assert winner._numbox_proxy_alias != loser._numbox_proxy_alias, (
        "the two bodies did not collide, so nothing here is about a retired alias"
    )
    for binding, which in ((winner, "shared"), (loser, "minted")):
        alias = binding._numbox_proxy_alias
        assert alias in _ABSENT_ALIASES, (
            f"the {which} name was not retired, so this asserts nothing about folding one"
        )
        with pytest.raises(_Unfingerprintable):
            _canon_value(binding, set())
        with pytest.raises(_Unfingerprintable):
            _canon_value(binding.as_func, set())


def test_a_live_alias_is_still_folded():
    """A ``@proxy`` function with an alias that is not retired, and its ``.as_func``, are folded by that alias.

    The refusal in the test above depends on the retirement alone. If every proxied function had no text, no body that
    captures one would have a fingerprint, so code generated for such a body would compile without a cache or be named
    by the weaker fingerprint.
    """
    from numba import float64

    from numbox.core.proxy.proxy import proxy

    @proxy(float64(float64))
    def uncollided(x):
        return x * 3.0

    assert _canon_value(uncollided, set()) == f"proxy({uncollided._numbox_proxy_alias})", (
        "a binding holding a name that identifies it stopped folding by that name"
    )
    assert _canon_value(uncollided.as_func, set()) == f"proxyfunc({uncollided._numbox_proxy_alias})", (
        "the function value of an uncollided binding stopped folding by its alias"
    )


def test_the_best_effort_walk_folds_module_attributes_only_when_asked():
    """With ``fold_module_attrs``, the best-effort fingerprint changes with what a module attribute holds.

    Without it, the text holds no module attribute, as before, so the callers that do not ask for it keep the text
    that they had. With it, the text holds a number by its value and a ufunc by its name.
    """
    helpers = types.ModuleType("helpers")

    def f(x):
        return helpers.op(x) * helpers.K

    def text(fold):
        return _fingerprint_function_best_effort(f, fold_module_attrs=fold)

    helpers.op, helpers.K = np.sin, 2.0
    plain, folded = text(False), text(True)
    assert "module_attrs" not in plain
    assert "helpers.K=2.0" in folded and "helpers.op=ufunc(numpy.sin)" in folded
    helpers.K = 3.0
    assert text(False) == plain and "helpers.K=3.0" in text(True)
    helpers.op = np.cos
    assert text(False) == plain and "helpers.op=ufunc(numpy.cos)" in text(True)


def test_the_best_effort_walk_gives_a_module_attribute_without_a_fingerprint_a_placeholder():
    """With ``fold_module_attrs``, a module attribute without a fingerprint gets a placeholder.

    The value is also appended to ``opaque``. Two bodies that differ only in such an attribute have one text. The
    values in ``opaque`` differ, so ``@proxy`` can distinguish the two bodies within one process, as it does for two
    bodies that capture such values.
    """
    import ctypes

    libm = open_libm()
    if libm is None:
        pytest.skip("No math library discoverable to take two distinct symbol addresses from")
    proto = ctypes.CFUNCTYPE(ctypes.c_double, ctypes.c_double)
    helpers = types.ModuleType("helpers")

    def f(x):
        return helpers.fp(x)

    texts, opaques = [], []
    for symbol in (libm.floor, libm.ceil):
        helpers.fp = proto(ctypes.cast(symbol, ctypes.c_void_p).value)
        opaque = []
        texts.append(_fingerprint_function_best_effort(f, opaque, fold_module_attrs=True))
        assert opaque and opaque[-1] is helpers.fp, "the attribute's value did not join the opaque values"
        opaques.append(opaque)
    assert "helpers.fp=<opaque:" in texts[0]
    assert texts[0] == texts[1]
    assert not _opaque_values_match(*opaques)


def test_the_best_effort_walk_folds_a_helper_with_the_module_attributes_that_the_helper_reads():
    """With ``fold_module_attrs``, the text of a jitted helper that the function calls holds what the helper reads.

    The function reads no module attribute itself. Its helper calls ``helpers.op``, and numba compiles the ufunc that
    the attribute holds into the helper and so into the function.
    """
    helpers = types.ModuleType("helpers")

    @njit
    def helper(x):
        return helpers.op(x)

    def f(x):
        return helper(x)

    texts = {}
    for fold in (False, True):
        texts[fold] = []
        for op in (np.sin, np.cos):
            helpers.op = op
            texts[fold].append(_fingerprint_function_best_effort(f, fold_module_attrs=fold))
    assert texts[False][0] == texts[False][1]
    assert texts[True][0] != texts[True][1]


def test_the_module_attribute_walk_asks_opaque_text_for_a_value_that_it_would_leave_out_or_raise_for():
    """With ``opaque_text``, the module-attribute walk folds the text that the callback gives a value without a fingerprint.

    Without the callback, the walk leaves out data without a fingerprint, such as a tuple that holds a numba type, and
    it raises for an ``@intrinsic`` of the user's. The callback receives each such value in the order of the walk.
    """
    helpers = types.ModuleType("helpers")
    helpers.T = (float32,)

    @intrinsic
    def g(typingctx, x):
        def codegen(context, builder, sig, args):
            return args[0]
        return x(x), codegen

    helpers.g = g
    asked = []

    def opaque_text(value):
        asked.append(value)
        return "<asked>"

    namespace = {"helpers": helpers}
    text = _fingerprint_module_attrs({"T", "g"}, namespace, set(), True, opaque_text)
    assert text == ";module_attrs=[helpers.T=<asked>;helpers.g=<asked>]"
    assert asked == [helpers.T, helpers.g]
    assert _fingerprint_module_attrs({"T"}, namespace, set(), True) == ""
    with pytest.raises(_Unfingerprintable):
        _fingerprint_module_attrs({"g"}, namespace, set(), True)


def _hashed(text):
    """Return what the fingerprint writes for a container with that text: the SHA-256 of a text over 72 characters."""
    if len(text) <= 72:
        return text
    return f"sha256({hashlib.sha256(text.encode('utf-8')).hexdigest()})"


def test_the_fingerprint_writes_a_long_container_as_the_hash_of_its_text():
    """The fingerprint writes a tuple, a list, a set or a dict whose text has over 72 characters as a SHA-256.

    The rule applies at every place that holds the container. The text therefore does not depend on whether two
    places hold one object or two equal objects. A text of at most 72 characters is written unchanged, and a value that
    holds no long container has the text that it had without the rule.
    """
    numbers = tuple(float(number) for number in range(20))
    in_order = ",".join(repr(number) for number in numbers)
    sorted_texts = sorted(repr(number) for number in numbers)
    cases = [
        (numbers, f"tuple[{in_order}]"),
        (list(numbers), f"list[{in_order}]"),
        (set(numbers), f"set[{','.join(sorted_texts)}]"),
        (frozenset(numbers), f"frozenset[{','.join(sorted_texts)}]"),
        (dict.fromkeys(numbers, 1.0), "dict[" + ",".join(f"{key}:1.0" for key in sorted_texts) + "]"),
    ]
    for held, content in cases:
        hashed = _hashed(content)
        assert len(content) > 72 and hashed != content and _canon_value(held, set()) == hashed
        assert _canon_value((held, held), set()) == _hashed(f"tuple[{hashed},{hashed}]")
        in_a_list = _hashed(f"list[{hashed}]")
        assert _canon_value({"a": held, "b": [held]}, set()) == _hashed(f"dict['a':{hashed},'b':{in_a_list}]")
    equal = tuple(list(numbers))
    assert equal == numbers and equal is not numbers
    assert _canon_value((numbers, equal), set()) == _canon_value((numbers, numbers), set())

    # The text of a tuple that holds one string has nine characters besides the string. A text of 72 characters is as
    # long as the hash, and it is written unchanged.
    at_the_limit, over_the_limit = f"tuple['{'x' * 63}']", f"tuple['{'x' * 64}']"
    assert len(at_the_limit) == 72 and _canon_value(("x" * 63,), set()) == at_the_limit
    assert _canon_value(("x" * 64,), set()) == _hashed(over_the_limit) != over_the_limit
    # The rule counts characters, not bytes. This text has 49 characters and 89 bytes in UTF-8.
    outside_ascii = f"tuple['{chr(233) * 40}']"
    assert len(outside_ascii) == 49 and len(outside_ascii.encode("utf-8")) == 89
    assert _canon_value((chr(233) * 40,), set()) == outside_ascii
    assert _canon_value((1.0, [2.0, {3.0}], {"a": (4.0,)}), set()) == "tuple[1.0,list[2.0,set[3.0]],dict['a':tuple[4.0]]]"


def test_the_walk_of_one_function_computes_the_text_of_a_container_once(monkeypatch):
    """The walk of one function computes the text of a container that many containers share once.

    Forty containers, each of which holds the one before it twice, have 2**40 paths to the first, and the walk computes
    forty texts. The walk keeps the record of the texts for the functions that it is inside, and it starts a new
    record each time that it enters a function. A caller and a helper that each read one tuple under two names
    therefore compute the text of the tuple once each.

    The last part nests thirty functions. Each of them holds the one before it in a tuple, as a default and in a list
    on a module. The list also holds a value without a text, so the walk leaves the list out. The walk still computes
    the text of each tuple once in each function and mode, because the record keeps a text that the walk computed for
    data that it left out.
    """
    calls = []
    real = fingerprint._canon_value

    def counted(value, seen, fold_named=False):
        calls.append(value)
        assert len(calls) < 100_000, "the walk computes the text of a shared container again"
        return real(value, seen, fold_named)

    monkeypatch.setattr(fingerprint, "_canon_value", counted)
    numbers = tuple(float(number) for number in range(20))
    first = _canon_value(numbers, set())
    wraps = [
        (lambda held: (held, held), lambda text: f"tuple[{text},{text}]"),
        (lambda held: [held, held], lambda text: f"list[{text},{text}]"),
        (lambda held: {"a": held, "b": held}, lambda text: f"dict['a':{text},'b':{text}]"),
        (lambda held: frozenset([(held, 1.0), (held, 2.0)]),
         lambda text: "frozenset[" + ",".join(sorted(_hashed(f"tuple[{text},{n}]") for n in (1.0, 2.0))) + "]"),
    ]
    for wrap, content in wraps:
        nested, text = numbers, first
        for _ in range(40):
            nested, text = wrap(nested), _hashed(content(text))
        assert _canon_value(nested, set()) == text
        body = _make("def f(x):\n    return len(NESTED) + x\n", NESTED=nested)
        for mode in (False, True, _FOLD_NAMED_FOR_ALIAS):
            calls.clear()
            assert f"NESTED={_canon_value(nested, set(), mode)}" in _fingerprint_function(body, set(), mode), mode

    # Only the tuple holds this string, so the walk calls _canon_value for the string once for each time that it
    # computes the text of the tuple.
    only_here = "a string that one tuple holds"
    marked = (only_here, *numbers)
    helper = _make("def f(x):\n    return len(A) + len(B) + x\n", A=marked, B=marked)
    caller = _make("def f(x):\n    return len(A) + len(B) + helper(x)\n", A=marked, B=marked, helper=helper)
    for mode in (False, True, _FOLD_NAMED_FOR_ALIAS):
        calls.clear()
        _fingerprint_function(caller, set(), mode)
        assert sum(value is only_here for value in calls) == 2, mode

    held = numbers
    for level in range(30):
        helpers = types.ModuleType("helpers")
        helpers.K, helpers.D = float(level), [held, object()]
        f = _make("def f(x, cfg, t=T):\n    return x * helpers.K + cfg.D + len(t)\n", helpers=helpers, T=held)
        held = (f, float(level))
    for mode in (False, True, _FOLD_NAMED_FOR_ALIAS):
        calls.clear()
        assert "helpers.D" not in _fingerprint_function(f, set(), mode), mode


def test_the_fingerprint_of_a_set_or_a_dict_does_not_depend_on_its_order():
    """Two equal sets, or two equal dicts, that iterate in different orders have the same text.

    The walk sorts the texts of the elements of a set, and it sorts the pairs of the texts of the keys and the values
    of a dict. The elements and the values here hold one long tuple. Two keys of the last dict have the same text.
    """
    numbers = tuple(float(number) for number in range(20))
    one_text, two_text = (_canon_value((numbers, number), set()) for number in (1.0, 2.0))
    low, high = sorted([one_text, two_text])
    assert low.startswith("sha256(") and low != high

    class Either(frozenset):
        backwards = False

        def __iter__(self):
            elements = sorted(frozenset.__iter__(self), key=lambda element: element[1])
            return iter(elements[::-1] if self.backwards else elements)

    one, other = Either([(numbers, 1.0), (numbers, 2.0)]), Either([(numbers, 1.0), (numbers, 2.0)])
    other.backwards = True
    assert list(one) == list(other)[::-1]
    assert _canon_value(one, set()) == _hashed(f"Either[{low},{high}]") == _canon_value(other, set())

    first, second = {"a": (numbers, 1.0), "b": (numbers, 2.0)}, {"b": (numbers, 2.0), "a": (numbers, 1.0)}
    assert list(first) == list(second)[::-1]
    assert _canon_value(first, set()) == _hashed(f"dict['a':{one_text},'b':{two_text}]") == _canon_value(second, set())

    # The two keys are two functions with the same code, so they have the same text.
    twins = [_make("def f(x):\n    return x\n") for _ in range(2)]
    key = _canon_value(twins[0], set())
    assert key == _canon_value(twins[1], set())
    first = {twins[0]: (numbers, 1.0), twins[1]: (numbers, 2.0)}
    second = {twins[1]: (numbers, 2.0), twins[0]: (numbers, 1.0)}
    assert _canon_value(first, set()) == _hashed(f"dict[{key}:{low},{key}:{high}]") == _canon_value(second, set())


def test_the_record_of_container_texts_is_kept_for_the_functions_that_the_walk_is_inside(monkeypatch):
    """The walk does not use a text that it computed inside a function for the same container outside that function.

    ``table`` is a list that holds a function which reads the list. Inside the function, the walk writes
    ``recursive(<name>)`` for the function in the text of the list. Outside the function, the text of the list holds
    the text of the function. A tuple holds the function first and the list second, so the walk computes the text of
    the list inside the function first. The text of the tuple still holds the text that the list has outside.

    The second part covers a result that is a text in one place and an exception in the other. ``helpers.D`` is a list
    of ``x`` and ``h``. ``x`` has a text only for an alias, because its default is a numba type. ``h`` has a text only
    without ``fold_named``. ``y`` reads ``helpers.D`` by an attribute name, the tuple ``held`` holds ``y``, and ``x``
    reads ``held``. Outside ``x``, the list has no text in any mode, and the walk for an alias leaves it out. Inside
    ``x``, the list has a text without ``fold_named``, because ``x`` is ``recursive(x)`` in it, and the walk raises. The
    root reads ``held`` first and ``x`` second, so the walk computes the text of ``held`` outside ``x`` first, and it
    still raises inside ``x``. In the third case, ``x`` does not read ``held`` itself: ``x`` calls a function that a
    module holds, and that function reads ``held``. The walk follows such a function only with ``fold_named``. Each
    result is the same when the record keeps nothing.
    """
    table = [float(number) for number in range(20)]
    reader = _make("def f(x):\n    return len(TABLE) + x\n", TABLE=table)
    table.append(reader)
    inside = _hashed("list[" + ",".join([*(repr(number) for number in table[:20]), "function(recursive(f))"]) + "]")
    outside = _canon_value(table, set())
    assert f"TABLE={inside}" in _canon_value(reader, set()) and outside != inside
    path = _Path()
    expected = _hashed(f"tuple[{_canon_value(reader, set())},{outside},{outside}]")
    assert _canon_value((reader, table, table), path) == expected
    assert path.texts[id(table), False] == (outside, table)

    class KeepsNothing(dict):
        def __setitem__(self, key, value):
            pass

    class PathWithoutARecord(_Path):
        def __init__(self, ids=()):
            super().__init__(ids)
            self.texts = KeepsNothing()

    for case in ("x first", "h first", "through a module"):
        for path_class in (_Path, PathWithoutARecord):
            other = types.ModuleType("other")
            other.op = _make("def f(x):\n    return OBJ.k + x\n", OBJ=object())
            h = _make("def f(x):\n    return other.op(x)\n", other=other)
            helpers = types.ModuleType("helpers")
            helpers.K = 2.0
            y = _make("def f(x, cfg):\n    return x * helpers.K + cfg.D\n", helpers=helpers)
            held = (y, *(float(number) for number in range(20)))
            if case == "through a module":
                more = types.ModuleType("more")
                more.fn = _make("def f(x):\n    return len(C) + x\n", C=held)
                x = _make("def f(x, t=float64):\n    return more.fn(x) + t(x)\n", more=more, float64=float64)
            else:
                x = _make("def f(x, t=float64):\n    return len(C) + t(x)\n", C=held, float64=float64)
            helpers.D = [x, h] if case == "x first" else [h, x]
            root = _make("def f(x):\n    return len(A) + B(x)\n", A=held, B=x)
            monkeypatch.setattr(fingerprint, "_Path", path_class)
            assert "helpers.D" not in _fingerprint_function(y, set(), _FOLD_NAMED_FOR_ALIAS), case
            with pytest.raises(_Unfingerprintable):
                _fingerprint_function(root, set(), _FOLD_NAMED_FOR_ALIAS)


def test_the_search_for_a_text_without_fold_named_uses_the_functions_that_the_walk_is_inside():
    """A function has no text if it reads data on a module that has a text only without ``fold_named``.

    ``helpers.D`` is a list of ``g`` and ``h``. ``g`` uses the name ``D`` and has a numba type as a default, which has a
    text only for an alias. ``h`` calls a function that reads a value without a text, so ``h`` has a text only without
    ``fold_named``. The walk of ``g`` for an alias finds no text for the list. It then searches for a text of the list
    without ``fold_named``. The walk is inside ``g``, so ``g`` is ``recursive(g)`` in that text, and the list has a
    text. The walk therefore raises. A search that started with no functions would walk ``g`` and find no text for its
    default. The walk would then leave the list out, and two functions that differ only in ``h`` would have one
    fingerprint.
    """
    other = types.ModuleType("other")
    other.op = _make("def f(x):\n    return OBJ.k + x\n", OBJ=object())
    helpers = types.ModuleType("helpers")
    helpers.K = 2.0
    g = _make("def f(x, cfg, t=float64):\n    return x * helpers.K + cfg.D + t(1)\n", helpers=helpers, float64=float64)
    helpers.D = [g, _make("def f(x):\n    return other.op(x)\n", other=other)]
    assert "helpers.D" not in _fingerprint_function(_make("def f(x, cfg):\n    return helpers.K + cfg.D\n",
                                                          helpers=helpers), set(), _FOLD_NAMED_FOR_ALIAS)
    with pytest.raises(_Unfingerprintable):
        _fingerprint_function(g, set(), _FOLD_NAMED_FOR_ALIAS)


def test_the_record_of_container_texts_is_kept_for_each_mode_and_holds_each_container():
    """The record of one walk has an entry for each mode of a container, and each entry holds the container.

    The text of a container depends on ``fold_named``, so the record keeps one text for each mode. The record holds
    each container that it names, so Python cannot give the id of one to another object during the walk. A qualified
    name can hold a lone surrogate, which UTF-8 does not encode. The hash is taken of the bytes that ``surrogatepass``
    gives for it.
    """
    helpers = types.ModuleType("helpers")
    helpers.op = math.sin
    held = (_make("def f(x):\n    return helpers.op(x)\n", helpers=helpers), 1.0)
    plain, named = _canon_value(held, set()), _canon_value(held, set(), True)
    assert plain != named
    path = _Path()
    assert [_canon_value(held, path), _canon_value(held, path, True), _canon_value(held, path)] == [plain, named, plain]
    assert path.texts[id(held), False] == (plain, held) and path.texts[id(held), True] == (named, held)

    # Each iteration of this list makes a new list, and only the record still holds the one before it.
    class Fresh(list):
        def __iter__(self):
            return ([float(number)] * 30 for number in range(8))

    lists = [_hashed("list[" + ",".join([repr(float(number))] * 30) + "]") for number in range(8)]
    assert len(set(lists)) == 8 and _canon_value(Fresh(), set()) == _hashed(f"Fresh[{','.join(lists)}]")

    odd = _make("def f(x):\n    return x\n")
    odd.__qualname__ = "\ud800"
    content = f"tuple[{_canon_value(odd, set())},1.0]"
    encoded = b"\xed\xa0\x80".join(part.encode("utf-8") for part in content.split("\ud800"))
    assert "\ud800" in content and _canon_value((odd, 1.0), set()) == f"sha256({hashlib.sha256(encoded).hexdigest()})"


def test_the_walk_for_an_alias_records_the_enum_classes_of_a_container_at_each_place(monkeypatch):
    """The list of enum classes holds the classes of a container once for each place that holds the container.

    Two enum classes with one name and the same members have one text, and numbox compares the classes that two bodies
    with one alias read, pair by pair. A text from the record of container texts would add no class for its place.
    Two bodies that differ only in the class at that place would then compare as one body. ``_container_text``
    therefore does not record a container in which the walk for an alias met an enum class. ``P`` and ``Q`` hold the
    two classes, and ``R`` is the object of ``P`` in one function and the object of ``Q`` in the other. The cases are a
    short tuple, a long tuple, a member, a tuple in a tuple, a list, a dict and a tuple with a function that reads a
    member.

    The walk records such a container if no list is set, and a walk in another mode records it too. The walk for an
    alias still records a container without an enum class after it has met an enum class.
    """
    from numbox.utils.fingerprint import _ENUM_CLASSES_MET

    first, second = enum.Enum("Scale", {"A": 1}), enum.Enum("Scale", {"A": 1})
    numbers = tuple(float(number) for number in range(20))

    def walk_with_a_list(function_or_value, path=None):
        met = []
        token = _ENUM_CLASSES_MET.set(met)
        try:
            if path is None:
                return _fingerprint_function(function_or_value, set(), _FOLD_NAMED_FOR_ALIAS), met
            return [_canon_value(function_or_value, path, mode) for mode in (_FOLD_NAMED_FOR_ALIAS, True)], met
        finally:
            _ENUM_CLASSES_MET.reset(token)

    wraps = [lambda held: (held, 0.0), lambda held: (held, *numbers), lambda held: (held.A, 0.0),
             lambda held: ((held, 0.0), 1.0), lambda held: [held], lambda held: {"k": held},
             lambda held: (_make("def f(x):\n    return E.A.value + x\n", E=held), 0.0)]
    source = "def f(x):\n    return len(P) + len(Q) + len(R) + x\n"
    for wrap in wraps:
        p, q = wrap(first), wrap(second)
        assert _canon_value(p, set(), _FOLD_NAMED_FOR_ALIAS) == _canon_value(q, set(), _FOLD_NAMED_FOR_ALIAS)
        text, met = walk_with_a_list(_make(source, P=p, Q=q, R=p))
        other_text, other_met = walk_with_a_list(_make(source, P=p, Q=q, R=q))
        assert text == other_text
        assert met == [first, second, first] and other_met == [first, second, second]

        path = _Path()
        _, met = walk_with_a_list(p, path)
        assert met == [first]
        assert (id(p), True) in path.texts and (id(p), _FOLD_NAMED_FOR_ALIAS) not in path.texts
        path = _Path()
        _canon_value(p, path, _FOLD_NAMED_FOR_ALIAS)
        assert (id(p), _FOLD_NAMED_FOR_ALIAS) in path.texts

    # Ten tuples that each hold the one before it twice have 2**10 paths to the first. The first holds the class.
    nested = (first, 0.0)
    for _ in range(10):
        nested = (nested, nested)
    _, met = walk_with_a_list(_make("def f(x):\n    return len(NESTED) + x\n", NESTED=nested))
    assert met == [first] * 2 ** 10

    calls = []
    real = fingerprint._canon_value

    def counted(value, seen, fold_named=False):
        calls.append(value)
        assert len(calls) < 100_000, "the walk computes the text of a shared container again"
        return real(value, seen, fold_named)

    monkeypatch.setattr(fingerprint, "_canon_value", counted)
    nested = numbers
    for _ in range(40):
        nested = (nested, nested)
    # The walk takes the globals in the order of their names, so it meets the class before the tuples.
    _, met = walk_with_a_list(_make("def f(x):\n    return A.A.value + len(NESTED) + x\n", A=first, NESTED=nested))
    assert met == [first]
