"""Tests of numbox's part of numba's cache key, the decorators that add it, and the functions that numbox keys.

numbox's part holds numbox's version, the jit options as numba compiles them, and the settings in ``KEYED_SETTINGS``.
The tests check that a change of a setting or an option changes the key, in this process and in child processes that
share one ``NUMBA_CACHE_DIR``. They check that ``numbox_njit``, ``numbox_cfunc``, ``cres``, ``proxy`` and the work
builder key what they compile, and that an option the key cannot hold makes the function compile without a cache, with
an ``UncachedWarning``. The last tests check how importing ``numbox.core`` installs the key. The repair of a cached
caller of a proxied function is tested in ``test_proxy_cache_stale.py``.
"""
import ast
import collections
import inspect
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys

from concurrent.futures import ThreadPoolExecutor

import numba
import numbox
import numpy as np
import pytest

from numba import njit
from numba.core import compiler as numba_compiler, config as numba_config
from numba.core.compiler import Compiler
from numba.core.cpu_options import FastMathOptions, InlineOptions, ParallelOptions
from numba.core.registry import cpu_target
from numba.experimental import jitclass

from numbox.core import cache_key
from numbox.core.cache_key import (
    KEYED_SETTINGS, UNKEYED_SETTINGS, UncachedWarning, explain_cache_key, numbox_cfunc, numbox_njit,
)
from numbox.core.proxy import proxy as proxy_module
from numbox.core.proxy.proxy import proxy
from numbox.core.work import builder
from numbox.utils import highlevel


def _child_env(cache_dir, **extra):
    """Return the environment for a child process that caches in ``cache_dir``, with ``extra`` added.

    The keyed settings and ``NUMBOX_JIT_OPTIONS`` are removed, so the child runs under numba's defaults and numbox's
    default options. ``PYTHONPATH`` holds this process's ``sys.path``, and bytecode writing is disabled.
    """
    env = {k: v for k, v in os.environ.items() if k not in KEYED_SETTINGS and k != "NUMBOX_JIT_OPTIONS"}
    env["NUMBA_CACHE_DIR"] = str(cache_dir)
    env["PYTHONPATH"] = os.pathsep.join(sys.path)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.update(extra)
    return env


def _run(script, env, out, *args):
    """Run ``script`` in a child process, assert that it succeeds, and return the JSON report that it writes to ``out``.

    The child writes its report to a file, not to stdout, because several settings make numba print its dumps to
    stdout.
    """
    r = subprocess.run(
        [sys.executable, str(script), str(out), *args],
        capture_output=True, text=True, encoding="utf-8", errors="replace", env=env,
    )
    assert r.returncode == 0, f"{script.name} {args} failed:\n{r.stderr[-4000:]}"
    with open(out, encoding="utf-8") as f:
        return json.load(f)


# ---- The classification ----

_ENVIRON_READ = re.compile(
    r"""os\.environ(?:\.get)?\s*[\[(]\s*['"](NUMBA_[A-Z0-9_]+)['"]|['"](NUMBA_[A-Z0-9_]+)['"]\s+in\s+os\.environ"""
)


def test_every_setting_numba_reads_is_classified():
    """Every ``NUMBA_*`` setting that the installed numba reads is in ``KEYED_SETTINGS`` or in ``UNKEYED_SETTINGS``.

    A numba release that reads a new setting fails this test in the CI cell that runs it, because the setting may change
    the code numba emits, and the key must then hold it. numba reads most settings in ``config.py`` and a few through
    ``os.environ`` in other modules, so the test scans both and skips numba's own tests. It also checks that no setting
    is in both tables.
    """
    read = set(re.findall(r'"(NUMBA_[A-Z0-9_]+)"', inspect.getsource(numba_config)))
    root = pathlib.Path(numba.__file__).parent
    for path in root.rglob("*.py"):
        rel = path.relative_to(root).as_posix()
        if rel.startswith("tests/") or "/tests/" in rel:
            continue
        for match in _ENVIRON_READ.finditer(path.read_text(encoding="utf-8", errors="replace")):
            read.add(match.group(1) or match.group(2))
    assert not set(KEYED_SETTINGS) & set(UNKEYED_SETTINGS)
    unclassified = read - set(KEYED_SETTINGS) - set(UNKEYED_SETTINGS)
    assert not unclassified, f"numba {numba.__version__} reads settings nobody has classified: {sorted(unclassified)}"


def test_every_keyed_setting_names_the_config_attribute_numba_reads_it_into():
    source = inspect.getsource(numba_config)
    for env, attribute in KEYED_SETTINGS.items():
        if f'"{env}"' not in source:
            continue
        assert re.search(rf'^\s*{attribute}\s*=\s*_readenv\(\s*"{env}"', source, re.M), (env, attribute)
        assert hasattr(numba_config, attribute), (env, attribute)


# ---- The key, in code ----

@numbox_njit(cache=True)
def _keyed_for_settings(x):
    return x + 1


def _key_of(func):
    """Return the key under which numba's cache would now look up ``func`` for an ``int64`` argument.

    The key ends with numbox's part if numbox keys ``func``.
    """
    return func._cache._index_key((numba.int64,), cpu_target.target_context.codegen())


@pytest.mark.parametrize("env", sorted(KEYED_SETTINGS))
def test_a_setting_changed_in_code_changes_the_key(env, monkeypatch):
    """A keyed setting assigned in ``numba.config`` changes the key of the next lookup.

    numbox reads each setting from ``numba.config`` whenever numba looks the function up in its cache.
    """
    key_before = _key_of(_keyed_for_settings)
    monkeypatch.setattr(numba_config, KEYED_SETTINGS[env], "numbox-test-value", raising=False)
    assert explain_cache_key(_keyed_for_settings)["settings"][env] == "'numbox-test-value'"
    key_after = _key_of(_keyed_for_settings)
    assert key_after != key_before
    assert repr((env, "'numbox-test-value'")) in key_after[-1][2]


def test_the_key_is_numbas_with_numboxs_version_flags_and_settings_beside_it(monkeypatch):
    """numbox appends one part to numba's key, and only for a function that it keys.

    The part holds numbox's version, the flags and the settings. A plain ``njit`` of the same function is cached under
    numba's key alone, and a different numbox version gives a different key.
    """
    plain = njit(cache=True)(_keyed_for_settings.py_func)
    numbas = _key_of(plain)
    key = _key_of(_keyed_for_settings)
    assert key[:-1] == numbas
    explained = explain_cache_key(_keyed_for_settings)
    assert key[-1] == (numbox.__version__, explained["flags"], cache_key._settings_canon())
    monkeypatch.setattr(numbox, "__version__", "0.0.0+numbox-test")
    assert _key_of(_keyed_for_settings)[-1][0] == "0.0.0+numbox-test"
    assert _key_of(plain) == numbas


def test_numbas_opt_level_keeps_max_apart_from_three():
    """The key holds ``'max'`` for ``NUMBA_OPT=max`` and ``3`` for ``NUMBA_OPT=3``.

    numba reads ``max`` into an ``int`` of value 3 that stores ``'max'`` in ``_raw_value``, and it configures its code
    generator differently for ``max``. The test also checks that a bool and the equal int have the same text.
    """
    assert cache_key._setting_value(numba_config._OptLevel("max")) == "'max'"
    assert cache_key._setting_value(numba_config._OptLevel(3)) == "3"
    assert cache_key._setting_value(3) == "3"
    assert cache_key._setting_value(True) == cache_key._setting_value(1)


_SHARED_OPTIONS = '''
import json
import sys

import numba
import numpy as np

from numbox.core.cache_key import numbox_njit

shared = numbox_njit(cache=True, parallel=True, locals={"acc": numba.float64})


def total(n):
    acc = 0.0
    for i in numba.prange(n):
        acc += i
    return acc


def doubled(n):
    acc = 0.0
    for i in numba.prange(n):
        acc += 2 * i
    return acc


total_, doubled_ = shared(total), shared(doubled)
results = [total_(3), total_(np.int32(3)), doubled_(3)]
with open(sys.argv[1], "w", encoding="utf-8") as out:
    json.dump([results, [sum(f.stats.cache_hits.values()) for f in (total_, doubled_)]], out)
'''


def test_options_numba_changes_in_a_compile_key_every_compile_alike_in_the_next_process(tmp_path):
    """A second process loads every entry that the first saved, although numba's first compile changes ``locals``.

    One ``numbox_njit`` call decorates two functions, which therefore share one ``locals`` dict, and one of them
    compiles for two signatures. numba's SSA pass adds names to ``locals`` during a compile, and a cache hit adds none.
    The second process must still load all three entries.
    """
    script = tmp_path / "shared_options.py"
    script.write_text(_SHARED_OPTIONS, encoding="utf-8")
    cache = tmp_path / "cache"
    assert _run(script, _child_env(cache), tmp_path / "one.json") == [[3.0, 3.0, 6.0], [0, 0]]
    assert _run(script, _child_env(cache), tmp_path / "two.json") == [[3.0, 3.0, 6.0], [2, 1]]


# ---- Settings, across processes ----

_SWEEP_MODULE = '''
import numpy as np
from numba import prange

from numbox.core.cache_key import numbox_njit


@numbox_njit(cache=True)
def index(a, i):
    return a[i]


@numbox_njit(cache=True, parallel=True)
def parallel_tuple(a, b, c):
    t = (a, b, c)
    out = np.empty_like(a)
    for i in prange(a.shape[0]):
        out[i] = t[0][i] + t[1][i] + t[2][i]
    return out
'''

_SWEEP_RUN = '''
import json
import sys

import numpy as np
from numba.core import config

import sweep_module
from numbox.core.cache_key import KEYED_SETTINGS, _setting_value

out = {"settings": {env: _setting_value(getattr(config, attr, None)) for env, attr in KEYED_SETTINGS.items()}}
a = np.arange(3.0)
out["index"] = float(sweep_module.index(a, 1))
out["index_hits"] = sum(sweep_module.index.stats.cache_hits.values())
out["index_misses"] = sum(sweep_module.index.stats.cache_misses.values())
if out["settings"]["NUMBA_BOUNDSCHECK"] == "1":
    try:
        sweep_module.index(a, 5)
        out["out_of_bounds"] = "no error"
    except IndexError:
        out["out_of_bounds"] = "IndexError"
if "parallel" in sys.argv[2:]:
    try:
        out["parallel_tuple"] = float(sweep_module.parallel_tuple(a, a, a).sum())
        out["parallel_tuple_hits"] = sum(sweep_module.parallel_tuple.stats.cache_hits.values())
    except Exception as exc:
        out["parallel_tuple"] = type(exc).__name__
with open(sys.argv[1], "w", encoding="utf-8") as f:
    json.dump(out, f)
'''

#: The value to which the sweep sets each keyed setting, other than numba's default. The sweep sets
#: ``NUMBA_ENABLE_AVX`` to the opposite of the value that the first child reports, because numba's default for that
#: setting depends on the host.
_FLIPS = {
    "NUMBA_BOUNDSCHECK": "1",
    "NUMBA_OPT": "0",
    "NUMBA_LOOP_VECTORIZE": "0",
    "NUMBA_SLP_VECTORIZE": "1",
    "NUMBA_DEBUGINFO": "1",
    "NUMBA_ENABLE_PROFILING": "1",
    "NUMBA_EXTEND_VARIABLE_LIFETIMES": "1",
    "NUMBA_LLVM_REFPRUNE_PASS": "0",
    "NUMBA_LLVM_REFPRUNE_FLAGS": "per_bb",
    "NUMBA_DEBUG_NRT": "1",
    "NUMBA_DEBUG_NRT_STACK_LIMIT": "5",
    "NUMBA_FULL_TRACEBACKS": "1",
    "NUMBA_DEVELOPER_MODE": "1",
    "NUMBA_DEBUG_JIT": "1",
    "NUMBA_DEBUG_ARRAY_OPT": "1",
    "NUMBA_DEBUG_ARRAY_OPT_RUNTIME": "1",
    "NUMBA_PARFOR_MAX_TUPLE_SIZE": "2",
    "NUMBA_GDB_BINARY": "gdb-of-the-cache-key-test",
    "NUMBA_DUMP_ASSEMBLY": "1",
    "NUMBA_DEBUG": "1",
    "NUMBA_DIFF_IR": "1",
    "NUMBA_DISABLE_INTEL_SVML": "1",
}


def test_the_sweep_flips_every_keyed_setting_but_enable_avx():
    assert set(_FLIPS) | {"NUMBA_ENABLE_AVX"} == set(KEYED_SETTINGS)


def test_every_keyed_setting_misses_when_flipped_and_hits_when_flipped_back(tmp_path):
    """A child process misses the cache under a changed keyed setting and hits it again under numba's defaults.

    A first child compiles and caches under numba's defaults. For each setting, a child with the setting changed must
    miss the cache. It must also show the setting's effect if the probe can observe it: ``NUMBA_BOUNDSCHECK`` makes an
    index past the end raise ``IndexError``, and ``NUMBA_PARFOR_MAX_TUPLE_SIZE`` makes the parallel function fail to
    compile. A later child that runs under numba's defaults again must then load the first entry. The test gives each
    setting its own copy of the first cache, so it can check the settings in parallel threads.
    """
    (tmp_path / "sweep_module.py").write_text(_SWEEP_MODULE, encoding="utf-8")
    script = tmp_path / "sweep_run.py"
    script.write_text(_SWEEP_RUN, encoding="utf-8")
    base = tmp_path / "cache"
    cold = _run(script, _child_env(base), tmp_path / "cold.json", "parallel")
    assert (cold["index"], cold["index_hits"], cold["index_misses"]) == (1.0, 0, 1)
    assert cold["parallel_tuple"] == 9.0
    flips = dict(_FLIPS, NUMBA_ENABLE_AVX="0" if cold["settings"]["NUMBA_ENABLE_AVX"] == "1" else "1")
    source = inspect.getsource(numba_config)
    # The sweep skips a setting that this numba version does not read.
    flips = {env: value for env, value in flips.items() if f'"{env}"' in source}

    def flip(env):
        cache = tmp_path / f"cache-{env}"
        shutil.copytree(base, cache)
        args = ("parallel",) if env == "NUMBA_PARFOR_MAX_TUPLE_SIZE" else ()
        flipped = _run(script, _child_env(cache, **{env: flips[env]}), tmp_path / f"{env}-flipped.json", *args)
        back = _run(script, _child_env(cache), tmp_path / f"{env}-back.json", "parallel")
        return env, flipped, back

    with ThreadPoolExecutor(max_workers=max(2, os.cpu_count() or 2)) as pool:
        results = {env: (flipped, back) for env, flipped, back in pool.map(flip, sorted(flips))}
    for env, (flipped, back) in results.items():
        assert flipped["settings"][env] != cold["settings"][env], f"{env}={flips[env]} did not take"
        assert (flipped["index"], flipped["index_misses"]) == (1.0, 1), f"{env} flipped was served the default's binary"
        assert (back["index_hits"], back["parallel_tuple_hits"]) == (1, 1), f"{env} flipped back missed"
    assert results["NUMBA_BOUNDSCHECK"][0]["out_of_bounds"] == "IndexError"
    assert results["NUMBA_PARFOR_MAX_TUPLE_SIZE"][0]["parallel_tuple"] == "UnsupportedParforsError"


# ---- The opt-in ----

def _plain(x):
    return x + 1


def test_numbox_njit_keys_lazy_and_eager_compiles_and_njit_does_not():
    lazy = numbox_njit(cache=True)(_plain)
    eager = numbox_njit("float64(float64)", cache=True)(_plain)
    called = numbox_njit(_plain, cache=True)
    plain = njit(cache=True)(_plain)
    for keyed in (lazy, eager, called):
        assert keyed._cache._numbox_keyed[0] == "njit"
        assert set(explain_cache_key(keyed)) == {"numbox", "flags", "settings"}
    with pytest.raises(ValueError, match="has no cache numbox keys"):
        explain_cache_key(plain)
    with pytest.raises(ValueError, match="has no cache numbox keys"):
        explain_cache_key(numbox_njit(_plain))
    assert eager(1.0) == 2.0


def test_numbox_cfunc_is_keyed_apart_from_an_njit_of_the_same_function():
    """numbox's part records the decorator kind, so a ``numbox_cfunc`` and a ``numbox_njit`` have separate entries.

    Under numba's key alone, an eager ``njit`` given the same signature as a numba ``Signature`` object shares the
    ``@cfunc``'s entry. numba compiles a ``@cfunc`` without the CPython wrapper (``no_cpython_wrapper`` in
    ``_CFuncCompiler._customize_flags``), so an ``njit`` that loads the ``@cfunc``'s entry crashes the process with a
    segmentation fault when Python calls it. This test passes the signature as a string, for which numba's own keys
    already differ, and checks the kind in each function's flags.
    """
    c = numbox_cfunc("float64(float64)", cache=True)(_plain)
    j = numbox_njit("float64(float64)", cache=True)(_plain)
    assert c._cache._numbox_keyed[0] == "cfunc"
    assert explain_cache_key(c)["flags"].startswith("kind=cfunc;")
    assert explain_cache_key(j)["flags"].startswith("kind=njit;")
    assert c.ctypes(1.0) == 2.0


def test_the_flags_are_in_the_key():
    fast = numbox_njit(cache=True, fastmath=True)(_plain)
    plain = numbox_njit(cache=True)(_plain)
    typed = numbox_njit(cache=True, locals={"y": numba.float32})(_plain)
    assert explain_cache_key(fast)["flags"] != explain_cache_key(plain)["flags"]
    assert ";fastmath=fastmath[fast];" in explain_cache_key(fast)["flags"]
    assert explain_cache_key(typed)["flags"] != explain_cache_key(plain)["flags"]
    assert "float32" in explain_cache_key(typed)["flags"].partition(";locals=")[2]


def test_a_set_of_fastmath_flags_and_a_dict_of_locals_are_written_in_one_order():
    """numbox writes a set of fast-math flags and a ``locals`` dict into the key in sorted order.

    The iteration order of a set of names changes with each process's hash seed. Two ``locals`` dicts that hold the
    same entries in different orders give the same types to the same variables, so their text in the key is the same.
    """
    flags = {"nnan", "ninf", "nsz", "arcp", "contract", "afn", "reassoc"}
    assert cache_key._flag_value_text(FastMathOptions(flags), "x") == "fastmath[" + ",".join(sorted(flags)) + "]"
    one = {"b": numba.float32, "a": numba.int64}
    forward = numbox_njit(cache=True, locals=one)(_plain)
    backward = numbox_njit(cache=True, locals=dict(reversed(list(one.items()))))(_plain)
    assert explain_cache_key(forward)["flags"] == explain_cache_key(backward)["flags"]


def test_options_numba_takes_in_another_form_are_keyed_as_numba_takes_them():
    """An option given in another form has the same text in the key as the plain form that numba converts it to.

    numba turns a numpy bool into a bool, a dict of fast-math flags into the set of the flags it enables, and an options
    object into its values. The key holds the options that numba compiles under.
    """
    def flags(**options):
        return explain_cache_key(numbox_njit(cache=True, **options)(_plain))["flags"]

    assert flags(boundscheck=np.True_, nogil=np.True_) == flags(boundscheck=True, nogil=True)
    assert flags(fastmath={"nnan": np.True_, "ninf": False}) == flags(fastmath={"nnan"})
    assert flags(fastmath=FastMathOptions({"nsz", "arcp"})) == flags(fastmath={"arcp", "nsz"})
    assert flags(parallel=ParallelOptions({"fusion": np.False_})) == flags(parallel=ParallelOptions({"fusion": False}))
    assert flags(parallel=ParallelOptions({"fusion": False})) != flags(parallel=True)


def _cost_model(expr, caller, callee):
    return True


def _plus_two(x):
    return x + 2


def test_a_function_as_the_inline_cost_model_compiles_uncached_with_a_warning():
    """The key holds ``inline='always'`` and ``inline='never'``, but not a function given as the cost model.

    Such a function is code, which the key does not hold, so the decorated function compiles without a cache, and
    numbox warns with ``UncachedWarning``.
    """
    assert cache_key._flag_value_text(InlineOptions("always"), "x") == "inline['always']"
    modeled = numbox_njit(cache=True, inline=_cost_model)(_plus_two)
    modeled._cache.flush()
    with pytest.warns(UncachedWarning, match="the jit flag inline is a cost model"):
        assert modeled(1) == 3
    assert modeled._cache._cache_file._load_index() == {}


def _pipeline_for(error_model):
    class Pipeline(Compiler):
        def __init__(self, typingctx, targetctx, library, args, return_type, flags, locals):
            flags = flags.copy()
            flags.error_model = error_model
            super().__init__(typingctx, targetctx, library, args, return_type, flags, locals)
    return Pipeline


def _divides_by(a, b):
    return a / b


def test_a_pipeline_class_of_ones_own_compiles_uncached_with_a_warning():
    divides = numbox_njit(cache=True, pipeline_class=_pipeline_for("numpy"))(_divides_by)
    divides._cache.flush()
    with pytest.warns(UncachedWarning, match=r"the pipeline class is _pipeline_for\.<locals>\.Pipeline, not numba's"):
        assert divides(1.0, 0.0) == np.inf
    assert divides._cache._cache_file._load_index() == {}


def _halves(a):
    return a / 2.0


class _PipelineReadAfresh:
    """A pipeline callable without a ``__qualname__`` whose ``repr`` returns a different string each time."""

    def __init__(self):
        self.reads = 0

    def __call__(self, *args):
        return Compiler(*args)

    def __repr__(self):
        self.reads += 1
        return f"a pipeline read {self.reads} times"


def test_a_pipeline_without_a_qualname_compiles_uncached_with_one_warning():
    """The refusal message names the pipeline's type, not its ``repr``, so numbox issues one ``UncachedWarning`` per
    process for a function compiled under a pipeline whose ``repr`` returns a different string each time."""
    halves = numbox_njit(cache=True, pipeline_class=_PipelineReadAfresh())(_halves)
    halves._cache.flush()
    with pytest.warns(UncachedWarning, match="the pipeline class is an instance of _PipelineReadAfresh") as caught:
        assert halves(1.0) == 0.5
        assert halves(np.float32(1.0)) == 0.5
    assert len([w for w in caught if issubclass(w.category, UncachedWarning)]) == 1
    assert halves._cache._cache_file._load_index() == {}


def test_a_type_in_locals_that_names_an_address_is_refused_and_one_that_only_reads_alike_is_not():
    for addressed in (numba.typeof(njit(_plain)), numba.deferred_type(), _Tally.class_type.instance_type):
        with pytest.raises(cache_key._Unkeyable, match="names an object by its address"):
            cache_key._type_text(addressed, "a type in locals")
    record = numba.from_dtype(np.dtype([("reg_0x04", np.int32)]))
    for stable in (record, numba.types.literal("0x04")):
        assert cache_key._type_text(stable, "a type in locals").startswith("numbatype(")


def _recompiled(x):
    return x + 1


def test_a_recompile_after_a_setting_changed_in_code_saves_the_new_value(monkeypatch):
    """A recompile after a setting changed in ``numba.config`` saves its entry under the new value.

    numbox computes its part again at each lookup and at each save, so the key of the saved entry holds the new value,
    not the value of the first compile.
    """
    recompiled = numbox_njit(cache=True)(_recompiled)
    recompiled._cache.flush()
    assert recompiled(1) == 2
    monkeypatch.setattr(numba_config, "BOUNDSCHECK", 1)
    recompiled.recompile()
    now = [dict(ast.literal_eval(key[-1][2])) for key in recompiled._cache._cache_file._load_index()]
    assert any(settings["NUMBA_BOUNDSCHECK"] == "1" for settings in now)


@jitclass([("n", numba.int64)])
class _Tally:
    def __init__(self, n):
        self.n = n


def _counts(n):
    t = _Tally(n)
    return t.n


def test_a_flag_with_no_stable_form_compiles_uncached_with_a_warning():
    """A jitclass instance type in ``locals`` makes the function compile without a cache, and numbox warns once.

    numba's text for the type holds an address that differs in every process, so the key cannot hold it.
    ``explain_cache_key`` raises ``ValueError`` for such a function.
    """
    counts = numbox_njit(cache=True, locals={"t": _Tally.class_type.instance_type})(_counts)
    with pytest.warns(UncachedWarning, match="a type in locals is the numba type"):
        assert counts(3) == 3
    assert counts._cache._cache_file._load_index() == {}
    with pytest.raises(ValueError, match="compiles without an on-disk cache"):
        explain_cache_key(counts)


_Pair = collections.namedtuple("_Pair", "a b")


def _first_of_a_pair(x):
    return _Pair(x, 2.0 * x).a


def test_explain_cache_key_names_the_cause_for_a_function_that_shares_its_cache_entry(monkeypatch):
    """``explain_cache_key`` names the shared cache entry of a function that numbox compiled without a cache.

    The two ``cres`` functions have one source and differ only in the named tuple class that a global holds. The alias
    leaves such a class out, so the two have one alias and one cache entry, and numbox compiles the second without
    numba's cache. The error for the second names that cause. It does not advise ``cache=True``, which the function
    was declared with. A ``cres`` function that was declared without a cache keeps the general error.
    """
    signature = numba.float64(numba.float64)
    first = highlevel.cres(signature, cache=True)(_first_of_a_pair)
    monkeypatch.setattr(sys.modules[__name__], "_Pair", collections.namedtuple("_Pair", "b a"))
    second = highlevel.cres(signature, cache=True)(_first_of_a_pair)
    assert (first(1.0), second(1.0)) == (1.0, 2.0)
    assert explain_cache_key(first)["alias"].startswith("numbox_")
    shared = "compiles without an on-disk cache: another function of this process has the same alias and the same cache"
    with pytest.raises(ValueError, match=shared) as raised:
        explain_cache_key(second)
    assert "cache=True" not in str(raised.value)
    with pytest.raises(ValueError, match="has no cache numbox keys"):
        explain_cache_key(highlevel.cres(signature)(_first_of_a_pair))


def test_explain_cache_key_lists_the_parts():
    parts = explain_cache_key(_keyed_for_settings)
    assert set(parts) == {"numbox", "flags", "settings"}
    assert parts["numbox"] == numbox.__version__
    assert parts["flags"].startswith("kind=njit;flags=[")
    assert set(parts["settings"]) == set(KEYED_SETTINGS)
    assert all(isinstance(value, str) for value in parts["settings"].values())


def test_the_keyed_decorators_take_numbas_arguments_unchanged():
    assert numbox_njit(signature_or_function=_plain, cache=True)._cache._numbox_keyed[0] == "njit"
    c = numbox_cfunc("float64(float64)", {}, True)(_plain)
    assert c._cache._numbox_keyed[0] == "cfunc"
    assert c.ctypes(1.0) == 2.0


@numbox_njit(cache=True)
def _divides(a, b):
    return a / b


@numbox_njit(cache=True, error_model="numpy")
def _divides_under_numpy(a, b):
    return _divides(a, b)


def test_a_callee_compiled_inside_a_caller_is_keyed_with_the_flags_it_takes_from_it():
    """A callee that numba compiles inside a caller is saved under the ``error_model`` that it takes from the caller.

    numba gives the callee the caller's ``error_model`` when the callee sets none. The callee's saved key holds
    ``'numpy'``, while the key of a direct call from Python holds ``'python'``.
    """
    _divides_under_numpy._cache.flush()
    _divides._cache.flush()
    assert _divides_under_numpy(1.0, 0.0) == np.inf
    taken = _saved_flags(_divides)
    assert taken and all(";error_model='numpy';" in flags for flags in taken)
    assert ";error_model='python';" in explain_cache_key(_divides)["flags"]


def _saved_flags(func):
    return [key[-1][1] for key in func._cache._cache_file._load_index()]


def _sums_in_parallel(n):
    acc = 0.0
    for i in numba.prange(n):
        acc += i
    return acc


def _sums_with_a_typed_local(n):
    acc = 0.0
    for i in range(n):
        acc += i
    return acc


def test_a_compile_saves_the_flags_a_later_lookup_reads():
    """numba's SSA pass adds names to ``locals`` during a compile, and the key leaves them out, so the entry that a
    compile saves has the key that a later lookup computes."""
    typed = numbox_njit(cache=True, locals={"acc": numba.float64})(_sums_with_a_typed_local)
    typed._cache.flush()
    before = explain_cache_key(typed)["flags"]
    assert typed(4) == 6.0
    assert set(typed._compiler.locals) != {"acc"}
    assert _saved_flags(typed) == [before] == [explain_cache_key(typed)["flags"]]


def test_a_parallel_dict_compiles_uncached_with_a_warning():
    """A ``parallel`` dict makes the function compile without a cache, with a warning.

    numba removes each choice from a ``parallel`` dict as it parses the dict, so a later compile given the same dict
    uses numba's defaults. The key therefore does not hold such a dict, and ``explain_cache_key`` raises ``ValueError``.
    """
    parallel = numbox_njit(cache=True, parallel={"fusion": False})(_sums_in_parallel)
    parallel._cache.flush()
    with pytest.warns(UncachedWarning, match="the jit flag parallel is a dict"):
        assert parallel(4) == 6.0
    assert parallel._cache._cache_file._load_index() == {}
    with pytest.raises(ValueError, match="the jit flag parallel is a dict"):
        explain_cache_key(parallel)


def _sums_in_parallel_given_a_dict(n):
    acc = 0.0
    for i in numba.prange(n):
        acc += 3 * i
    return acc


def _sums_in_parallel_given_a_dict_subclass(n):
    acc = 0.0
    for i in numba.prange(n):
        acc += 2 * i
    return acc


def test_a_refused_parallel_dict_reaches_numba_whole(monkeypatch):
    """numbox refuses a ``parallel`` dict before it parses the options, so numba's first compile still receives every
    choice in the dict. A dict subclass is refused in the same way."""
    seen = {}
    compile_extra = numba_compiler.compile_extra

    def recording(*args, **kwargs):
        seen.setdefault(args[2].__name__, []).append(bool(kwargs["flags"].auto_parallel.fusion))
        return compile_extra(*args, **kwargs)

    monkeypatch.setattr(numba_compiler, "compile_extra", recording)
    for given, body in (({"fusion": False}, _sums_in_parallel_given_a_dict),
                        (collections.OrderedDict(fusion=False), _sums_in_parallel_given_a_dict_subclass)):
        refused = numbox_njit(cache=True, parallel=given)(body)
        refused._cache.flush()
        with pytest.warns(UncachedWarning, match="the jit flag parallel is a dict"):
            refused(4)
        assert seen[body.__name__] == [False]


def test_a_cfuncs_key_holds_the_flags_numba_compiles_it_under():
    """numba's compiler changes a C callback's flags after it parses them: no CPython wrapper and no object mode.

    The key holds the flags as numba compiles them, so ``nopython=True``, which every C callback has, gives the same
    flags as no ``nopython`` option.
    """
    flags = explain_cache_key(numbox_cfunc("float64(float64)", cache=True)(_plain))["flags"]
    assert ";no_cpython_wrapper=True;" in flags and ";enable_pyobject=False;" in flags
    assert explain_cache_key(numbox_cfunc("float64(float64)", cache=True, nopython=True)(_plain))["flags"] == flags


def _sums_into_a_renamed_variable(n):
    x = 0
    for i in range(n):
        x = x + i
    return x


def test_a_name_with_a_dot_is_keyed_unless_numbas_ssa_pass_added_it():
    """The key leaves out the dotted names that numba's SSA pass adds to ``locals``, and holds one the caller gives.

    The SSA pass names each later definition of a variable after the variable: ``x.1``, then ``x.2``. If ``locals``
    holds ``x``, the pass adds those names to ``locals`` with the type of ``x``, and the key leaves them out. If
    ``locals`` holds only ``x.1``, numba types that definition with it, and the key holds it.
    """
    dotted = numbox_njit(cache=True, locals={"x.1": numba.float64})(_sums_into_a_renamed_variable)
    plain = numbox_njit(cache=True)(_sums_into_a_renamed_variable)
    dotted._cache.flush()
    assert isinstance(dotted(4), float) and isinstance(plain(4), int)
    assert "x.1" in explain_cache_key(dotted)["flags"].partition(";locals=")[2]
    given = numbox_njit(cache=True, locals={"x": numba.float64})(_sums_into_a_renamed_variable)
    given._cache.flush()
    before = explain_cache_key(given)["flags"]
    assert isinstance(given(4), float)
    assert any(name.startswith("x.") for name in given._compiler.locals)
    assert explain_cache_key(given)["flags"] == before


def test_explain_cache_key_reads_what_cres_returns():
    wrapper = highlevel.cres(numba.float64(numba.float64), cache=True)(_halved_by_cres)
    assert explain_cache_key(wrapper)["flags"].startswith("kind=njit;")


# ---- What numbox compiles ----

def _keyed_at_decoration(monkeypatch, module):
    """Replace ``module.njit`` with a spy, and return the list in which the spy records whether numbox keys each
    function at its decoration."""
    seen = []
    real = module.njit

    def spy(*args, **kwargs):
        decorator = real(*args, **kwargs)

        def wrap(func):
            seen.append(cache_key._keys(func))
            return decorator(func)
        return wrap

    monkeypatch.setattr(module, "njit", spy)
    return seen


def test_numboxs_own_functions_are_keyed_and_a_module_named_alike_is_not():
    """numbox keys every function of a numbox module, whatever decorator compiles it.

    ``vector_push``, which numba's plain ``njit`` decorates, is keyed. A function of a module whose name only starts
    with ``numbox``, such as ``numboxer``, is not keyed.
    """
    from numbox.core.vector.vector import vector_push
    assert vector_push._cache._numbox_keyed[0] == "njit"

    def named():
        pass

    named.__module__ = "numbox.elsewhere"
    assert cache_key._keys(named)
    named.__module__ = "numboxer"
    assert not cache_key._keys(named)


def _halved(x):
    return x / 2.0


def _halved_by_cres(x):
    return x / 2.0


def test_a_function_passed_through_cres_is_keyed(monkeypatch):
    # cres compiles the function through _compile_body of the proxy module, as @proxy does.
    seen = _keyed_at_decoration(monkeypatch, proxy_module)
    highlevel.cres(numba.float64(numba.float64), cache=True)(_halved)
    assert seen == [True]
    assert not cache_key._keys(_halved)


def test_a_function_passed_through_proxy_is_keyed_and_so_is_its_wrapper(monkeypatch):
    seen = _keyed_at_decoration(monkeypatch, proxy_module)
    wrapper = proxy(numba.float64(numba.float64), jit_options={"cache": True})(_halved)
    assert seen == [True, True]
    assert wrapper._cache._numbox_keyed[0] == "njit"
    assert wrapper(3.0) == 1.5
    assert explain_cache_key(wrapper.as_func)["flags"].startswith("kind=njit;")


def _quartered(x):
    return x / 4.0


def _quartered_by_cres(x):
    return x / 4.0


def test_the_key_of_a_proxied_body_and_of_a_cres_function_holds_the_alias():
    """numbox's part of the key holds the alias of a ``@proxy`` body and of a ``cres`` function.

    numba's key holds a function's bytecode and closure, which are equal for two functions that differ only in a value
    that they read through a module. The alias holds that value, so each function has a cache entry of its own. The
    wrapper of a ``@proxy`` function calls the body by a name, here the alias, and the wrapper's key holds that name. A
    ``numbox_njit`` function has no alias, and its key has no fourth item.
    """
    wrapper = proxy(numba.float64(numba.float64), jit_options={"cache": True})(_quartered)
    explained = explain_cache_key(wrapper.as_func)
    assert explained["alias"] == wrapper._numbox_proxy_alias
    cache = wrapper.as_func._numbox_dispatcher._cache
    assert cache_key._key_part(cache._numbox_keyed, cache._numbox_alias)[3] == explained["alias"]

    value = highlevel.cres(numba.float64(numba.float64), cache=True)(_quartered_by_cres)
    assert explain_cache_key(value)["alias"] + "_jit" == value._numbox_jit_alias

    assert explain_cache_key(wrapper)["alias"] == explained["alias"]
    assert cache_key._key_part(wrapper._cache._numbox_keyed, wrapper._cache._numbox_alias)[3] == explained["alias"]
    plain = numbox_njit(cache=True)(_plain)
    assert "alias" not in explain_cache_key(plain)
    assert len(cache_key._key_part(plain._cache._numbox_keyed, plain._cache._numbox_alias)) == 3


_HELD = None


def _calls_what_a_global_holds(x):
    return _HELD(x)


def _eighth_by_cres(x):
    return x / 8.0


def test_the_key_of_a_function_whose_globals_hold_a_numbox_function_ends_with_a_mark(monkeypatch):
    """numbox ends the key of a function with a mark while the function's globals hold a numbox function.

    numba's key holds no global, so numba alone gives a function one key whether a global holds a jitted function or
    a numbox function. With the mark, the function has an entry for each of the two cases. numbox marks the key of
    every function that numba caches, so the key of a ``numba.njit`` function has the mark as well.
    ``explain_cache_key`` reports the mark, because two results that differ must belong to two different keys.
    """
    keyed = numbox_njit(cache=True)(_calls_what_a_global_holds)
    unkeyed = njit(cache=True)(_calls_what_a_global_holds)

    def keys():
        codegen = cpu_target.target_context.codegen()
        return [func._cache._index_key((numba.float64,), codegen) for func in (keyed, unkeyed)]

    monkeypatch.setattr(sys.modules[__name__], "_HELD", njit(_quartered))
    without = keys()
    assert all(key[-1] != cache_key._HOLDS_ALIASES for key in without)
    assert "holds_numbox_function" not in explain_cache_key(keyed)

    monkeypatch.setattr(sys.modules[__name__], "_HELD", highlevel.cres(numba.float64(numba.float64))(_eighth_by_cres))
    assert keys() == [key + (__name__, cache_key._HOLDS_ALIASES) for key in without]
    assert explain_cache_key(keyed)["holds_numbox_function"] is True


def test_the_builders_kernel_names_fold_the_keyed_settings(monkeypatch):
    before, _ = builder._kernel_fingerprint("body", [], [], {"cache": True})
    monkeypatch.setattr(numba_config, "BOUNDSCHECK", 1)
    after, _ = builder._kernel_fingerprint("body", [], [], {"cache": True})
    assert after != before


def test_the_builders_derive_anchors_fold_the_keyed_settings(monkeypatch):
    names = []

    def no_anchor(anchor, src):
        names.append(anchor.name)
        return "no anchor in this test"

    monkeypatch.setattr(builder, "_anchor_or_error", no_anchor)
    args = (numba.float64(numba.float64), "float64(float64)", _halved, "a derive's fingerprint", {"cache": True})
    assert builder._derive_anchor_cres(*args) is None
    monkeypatch.setattr(numba_config, "BOUNDSCHECK", 1)
    assert builder._derive_anchor_cres(*args) is None
    assert len(names) == 2 and names[0] != names[1]


_CALLS_BINDING = '''
import json
import sys

from numbox.core.bindings.libm import cos
from numbox.core.cache_key import numbox_njit


@numbox_njit(cache=True)
def calls_cos(x):
    return cos(x) + 1.0


with open(sys.argv[1], "w", encoding="utf-8") as fh:
    json.dump([calls_cos(0.0), sum(calls_cos.stats.cache_hits.values())], fh)
'''


def test_a_keyed_caller_of_a_binding_hits_warm(tmp_path):
    script = tmp_path / "calls_binding.py"
    script.write_text(_CALLS_BINDING, encoding="utf-8")
    cache = tmp_path / "cache"
    assert _run(script, _child_env(cache), tmp_path / "one.json") == [2.0, 0]
    assert _run(script, _child_env(cache), tmp_path / "two.json") == [2.0, 1]


_BINDING = '''
import json
import sys

from numbox.core.bindings.libm import cos

with open(sys.argv[1], "w", encoding="utf-8") as f:
    json.dump([cos(0.0), sum(cos.stats.cache_hits.values()), cos._cache._numbox_keyed[0]], f)
'''


def test_a_binding_misses_under_a_changed_numbox_jit_options(tmp_path):
    """A binding misses the cache under a changed ``NUMBOX_JIT_OPTIONS`` and hits it again under the original value.

    numbox compiles every binding with the options of ``NUMBOX_JIT_OPTIONS``. numba's key does not hold them, and
    numbox's part does.
    """
    script = tmp_path / "binding.py"
    script.write_text(_BINDING, encoding="utf-8")
    cache = tmp_path / "cache"
    assert _run(script, _child_env(cache), tmp_path / "one.json") == [1.0, 0, "njit"]
    assert _run(script, _child_env(cache), tmp_path / "two.json") == [1.0, 1, "njit"]
    fast = _child_env(cache, NUMBOX_JIT_OPTIONS='{"cache": true, "fastmath": true}')
    assert _run(script, fast, tmp_path / "three.json") == [1.0, 0, "njit"]
    assert _run(script, _child_env(cache), tmp_path / "four.json") == [1.0, 1, "njit"]


# ---- Installing the key ----

_NUMBOX_CORE_LOADS = (
    "import sys, numbox.core; print(*sorted(m for m in sys.modules if m.partition('.')[0] == 'numbox'))"
)


def test_every_module_numbox_core_loads_imports_first_in_a_fresh_interpreter(tmp_path):
    """Each module that ``numbox.core`` loads can be the first import of a fresh interpreter.

    Python runs the ``__init__`` of ``numbox.core``, which installs the cache key, before any of its submodules,
    whichever module a program imports first. A module that ``numbox.core`` loads must therefore not need
    ``numbox.core`` while it loads itself, because ``numbox.core`` is then only partly initialized.
    """
    env = _child_env(tmp_path / "cache")
    listing = subprocess.run([sys.executable, "-c", _NUMBOX_CORE_LOADS], capture_output=True, text=True, env=env)
    assert listing.returncode == 0, listing.stderr[-2000:]
    modules = listing.stdout.split()
    assert "numbox.core.cache_key" in modules
    failed = {}
    for name in modules:
        r = subprocess.run([sys.executable, "-c", f"import {name}"], capture_output=True, text=True, env=env)
        if r.returncode:
            failed[name] = r.stderr.strip().splitlines()[-1]
    assert not failed, failed


# ---- The install ----

_FAILED_INSTALL = '''
import builtins
import json
import sys
import types
import warnings

from numba.core import caching
from numba.core.ccallback import CFunc
from numba.core.dispatcher import Dispatcher

HOOKS = [(caching.Cache, "_index_key"), (caching.Cache, "load_overload"), (caching.Cache, "save_overload"),
         (Dispatcher, "enable_caching"), (CFunc, "enable_caching")]
plain_setattr = builtins.setattr


def refusing_setattr(obj, name, value):
    if obj is CFunc and name == "enable_caching":
        raise RuntimeError("refused")
    plain_setattr(obj, name, value)


class RefusingModule(types.ModuleType):
    def __setattr__(self, name, value):
        if name == "_numbox_cache_key":
            raise RuntimeError("refused")
        super().__setattr__(name, value)


def state():
    return {"marker": getattr(caching, "_numbox_cache_key", None),
            "installed": [hasattr(getattr(owner, name), "__wrapped__") for owner, name in HOOKS]}


if sys.argv[2] == "hook":
    builtins.setattr = refusing_setattr
else:
    caching.__class__ = RefusingModule
try:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        import numbox.core.cache_key
finally:
    builtins.setattr = plain_setattr
    caching.__class__ = types.ModuleType
first = state()
first["warned"] = [str(w.message) for w in caught if "cache key" in str(w.message)]
for name in [m for m in sys.modules if m == "numbox" or m.startswith("numbox.")]:
    del sys.modules[name]
import numbox.core.cache_key  # noqa: E402,F811
with open(sys.argv[1], "w", encoding="utf-8") as out:
    json.dump([first, state()], out)
'''


@pytest.mark.parametrize("refused", ["hook", "marker"])
def test_a_failed_install_leaves_numba_as_it_was_and_the_next_import_installs(tmp_path, refused):
    """A failed install leaves numba unchanged and warns once, and a fresh import of numbox then installs every hook.

    The child process makes the last of the five hook assignments fail, or the assignment of the install marker after
    them. numbox restores the hooks that it assigned and sets no marker. The child then removes numbox's modules from
    ``sys.modules`` and imports numbox again, which installs all five hooks.
    """
    script = tmp_path / "failed_install.py"
    script.write_text(_FAILED_INSTALL, encoding="utf-8")
    first, second = _run(script, _child_env(tmp_path / "cache"), tmp_path / "out.json", refused)
    assert first["marker"] is None
    assert first["installed"] == [False] * 5
    assert len(first["warned"]) == 1
    assert first["warned"][0].startswith(
        "numbox: could not add its part to numba's cache key (RuntimeError('refused'))")
    assert second == {"marker": True, "installed": [True] * 5}
