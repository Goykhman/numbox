"""Cross-process tests of how numbox repairs a cached caller of a proxied body after the body changes.

``@proxy`` publishes each body under an alias that folds the body's fingerprint, so an edit to the body renames the
alias. numba's cache key for a ``cache=True`` caller does not cover its callees, so after the edit the caller's entry
still loads and refers to an alias that the new process does not register. Without numbox's cache check, the process
then crashes, as ``test_stale_proxy_alias_is_discarded_and_recompiled`` describes. The tests check that numbox discards
such an entry with a warning and that numba compiles the caller again, for ``@njit`` and ``@guvectorize`` callers, for a
binding whose C symbol disappears, and in strict mode. Each scenario also includes a binding that is never edited,
with a caller in the same file and cache directory. That caller must load from the cache without a warning, so a fix
that disabled caching or discarded the whole directory fails. Other tests cover a caller that reads ``.as_func`` as a
module-level constant. Its code refers to the companion alias, under which numbox publishes the body's numba entry
point, and numbox repairs it in the same way. The in-process behavior of aliases, collisions and traps is tested in
``test_proxy.py``.
"""
import os
import subprocess
import sys
import textwrap

import pytest

from numbox.core.proxy.proxy import _undefined_symbols

_EDITED = "proxied_binding.py"
_HEALED = {"call_scale": "compiled", "call_scale2": "compiled", "call_offset": "served", "plain": "served"}
_OLD_BODY = {"call_scale": "11.0", "call_scale2": "12.0", "call_offset": "108.0", "plain": "12.0"}
_NEW_BODY = {"call_scale": "16.0", "call_scale2": "17.0", "call_offset": "108.0", "plain": "12.0"}


def _write_binding(path, name, expr):
    """Write a module with one proxied binding named ``name`` that returns ``expr``.

    A rewrite of an existing file moves its modification time 10 seconds forward instead of relying on the clock. The
    new body has the same length as the old one. numba's source stamp is ``(st_mtime, st_size)``, and CPython
    validates a ``.pyc`` file by the same pair. On a file system with coarse timestamps, a rewrite within the same
    second would otherwise leave the stamp unchanged, and numba would not detect the edit. If the stamp still matches
    after the rewrite, the function raises ``RuntimeError``, because the scenario would then test nothing. ``proxy``
    requires the decorator line to be on line 8 or later, and the generated module puts it on line 11.
    """
    before = path.stat() if path.exists() else None
    path.write_text(textwrap.dedent(f'''
        """A proxied binding. The alias published for this body folds the body's fingerprint, so any edit below
        renames it and leaves every cached object that referenced the old name pointing at nothing.
        """
        from numba import types
        from numbox.core.proxy.proxy import proxy

        SIG = types.float64(types.float64)


        @proxy(SIG, jit_options={{"cache": True}})
        def {name}(x):
            return {expr}
    '''), encoding="utf-8")
    if before is None:
        return
    os.utime(path, (before.st_mtime + 10,) * 2)
    after = path.stat()
    if (after.st_mtime, after.st_size) == (before.st_mtime, before.st_size):
        raise RuntimeError(
            f"{path.name} kept its (st_mtime, st_size) across the rewrite, so the edit is invisible to numba and "
            "the scenario would quietly prove nothing"
        )


def _write_scenario(tmp_path):
    """Write the bindings, their cached callers and the probe script into ``tmp_path``, and return the probe's path.

    The two bindings are in separate files, so an edit to one changes neither the alias nor the source stamp of the
    other. The four cached callers share one file, so the controls share the module, the cache directory and the probe
    run with the stale callers. ``call_scale`` and ``call_scale2`` both call the edited binding, so the test can check
    that numbox discards every stale entry, not only the first one that numba loads. ``plain`` refers to no alias, so
    the cache check returns early for it, and it must load from the cache as before.
    """
    _write_binding(tmp_path / _EDITED, "scale", "x * 2.0")
    _write_binding(tmp_path / "proxied_binding_stable.py", "offset", "x + 100.0")
    (tmp_path / "cached_callers.py").write_text(textwrap.dedent('''
        """Cached callers of both bindings, in a file the edit never touches, so their numba cache keys still match
        afterwards and the warm entries are served."""
        from numba import njit

        from proxied_binding import scale
        from proxied_binding_stable import offset


        @njit(cache=True)
        def call_scale(x):
            return scale(x) + 1.0


        @njit(cache=True)
        def call_scale2(x):
            return scale(x) + 2.0


        @njit(cache=True)
        def call_offset(x):
            return offset(x) + 3.0


        @njit(cache=True)
        def plain(x):
            return x + 7.0
    '''), encoding="utf-8")

    probe = tmp_path / "stale_alias_probe.py"
    probe.write_text(textwrap.dedent('''
        import os
        import warnings

        from numba.core.types import float64

        import proxied_binding as edited
        import proxied_binding_stable as stable

        print("ALIAS_edited", edited.scale._numbox_proxy_alias, flush=True)
        print("ALIAS_stable", stable.offset._numbox_proxy_alias, flush=True)
        print("BINDINGS_IMPORTED", flush=True)

        # The discard warning is caught here rather than read off stderr: an inherited -W setting would otherwise
        # decide whether it is printed, swallowed, or fatal, and the default filter shows a given warning once.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            from cached_callers import call_offset, call_scale, call_scale2, plain
            fns = {"call_scale": call_scale, "call_scale2": call_scale2, "call_offset": call_offset, "plain": plain}
            print("CALLERS_IMPORTED", flush=True)
            if os.environ["PRECOMPILE"] == "1":
                for name, fn in fns.items():
                    fn.compile((float64,))
                    print("COMPILED", name, flush=True)
            for name, fn in fns.items():
                print(f"RESULT_{name}", fn(5.0), flush=True)

        for name, fn in fns.items():
            hits = sum(fn.stats.cache_hits.values())
            misses = sum(fn.stats.cache_misses.values())
            state = "served" if hits and not misses else "compiled" if misses and not hits else f"{hits}/{misses}"
            print(f"STATS_{name}", state, flush=True)
        print("WARNINGS", " | ".join(f"{w.category.__name__}: {w.message}".replace("\\n", " ") for w in caught))
        print("DONE ok", flush=True)
    '''), encoding="utf-8")
    return probe


def _edit_body(tmp_path):
    """Change the edited binding's body from ``x * 2.0`` to ``x * 3.0``, a change that renames the alias."""
    _write_binding(tmp_path / _EDITED, "scale", "x * 3.0")


def _probe_env(tmp_path, cache_name, precompile=False):
    """Return the environment for one probe run, with its own ``NUMBA_CACHE_DIR`` under ``tmp_path``.

    numbox writes its own anchor files under ``NUMBA_CACHE_DIR`` as well, so each test keeps the whole scenario out of
    the developer's cache. ``PYTHONPATH`` holds ``tmp_path`` and this process's ``sys.path``, so the probe imports
    numbox from where this test found it. ``tmp_path`` is listed explicitly, because ``PYTHONSAFEPATH`` removes the
    script's directory from the path. Bytecode writing is disabled, because CPython also checks a ``.pyc`` file by
    ``(st_mtime, st_size)`` and could miss a same-length edit.

    The function removes inherited variables that would change what the scenario tests. ``PYTHONWARNINGS`` and
    ``PYTHONDEVMODE`` change the warning filters, and ``PYTHONWARNINGS=error`` would turn an unrelated warning into an
    error that ends the probe. ``NUMBA_DISABLE_JIT`` would disable compilation. Under ``NUMBA_OPT=0``, numba does not
    cache a caller of a proxied function and warns that the caller uses dynamic globals. ``NUMBOX_PROXY_CACHE_STRICT``
    would turn every repair below into an error, so a strict run sets it explicitly.
    """
    env = dict(os.environ)
    for hostile in ("PYTHONWARNINGS", "PYTHONDEVMODE", "NUMBA_DISABLE_JIT", "NUMBA_OPT", "NUMBOX_PROXY_CACHE_STRICT"):
        env.pop(hostile, None)
    env["NUMBA_CACHE_DIR"] = str(tmp_path / cache_name)
    env["PYTHONPATH"] = os.pathsep.join([str(tmp_path)] + sys.path)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PRECOMPILE"] = "1" if precompile else "0"
    return env


def _run_probe(probe, env):
    """Run a probe to completion and return the ``CompletedProcess``.

    Some scenarios expect the child to crash, so the caller decides which return code is acceptable. With a timeout
    of 300 seconds, ``subprocess.run`` kills a child that crashed but does not exit, for example because a crash
    reporter keeps the process alive.
    """
    return subprocess.run(
        [sys.executable, str(probe)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=300,
    )


def _report(r):
    """Return a run's return code, stdout and stderr as one text, so that a failure shows how the child ended."""
    return f"rc={r.returncode}\n--- stdout ---\n{r.stdout}--- stderr ---\n{r.stderr}"


def _fields(r):
    """Return the probe's ``KEY value`` lines as a dict, after asserting that the probe printed ``DONE ok``.

    ``DONE`` is missing if the child crashed before the end.
    """
    fields = dict(line.split(" ", 1) for line in r.stdout.splitlines() if " " in line)
    assert fields.get("DONE") == "ok", f"the probe did not run to completion\n{_report(r)}"
    return fields


def _warm(probe, env):
    """Run the probe to fill the cache, and return its fields.

    A failure here means that the scenario is broken, not that the behavior under test failed, so the function raises
    ``RuntimeError`` instead of failing an assertion.
    """
    r = _run_probe(probe, env)
    if r.returncode != 0 or "DONE ok" not in r.stdout:
        raise RuntimeError(f"warming the cache failed\n{_report(r)}")
    return _fields(r)


def _stats(fields, names=_HEALED):
    return {name: fields[f"STATS_{name}"] for name in names}


def _results(fields, names=_HEALED):
    return {name: fields[f"RESULT_{name}"] for name in names}


def test_unedited_rerun_is_served_from_cache(tmp_path):
    """An unchanged second run loads every caller from the cache and returns the same results.

    The other tests depend on this: a caller that numba compiled again would never load a stale entry. The test runs
    the probe twice against one cache directory.
    """
    probe = _write_scenario(tmp_path)
    env = _probe_env(tmp_path, "nbcache")

    cold = _warm(probe, env)
    assert _stats(cold) == dict.fromkeys(_HEALED, "compiled"), _stats(cold)
    assert _results(cold) == _OLD_BODY, _results(cold)

    warm = _warm(probe, env)
    assert _stats(warm) == dict.fromkeys(_HEALED, "served"), f"an unchanged re-run recompiled: {_stats(warm)}"
    assert _results(warm) == _results(cold), _results(warm)


def test_editing_a_proxied_body_renames_only_that_binding_alias(tmp_path):
    """The edit renames the alias of the edited binding and leaves the alias of the other binding unchanged.

    The edit therefore makes only the callers of the edited binding stale, and the other binding remains a valid
    control. The test runs the edited scenario against a new cache directory, so no stale entry is involved, and it
    checks the new results.
    """
    probe = _write_scenario(tmp_path)
    before = _warm(probe, _probe_env(tmp_path, "nbcache"))

    _edit_body(tmp_path)
    after = _warm(probe, _probe_env(tmp_path, "nbcache_after_edit"))

    assert after["ALIAS_edited"] != before["ALIAS_edited"], "the edited body kept its alias"
    assert after["ALIAS_stable"] == before["ALIAS_stable"], "the untouched body was re-keyed"
    assert _results(after) == _NEW_BODY, _results(after)


@pytest.mark.parametrize("precompile", [False, True], ids=["call", "compile"])
def test_stale_proxy_alias_is_discarded_and_recompiled(tmp_path, precompile):
    """After an edit to a proxied body, numbox discards the stale cached callers, and numba compiles them again.

    Without the cache check, the process crashes. In the ``call`` case, the first call of a stale caller crashes with a
    segmentation fault: stdout stops after the callers are imported, and stderr is empty. LLVM's runtime linker resolves
    an object's external symbols in one batch, so the one missing alias zeroes every external relocation in the loaded
    object. In the ``compile`` case, the stale load itself succeeds, because no code in the object has run yet. The
    next cached load of any object then aborts the process with ``LLVM ERROR: Symbol not found`` and the old alias,
    because the execution engine retains the error of the first load.

    With the check, both callers of the edited body compile again, the caller of the other binding loads from the
    cache, and a ``StaleProxyCacheWarning`` names the old alias. A third run loads every caller from the cache without
    a warning, so the repair costs one compilation, not one in every later process.
    """
    probe = _write_scenario(tmp_path)
    env = _probe_env(tmp_path, "nbcache", precompile=precompile)
    stale_alias = _warm(probe, env)["ALIAS_edited"]

    _edit_body(tmp_path)
    r = _run_probe(probe, env)
    if r.returncode == 0 and _fields(r)["STATS_call_offset"] != "served":
        raise RuntimeError(f"the edit re-keyed the callers too, so no stale entry was ever loaded\n{_report(r)}")
    assert r.returncode == 0, f"a cache entry referencing an unregistered proxy alias reached the engine\n{_report(r)}"
    fields = _fields(r)
    assert _results(fields) == _NEW_BODY, _results(fields)
    assert _stats(fields) == _HEALED, f"the wrong entries were discarded: {_stats(fields)}"
    assert "StaleProxyCacheWarning" in fields["WARNINGS"], f"the discard was not announced: {fields['WARNINGS']}"
    assert stale_alias in fields["WARNINGS"], f"no warning named {stale_alias}: {fields['WARNINGS']}"

    healed = _fields(_run_probe(probe, env))
    assert _stats(healed) == dict.fromkeys(_HEALED, "served"), f"the recompile was not written back: {_stats(healed)}"
    assert "StaleProxyCacheWarning" not in healed["WARNINGS"], f"the heal repeats forever: {healed['WARNINGS']}"


_CONST_FNS = ("const_scale", "disp_scale", "const_offset", "disp_offset")
_CONST_OLD_BODY = {"const_scale": "11.0", "disp_scale": "12.0", "const_offset": "108.0", "disp_offset": "109.0",
                   "direct": "10.0"}
_CONST_NEW_BODY = {"const_scale": "16.0", "disp_scale": "17.0", "const_offset": "108.0", "disp_offset": "109.0",
                   "direct": "15.0"}


def _write_const_caller_scenario(tmp_path):
    """Write the two bindings, four cached callers and the probe script, and return the probe's path.

    A ``const_*`` caller reads a binding's ``.as_func`` as a module-level constant. numbox lowers the constant as a
    declaration of the companion alias, the name under which the body's numba entry point is published, so the
    caller's object imports that name. A ``disp_*`` caller calls the dispatcher, and its code refers to the alias of
    the body's C entry point. The cache check looks for both names. Both routes call the edited binding and the
    unchanged one. The callers of the unchanged binding are the control: a repair of the constant route that stopped
    caching it would make ``const_offset`` compile again. The signatures are explicit, so every caller compiles at
    import, inside the probe's warning capture.
    """
    _write_binding(tmp_path / _EDITED, "scale", "x * 2.0")
    _write_binding(tmp_path / "proxied_binding_stable.py", "offset", "x + 100.0")
    (tmp_path / "const_callers.py").write_text(textwrap.dedent('''
        """Cached callers of both bindings by both routes, in a file the edit never touches."""
        from numba import njit
        from numba.core.types import float64

        from proxied_binding import scale
        from proxied_binding_stable import offset

        SCALE_AS_FUNC = scale.as_func
        OFFSET_AS_FUNC = offset.as_func


        @njit(float64(float64), cache=True)
        def const_scale(x):
            return SCALE_AS_FUNC(x) + 1.0


        @njit(float64(float64), cache=True)
        def disp_scale(x):
            return scale(x) + 2.0


        @njit(float64(float64), cache=True)
        def const_offset(x):
            return OFFSET_AS_FUNC(x) + 3.0


        @njit(float64(float64), cache=True)
        def disp_offset(x):
            return offset(x) + 4.0
    '''), encoding="utf-8")

    probe = tmp_path / "const_caller_probe.py"
    probe.write_text(textwrap.dedent('''
        import os
        import pathlib
        import warnings

        import proxied_binding as edited

        print("ALIAS_edited", edited.scale._numbox_proxy_alias, flush=True)

        # Whether numba refused to cache a caller is reported as a warning at its compile, so the import has to
        # happen under the capture, as does every call: the refusal is re-emitted on each run.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            import const_callers
            fns = {name: getattr(const_callers, name)
                   for name in ("const_scale", "disp_scale", "const_offset", "disp_offset")}
            for name, fn in fns.items():
                print(f"RESULT_{name}", fn(5.0), flush=True)
            print("RESULT_direct", edited.scale(5.0), flush=True)

        # Counting the files a caller actually left behind is the only way to tell "cached" from "refused, and
        # recompiled quietly enough to look the same": both report a miss on every run.
        cache_dir = pathlib.Path(os.environ["NUMBA_CACHE_DIR"])
        for name, fn in fns.items():
            hits = sum(fn.stats.cache_hits.values())
            misses = sum(fn.stats.cache_misses.values())
            state = "served" if hits and not misses else "compiled" if misses and not hits else f"{hits}/{misses}"
            print(f"STATS_{name}", state, flush=True)
            for kind in ("nbi", "nbc"):
                written = sum(1 for _ in cache_dir.rglob(f"const_callers.{name}-*.{kind}"))
                print(f"{kind.upper()}_{name}", written, flush=True)
        print("WARNINGS", " | ".join(f"{w.category.__name__}: {w.message}".replace("\\n", " ") for w in caught))
        print("DONE ok", flush=True)
    '''), encoding="utf-8")
    return probe


def test_a_const_reference_caller_becomes_cacheable(tmp_path):
    """numba caches a ``cache=True`` caller that reads a proxied binding's ``.as_func`` as a compile-time constant.

    numbox lowers the constant by declaring the body's numba entry point as a symbol, the companion alias. The globals
    that hold the value's other addresses are unused, and LLVM removes them before numba checks the module for dynamic
    globals. Otherwise numba would refuse to cache the caller on every run, with ``Cannot cache
    compiled function "const_scale" as it uses dynamic globals``, and every process would compile it again. The test
    asserts that no such warning appears and that the cache holds the caller's index and data files. ``disp_offset``,
    a dispatcher caller of the unchanged binding, must also load from the cache in the second run.
    """
    probe = _write_const_caller_scenario(tmp_path)
    env = _probe_env(tmp_path, "nbcache")

    cold = _warm(probe, env)
    assert _results(cold, _CONST_OLD_BODY) == _CONST_OLD_BODY, _results(cold, _CONST_OLD_BODY)
    assert cold["STATS_const_scale"] == "compiled", f"a cold run served something: {_stats(cold, _CONST_FNS)}"

    warm = _warm(probe, env)
    assert warm["STATS_disp_offset"] == "served", f"the control caller recompiled: {_stats(warm, _CONST_FNS)}"
    refused = 'Cannot cache compiled function "const_scale"'

    assert warm["STATS_const_scale"] == "served", f"the const caller did not cache: {_stats(warm, _CONST_FNS)}"
    assert refused not in cold["WARNINGS"], f"numba declined the const caller: {cold['WARNINGS']}"
    assert refused not in warm["WARNINGS"], f"numba declined the const caller: {warm['WARNINGS']}"
    assert int(cold["NBI_const_scale"]) >= 1 and int(cold["NBC_const_scale"]) >= 1, (
        f"nothing was written for the const caller: {cold['NBI_const_scale']}/{cold['NBC_const_scale']}"
    )
    assert warm["STATS_const_offset"] == "served", (
        f"the second const caller did not cache, so only one binding's const route is pinned: "
        f"{_stats(warm, _CONST_FNS)}"
    )


def test_a_const_reference_caller_is_repaired_after_an_edit(tmp_path):
    """After an edit, numbox discards a cached caller that reads ``.as_func`` as a constant, and it runs the new body.

    The edit renames the body's alias and the companion alias. The caller's cached object imports the old companion,
    which the new process does not register. The cache check therefore discards the entry with a
    ``StaleProxyCacheWarning`` that names the caller and the old companion, and numba compiles the caller again. The
    dispatcher caller is repaired in the same run. If the constant were lowered with the body's code linked into the
    caller, the caller's object would import no alias, and ``const_scale`` would return 11.0, the old body's result,
    without a warning.

    ``const_offset`` and ``disp_offset`` are the control: a repair that discarded the whole directory would make them
    compile again. A third run loads every caller from the cache without a warning, so the repair costs one
    compilation, not one in every later process.
    """
    probe = _write_const_caller_scenario(tmp_path)
    env = _probe_env(tmp_path, "nbcache")
    cold = _warm(probe, env)
    assert _results(cold, _CONST_OLD_BODY) == _CONST_OLD_BODY
    stale_companion = cold["ALIAS_edited"] + "_jit"

    _edit_body(tmp_path)
    fields = _fields(_run_probe(probe, env))

    assert _results(fields, _CONST_NEW_BODY) == _CONST_NEW_BODY, (
        f"a caller did not reach the new body: {_results(fields, _CONST_NEW_BODY)}"
    )
    assert fields["STATS_const_scale"] == "compiled" and fields["STATS_disp_scale"] == "compiled", (
        f"a caller of the edited binding was not compiled again: {_stats(fields, _CONST_FNS)}"
    )
    assert fields["STATS_const_offset"] == "served" and fields["STATS_disp_offset"] == "served", (
        f"the untouched binding's callers were invalidated too: {_stats(fields, _CONST_FNS)}"
    )
    assert "const_callers.const_scale-" in fields["WARNINGS"], (
        f"the discard of the const caller went unannounced: {fields['WARNINGS']}"
    )
    assert stale_companion in fields["WARNINGS"], f"no warning named {stale_companion}: {fields['WARNINGS']}"
    assert "const_callers.disp_scale-" in fields["WARNINGS"], (
        f"the discard of the dispatcher caller went unannounced: {fields['WARNINGS']}"
    )

    healed = _fields(_run_probe(probe, env))
    assert _results(healed, _CONST_NEW_BODY) == _CONST_NEW_BODY, _results(healed, _CONST_NEW_BODY)
    assert _stats(healed, _CONST_FNS) == dict.fromkeys(_CONST_FNS, "served"), (
        f"the recompile was not written back: {_stats(healed, _CONST_FNS)}"
    )
    assert "StaleProxyCacheWarning" not in healed["WARNINGS"], f"the repair repeats forever: {healed['WARNINGS']}"


def _write_cres_const_scenario(tmp_path):
    """Write two ``cres`` functions, two cached callers that hold them as constants, and the probe; return its path.

    The functions and their callers are in two files, so an edit to a function leaves the callers' file unchanged.
    Neither file imports ``numbox.core.proxy``. The probe reports whether the cache check is installed, because the
    import of ``numbox.utils.highlevel`` alone must install it. Without the check, a cached caller that imports an
    alias this process has not registered would crash the process when numba loads it.
    """
    (tmp_path / "cres_ops.py").write_text(textwrap.dedent('''
        """Two functions compiled with cres. The edit changes the first and leaves the second as the control."""
        from numba.core.types import float64

        from numbox.utils.highlevel import cres


        @cres(float64(float64), cache=True)
        def scale(x):
            return x * 2.0


        @cres(float64(float64), cache=True)
        def offset(x):
            return x + 100.0
    '''), encoding="utf-8")
    (tmp_path / "cres_const_callers.py").write_text(textwrap.dedent('''
        """Cached callers that read the two functions as module-level constants, in a file the edit never touches."""
        from numba import njit
        from numba.core.types import float64

        from cres_ops import offset, scale


        @njit(float64(float64), cache=True)
        def const_scale(x):
            return scale(x) + 1.0


        @njit(float64(float64), cache=True)
        def const_offset(x):
            return offset(x) + 3.0
    '''), encoding="utf-8")

    probe = tmp_path / "cres_const_probe.py"
    probe.write_text(textwrap.dedent('''
        import warnings

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            import cres_const_callers
            fns = {name: getattr(cres_const_callers, name) for name in ("const_scale", "const_offset")}
            for name, fn in fns.items():
                print(f"RESULT_{name}", fn(5.0), flush=True)

        for name, fn in fns.items():
            hits = sum(fn.stats.cache_hits.values())
            misses = sum(fn.stats.cache_misses.values())
            state = "served" if hits and not misses else "compiled" if misses and not hits else f"{hits}/{misses}"
            print(f"STATS_{name}", state, flush=True)

        import cres_ops
        from numba.core import caching

        print("ALIAS_scale", cres_ops.scale._numbox_jit_alias, flush=True)
        print("GUARD", getattr(caching, "_numbox_proxy_alias_guard", False), flush=True)
        print("WARNINGS", " | ".join(f"{w.category.__name__}: {w.message}".replace("\\n", " ") for w in caught))
        print("DONE ok", flush=True)
    '''), encoding="utf-8")
    return probe


_CRES_CONST_FNS = ("const_scale", "const_offset")


def test_a_caller_of_a_cres_constant_is_repaired_after_an_edit(tmp_path):
    """After an edit to a ``cres`` function, numbox discards a cached caller that holds it as a constant.

    ``cres`` publishes the function's numba entry point under an alias, and the caller's cached object imports that
    name. The edit renames the alias, so the cache check discards the caller's entry with a ``StaleProxyCacheWarning``
    that names the caller and the old alias, and numba compiles the caller again. If the function's code were linked
    into the caller instead, ``const_scale`` would keep returning 11.0, the old function's result, without a warning.

    ``const_offset`` is the control: its function is in the edited file but is unchanged, so its alias is the same and
    the caller must still load from the cache. A third run loads both callers from the cache without a warning.
    """
    probe = _write_cres_const_scenario(tmp_path)
    env = _probe_env(tmp_path, "nbcache")

    cold = _warm(probe, env)
    assert _results(cold, _CRES_CONST_FNS) == {"const_scale": "11.0", "const_offset": "108.0"}
    assert cold["GUARD"] == "True", "the cache check is not installed in a process that only uses cres"
    warm = _warm(probe, env)
    assert _stats(warm, _CRES_CONST_FNS) == dict.fromkeys(_CRES_CONST_FNS, "served"), (
        f"a caller of a cres constant did not cache: {_stats(warm, _CRES_CONST_FNS)}\n{warm['WARNINGS']}"
    )

    _rewrite(tmp_path / "cres_ops.py", "x * 2.0", "x * 3.0")
    fields = _fields(_run_probe(probe, env))

    assert _results(fields, _CRES_CONST_FNS) == {"const_scale": "16.0", "const_offset": "108.0"}, (
        f"the caller did not reach the new function: {_results(fields, _CRES_CONST_FNS)}"
    )
    assert _stats(fields, _CRES_CONST_FNS) == {"const_scale": "compiled", "const_offset": "served"}, (
        f"the edit did not invalidate exactly the caller of the edited function: {_stats(fields, _CRES_CONST_FNS)}"
    )
    assert "cres_const_callers.const_scale-" in fields["WARNINGS"], (
        f"the discard of the caller went unannounced: {fields['WARNINGS']}"
    )
    assert cold["ALIAS_scale"] in fields["WARNINGS"], f"no warning named {cold['ALIAS_scale']}: {fields['WARNINGS']}"
    assert fields["ALIAS_scale"] != cold["ALIAS_scale"], "the edit did not rename the alias"

    healed = _fields(_run_probe(probe, env))
    assert _results(healed, _CRES_CONST_FNS) == {"const_scale": "16.0", "const_offset": "108.0"}
    assert _stats(healed, _CRES_CONST_FNS) == dict.fromkeys(_CRES_CONST_FNS, "served"), (
        f"the recompile was not written back: {_stats(healed, _CRES_CONST_FNS)}"
    )
    assert "StaleProxyCacheWarning" not in healed["WARNINGS"], f"the repair repeats forever: {healed['WARNINGS']}"


def _write_shared_alias_scenario(tmp_path):
    """Write a factory that makes two ``cres`` functions with one alias, a cached caller of one, and the probe.

    The two functions build a named tuple of the class that the factory passes them as a closure variable, and return
    its field ``first``. The classes ``Left`` and ``Right`` have the same fields in another order, so the function over
    ``Left`` returns ``x`` and the one over ``Right`` returns ``x + 1.0``. numba compiles the class into each function,
    but the alias leaves out a class of the user's own, so both functions compute one alias. ``TWINS`` selects which
    of them the process makes: ``alone`` makes only the function over ``Left``, and ``left_first`` and ``right_first``
    make both in that order. The caller holds the function over ``Left`` as a constant.
    """
    (tmp_path / "twin_ops.py").write_text(textwrap.dedent('''
        """Two functions that one factory makes. Their code is equal, and they differ in the class that each captures."""
        import os
        from collections import namedtuple

        from numba.core.types import float64

        from numbox.utils.highlevel import cres

        Left = namedtuple("Left", ["first", "second"])
        Right = namedtuple("Right", ["second", "first"])


        def make(shape):
            @cres(float64(float64))
            def twin(x):
                return shape(x, x + 1.0).first
            return twin


        order = os.environ["TWINS"]
        RIGHT = make(Right) if order == "right_first" else None
        LEFT = make(Left)
        if order == "left_first":
            RIGHT = make(Right)
    '''), encoding="utf-8")
    (tmp_path / "twin_callers.py").write_text(textwrap.dedent('''
        """A cached caller that reads the function over Left as a module-level constant."""
        from numba import njit
        from numba.core.types import float64

        from twin_ops import LEFT


        @njit(float64(float64), cache=True)
        def call_left(x):
            return LEFT(x)
    '''), encoding="utf-8")

    probe = tmp_path / "twin_probe.py"
    probe.write_text(textwrap.dedent('''
        import warnings

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            import twin_callers
            print("RESULT_call_left", twin_callers.call_left(0.0), flush=True)

        fn = twin_callers.call_left
        hits = sum(fn.stats.cache_hits.values())
        misses = sum(fn.stats.cache_misses.values())
        state = "served" if hits and not misses else "compiled" if misses and not hits else f"{hits}/{misses}"
        print("STATS_call_left", state, flush=True)

        import twin_ops

        print("ALIAS_left", twin_ops.LEFT._numbox_jit_alias, flush=True)
        print("ALIAS_right", getattr(twin_ops.RIGHT, "_numbox_jit_alias", "none"), flush=True)
        print("WARNINGS", " | ".join(f"{w.category.__name__}: {w.message}".replace("\\n", " ") for w in caught))
        print("DONE ok", flush=True)
    '''), encoding="utf-8")
    return probe


@pytest.mark.parametrize("order", ["left_first", "right_first"])
def test_a_caller_of_a_constant_is_not_served_another_function_with_the_same_alias(tmp_path, order):
    """A cached caller that holds a function as a constant never runs another function that computes the same alias.

    The caller is cached in a process that makes only the function over ``Left``, and a second run there serves it
    from the cache. The next process makes the function over ``Right`` as well, which computes the same alias. The
    caller must still return 0.0 for the argument 0.0, and numbox must discard its cache entry instead of loading it.
    The entry refers to the alias's name, and that name belongs to whichever function the process made first. The name
    resolves to the function over ``Right`` in the order ``right_first``, so a caller loaded from the cache would
    return 1.0. In the order ``left_first``, the name would resolve to that function only if the second registration
    replaced the first.

    A further run in the same process shape must discard the entry again. The entry that the previous run wrote refers
    to a name that two functions share, or to a name used only in the process that wrote it.
    """
    probe = _write_shared_alias_scenario(tmp_path)
    env = _probe_env(tmp_path, "nbcache")

    env["TWINS"] = "alone"
    cold = _warm(probe, env)
    assert cold["RESULT_call_left"] == "0.0"
    warm = _warm(probe, env)
    assert warm["STATS_call_left"] == "served", f"the caller of a constant did not cache: {warm['WARNINGS']}"

    env["TWINS"] = order
    for run in ("first", "second"):
        fields = _fields(_run_probe(probe, env))
        assert fields["ALIAS_left"].split("_jit")[0] == fields["ALIAS_right"].split("_jit")[0], (
            "the two functions did not compute one alias, so the test would pass without exercising the rule"
        )
        assert fields["RESULT_call_left"] == "0.0", (
            f"on the {run} run with both functions, the caller ran the function over Right\n{fields['WARNINGS']}"
        )
        assert fields["STATS_call_left"] == "compiled", (
            f"on the {run} run, the caller was loaded from the cache although two functions share its alias"
        )
        assert "twin_callers.call_left-" in fields["WARNINGS"], f"the discard went unannounced: {fields['WARNINGS']}"


def test_strict_mode_raises_for_a_shared_alias_in_every_run_and_names_the_cause(tmp_path):
    """In strict mode, loading a cached caller whose constant shares its alias raises an error that names the cause.

    The process creates two functions that compute one alias, so numbox does not load the cached caller of either
    function. The alias is registered and the process can call it. An error that named only an alias that the process
    cannot call would lead the user to look for a missing function, so the error must name the sharing as a possible
    cause.

    Deleting the caller's cache files does not stop the error, as the docstring of ``StaleProxyCacheError`` states. The
    next strict run compiles the caller and writes a new entry. The following run finds that entry stale for the same
    reason and raises the error again.
    """
    probe = _write_shared_alias_scenario(tmp_path)
    env = _probe_env(tmp_path, "nbcache")
    env["TWINS"] = "alone"
    _warm(probe, env)

    env["TWINS"] = "left_first"
    env["NUMBOX_PROXY_CACHE_STRICT"] = "1"
    r = _run_probe(probe, env)
    assert r.returncode != 0 and "StaleProxyCacheError" in r.stderr, (
        f"strict mode loaded or repaired a caller whose alias two functions share\n{_report(r)}"
    )
    message = r.stderr[r.stderr.index("StaleProxyCacheError"):]
    assert "two of its functions share" in message, f"the error does not name the sharing as a cause\n{_report(r)}"

    entries = list((tmp_path / "nbcache").rglob("twin_callers.call_left-*"))
    assert entries, "the scenario wrote no cache entry for the caller, so there is nothing to delete"
    for entry in entries:
        entry.unlink()
    fresh = _fields(_run_probe(probe, env))
    assert (fresh["RESULT_call_left"], fresh["STATS_call_left"]) == ("0.0", "compiled"), fresh
    again = _run_probe(probe, env)
    assert again.returncode != 0 and "StaleProxyCacheError" in again.stderr, (
        f"the strict run after the one that wrote a new entry did not raise\n{_report(again)}"
    )


def _write_rebound_constant_scenario(tmp_path):
    """Write a module whose constant holds one of two ``cres`` functions, a cached caller of the constant, and the probe.

    ``CONSTANT`` selects the functions that the process creates and the one that ``VALUE`` holds. ``one`` and ``two``
    create both ``cres`` functions and bind ``VALUE`` to the first and to the second, respectively. ``two_only``
    creates only the second function and binds ``VALUE`` to it. ``plain`` creates both and binds ``VALUE`` to a jitted
    function, which has no alias. ``wrapped`` creates both and binds ``VALUE`` to a jitted function that calls the
    first. The caller's own file is the same in every run, so numba's cache index does not change.

    With ``WRITE_AS_0_7_10=1``, the probe caches the caller as numbox 0.7.10 did: under numba's key alone and without
    a record. The probe prints the kinds of the keys in the caller's index after the call. ``marked`` is the entry of
    a caller that reaches a numbox function, ``record`` is the record of such an entry, and ``plain`` is an entry
    under numba's key alone.
    """
    (tmp_path / "rebound_ops.py").write_text(textwrap.dedent('''
        """Three functions and a constant that holds one of them. An environment variable selects which."""
        import os

        from numba import njit
        from numba.core.types import float64

        from numbox.utils.highlevel import cres


        def plus_one(x):
            return x + 1.0


        def plus_two(x):
            return x + 2.0


        @njit(float64(float64))
        def plus_three(x):
            return x + 3.0


        chosen = os.environ["CONSTANT"]
        ONE = None if chosen == "two_only" else cres(float64(float64))(plus_one)
        TWO = cres(float64(float64))(plus_two)


        @njit
        def one_plus_hundred(x):
            return ONE(x) + 100.0


        VALUE = {"one": ONE, "plain": plus_three, "wrapped": one_plus_hundred}.get(chosen, TWO)
    '''), encoding="utf-8")
    (tmp_path / "rebound_callers.py").write_text(textwrap.dedent('''
        """A cached caller that reads the constant of another module."""
        from numba import njit
        from numba.core.types import float64

        from rebound_ops import VALUE


        @njit(float64(float64), cache=True)
        def call_value(x):
            return VALUE(x)
    '''), encoding="utf-8")

    probe = tmp_path / "rebound_probe.py"
    probe.write_text(textwrap.dedent('''
        import os
        import warnings

        if os.environ.get("WRITE_AS_0_7_10") == "1":
            import numbox.core.cache_key
            import numbox.core.proxy.proxy
            numbox.core.cache_key._held_aliases = numbox.core.proxy.proxy._held_aliases = lambda py_func: None

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            import rebound_callers
            print("RESULT_call_value", rebound_callers.call_value(0.0), flush=True)

        fn = rebound_callers.call_value
        hits = sum(fn.stats.cache_hits.values())
        misses = sum(fn.stats.cache_misses.values())
        state = "served" if hits and not misses else "compiled" if misses and not hits else f"{hits}/{misses}"
        print("STATS_call_value", state, flush=True)
        kinds = sorted(
            "record" if key[0] == "numbox-held-aliases" else "marked" if key[-1] == "numbox-holds-aliases" else "plain"
            for key in fn._cache._cache_file._load_index()
        )
        print("INDEX", " ".join(kinds), flush=True)
        print("WARNINGS", " | ".join(f"{w.category.__name__}: {w.message}".replace("\\n", " ") for w in caught))
        print("DONE ok", flush=True)
    '''), encoding="utf-8")
    return probe


def _data_files(cache_dir, function):
    """Return the data files that numba's cache holds for ``function``, a module and a function name joined by a dot.

    numba numbers a function's data files in the order in which their keys were first saved. numbox saves its record
    of an entry directly after the entry, so the file of the first entry ends in ``.1.nbc`` and the file of its record
    in ``.2.nbc``.
    """
    return sorted(cache_dir.rglob(f"{function}-*.nbc"))


def test_a_cached_caller_follows_a_rebound_constant(tmp_path):
    """A cached caller of a constant that another module rebinds is discarded, and it then calls the new function.

    numba treats a global as a constant and does not record its value in the cache index, so numba alone loads the
    caller's entry in every run in which the caller's file is unchanged. The entry refers to the name of the function
    that the constant held when the entry was written, and a process that still creates that function registers the
    name. numbox records the functions that the caller's globals held beside the entry. numbox discards the entry with
    a warning in a run in which the globals hold another function, and numba then compiles the caller again. The new
    entry loads in each run in which the constant holds the same function, whether or not the run creates the other.
    """
    probe = _write_rebound_constant_scenario(tmp_path)
    env = _probe_env(tmp_path, "nbcache")

    env["CONSTANT"] = "one"
    cold = _warm(probe, env)
    assert cold["RESULT_call_value"] == "1.0"
    warm = _warm(probe, env)
    assert (warm["STATS_call_value"], warm["WARNINGS"]) == ("served", ""), f"the caller of a constant did not cache: {warm}"

    env["CONSTANT"] = "two"
    rebound = _fields(_run_probe(probe, env))
    assert (rebound["STATS_call_value"], rebound["RESULT_call_value"]) == ("compiled", "2.0"), (
        f"the caller kept the function that the constant no longer holds\n{rebound}"
    )
    assert "StaleProxyCacheWarning" in rebound["WARNINGS"] and "rebound_callers.call_value-" in rebound["WARNINGS"], (
        f"the discard went unannounced: {rebound['WARNINGS']}"
    )
    again = _fields(_run_probe(probe, env))
    assert (again["STATS_call_value"], again["RESULT_call_value"], again["WARNINGS"]) == ("served", "2.0", ""), again

    env["CONSTANT"] = "two_only"
    alone = _fields(_run_probe(probe, env))
    assert (alone["STATS_call_value"], alone["RESULT_call_value"], alone["WARNINGS"]) == ("served", "2.0", ""), (
        f"an entry was discarded although the constant holds the function it was compiled for\n{alone}"
    )

    env["CONSTANT"] = "one"
    back = _fields(_run_probe(probe, env))
    assert (back["STATS_call_value"], back["RESULT_call_value"]) == ("compiled", "1.0"), back
    assert len(_data_files(tmp_path / "nbcache", "rebound_callers.call_value")) == 2, (
        "the entry and its record were not overwritten in place"
    )


def test_a_cached_caller_follows_a_constant_that_no_longer_holds_a_numbox_function(tmp_path):
    """A cached caller is compiled again when its constant held a ``cres`` function and now holds a jitted function.

    numbox caches a caller that reaches a numbox function under a key of its own. The caller reaches none in the
    second run, so numba looks its entry up under numba's key alone and finds none. numbox warns, because the index
    holds an entry under the other key. The new entry calls no numbox function. The first entry stays in the index
    with its record, which shows the function that it calls. It loads again in a run in which the constant holds
    that function.
    """
    probe = _write_rebound_constant_scenario(tmp_path)
    env = _probe_env(tmp_path, "nbcache")
    env["CONSTANT"] = "one"
    assert _warm(probe, env)["INDEX"] == "marked record"

    env["CONSTANT"] = "plain"
    rebound = _fields(_run_probe(probe, env))
    assert (rebound["STATS_call_value"], rebound["RESULT_call_value"]) == ("compiled", "3.0"), (
        f"the caller kept the function that the constant no longer holds\n{rebound}"
    )
    assert "StaleProxyCacheWarning" in rebound["WARNINGS"] and "rebound_callers.call_value-" in rebound["WARNINGS"], (
        f"the entry under the other key went unannounced: {rebound['WARNINGS']}"
    )
    assert "they hold none now" in rebound["WARNINGS"], rebound["WARNINGS"]
    assert rebound["INDEX"] == "marked plain record", rebound["INDEX"]
    again = _fields(_run_probe(probe, env))
    assert (again["STATS_call_value"], again["RESULT_call_value"], again["WARNINGS"]) == ("served", "3.0", ""), again

    env["CONSTANT"] = "one"
    back = _fields(_run_probe(probe, env))
    assert (back["STATS_call_value"], back["RESULT_call_value"], back["WARNINGS"]) == ("served", "1.0", ""), (
        f"the entry for the function that the constant holds again did not load\n{back}"
    )

    env["CONSTANT"] = "two"
    other = _fields(_run_probe(probe, env))
    assert (other["STATS_call_value"], other["RESULT_call_value"]) == ("compiled", "2.0"), other
    assert "held other numbox functions" in other["WARNINGS"], other["WARNINGS"]
    assert other["INDEX"] == "marked record", (
        f"an entry under numba's key alone outlived the save of the caller's entry: {other['INDEX']}"
    )


def test_a_cached_caller_follows_a_constant_that_starts_to_hold_a_numbox_function(tmp_path):
    """A cached caller is compiled again when its constant held a jitted function and now holds a ``cres`` function.

    The first entry was written while the caller reached no numbox function, so it lies under numba's key alone and
    has no record. numba's key holds no global, and numba alone would load that entry in the second run and call the
    jitted function. The caller reaches a numbox function in the second run, so numba looks the entry up under the
    other key. numbox warns, numba compiles the caller, and the new entry replaces the first. numbox removes the
    first entry because it has no record: an entry under numba's key alone can also come from numbox 0.7.10, which
    cached callers of numbox functions under that key.
    """
    probe = _write_rebound_constant_scenario(tmp_path)
    env = _probe_env(tmp_path, "nbcache")
    env["CONSTANT"] = "plain"
    assert _warm(probe, env)["INDEX"] == "plain"
    warm = _warm(probe, env)
    assert (warm["STATS_call_value"], warm["RESULT_call_value"], warm["WARNINGS"]) == ("served", "3.0", ""), warm

    env["CONSTANT"] = "one"
    rebound = _fields(_run_probe(probe, env))
    assert (rebound["STATS_call_value"], rebound["RESULT_call_value"]) == ("compiled", "1.0"), (
        f"the caller kept the jitted function that the constant no longer holds\n{rebound}"
    )
    assert "StaleProxyCacheWarning" in rebound["WARNINGS"] and "rebound_callers.call_value-" in rebound["WARNINGS"], (
        f"the entry under the other key went unannounced: {rebound['WARNINGS']}"
    )
    assert "before its globals held a numbox function" in rebound["WARNINGS"], rebound["WARNINGS"]
    assert "held now: numbox_pxy_plus_one_" in rebound["WARNINGS"], rebound["WARNINGS"]
    assert rebound["INDEX"] == "marked record", rebound["INDEX"]
    again = _fields(_run_probe(probe, env))
    assert (again["STATS_call_value"], again["RESULT_call_value"], again["WARNINGS"]) == ("served", "1.0", ""), again


def test_a_cached_caller_follows_a_constant_that_changes_to_a_jitted_function_calling_the_same_function(tmp_path):
    """A cached caller is compiled again when its constant changes between a ``cres`` function and a caller of it.

    The jitted function calls the ``cres`` function that the constant held before, so the caller reaches the same
    numbox function in both runs, and its key has the mark in both. The record distinguishes the two runs, because it
    names the variable and the function that hold the ``cres`` function.
    """
    probe = _write_rebound_constant_scenario(tmp_path)
    env = _probe_env(tmp_path, "nbcache")
    env["CONSTANT"] = "one"
    _warm(probe, env)

    in_caller, in_wrapper = "_jit as VALUE in rebound_callers.call_value", "_jit as ONE in rebound_ops.one_plus_hundred"
    for constant, result, then, now in (
            ("wrapped", "101.0", in_caller, in_wrapper), ("one", "1.0", in_wrapper, in_caller)):
        env["CONSTANT"] = constant
        rebound = _fields(_run_probe(probe, env))
        assert (rebound["STATS_call_value"], rebound["RESULT_call_value"]) == ("compiled", result), (
            f"the caller kept the function that the constant held before it changed to {constant!r}\n{rebound}"
        )
        assert "held other numbox functions" in rebound["WARNINGS"], rebound["WARNINGS"]
        assert f"{then}; held now: " in rebound["WARNINGS"] and rebound["WARNINGS"].endswith(f"{now})"), (
            f"the warning does not name the variable that held the function and the one that holds it now: {rebound}"
        )
        again = _fields(_run_probe(probe, env))
        assert (again["STATS_call_value"], again["RESULT_call_value"], again["WARNINGS"]) == ("served", result, ""), again


def test_a_cached_caller_follows_two_constants_that_exchange_their_functions(tmp_path):
    """A cached caller is compiled again when two of its constants exchange their ``cres`` functions.

    The caller reaches the same two numbox functions in both runs. The record names the variable that holds each of
    them, so the record of one run does not match the other run.
    """
    (tmp_path / "exchange_callers.py").write_text(textwrap.dedent('''
        """A cached caller of two constants. An environment variable selects which function each of them holds."""
        import os

        from numba import njit
        from numba.core.types import float64

        from numbox.utils.highlevel import cres


        def plus_one(x):
            return x + 1.0


        def plus_two(x):
            return x + 2.0


        ONE = cres(float64(float64))(plus_one)
        TWO = cres(float64(float64))(plus_two)
        FIRST, SECOND = (TWO, ONE) if os.environ["ORDER"] == "exchanged" else (ONE, TWO)


        @njit(float64(float64), cache=True)
        def call(x):
            return 10.0 * FIRST(x) + SECOND(x)


        CACHED = (call,)
    '''), encoding="utf-8")
    probe = _write_caller_probe(tmp_path)
    env = _probe_env(tmp_path, "nbcache")
    env["CALLER"] = "exchange_callers"
    env["ORDER"] = "as written"
    assert _warm(probe, env)["RESULT"] == "12.0"

    for order, result in (("exchanged", "21.0"), ("as written", "12.0")):
        env["ORDER"] = order
        exchanged = _fields(_run_probe(probe, env))
        assert (exchanged["STATS"], exchanged["RESULT"]) == ("compiled", result), (
            f"the caller kept the functions that its constants held before the order became {order!r}\n{exchanged}"
        )
        assert "held other numbox functions" in exchanged["WARNINGS"], exchanged["WARNINGS"]
        again = _fields(_run_probe(probe, env))
        assert (again["STATS"], again["RESULT"], again["WARNINGS"]) == ("served", result, ""), again


def test_strict_mode_raises_when_a_constant_starts_to_hold_a_numbox_function(tmp_path):
    """In strict mode, a caller whose entry lies under the other key raises, and the entry stays in the index."""
    probe = _write_rebound_constant_scenario(tmp_path)
    env = _probe_env(tmp_path, "nbcache")
    env["CONSTANT"] = "plain"
    _warm(probe, env)

    strict_env = dict(env, CONSTANT="one", NUMBOX_PROXY_CACHE_STRICT="1")
    for attempt in ("first", "second"):
        r = _run_probe(probe, strict_env)
        assert r.returncode != 0 and "StaleProxyCacheError" in r.stderr, (
            f"the {attempt} strict run did not raise for the entry under the other key\n{_report(r)}"
        )
        assert "rebound_callers.call_value-" in r.stderr, f"the error does not name the entry\n{_report(r)}"

    kept = _fields(_run_probe(probe, env))
    assert (kept["STATS_call_value"], kept["RESULT_call_value"], kept["INDEX"]) == ("served", "3.0", "plain"), (
        f"strict mode did not leave the entry as it was\n{kept}"
    )


def test_held_aliases_tells_no_alias_from_no_record():
    """``_held_aliases`` returns ``()`` for a function that reaches no alias, and ``None`` if numbox keeps no record.

    numbox keeps no record for a function of its own. Its bindings therefore cost no second cache file each, and
    numbox reads no record when numba loads one of them.
    """
    from numba.core.types import float64

    from numbox.core.cache_key import _held_aliases
    from numbox.utils.fingerprint import _reachable_aliases
    from numbox.utils.highlevel import cres

    def body(x):
        return x + 1.0

    value = cres(float64(float64))(body)

    def caller(x):
        return value(x)

    def plain(x):
        return x + 2.0

    assert _held_aliases(plain) == ()
    assert _held_aliases(caller) == (f"{value._numbox_jit_alias} as value in {__name__}.{caller.__qualname__}",)
    assert _held_aliases(_reachable_aliases) is None, "a function of numbox itself gets a record"
    assert _held_aliases(len) is None, "a value that is not a Python function was walked"


def test_the_walk_names_the_variable_and_the_function_that_hold_each_numbox_function():
    """``_reachable_aliases`` returns ``<alias> as <name> in <function>`` for each place that holds a numbox function.

    The places are a global, a closure variable, a default argument, an element of a tuple or a dict among them, and
    a module attribute. A function that the caller reaches is the holder of the functions that it holds itself.
    """
    import types

    from numba import njit
    from numba.core.types import float64

    from numbox.utils.fingerprint import _reachable_aliases
    from numbox.utils.highlevel import cres

    def body_one(x):
        return x + 1.0

    def body_two(x):
        return x + 2.0

    one = cres(float64(float64))(body_one)
    two = cres(float64(float64))(body_two)
    a1, a2 = one._numbox_jit_alias, two._numbox_jit_alias
    table = (one, two)
    by_name = {"first": one}
    helpers = types.ModuleType("helpers")
    helpers.op = two

    @njit
    def wrapper(x):
        return one(x) + 100.0

    def holds(x):
        return one(x)

    def reaches(x):
        return wrapper(x)

    def many(x, op=two, *, other=one):
        return table[0](x) + by_name["first"](x) + helpers.op(x) + op(x) + other(x)

    here = f"{__name__}.{holds.__qualname__.rsplit('.', 1)[0]}"
    assert _reachable_aliases(holds) == (f"{a1} as one in {here}.holds",)
    assert _reachable_aliases(reaches) == (f"{a1} as one in {here}.wrapper",)
    assert _reachable_aliases(many) == tuple(sorted([
        f"{a1} as table[0] in {here}.many", f"{a2} as table[1] in {here}.many", f"{a1} as by_name[] in {here}.many",
        f"{a2} as helpers.op in {here}.many", f"{a2} as op in {here}.many", f"{a1} as other in {here}.many",
    ]))


def test_the_walk_reads_a_container_without_a_numbox_function_once():
    """``_reachable_aliases`` reads a container in which it found no numbox function once for each function.

    numba runs the walk for each function that it caches. A list, a tuple, a set and a dict sit under twelve tuples,
    each of which holds the one below it twice. 4096 paths lead to each of the four, and a second variable holds them
    as well. The walk reads each of the four once. The walk reads a container that holds a numbox function at each
    place, and each place is an item of the result. A list that holds itself ends the walk, and a dict that holds
    itself ends it too. A module has such a dict if it keeps ``globals()`` in a global. In both cases the result names
    the numbox function that the container holds. The walk keeps what it has read for one function only. A list can
    hold a helper that reads the list. The result then names the numbox function in the list once for the caller and
    once for the helper.
    """
    from numba.core.types import float64

    from numbox.utils.fingerprint import _reachable_aliases
    from numbox.utils.highlevel import cres

    def counted(kind, content):
        # The walk reads a dict through values() and each other container through iteration.
        class Counted(kind):
            reads = 0

            def __iter__(self):
                type(self).reads += 1
                return super().__iter__()

            def values(self):
                type(self).reads += 1
                return super().values()

        return Counted(content)

    def body(x):
        return x + 1.0

    one = cres(float64(float64))(body)
    alias = one._numbox_jit_alias
    leaves = (counted(list, [1.0]), counted(tuple, (2.0,)), counted(set, {3.0}), counted(dict, {"key": 4.0}))
    data = leaves
    for _ in range(12):
        data = (data, data)
    again = list(leaves)
    row = (one, 1.0)
    table = (row, row)
    loop = [one]
    loop.append(loop)
    names = {"one": one}
    names["names"] = names

    def reads_data(x):
        return x + data[0][0] + len(again)

    def reads_table(x):
        return table[1][0](x)

    def reads_loop(x):
        return loop[0](x)

    def reads_names(x):
        return names["one"](x)

    def helper(x):
        return handlers[1](x)

    handlers = [helper, one]

    def reads_handlers(x):
        return handlers[0](x)

    here = f"{__name__}.{reads_data.__qualname__.rsplit('.', 1)[0]}"
    assert _reachable_aliases(reads_data) == () and [type(leaf).reads for leaf in leaves] == [1, 1, 1, 1]
    assert _reachable_aliases(reads_table) == (
        f"{alias} as table[0][0] in {here}.reads_table", f"{alias} as table[1][0] in {here}.reads_table")
    assert _reachable_aliases(reads_loop) == (f"{alias} as loop[0] in {here}.reads_loop",)
    assert _reachable_aliases(reads_names) == (f"{alias} as names[] in {here}.reads_names",)
    assert _reachable_aliases(reads_handlers) == (
        f"{alias} as handlers[1] in {here}.helper", f"{alias} as handlers[1] in {here}.reads_handlers")


def test_reachable_aliases_reads_a_name_that_the_globals_lack_on_builtins(monkeypatch):
    """``_reachable_aliases`` follows a name that a function's globals lack to the value that ``builtins`` holds.

    numba reads such a name on the ``builtins`` module. A caller therefore holds a numbox function that a program
    assigned to a name of that module. A caller that uses the name only on another object, as in
    ``other.numbox_test_held(x)``, does not hold it.
    """
    import builtins

    from numba.core.types import float64

    from numbox.utils.fingerprint import _reachable_aliases
    from numbox.utils.highlevel import cres

    def body(x):
        return x + 1.0

    one = cres(float64(float64))(body)

    def caller(x):
        return numbox_test_held(x)  # noqa: F821

    def as_an_attribute(x, other):
        return other.numbox_test_held(x)

    here = f"{__name__}.{caller.__qualname__.rsplit('.', 1)[0]}"
    assert _reachable_aliases(caller) == ()
    monkeypatch.setattr(builtins, "numbox_test_held", one, raising=False)
    assert _reachable_aliases(caller) == (f"{one._numbox_jit_alias} as numbox_test_held in {here}.caller",)
    assert _reachable_aliases(as_an_attribute) == ()


@pytest.mark.parametrize("kind", [
    "vectorize", "guvectorize", "stencil", "jitclass method", "jitclass static method", "jitclass property",
    "jitclass setter", "jitclass constructor",
])
def test_the_walk_enters_each_function_that_numba_links_into_the_caller(kind):
    """``_reachable_aliases`` names a numbox function that the caller reaches only through a function of ``kind``.

    numba compiles the Python function of a ``@vectorize``, ``@guvectorize`` or ``@stencil`` function and of each
    method, static method and property accessor of a jitclass, and links the code into the caller. The item of the
    result names the linked function as the holder.
    """
    from numba import guvectorize, stencil, vectorize
    from numba.core.types import float64
    from numba.experimental import jitclass

    from numbox.utils.fingerprint import _reachable_aliases
    from numbox.utils.highlevel import cres

    def body_one(x):
        return x + 1.0

    one = cres(float64(float64))(body_one)

    def scalar(x):
        return one(x)

    def rows(x, out):
        out[0] = one(x[0])

    def window(a):
        return one(a[0])

    class Op:
        def __init__(self):
            self.value = one(0.0)

        def apply(self, x):
            return one(x)

        @staticmethod
        def static(x):
            return one(x)

        @property
        def twice(self):
            return one(self.value)

        @twice.setter
        def twice(self, x):
            self.value = one(x)

    linked, holder = {
        "vectorize": lambda: (vectorize(scalar), "scalar"),
        "guvectorize": lambda: (guvectorize("(n)->(n)")(rows), "rows"),
        "stencil": lambda: (stencil(window), "window"),
        "jitclass method": lambda: (jitclass([("value", float64)])(Op), "Op.apply"),
        "jitclass static method": lambda: (jitclass([("value", float64)])(Op), "Op.static"),
        "jitclass property": lambda: (jitclass([("value", float64)])(Op), "Op.twice"),
        "jitclass setter": lambda: (jitclass([("value", float64)])(Op), "Op.twice"),
        "jitclass constructor": lambda: (jitclass([("value", float64)])(Op), "Op.__init__"),
    }[kind]()
    if kind.startswith("jitclass"):
        # Each test keeps the one function of the class that it names, so that no other function reaches the alias.
        class_type = linked.class_type
        keep = {"jitclass method": "apply", "jitclass constructor": "__init__"}.get(kind)
        for name in [name for name in class_type.jit_methods if name != keep]:
            del class_type.jit_methods[name]
        if kind != "jitclass static method":
            class_type.jit_static_methods.clear()
        accessor = {"jitclass property": "get", "jitclass setter": "set"}.get(kind)
        for accessors in class_type.jit_props.values():
            for name in [name for name in accessors if name != accessor]:
                del accessors[name]

    def caller(x):
        return linked(x)

    here = f"{__name__}.{caller.__qualname__.rsplit('.', 1)[0]}"
    assert _reachable_aliases(caller) == (f"{one._numbox_jit_alias} as one in {here}.{holder}",)


def test_the_walk_finds_what_two_functions_read_through_one_module():
    """``_reachable_aliases`` looks into a module once for each function that reads through it.

    Each function reads other attributes of the module. A walk that looked into the module for the first function
    only would miss what the second reads, and numbox would not notice that the attribute holds another function.
    """
    import types

    from numba import njit
    from numba.core.types import float64

    from numbox.utils.fingerprint import _reachable_aliases
    from numbox.utils.highlevel import cres

    def body_one(x):
        return x + 1.0

    def body_two(x):
        return x + 2.0

    helpers = types.ModuleType("helpers")
    helpers.op_one = cres(float64(float64))(body_one)
    helpers.op_two = cres(float64(float64))(body_two)
    helpers.itself = helpers

    @njit
    def first(x):
        return helpers.op_one(x)

    @njit
    def second(x):
        return helpers.itself.op_two(x)

    def caller(x):
        return first(x) + second(x)

    here = f"{__name__}.{caller.__qualname__.rsplit('.', 1)[0]}"
    assert _reachable_aliases(caller) == tuple(sorted([
        f"{helpers.op_one._numbox_jit_alias} as helpers.op_one in {here}.first",
        f"{helpers.op_two._numbox_jit_alias} as helpers.op_two in {here}.second",
    ]))


def test_the_walk_looks_into_each_module_once_for_a_function(monkeypatch):
    """``_reachable_aliases`` looks into a module once for a function, regardless of how many ways lead to it.

    Six modules hold each other. The number of ways from the function's variable to one of them grows with the
    factorial of their number, and any two of them are a cycle. The walk names a module by the shortest way to it.
    """
    import types

    from numba.core.types import float64

    from numbox.utils import fingerprint
    from numbox.utils.highlevel import cres

    def body(x):
        return x + 1.0

    siblings = {name: types.ModuleType(f"sibling_{name}") for name in "abcdef"}
    for module in siblings.values():
        for name, other in siblings.items():
            if other is not module:
                setattr(module, name, other)
    siblings["f"].op = cres(float64(float64))(body)
    a = siblings["a"]

    def caller(x):
        return a.b.c.d.e.f.op(x)

    looks = []
    read_attributes = fingerprint._read_attributes

    def counting(module, referenced, reads):
        looks.append(module.__name__)
        assert len(looks) <= 100, "the walk does not end"
        return read_attributes(module, referenced, reads)

    monkeypatch.setattr(fingerprint, "_read_attributes", counting)
    assert fingerprint._reachable_aliases(caller) == (
        f"{siblings['f'].op._numbox_jit_alias} as a.f.op in {__name__}.{caller.__qualname__}",
    )
    assert sorted(looks) == sorted(module.__name__ for module in siblings.values())


def test_the_walk_gives_the_same_names_whatever_order_a_set_has(tmp_path):
    """The names in the result of ``_reachable_aliases`` are the same under every hash seed.

    Three globals hold one module, and a fourth module holds it as an attribute. The walk names the module by the
    global whose name comes first. Two modules hold a third one, and the walk names it through the one whose global
    comes first. The names that a function loads come from a ``set`` of strings, whose order depends on the hash seed
    of the process. The script runs as the main script, so the result names its module ``__main__``.
    """
    script = tmp_path / "seeded.py"
    script.write_text(textwrap.dedent('''
        import types

        from numba.core.types import float64

        from numbox.utils.fingerprint import _reachable_aliases
        from numbox.utils.highlevel import cres


        def body(x):
            return x + 1.0


        def body_two(x):
            return x + 2.0


        shared = types.ModuleType("shared")
        shared.op = cres(float64(float64))(body)
        inner = types.ModuleType("inner")
        inner.op_two = cres(float64(float64))(body_two)
        zeta = beta = alpha = shared
        delta = types.ModuleType("delta")
        delta.shared = shared
        gamma = types.ModuleType("gamma")
        gamma.inner = delta.inner = inner


        def caller(x):
            first = zeta.op(x) + delta.shared.op(x) + beta.op(x) + alpha.op(x)
            return first + gamma.inner.op_two(x) + delta.inner.op_two(x)


        print("NAMES", " | ".join(sorted(item.split(" as ")[1] for item in _reachable_aliases(caller))))
    '''), encoding="utf-8")
    env = _probe_env(tmp_path, "nbcache")
    for seed in ("1", "2", "3", "4"):
        r = _run_probe(script, dict(env, PYTHONHASHSEED=seed))
        names = "NAMES alpha.op in __main__.caller | delta.inner.op_two in __main__.caller\n"
        assert r.returncode == 0 and names in r.stdout, f"seed {seed}\n{_report(r)}"


def test_the_walk_keeps_what_a_module_level_getattr_returned_until_it_ends():
    """``_reachable_aliases`` keeps a function that a ``__getattr__`` made for one call until the walk returns.

    The walk remembers the functions that it has entered by their ``id``. Each of the two modules returns a new function
    at each call. Such a function is freed as soon as nothing holds it, and CPython can then give its ``id`` to the next
    one. The walk would confuse the second function with the first and miss the numbox function that the second holds.
    The second module therefore notes whether the function of the first is still alive.
    """
    import types
    import weakref

    from numba.core.types import float64

    from numbox.utils.fingerprint import _reachable_aliases
    from numbox.utils.highlevel import cres

    def body_one(x):
        return x + 1.0

    def body_two(x):
        return x + 2.0

    one, two = cres(float64(float64))(body_one), cres(float64(float64))(body_two)
    made, alive = [], []

    def fresh(value):
        def calls(x):
            return value(x)
        return calls

    class Making(types.ModuleType):
        def __getattr__(self, name):
            alive.append([reference() is not None for reference in made])
            function = fresh(self.__dict__["value"])
            made.append(weakref.ref(function))
            return function

    first, second = Making("first"), Making("second")
    first.value, second.value = one, two

    def reads_first(x):
        return first.calls(x)

    def reads_second(x):
        return second.calls(x)

    def caller(x):
        return reads_first(x) + reads_second(x)

    where = f"{__name__}.{fresh.__qualname__}.<locals>.calls"
    assert _reachable_aliases(caller) == tuple(sorted([
        f"{one._numbox_jit_alias} as value in {where}", f"{two._numbox_jit_alias} as value in {where}",
    ]))
    assert alive == [[], [True]]


def test_the_walk_reads_through_a_module_level_getattr_what_the_code_reads_on_the_module():
    """In a module that has a ``__getattr__``, ``_reachable_aliases`` reads what the code reads directly on the module.

    Such a module can store an attribute at the first access. What it holds then depends on what the process ran
    before. The walk reads the attribute as numba does when it compiles the code, so the result is the same before
    and after the module holds the attribute. The walk does not call the ``__getattr__`` with a name that the code
    reads on another object. It does not find what the code reads on the module in another way.
    """
    import types

    from numba.core.types import float64

    from numbox.utils.fingerprint import _reachable_aliases
    from numbox.utils.highlevel import cres

    def body(x):
        return x + 1.0

    value = cres(float64(float64))(body)
    alias = value._numbox_jit_alias
    asked = []

    def store_and_return(name):
        asked.append(f"storing.{name}")
        setattr(storing, name, value)
        return value

    storing = types.ModuleType("storing")
    storing.__getattr__ = store_and_return

    class Returning(types.ModuleType):
        def __getattr__(self, name):
            asked.append(f"returning.{name}")
            return value

    returning = Returning("returning")

    def refuse(name):
        asked.append(f"eager.{name}")
        raise AttributeError(name)

    eager = types.ModuleType("eager")
    eager.op = eager.other = value
    eager.__getattr__ = refuse

    def provide_inner(name):
        asked.append(f"outer.{name}")
        return inner

    inner = types.ModuleType("inner")
    inner.op = value
    outer = types.ModuleType("outer")
    outer.__getattr__ = provide_inner

    def fail(name):
        raise RuntimeError(name)

    failing = types.ModuleType("failing")
    failing.__getattr__ = fail

    def through_storing(x):
        return storing.op(x) + x.real

    def through_returning(x):
        return returning.op(x)

    def through_eager(x):
        return eager.op(x) + x.other

    def through_a_local(x):
        holder = eager
        return holder.op(x)

    def through_a_chain(x):
        return outer.inner.op(x)

    def through_failing(x):
        return failing.op(x)

    here = f"{__name__}.{through_storing.__qualname__.rsplit('.', 1)[0]}"
    for moment in ("before the module holds the attribute", "after it"):
        assert _reachable_aliases(through_storing) == (f"{alias} as storing.op in {here}.through_storing",), moment
    assert asked == ["storing.op"]
    assert _reachable_aliases(through_returning) == (f"{alias} as returning.op in {here}.through_returning",)
    assert _reachable_aliases(through_eager) == (f"{alias} as eager.op in {here}.through_eager",)
    assert _reachable_aliases(through_a_local) == ()
    assert _reachable_aliases(through_a_chain) == (f"{alias} as outer.inner.op in {here}.through_a_chain",)
    assert _reachable_aliases(through_failing) == ()
    assert asked == ["storing.op", "returning.op", "outer.inner"]


def test_strict_mode_raises_for_a_rebound_constant_and_keeps_the_entry(tmp_path):
    """In strict mode, a cached caller whose constant holds another function raises, and its entry stays on disk."""
    probe = _write_rebound_constant_scenario(tmp_path)
    env = _probe_env(tmp_path, "nbcache")
    env["CONSTANT"] = "one"
    _warm(probe, env)

    strict_env = dict(env, CONSTANT="two", NUMBOX_PROXY_CACHE_STRICT="1")
    for attempt in ("first", "second"):
        r = _run_probe(probe, strict_env)
        assert r.returncode != 0 and "StaleProxyCacheError" in r.stderr, (
            f"the {attempt} strict run did not raise for the rebound constant\n{_report(r)}"
        )
        assert "rebound_callers.call_value-" in r.stderr, f"the error does not name the entry\n{_report(r)}"

    kept = _fields(_run_probe(probe, env))
    assert (kept["STATS_call_value"], kept["RESULT_call_value"]) == ("served", "1.0"), (
        f"strict mode did not leave the entry as it was\n{kept}"
    )


def test_a_record_that_belongs_to_another_entry_discards_the_entry(tmp_path):
    """An entry whose record was written for other code is discarded, although the record names the right function.

    numba saves an entry and numbox then saves the record, so a process that ends between the two saves leaves a new
    entry beside the record of the earlier entry. The test builds that state from two caches. One was written while
    the constant held the first function, the other while it held the second. The entry's file of the second cache
    replaces the entry's file of the first. The record of the first cache still names the first function, and a run in
    which the constant holds the first function would accept the entry by that name alone. The entry calls the second
    function. The record also holds a digest of the entry's code, which no longer matches.
    """
    probe = _write_rebound_constant_scenario(tmp_path)
    caches = {}
    for constant in ("one", "two"):
        env = _probe_env(tmp_path, f"nbcache_{constant}")
        env["CONSTANT"] = constant
        _warm(probe, env)
        caches[constant] = _data_files(tmp_path / f"nbcache_{constant}", "rebound_callers.call_value")
        assert len(caches[constant]) == 2, f"expected an entry and its record: {caches[constant]}"
    caches["one"][0].write_bytes(caches["two"][0].read_bytes())

    env = _probe_env(tmp_path, "nbcache_one")
    env["CONSTANT"] = "one"
    mixed = _fields(_run_probe(probe, env))
    assert (mixed["STATS_call_value"], mixed["RESULT_call_value"]) == ("compiled", "1.0"), (
        f"an entry was loaded on the word of a record that was written for another entry\n{mixed}"
    )
    assert "belongs to another entry" in mixed["WARNINGS"], mixed["WARNINGS"]
    healed = _fields(_run_probe(probe, env))
    assert (healed["STATS_call_value"], healed["RESULT_call_value"], healed["WARNINGS"]) == ("served", "1.0", ""), healed


def test_an_entry_whose_record_is_missing_is_discarded(tmp_path):
    """The entry of a caller that reaches a numbox function is discarded if its record cannot be found.

    Without the record, nothing shows which functions the entry calls. A process that ends after numba saved the
    entry and before numbox saved the record leaves such an entry. The test removes the record's file, and numba's
    cache file then finds no record.
    """
    probe = _write_rebound_constant_scenario(tmp_path)
    env = _probe_env(tmp_path, "nbcache")
    env["CONSTANT"] = "one"
    _warm(probe, env)
    entry, record = _data_files(tmp_path / "nbcache", "rebound_callers.call_value")
    record.unlink()

    discarded = _fields(_run_probe(probe, env))
    assert (discarded["STATS_call_value"], discarded["RESULT_call_value"]) == ("compiled", "1.0"), (
        f"an entry without a record was loaded\n{discarded}"
    )
    assert "has no record" in discarded["WARNINGS"], discarded["WARNINGS"]
    healed = _fields(_run_probe(probe, env))
    assert (healed["STATS_call_value"], healed["RESULT_call_value"], healed["WARNINGS"]) == ("served", "1.0", ""), healed


def test_an_entry_whose_record_cannot_be_read_is_discarded(tmp_path):
    """The entry of a caller that reaches a numbox function is discarded if its record is not a record.

    The test saves a value of another shape under the record's key, through the cache file of the caller itself.
    """
    probe = _write_rebound_constant_scenario(tmp_path)
    env = _probe_env(tmp_path, "nbcache")
    env["CONSTANT"] = "one"
    _warm(probe, env)
    damage = tmp_path / "damage_record.py"
    damage.write_text(textwrap.dedent('''
        import rebound_callers

        cache_file = rebound_callers.call_value._cache._cache_file
        key = next(key for key in cache_file._load_index() if key[0] == "numbox-held-aliases")
        cache_file.save(key, "not a record")
        print("DONE ok", flush=True)
    '''), encoding="utf-8")
    _fields(_run_probe(damage, env))

    discarded = _fields(_run_probe(probe, env))
    assert (discarded["STATS_call_value"], discarded["RESULT_call_value"]) == ("compiled", "1.0"), (
        f"an entry was loaded although its record cannot be read\n{discarded}"
    )
    assert "cannot be read" in discarded["WARNINGS"], discarded["WARNINGS"]
    healed = _fields(_run_probe(probe, env))
    assert (healed["STATS_call_value"], healed["RESULT_call_value"], healed["WARNINGS"]) == ("served", "1.0", ""), healed


def test_an_entry_whose_record_file_is_damaged_is_discarded(tmp_path):
    """The entry of a caller that reaches a numbox function is discarded if the file of its record is damaged.

    The test truncates the record's file to half its length, and numba's cache file raises when it reads such a file.
    The constant holds the second function in the next run. A load of the entry would call the first function.
    """
    probe = _write_rebound_constant_scenario(tmp_path)
    env = _probe_env(tmp_path, "nbcache")
    env["CONSTANT"] = "one"
    _warm(probe, env)
    _entry, record = _data_files(tmp_path / "nbcache", "rebound_callers.call_value")
    record.write_bytes(record.read_bytes()[:record.stat().st_size // 2])

    env["CONSTANT"] = "two"
    discarded = _fields(_run_probe(probe, env))
    assert (discarded["STATS_call_value"], discarded["RESULT_call_value"]) == ("compiled", "2.0"), (
        f"an entry was loaded although the file of its record is damaged\n{discarded}"
    )
    assert "cannot be read" in discarded["WARNINGS"], discarded["WARNINGS"]
    healed = _fields(_run_probe(probe, env))
    assert (healed["STATS_call_value"], healed["RESULT_call_value"], healed["WARNINGS"]) == ("served", "2.0", ""), healed


def _write_caller_probe(tmp_path):
    """Write a probe that imports the module that ``CALLER`` names, calls its ``call(0.0)`` and reports on its cache.

    The module lists its cached functions in ``CACHED``. The probe prints ``served`` if numba loaded all of them from
    the cache. It also prints the kinds of the keys in their indexes.
    """
    probe = tmp_path / "caller_probe.py"
    probe.write_text(textwrap.dedent('''
        import importlib
        import os
        import warnings

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            callers = importlib.import_module(os.environ["CALLER"])
            print("RESULT", callers.call(0.0), flush=True)

        hits = sum(sum(fn.stats.cache_hits.values()) for fn in callers.CACHED)
        misses = sum(sum(fn.stats.cache_misses.values()) for fn in callers.CACHED)
        print("STATS", "served" if hits and not misses else "compiled" if misses and not hits else f"{hits}/{misses}")
        kinds = sorted({
            "record" if key[0] == "numbox-held-aliases" else "marked" if key[-1] == "numbox-holds-aliases" else "plain"
            for fn in callers.CACHED for key in fn._cache._cache_file._load_index()
        })
        print("INDEX", " ".join(kinds), flush=True)
        print("WARNINGS", " | ".join(f"{w.category.__name__}: {w.message}".replace("\\n", " ") for w in caught))
        print("DONE ok", flush=True)
    '''), encoding="utf-8")
    return probe


def _write_lazy_attribute_scenario(tmp_path):
    """Write a package that binds a proxied function at its first access, three modules of cached callers, and the probe.

    ``lazy_facade`` provides ``plus_one`` through a module-level ``__getattr__`` that stores the function in the
    package's namespace at the first access. The package therefore holds no ``plus_one`` until something reads it.
    With ``PROVIDE`` set, the package provides the function that ``PROVIDE`` names as ``plus_one``. ``CALLER`` names
    the module that the probe imports. The caller of
    ``lazy_through_package`` reaches a proxied function only through the package. The caller of ``lazy_both_ways``
    also reads one from a global. ``lazy_two_callers`` has two callers that reach a proxied function only through the
    package, and numba compiles the first before the second. The probe is the one that :func:`_write_caller_probe`
    writes.
    """
    package = tmp_path / "lazy_facade"
    package.mkdir()
    (package / "__init__.py").write_text(textwrap.dedent('''
        """A package that stores a name of its implementation module in its own namespace at the first access."""
        import os

        from lazy_facade import _impl


        def __getattr__(name):
            value = getattr(_impl, os.environ.get("PROVIDE", name) if name == "plus_one" else name)
            globals()[name] = value
            return value
    '''), encoding="utf-8")
    (package / "_impl.py").write_text(textwrap.dedent('''
        """Two proxied functions.

        The decorator of a @proxy function must not be above line 8 of its file.
        """
        from numba.core.types import float64

        from numbox.core.proxy.proxy import proxy


        @proxy(float64(float64))
        def plus_one(x):
            return x + 1.0


        @proxy(float64(float64))
        def plus_two(x):
            return x + 2.0
    ''').lstrip("\n"), encoding="utf-8")
    (tmp_path / "lazy_through_package.py").write_text(textwrap.dedent('''
        """A cached caller that reaches a proxied function only through the package."""
        from numba import njit
        from numba.core.types import float64

        import lazy_facade


        @njit(float64(float64), cache=True)
        def call(x):
            return lazy_facade.plus_one(x)


        CACHED = (call,)
    '''), encoding="utf-8")
    (tmp_path / "lazy_both_ways.py").write_text(textwrap.dedent('''
        """A cached caller that reads one proxied function from a global and another through the package."""
        from numba import njit
        from numba.core.types import float64

        import lazy_facade
        from lazy_facade._impl import plus_two


        @njit(float64(float64), cache=True)
        def call(x):
            return plus_two(lazy_facade.plus_one(x))


        CACHED = (call,)
    '''), encoding="utf-8")
    (tmp_path / "lazy_two_callers.py").write_text(textwrap.dedent('''
        """Two cached callers that reach a proxied function only through the package."""
        from numba import njit
        from numba.core.types import float64

        import lazy_facade


        @njit(float64(float64), cache=True)
        def first(x):
            return lazy_facade.plus_one(x)


        @njit(float64(float64), cache=True)
        def second(x):
            return lazy_facade.plus_one(x) + 10.0


        def call(x):
            return first(x) + second(x)


        CACHED = (first, second)
    '''), encoding="utf-8")
    return _write_caller_probe(tmp_path)


@pytest.mark.parametrize("caller,result,strict", [
    ("lazy_through_package", "1.0", False), ("lazy_both_ways", "3.0", False),
    ("lazy_two_callers", "12.0", False), ("lazy_two_callers", "12.0", True),
])
def test_a_caller_loads_from_the_cache_if_a_module_binds_an_attribute_at_first_access(tmp_path, caller, result, strict):
    """A cached caller loads from the cache in every later run if it reads a numbox function through a lazy package.

    The package stores ``plus_one`` in its namespace at the first access. numbox reads the attribute when it computes
    the key of a caller, as numba does when it compiles the caller. The key and the record are therefore the same in
    a run that compiles the callers and in a run that loads them. If numbox read only what the package holds, they
    would depend on what the process compiled before the caller's lookup. The first caller of a process would be
    saved under a key that no lookup computes. The second caller of ``lazy_two_callers`` would be cached under the
    key with the mark. The next run compiles nothing before the second caller's lookup, so that lookup would find the
    entry under the other key. numbox would warn, and in strict mode it would raise in every later run.
    """
    probe = _write_lazy_attribute_scenario(tmp_path)
    env = _probe_env(tmp_path, "nbcache")
    env["CALLER"] = caller
    if strict:
        env["NUMBOX_PROXY_CACHE_STRICT"] = "1"
    first = _warm(probe, env)
    assert (first["STATS"], first["RESULT"], first["INDEX"]) == ("compiled", result, "marked record"), first
    for run in ("second", "third"):
        again = _fields(_run_probe(probe, env))
        assert (again["STATS"], again["RESULT"], again["WARNINGS"], again["INDEX"]) == (
            "served", result, "", "marked record"), f"the {run} run did not load the caller from the cache\n{again}"


def test_a_cached_caller_follows_a_function_that_a_lazy_package_provides(tmp_path):
    """A cached caller is compiled again if a package with a ``__getattr__`` provides another function in a later run."""
    probe = _write_lazy_attribute_scenario(tmp_path)
    env = _probe_env(tmp_path, "nbcache")
    env["CALLER"] = "lazy_through_package"
    assert _warm(probe, env)["RESULT"] == "1.0"
    env["PROVIDE"] = "plus_two"
    rebound = _fields(_run_probe(probe, env))
    assert (rebound["STATS"], rebound["RESULT"]) == ("compiled", "2.0"), rebound
    assert "StaleProxyCacheWarning" in rebound["WARNINGS"] and "as lazy_facade.plus_one in" in rebound["WARNINGS"], rebound
    again = _fields(_run_probe(probe, env))
    assert (again["STATS"], again["RESULT"], again["WARNINGS"]) == ("served", "2.0", ""), again


def _write_main_script_scenario(tmp_path, expression="x + 10.0", options='{"cache": True}'):
    """Write ``tool.py``, which defines a proxied function and a cached caller of it, and ``importer.py``.

    The proxied function returns ``expression`` and compiles with the jit options ``options``. The global ``THIS`` of
    ``tool.py`` holds the module itself, and ``Pipeline`` is a pipeline class that ``tool.py`` defines.

    ``tool.py`` reports the name of its module, the alias of the proxied function, the caller's result and whether
    numba loaded the caller from the cache. When ``tool.py`` runs as a script with ``WORKER`` set, it reports once
    more from a worker process that ``multiprocessing`` starts with ``spawn``. ``importer.py`` imports ``tool`` and
    prints its report. When ``tool.py`` runs as a script with ``TWICE`` set, it imports ``importer``, so the process
    holds the file a second time under the name ``tool``.
    """
    script = tmp_path / "tool.py"
    script.write_text(textwrap.dedent('''
        """A proxied function and a cached caller.

        The decorator of a @proxy function must not be above line 8 of its file.
        """
        import multiprocessing
        import os
        import sys

        from numba import njit
        from numba.core.compiler import CompilerBase, DefaultPassBuilder
        from numba.core.types import float64

        from numbox.core.proxy.proxy import proxy

        THIS = sys.modules[__name__]
        TEN = 10.0


        class Pipeline(CompilerBase):
            def define_pipelines(self):
                manager = DefaultPassBuilder.define_nopython_pipeline(self.state)
                manager.finalize()
                return [manager]


        @proxy(float64(float64), jit_options={"cache": True})
        def body(x):
            return x + 10.0


        @njit(float64(float64), cache=True)
        def caller(x):
            return body(x) + 1.0


        def report(x):
            result = caller(x)
            served = sum(caller.stats.cache_hits.values()) and not sum(caller.stats.cache_misses.values())
            return f"REPORT {__name__} {body._numbox_proxy_alias} {result} {'served' if served else 'compiled'}"


        if __name__ == "__main__":
            print(report(1.0), flush=True)
            if os.environ.get("WORKER"):
                with multiprocessing.get_context("spawn").Pool(1) as pool:
                    print(pool.apply(report, (1.0,)), flush=True)
            if os.environ.get("TWICE"):
                import importer  # noqa: F401
    ''').lstrip("\n").replace("return x + 10.0", f"return {expression}").replace('{"cache": True}', options),
        encoding="utf-8")
    importer = tmp_path / "importer.py"
    importer.write_text("import tool\n\nprint(tool.report(1.0), flush=True)\n", encoding="utf-8")
    return script, importer


@pytest.mark.parametrize("expression, options", [
    ("x + 10.0", '{"cache": True}'),
    ("x + THIS.TEN", '{"cache": True}'),
    ("x + 10.0", '{"cache": True, "pipeline_class": Pipeline}'),
], ids=["reads nothing", "reads its own module", "names a class of the script in a jit option"])
def test_a_function_of_the_main_script_keeps_its_alias_and_its_cache_entries_in_a_worker(tmp_path, expression, options):
    """A proxied function of the main script and its cached caller serve the program and its ``spawn`` workers.

    Python names the module of a script ``__main__``, even when ``python -m`` runs it. A worker that ``multiprocessing``
    starts with ``spawn`` imports the script as ``__mp_main__``. numba keeps one cache index for the caller in all of
    them. numbox therefore uses ``__main__`` for the worker in the alias, in the key and in the record beside the
    caller's entry. With ``__mp_main__`` in any of them, the worker would discard the entry that the program wrote. The
    later runs are strict, so numbox would raise ``StaleProxyCacheError`` in place of discarding an entry.

    In the row ``reads its own module``, the function reads the script's own module as a value, through a global that
    holds the module. numbox reads the name of such a module in three places: for the text of the global, for the
    module whose attributes it reads, and for the module that the attribute ``THIS`` holds. It uses ``__main__`` for
    the worker in each.

    In the last row, the function compiles with a pipeline class that the script defines. Python's text of that
    option names the module of the class. numbox hashes the text into the alias, so it puts ``__main__`` in place of
    ``__mp_main__`` in that text as well. numbox compiles such a function without an on-disk cache. Its caller is
    cached.
    """
    script, _importer = _write_main_script_scenario(tmp_path, expression, options)
    env = _probe_env(tmp_path, "nbcache")
    first = _run_probe(script, env)
    assert first.returncode == 0, _report(first)
    reports = [first.stdout.split()]
    assert reports[0][1::3] == ["__main__", "compiled"], _report(first)
    strict = dict(env, NUMBOX_PROXY_CACHE_STRICT="1")
    with_worker = _run_probe(script, dict(strict, WORKER="1"))
    as_module = subprocess.run([sys.executable, "-m", "tool"], cwd=tmp_path, capture_output=True, text=True,
                               encoding="utf-8", errors="replace", env=strict, timeout=300)
    for r in (with_worker, as_module):
        assert r.returncode == 0 and "StaleProxyCache" not in r.stderr, _report(r)
        reports += [line.split() for line in r.stdout.splitlines()]
    assert [report[1] for report in reports] == ["__main__", "__main__", "__mp_main__", "__main__"], reports
    assert len({report[2] for report in reports}) == 1, f"the alias depends on the name of the module\n{reports}"
    assert [report[3:] for report in reports[1:]] == [["12.0", "served"]] * 3, reports


def test_a_program_that_imports_the_main_script_keeps_cache_entries_of_its_own(tmp_path):
    """A script and a program that imports the script's file each load cache entries of their own.

    The importing program names the module ``tool``, so it computes another alias for the proxied function. The entry
    that it writes for the caller calls a function that the script does not create. The key of the caller holds the name
    of its module, so each program finds the entry that it wrote. With one key for both, each program would discard the
    entry of the other at every run. The key of the wrapper around the proxied function holds the alias, so each
    program also finds the wrapper that it wrote. All runs are strict, so numbox would raise ``StaleProxyCacheError``
    in place of discarding an entry.
    """
    script, importer = _write_main_script_scenario(tmp_path)
    env = dict(_probe_env(tmp_path, "nbcache"), NUMBOX_PROXY_CACHE_STRICT="1")
    reports = []
    for probe in (script, importer, script, importer):
        r = _run_probe(probe, env)
        assert r.returncode == 0 and "StaleProxyCache" not in r.stderr, _report(r)
        reports += [line.split() for line in r.stdout.splitlines()]
    assert [report[1] for report in reports] == ["__main__", "tool", "__main__", "tool"], reports
    assert reports[0][2] == reports[2][2] != reports[1][2] == reports[3][2], f"the aliases are wrong\n{reports}"
    assert [report[3:] for report in reports] == [["12.0", "compiled"]] * 2 + [["12.0", "served"]] * 2, reports


def test_a_main_script_runs_its_own_body_after_a_program_imported_the_file(tmp_path):
    """A proxied function of a script runs its own body after a program that imports the file has cached another body.

    ``tool.py`` sets the global ``K`` to 2.0 as the main script and to 3.0 as an imported module, and its proxied
    function returns ``x * K``. The importing program runs first. numba keeps one cache index for the wrapper around
    the proxied function in both programs. The key of the wrapper holds the alias that the wrapper calls, so the script
    does not load the wrapper of the importing program. Under numba's key alone, the script would load that wrapper.
    numba imports the module of an entry that it loads, here ``tool``, and the import registers the alias that the
    entry calls. The script would then run the body that multiplies by 3.0. All runs are strict, so numbox would raise
    ``StaleProxyCacheError`` in place of discarding an entry.
    """
    script = tmp_path / "tool.py"
    script.write_text(textwrap.dedent('''
        """A proxied function that reads a global whose value depends on the name of the module.

        The decorator of a @proxy function must not be above line 8 of its file.
        """
        import sys

        from numba import njit
        from numba.core.types import float64

        from numbox.core.proxy.proxy import proxy

        K = 2.0 if __name__ == "__main__" else 3.0


        @proxy(float64(float64), jit_options={"cache": True})
        def body(x):
            return x * K


        @njit(float64(float64), cache=True)
        def caller(x):
            return body(x)


        def report():
            print("REPORT", __name__, body(4.0), caller(4.0), "tool" in sys.modules, flush=True)


        if __name__ == "__main__":
            report()
    ''').lstrip("\n"), encoding="utf-8")
    importer = tmp_path / "importer.py"
    importer.write_text("import tool\n\ntool.report()\n", encoding="utf-8")
    env = dict(_probe_env(tmp_path, "nbcache"), NUMBOX_PROXY_CACHE_STRICT="1")
    for _round in range(2):
        for probe, wanted in ((importer, "REPORT tool 12.0 12.0 True\n"), (script, "REPORT __main__ 8.0 8.0 False\n")):
            r = _run_probe(probe, env)
            assert r.returncode == 0 and r.stdout == wanted, _report(r)


def test_a_main_script_that_a_process_also_imports_under_its_own_name_keeps_both_copies_cached(tmp_path):
    """Each copy of a cached caller loads its own entry in a process that holds the caller's file under two names.

    The process runs ``tool.py`` as the main script, and a module that it imports then imports ``tool``. The process
    holds two copies of the proxied function and of the caller, one in ``__main__`` and one in ``tool``. The two copies
    of the proxied function have different aliases, and the two copies of the caller have different keys. The second run
    is strict, so numbox would raise ``StaleProxyCacheError`` in place of discarding an entry.
    """
    script, _importer = _write_main_script_scenario(tmp_path)
    env = dict(_probe_env(tmp_path, "nbcache"), TWICE="1")
    first = _run_probe(script, env)
    assert first.returncode == 0, _report(first)
    later = _run_probe(script, dict(env, NUMBOX_PROXY_CACHE_STRICT="1"))
    assert later.returncode == 0 and "StaleProxyCache" not in later.stderr, _report(later)
    reports = [line.split() for line in later.stdout.splitlines()]
    assert [report[1] for report in reports] == ["__main__", "tool"], reports
    assert reports[0][2] != reports[1][2], f"the two copies computed one alias\n{reports}"
    assert [report[3:] for report in reports] == [["12.0", "served"]] * 2, reports


def test_an_entry_whose_file_is_gone_is_compiled_again_without_a_warning(tmp_path):
    """A caller whose entry lost its data file is compiled again as numba alone does it, and numbox does not warn.

    The index holds an entry of the caller under each of the two keys. The test removes the data file of the entry
    that was written while the constant held a ``cres`` function. The constant then holds that function again. numba
    finds the key in the index and no file, and it compiles the caller. numbox warns of an entry under the other key
    only if the index lacks the key that numba looked up. The entry under numba's key alone is therefore no reason
    for a warning here.
    """
    probe = _write_rebound_constant_scenario(tmp_path)
    env = _probe_env(tmp_path, "nbcache")
    env["CONSTANT"] = "one"
    _warm(probe, env)
    env["CONSTANT"] = "plain"
    assert _warm(probe, env)["INDEX"] == "marked plain record"
    entry, _record, _plain = _data_files(tmp_path / "nbcache", "rebound_callers.call_value")
    entry.unlink()

    env["CONSTANT"] = "one"
    lost = _fields(_run_probe(probe, env))
    assert (lost["STATS_call_value"], lost["RESULT_call_value"], lost["WARNINGS"]) == ("compiled", "1.0", ""), lost


@pytest.mark.parametrize("constant,result", [("one", "1.0"), ("two", "2.0")])
def test_an_entry_that_numbox_0_7_10_wrote_is_replaced_once(tmp_path, constant, result):
    """A caller that numbox 0.7.10 cached is compiled once more, whichever function its constant holds now.

    numbox 0.7.10 and earlier cached every caller under numba's key alone and kept no record. Such an entry does not
    show the functions that it calls. It would call the first function in a run in which the constant holds the
    second. numba looks the caller up under the key for a function that reaches a numbox function and finds no entry.
    numbox finds the entry under numba's key alone and warns. The new entry replaces the old one, so the next run
    loads without a warning.
    """
    probe = _write_rebound_constant_scenario(tmp_path)
    env = _probe_env(tmp_path, "nbcache")
    env["CONSTANT"] = "one"
    old = _warm(probe, dict(env, WRITE_AS_0_7_10="1"))
    assert (old["RESULT_call_value"], old["INDEX"]) == ("1.0", "plain"), f"the scenario wrote another entry: {old}"

    env["CONSTANT"] = constant
    upgraded = _fields(_run_probe(probe, env))
    assert (upgraded["STATS_call_value"], upgraded["RESULT_call_value"]) == ("compiled", result), (
        f"an entry of numbox 0.7.10 was loaded\n{upgraded}"
    )
    assert "rebound_callers.call_value-" in upgraded["WARNINGS"], f"unannounced: {upgraded['WARNINGS']}"
    assert upgraded["INDEX"] == "marked record", f"the old entry is still in the index: {upgraded['INDEX']}"
    again = _fields(_run_probe(probe, env))
    assert (again["STATS_call_value"], again["RESULT_call_value"], again["WARNINGS"]) == ("served", result, ""), again


def _write_rebound_proxy_scenario(tmp_path):
    """Write a module whose global holds one of two proxied functions, three cached callers, and the probe.

    ``CONSTANT`` selects the function that ``VALUE`` holds: ``one`` and ``two`` select a proxied function, and
    ``plain`` selects a jitted function. Both proxied functions are created in every run, so both aliases are
    registered in every run. One caller is a jitted function and one is a gufunc, whose wrapper numba caches through
    its second cache implementation. The third caller calls no numbox function.
    """
    (tmp_path / "rebound_bindings.py").write_text(textwrap.dedent('''
        """Two proxied functions and a global that holds one of them. An environment variable selects which.

        The decorators stand below line 8, which proxy requires.
        """
        import os

        from numba import njit, types
        from numbox.core.proxy.proxy import proxy

        SIG = types.float64(types.float64)


        @proxy(SIG)
        def plus_one(x):
            return x + 1.0


        @proxy(SIG)
        def plus_two(x):
            return x + 2.0


        @njit(SIG)
        def plus_four(x):
            return x + 4.0


        VALUE = {"one": plus_one, "two": plus_two, "plain": plus_four}[os.environ["CONSTANT"]]
    '''), encoding="utf-8")
    (tmp_path / "rebound_proxy_callers.py").write_text(textwrap.dedent('''
        """Cached callers of the proxied function that a global of another module holds, and one cached function."""
        from numba import guvectorize, njit
        from numba.core.types import float64

        from rebound_bindings import VALUE


        @njit(float64(float64), cache=True)
        def call_value(x):
            return VALUE(x)


        @guvectorize([(float64[:], float64[:])], "(n)->(n)", cache=True, nopython=True)
        def gu_value(x, out):
            for i in range(x.shape[0]):
                out[i] = VALUE(x[i])


        @njit(float64(float64), cache=True)
        def plain(x):
            return x + 3.0
    '''), encoding="utf-8")
    probe = tmp_path / "rebound_proxy_probe.py"
    probe.write_text(textwrap.dedent('''
        import warnings

        import numpy as np

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            import rebound_proxy_callers
            print("RESULT_call_value", rebound_proxy_callers.call_value(0.0), flush=True)
            print("RESULT_gu_value", rebound_proxy_callers.gu_value(np.array([0.0]))[0], flush=True)
            print("RESULT_plain", rebound_proxy_callers.plain(0.0), flush=True)

        fn = rebound_proxy_callers.call_value
        hits = sum(fn.stats.cache_hits.values())
        misses = sum(fn.stats.cache_misses.values())
        state = "served" if hits and not misses else "compiled" if misses and not hits else f"{hits}/{misses}"
        print("STATS_call_value", state, flush=True)
        print("WARNINGS", " | ".join(f"{w.category.__name__}: {w.message}".replace("\\n", " ") for w in caught))
        print("DONE ok", flush=True)
    '''), encoding="utf-8")
    return probe


def test_cached_callers_follow_a_global_that_holds_another_proxied_function(tmp_path):
    """A cached function and a cached gufunc are discarded when the global they call holds another proxied function.

    Both proxied functions are created in every run, so the alias that each entry refers to is registered in every
    run, and the check of the aliases alone would load both entries. A cached function that calls no numbox function
    gets no record.
    """
    probe = _write_rebound_proxy_scenario(tmp_path)
    env = _probe_env(tmp_path, "nbcache")

    env["CONSTANT"] = "one"
    cold = _warm(probe, env)
    assert (cold["RESULT_call_value"], cold["RESULT_gu_value"], cold["RESULT_plain"]) == ("1.0", "1.0", "3.0"), cold
    warm = _warm(probe, env)
    assert (warm["STATS_call_value"], warm["WARNINGS"]) == ("served", ""), f"the callers did not cache: {warm}"
    assert len(_data_files(tmp_path / "nbcache", "rebound_proxy_callers.plain")) == 1, (
        "numbox wrote a record for a function that calls no numbox function"
    )

    env["CONSTANT"] = "two"
    rebound = _fields(_run_probe(probe, env))
    assert (rebound["RESULT_call_value"], rebound["RESULT_gu_value"], rebound["RESULT_plain"]) == ("2.0", "2.0", "3.0"), (
        f"a caller kept the function that the global no longer holds\n{rebound}"
    )
    assert rebound["STATS_call_value"] == "compiled", rebound
    for caller in ("rebound_proxy_callers.call_value-", "rebound_proxy_callers.gu_value-"):
        assert caller in rebound["WARNINGS"], f"the discard of {caller} went unannounced: {rebound['WARNINGS']}"
    assert "rebound_proxy_callers.plain-" not in rebound["WARNINGS"], rebound["WARNINGS"]
    again = _fields(_run_probe(probe, env))
    assert (again["STATS_call_value"], again["RESULT_gu_value"], again["WARNINGS"]) == ("served", "2.0", ""), again


def _write_linked_function_scenario(tmp_path):
    """Write three cached callers that reach a proxied function only through a function that numba links into them.

    The first caller calls a ``@guvectorize`` function, the second a ``@stencil`` function and the third a method of a
    jitclass. Each of those three reads the global ``VALUE`` of ``rebound_bindings``, which
    :func:`_write_rebound_proxy_scenario` writes. No caller holds a numbox function itself.
    """
    _write_rebound_proxy_scenario(tmp_path)
    (tmp_path / "linked_callers.py").write_text(textwrap.dedent('''
        """Three cached callers. Each calls one function that reads the global and that numba links into the caller."""
        import numpy as np
        from numba import guvectorize, njit, stencil
        from numba.core.types import float64
        from numba.experimental import jitclass

        from rebound_bindings import VALUE


        @guvectorize([(float64[:], float64[:])], "(n)->(n)", nopython=True)
        def kernel(x, out):
            for i in range(x.shape[0]):
                out[i] = VALUE(x[i])


        @stencil
        def window(a):
            return VALUE(a[0])


        @jitclass([])
        class Op:
            def __init__(self):
                pass

            def apply(self, x):
                return VALUE(x)


        @njit(cache=True)
        def through_guvectorize(x):
            out = np.empty_like(x)
            kernel(x, out)
            return out[0]


        @njit(cache=True)
        def through_stencil(x):
            return window(x)[0]


        @njit(cache=True)
        def through_jitclass(x):
            return Op().apply(x[0])
    '''), encoding="utf-8")
    probe = tmp_path / "linked_probe.py"
    probe.write_text(textwrap.dedent('''
        import warnings

        import numpy as np

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            import linked_callers
            for name in ("through_guvectorize", "through_stencil", "through_jitclass"):
                fn = getattr(linked_callers, name)
                print(f"RESULT_{name}", fn(np.zeros(3)), flush=True)
                hits = sum(fn.stats.cache_hits.values())
                misses = sum(fn.stats.cache_misses.values())
                state = "served" if hits and not misses else "compiled" if misses and not hits else f"{hits}/{misses}"
                print(f"STATS_{name}", state, flush=True)

        print("WARNINGS", " | ".join(f"{w.category.__name__}: {w.message}".replace("\\n", " ") for w in caught))
        print("DONE ok", flush=True)
    '''), encoding="utf-8")
    return probe


def test_cached_callers_follow_a_global_of_a_function_that_numba_links_into_them(tmp_path):
    """A cached caller is discarded when a function that numba links into it reads a global that holds another function.

    The linked function is a ``@guvectorize`` function, a ``@stencil`` function or a method of a jitclass. The global
    holds one of two proxied functions, and both are created in every run. The caller holds no numbox function itself,
    so numbox finds the proxied function only if it looks into the linked function.
    """
    probe = _write_linked_function_scenario(tmp_path)
    env = _probe_env(tmp_path, "nbcache")
    callers = ("through_guvectorize", "through_stencil", "through_jitclass")

    env["CONSTANT"] = "one"
    assert [_warm(probe, env)[f"RESULT_{caller}"] for caller in callers] == ["1.0"] * 3
    warm = _warm(probe, env)
    assert [warm[f"STATS_{caller}"] for caller in callers] == ["served"] * 3, f"the callers did not cache: {warm}"
    assert warm["WARNINGS"] == "", warm

    env["CONSTANT"] = "two"
    rebound = _fields(_run_probe(probe, env))
    for caller in callers:
        assert (rebound[f"RESULT_{caller}"], rebound[f"STATS_{caller}"]) == ("2.0", "compiled"), (
            f"{caller} kept the function that the global no longer holds\n{rebound}"
        )
        assert f"linked_callers.{caller}-" in rebound["WARNINGS"], f"unannounced: {rebound['WARNINGS']}"
    again = _fields(_run_probe(probe, env))
    assert [again[f"STATS_{caller}"] for caller in callers] == ["served"] * 3, again
    assert again["WARNINGS"] == "", again


def test_cached_callers_follow_a_global_that_starts_to_hold_a_proxied_function(tmp_path):
    """A cached function and a cached gufunc are compiled again when their global held a jitted function before.

    Their first entries call the jitted function and lie under numba's key alone. The global holds a proxied function
    in the second run, and numba alone would load both entries. A cached function that calls no numbox function
    keeps its entry.
    """
    probe = _write_rebound_proxy_scenario(tmp_path)
    env = _probe_env(tmp_path, "nbcache")

    env["CONSTANT"] = "plain"
    cold = _warm(probe, env)
    assert (cold["RESULT_call_value"], cold["RESULT_gu_value"], cold["RESULT_plain"]) == ("4.0", "4.0", "3.0"), cold
    warm = _warm(probe, env)
    assert (warm["STATS_call_value"], warm["WARNINGS"]) == ("served", ""), f"the callers did not cache: {warm}"

    env["CONSTANT"] = "one"
    rebound = _fields(_run_probe(probe, env))
    assert (rebound["RESULT_call_value"], rebound["RESULT_gu_value"], rebound["RESULT_plain"]) == ("1.0", "1.0", "3.0"), (
        f"a caller kept the jitted function that the global no longer holds\n{rebound}"
    )
    assert rebound["STATS_call_value"] == "compiled", rebound
    for caller in ("rebound_proxy_callers.call_value-", "rebound_proxy_callers.gu_value-"):
        assert caller in rebound["WARNINGS"], f"the discard of {caller} went unannounced: {rebound['WARNINGS']}"
    assert "rebound_proxy_callers.plain-" not in rebound["WARNINGS"], rebound["WARNINGS"]
    again = _fields(_run_probe(probe, env))
    assert (again["STATS_call_value"], again["RESULT_gu_value"], again["WARNINGS"]) == ("served", "1.0", ""), again


def _write_optional_numbox_scenario(tmp_path):
    """Write a module that imports numbox only if its setting selects a numbox function, a cached caller, and the probe.

    ``CONSTANT`` is ``numbox`` or ``plain``. With ``plain``, ``VALUE`` holds a jitted function and the process never
    imports numbox, which the probe reports as ``NUMBOX False``. The caller's own file is the same in every run.
    """
    (tmp_path / "optional_ops.py").write_text(textwrap.dedent('''
        """A constant that holds a numbox function or a jitted function. Only the first choice imports numbox."""
        import os

        from numba import njit
        from numba.core.types import float64

        if os.environ["CONSTANT"] == "numbox":
            from numbox.utils.highlevel import cres

            @cres(float64(float64))
            def VALUE(x):
                return x + 1.0
        else:
            @njit(float64(float64))
            def VALUE(x):
                return x + 2.0
    '''), encoding="utf-8")
    (tmp_path / "optional_callers.py").write_text(textwrap.dedent('''
        """A cached caller that reads the constant of another module."""
        from numba import njit
        from numba.core.types import float64

        from optional_ops import VALUE


        @njit(float64(float64), cache=True)
        def call_value(x):
            return VALUE(x)
    '''), encoding="utf-8")
    probe = tmp_path / "optional_probe.py"
    probe.write_text(textwrap.dedent('''
        import sys
        import warnings

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            import optional_callers
            print("RESULT_call_value", optional_callers.call_value(0.0), flush=True)

        fn = optional_callers.call_value
        hits = sum(fn.stats.cache_hits.values())
        misses = sum(fn.stats.cache_misses.values())
        state = "served" if hits and not misses else "compiled" if misses and not hits else f"{hits}/{misses}"
        print("STATS_call_value", state, flush=True)
        print("NUMBOX", "numbox" in sys.modules, flush=True)
        print("WARNINGS", " | ".join(f"{w.category.__name__}: {w.message}".replace("\\n", " ") for w in caught))
        print("DONE ok", flush=True)
    '''), encoding="utf-8")
    return probe


@pytest.mark.parametrize("first", ["numbox", "plain"])
def test_a_process_without_numbox_does_not_load_a_caller_of_a_numbox_function(tmp_path, first):
    """A process that never imports numbox compiles a cached caller itself instead of loading one that calls numbox.

    An entry that calls a numbox function refers to an alias, which only a process that created the function
    registers. A process without numbox would load such an entry under numba's key and end with a segmentation
    fault. numbox caches a caller that reaches a numbox function under a key that only numbox computes, so the two
    kinds of process keep an entry each. After each kind has written its entry, each loads its own.
    """
    probe = _write_optional_numbox_scenario(tmp_path)
    env = _probe_env(tmp_path, "nbcache")
    expected = {"numbox": ("1.0", "True"), "plain": ("2.0", "False")}
    second = "plain" if first == "numbox" else "numbox"
    states = []
    for constant in (first, second, first, second, first, second):
        r = _run_probe(probe, dict(env, CONSTANT=constant))
        assert r.returncode == 0, f"the process with CONSTANT={constant} ended abnormally\n{_report(r)}"
        fields = _fields(r)
        assert (fields["RESULT_call_value"], fields["NUMBOX"]) == expected[constant], (constant, fields)
        states.append(fields["STATS_call_value"])
    assert states[-2:] == ["served", "served"], f"the two kinds of process keep replacing each other's entry: {states}"


def _write_module_attribute_scenario(tmp_path):
    """Write cached bodies that read a module attribute, a cached caller of one, and the probe; return the probe.

    ``attr_ops`` holds a factory that binds ``attr_helpers.op`` and decorates a body that calls it, once for
    ``numpy.floor`` and once for ``numpy.ceil``. ``BODY`` selects the decorator: ``proxy``, ``intrinsic`` for a
    ``@proxy`` body that also calls an ``@intrinsic``, which leaves it without a full fingerprint, or ``cres``. Each
    body compiles with ``cache=True``. ``attr_ops`` also holds ``PICKED``, a cached ``@proxy`` function at module
    level that calls ``attr_picked.op``, and ``PICK`` selects whether that attribute holds the floor or the ceiling.
    ``attr_callers`` holds a cached caller of ``PICKED``. No file changes between runs, so numba's own key for each
    body and for the caller is the same in every run.
    """
    (tmp_path / "attr_helpers.py").write_text('"""An attribute that the factory in attr_ops binds."""\nop = None\n',
                                              encoding="utf-8")
    (tmp_path / "attr_picked.py").write_text(textwrap.dedent('''
        """An attribute that holds one of two ufuncs. An environment variable selects which."""
        import os

        import numpy

        op = numpy.floor if os.environ["PICK"] == "floor" else numpy.ceil
    '''), encoding="utf-8")
    (tmp_path / "attr_ops.py").write_text(textwrap.dedent('''
        """Bodies with one source each that differ in the function that a module attribute holds.

        The decorators stand below line 8, which proxy requires.
        """
        import os

        import numpy
        from numba.core.types import float64

        import attr_helpers
        import attr_picked
        from numbox.core.proxy.proxy import proxy
        from numbox.utils.clock import monotonic_ns
        from numbox.utils.highlevel import cres

        SIG = float64(float64)


        def make(op):
            attr_helpers.op = op
            if os.environ["BODY"] == "cres":
                @cres(SIG, cache=True)
                def body(x):
                    return attr_helpers.op(x)
            elif os.environ["BODY"] == "intrinsic":
                @proxy(SIG, jit_options={"cache": True})
                def body(x):
                    monotonic_ns()
                    return attr_helpers.op(x)
            else:
                @proxy(SIG, jit_options={"cache": True})
                def body(x):
                    return attr_helpers.op(x)
            return body


        FLOOR = make(numpy.floor)
        CEIL = make(numpy.ceil)


        @proxy(SIG, jit_options={"cache": True})
        def PICKED(x):
            return attr_picked.op(x)
    '''), encoding="utf-8")
    (tmp_path / "attr_callers.py").write_text(textwrap.dedent('''
        """Jitted callers of the two factory products, and a cached caller of the function at module level."""
        from numba import njit
        from numba.core.types import float64

        from attr_ops import CEIL, FLOOR, PICKED


        @njit(float64(float64))
        def call_floor(x):
            return FLOOR(x)


        @njit(float64(float64))
        def call_ceil(x):
            return CEIL(x)


        @njit(float64(float64), cache=True)
        def call_picked(x):
            return PICKED(x)
    '''), encoding="utf-8")
    probe = tmp_path / "attr_probe.py"
    probe.write_text(textwrap.dedent('''
        import os
        import warnings

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            import attr_callers
            import attr_ops
            print("JITTED", attr_callers.call_floor(2.5), attr_callers.call_ceil(2.5), flush=True)
            print("PICKED", attr_ops.PICKED(2.5), attr_callers.call_picked(2.5), flush=True)
        if os.environ["BODY"] != "cres":
            print("PYTHON", attr_ops.FLOOR(2.5), attr_ops.CEIL(2.5), flush=True)
        fn = attr_callers.call_picked
        hits = sum(fn.stats.cache_hits.values())
        misses = sum(fn.stats.cache_misses.values())
        state = "served" if hits and not misses else "compiled" if misses and not hits else f"{hits}/{misses}"
        print("STATS_call_picked", state, flush=True)
        print("WARNINGS", " | ".join(f"{w.category.__name__}: {w.message}".replace("\\n", " ") for w in caught))
        print("DONE ok", flush=True)
    '''), encoding="utf-8")
    return probe


def test_cached_bodies_that_differ_in_an_enum_class_keep_their_own_code(tmp_path):
    """Two cached bodies with one source that read another enum class through one global each run their own code.

    numba compiles the value of the member ``K.A`` into each body, and its key for a body does not hold the global.
    The alias holds the names and the values of the members of the class, and numbox adds the alias to the key. The
    two classes have one name, so only the value of the member separates the two aliases. With one alias for both,
    the second body would load the code that numba cached for the first.
    """
    probe = tmp_path / "enum_bodies.py"
    probe.write_text(textwrap.dedent('''
        """Two cached bodies that read one global, which holds another enum class at each decoration.

        The decorator of a @proxy function must not be above line 8 of its file.
        """
        import enum
        import warnings

        from numba.core.types import float64

        from numbox.core.proxy.proxy import proxy
        from numbox.utils.highlevel import cres


        def make(decorator):
            @decorator
            def body(x):
                return x + K.A.value
            return body


        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            results = []
            for decorator in (proxy(float64(float64), jit_options={"cache": True}), cres(float64(float64), cache=True)):
                for value in (2, 3):
                    K = enum.IntEnum("K", {"A": value})
                    results.append(make(decorator)(0.5))
        print("RESULTS", *results, flush=True)
        print("WARNINGS", " | ".join(w.category.__name__ for w in caught))
        print("DONE ok", flush=True)
    ''').lstrip("\n"), encoding="utf-8")
    env = _probe_env(tmp_path, "nbcache")
    for run in ("cold", "warm"):
        fields = _fields(_run_probe(probe, env))
        assert fields["RESULTS"] == "2.5 3.5 2.5 3.5", f"on the {run} run, a body ran the code of the other\n{fields}"
        assert fields["WARNINGS"] == "", f"on the {run} run, numbox warned\n{fields}"


def test_cached_bodies_that_differ_in_an_enum_member_with_one_repr_keep_their_own_code(tmp_path):
    """Two cached bodies with one source that read two enum members with one repr each run their own code.

    The class of each member defines ``__repr__``, which returns the name of the member and not its value. numba
    compiles the value of the member into each body, and its key for a body does not hold the global. The alias holds
    the value of the member, and numbox adds the alias to the key. Both bodies would have one alias if the alias held
    the repr of the member, and the second body would load the code that numba cached for the first.
    """
    probe = tmp_path / "enum_member_bodies.py"
    probe.write_text(textwrap.dedent('''
        """Two cached bodies that read one global, which holds another enum member at each decoration.

        The decorator of a @proxy function must not be above line 8 of its file.
        """
        import enum
        import warnings

        from numba.core.types import float64

        from numbox.core.proxy.proxy import proxy
        from numbox.utils.highlevel import cres


        class Named(enum.IntEnum):
            def __repr__(self):
                return self.name


        def make(decorator):
            @decorator
            def body(x):
                return x + MEMBER.value
            return body


        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            results = []
            for decorator in (proxy(float64(float64), jit_options={"cache": True}), cres(float64(float64), cache=True)):
                for value in (2, 3):
                    MEMBER = Named("K", {"A": value}).A
                    results.append(make(decorator)(0.5))
        print("RESULTS", *results, flush=True)
        print("WARNINGS", " | ".join(w.category.__name__ for w in caught))
        print("DONE ok", flush=True)
    ''').lstrip("\n"), encoding="utf-8")
    env = _probe_env(tmp_path, "nbcache")
    for run in ("cold", "warm"):
        fields = _fields(_run_probe(probe, env))
        assert fields["RESULTS"] == "2.5 3.5 2.5 3.5", f"on the {run} run, a body ran the code of the other\n{fields}"
        assert fields["WARNINGS"] == "", f"on the {run} run, numbox warned\n{fields}"


def _write_left_out_value_scenario(tmp_path):
    """Write a probe that decorates one cached body several times, each time with another class of the user's own.

    ``shapes.py`` defines the named tuples ``Left`` and ``Right``, which have the same fields in another order. A body
    builds a named tuple of its class from ``x`` and ``x + 1.0`` and returns the field ``first``, which is ``0.0`` over
    ``Left`` and ``1.0`` over ``Right`` for the argument ``0.0``. The alias leaves out a class of the user's own, so
    every body of the probe has one alias. ``ORDER`` lists the classes, one for each decoration, and ``BODY`` selects
    ``@proxy`` or ``cres``. With ``PLACE=global``, each body reads its class in the global ``K``, and numba's cache
    key is the same for all bodies. With ``PLACE=attribute``, each body reads its class as ``shapes.K``, and numba's
    key is the same for all bodies too. With ``PLACE=closure``, each body captures its class, and numba's key holds a
    pickle of the closure. With ``PLACE=lines``, the probe defines the body at two lines, for the two classes of
    ``ORDER``, and numba keeps a cache index for each line. The probe prints the value of each body for the argument
    ``0.0``. It also prints the class
    of the cache of each body's dispatcher, which is ``NullCache`` for a body that numba compiled without its cache,
    and whether numba loaded each body from the cache. With ``NESTED``, the probe decorates one more body, which reads
    the class that ``NESTED`` names, while the first body of ``ORDER`` compiles.
    """
    (tmp_path / "shapes.py").write_text(textwrap.dedent('''
        """Two classes with the same fields in another order."""
        from collections import namedtuple

        Left = namedtuple("Left", ["first", "second"])
        Right = namedtuple("Right", ["second", "first"])
        K = None
    ''').lstrip("\n"), encoding="utf-8")
    probe = tmp_path / "left_out_value.py"
    probe.write_text(textwrap.dedent('''
        """Cached bodies with one source that differ in the class that each reads.

        The decorator of a @proxy function must not be above line 8 of its file.
        """
        import os

        from numba.core.types import float64

        import numbox.core.proxy.proxy as proxy_module
        import shapes
        from numbox.utils.highlevel import cres

        if os.environ["BODY"] == "cres":
            DECORATOR = cres(float64(float64), cache=True)
        else:
            DECORATOR = proxy_module.proxy(float64(float64), jit_options={"cache": True})


        def make_over_a_global(name):
            global K
            K = getattr(shapes, name)

            @DECORATOR
            def body(x):
                return K(x, x + 1.0).first
            return body


        def make_over_a_module_attribute(name):
            shapes.K = getattr(shapes, name)

            @DECORATOR
            def body(x):
                return shapes.K(x, x + 1.0).first
            return body


        def make_over_a_closure_variable(name):
            shape = getattr(shapes, name)

            @DECORATOR
            def body(x):
                return shape(x, x + 1.0).first
            return body


        def make_at_two_lines(first, second):
            global K
            K = getattr(shapes, first)

            @DECORATOR
            def body(x):
                return K(x, x + 1.0).first
            one = body
            K = getattr(shapes, second)

            @DECORATOR
            def body(x):
                return K(x, x + 1.0).first
            return [one, body]


        make = {"closure": make_over_a_closure_variable,
                "attribute": make_over_a_module_attribute}.get(os.environ.get("PLACE"), make_over_a_global)


        def decorate_another_body_during_the_next_compile(name, other):
            """Replace the njit that compiles a body by one that first decorates the body that reads ``other``."""
            real_njit = proxy_module.njit

            def njit(sig, **options):
                decorate = real_njit(sig, **options)

                def run(func):
                    global K
                    proxy_module.njit = real_njit
                    print("NESTED", make(other)(0.0), flush=True)
                    K = getattr(shapes, name)
                    return decorate(func)
                return run
            proxy_module.njit = njit


        def loaded(dispatcher):
            return "loaded" if sum(dispatcher.stats.cache_hits.values()) else "compiled"


        order = os.environ["ORDER"].split()
        if os.environ.get("NESTED"):
            decorate_another_body_during_the_next_compile(order[0], os.environ["NESTED"])
        bodies = make_at_two_lines(*order) if os.environ.get("PLACE") == "lines" else [make(name) for name in order]
        dispatchers = [getattr(body, "as_func", body)._numbox_dispatcher for body in bodies]
        print("RESULTS", *[body(0.0) for body in bodies], flush=True)
        print("CACHES", *[type(dispatcher._cache).__name__ for dispatcher in dispatchers])
        print("LOADED", *[loaded(dispatcher) for dispatcher in dispatchers])
        print("DONE ok", flush=True)
    ''').lstrip("\n"), encoding="utf-8")
    return probe


@pytest.mark.parametrize("body", ["proxy", "cres"])
@pytest.mark.parametrize("place", ["global", "attribute"])
def test_cached_bodies_that_differ_in_a_value_that_the_alias_leaves_out_keep_their_own_code(tmp_path, body, place):
    """Cached bodies that differ only in a class of the user's own each run their own code.

    A global or a module attribute holds the class. The bodies have one alias and one cache key. numbox compiles the
    second body of a process without the cache, and it empties the cache index. Without the first step, the second body
    would load the entry of the first, or the entry that another process saved for its own first body in the meantime.
    Without the second step, the first body of the second run would load the entry that the first run saved for the
    other body. The third body of a run reads the same class as the first body. numbox compiles it without the cache
    too. The first body of the second run would otherwise load its entry.
    """
    probe = _write_left_out_value_scenario(tmp_path)
    env = _probe_env(tmp_path, "nbcache")
    env.update(BODY=body, PLACE=place)
    for order in ("Left Right Left", "Right Left Right"):
        env["ORDER"] = order
        fields = _fields(_run_probe(probe, env))
        wanted = " ".join({"Left": "0.0", "Right": "1.0"}[name] for name in order.split())
        assert fields["RESULTS"] == wanted, f"with the order {order}, a body ran the code of another\n{fields}"
        assert fields["CACHES"] == "FunctionCache NullCache NullCache", fields


@pytest.mark.parametrize("body", ["proxy", "cres"])
def test_cached_bodies_that_differ_in_an_enum_class_with_the_text_of_another_keep_their_own_code(tmp_path, body):
    """Cached bodies each run their own code if they differ only in the enum class that a global holds.

    The two classes have one qualified name and the same members. The alias holds the name and the members of an enum
    class, so the bodies have one alias and one cache key. ``is`` between members of two classes is ``False`` in
    compiled code, so a body returns ``2.0`` for ``1.0`` over the class ``FIXED`` and ``3.0`` over the class ``OTHER``.
    numbox compares the enum classes that the bodies read. It compiles the second body of a process without the cache
    and empties the cache index, as it does for two bodies that differ in a value that the alias leaves out. The third
    body reads the same class as the first, and numbox compiles it without the cache too. The second run creates the
    bodies in the other order.
    """
    probe = tmp_path / "enum_classes.py"
    probe.write_text(textwrap.dedent('''
        """Cached bodies with one source that differ only in the enum class that the global K holds.

        The decorator of a @proxy function must not be above line 8 of its file.
        """
        import enum
        import os

        from numba.core.types import float64

        from numbox.core.proxy.proxy import proxy
        from numbox.utils.highlevel import cres

        FIXED = enum.Enum("Scale", {"A": 1})
        OTHER = enum.Enum("Scale", {"A": 1})
        if os.environ["BODY"] == "cres":
            DECORATOR = cres(float64(float64), cache=True)
        else:
            DECORATOR = proxy(float64(float64), jit_options={"cache": True})


        def make(scale):
            global K
            K = scale

            @DECORATOR
            def body(x):
                return x + 1.0 if K.A is FIXED.A else x + 2.0
            return body


        bodies = [make({"FIXED": FIXED, "OTHER": OTHER}[name]) for name in os.environ["ORDER"].split()]
        dispatchers = [getattr(body, "as_func", body)._numbox_dispatcher for body in bodies]
        print("RESULTS", *[body(1.0) for body in bodies], flush=True)
        print("CACHES", *[type(dispatcher._cache).__name__ for dispatcher in dispatchers])
        print("DONE ok", flush=True)
    ''').lstrip("\n"), encoding="utf-8")
    env = _probe_env(tmp_path, "nbcache")
    env["BODY"] = body
    for order in ("FIXED OTHER FIXED", "OTHER FIXED OTHER"):
        env["ORDER"] = order
        fields = _fields(_run_probe(probe, env))
        wanted = " ".join({"FIXED": "2.0", "OTHER": "3.0"}[name] for name in order.split())
        assert fields["RESULTS"] == wanted, f"with the order {order}, a body ran the code of another\n{fields}"
        assert fields["CACHES"] == "FunctionCache NullCache NullCache", fields


@pytest.mark.parametrize("body", ["proxy", "cres"])
@pytest.mark.parametrize("place, second_order", [("closure", "Right Left"), ("lines", "Left Right")])
def test_cached_bodies_with_one_alias_that_numba_keeps_apart_are_loaded_from_the_cache(tmp_path, body, place, second_order):
    """Cached bodies that differ only in a class of the user's own keep a cache entry each if numba separates them.

    The bodies have one alias. With ``closure``, each body captures its class, and numba's cache key holds a pickle of
    the closure. With ``lines``, the two bodies are defined at two lines, and numba keeps an index file for each line.
    In both cases no body can load the entry of another. numbox therefore compiles each body with the cache, and the
    second run loads both. With ``closure``, the second run creates the bodies in the other order.
    """
    probe = _write_left_out_value_scenario(tmp_path)
    env = _probe_env(tmp_path, "nbcache")
    env.update(BODY=body, PLACE=place)
    for order, loaded in (("Left Right", "compiled compiled"), (second_order, "loaded loaded")):
        env["ORDER"] = order
        fields = _fields(_run_probe(probe, env))
        wanted = " ".join({"Left": "0.0", "Right": "1.0"}[name] for name in order.split())
        assert fields["RESULTS"] == wanted, f"with the order {order}, a body ran the code of another\n{fields}"
        assert fields["CACHES"] == "FunctionCache FunctionCache", fields
        assert fields["LOADED"] == loaded, fields


@pytest.mark.parametrize("body", ["proxy", "cres"])
def test_cached_bodies_with_two_aliases_at_one_line_of_two_files_are_loaded_from_the_cache(tmp_path, body):
    """Two unrelated cached bodies that start at the same line of two files keep a cache entry each.

    Each body reads a class of the user's own by a bare name, so its alias leaves a value out. The bodies have two
    names and therefore two aliases, and numba keeps their entries in two index files. No body can load the entry of
    the other. numbox therefore compiles both with the cache, and the second run loads both.
    """
    for name, factor in (("left", 2.0), ("right", 3.0)):
        (tmp_path / f"shape_{name}.py").write_text(textwrap.dedent(f'''
            """A cached body that reads a class of the user's own by a bare name."""
            import os
            from collections import namedtuple

            from numba.core.types import float64

            from numbox.core.proxy.proxy import proxy
            from numbox.utils.highlevel import cres

            Pair = namedtuple("Pair", ["first", "second"])
            if os.environ["BODY"] == "cres":
                DECORATOR = cres(float64(float64), cache=True)
            else:
                DECORATOR = proxy(float64(float64), jit_options={{"cache": True}})


            @DECORATOR
            def body_{name}(x):
                return Pair(x * {factor}, x).first
        ''').lstrip("\n"), encoding="utf-8")
    probe = tmp_path / "two_files.py"
    probe.write_text(textwrap.dedent('''
        """Import two modules whose cached bodies start at the same line, and call each body."""
        import warnings

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            from shape_left import body_left
            from shape_right import body_right
            bodies = [body_left, body_right]
            print("RESULTS", *[body(1.0) for body in bodies], flush=True)
        dispatchers = [getattr(body, "as_func", body)._numbox_dispatcher for body in bodies]
        aliases = {getattr(body, "_numbox_jit_alias", None) or body._numbox_proxy_alias for body in bodies}
        print("ALIASES", len(aliases), flush=True)
        print("LINES", *[d.py_func.__code__.co_firstlineno for d in dispatchers], flush=True)
        print("LOADED", *["loaded" if sum(d.stats.cache_hits.values()) else "compiled" for d in dispatchers])
        print("WARNINGS", " ".join(sorted({w.category.__name__ for w in caught})))
        print("DONE ok", flush=True)
    ''').lstrip("\n"), encoding="utf-8")
    env = _probe_env(tmp_path, "nbcache")
    env["BODY"] = body
    for loaded in ("compiled compiled", "loaded loaded"):
        fields = _fields(_run_probe(probe, env))
        assert fields["RESULTS"] == "2.0 3.0", fields
        assert fields["ALIASES"] == "2", fields
        lines = fields["LINES"].split()
        assert lines[0] == lines[1], f"the test needs two bodies that start at one line\n{fields}"
        assert fields["LOADED"] == loaded, fields
        assert fields["WARNINGS"] == "", fields


def _write_named_value_scenario(tmp_path):
    """Write a probe whose cached bodies differ only in a function that ``math`` or NumPy provides.

    ``NAMES`` lists the functions, each as ``module.name``, such as ``math.sin`` or ``numpy.cos``. The probe decorates
    one body for each name. With ``PLACE=global``, each body reads its function in the global ``K``. With
    ``PLACE=closure``, each body captures its function. With ``PLACE=helper``, each body calls a jitted helper that
    reads the function in the global ``K`` and also builds a named tuple, so the helper has no fingerprint. ``BODY``
    selects ``@proxy`` or ``cres``. The probe prints the value of each body for the argument ``0.0``, the number of
    different aliases, whether numba loaded each body from the cache, and the categories of the warnings.
    """
    probe = tmp_path / "named_value.py"
    probe.write_text(textwrap.dedent('''
        """Cached bodies with one source that differ in the function that each reads.

        The decorator of a @proxy function must not be above line 8 of its file.
        """
        import importlib
        import os
        import warnings
        from collections import namedtuple

        from numba import njit
        from numba.core.types import float64

        from numbox.core.proxy.proxy import proxy
        from numbox.utils.highlevel import cres

        Pair = namedtuple("Pair", ["first", "second"])
        if os.environ["BODY"] == "cres":
            DECORATOR = cres(float64(float64), cache=True)
        else:
            DECORATOR = proxy(float64(float64), jit_options={"cache": True})


        def function_named(name):
            module, _, attribute = name.rpartition(".")
            return getattr(importlib.import_module(module), attribute)


        def make_over_a_global(name):
            global K
            K = function_named(name)

            @DECORATOR
            def body(x):
                return K(x)
            return body


        def make_over_a_closure_variable(name):
            op = function_named(name)

            @DECORATOR
            def body(x):
                return op(x)
            return body


        def make_over_a_helper(name):
            global K, HELPER
            K = function_named(name)

            @njit
            def helper(x):
                return Pair(K(x), x).first
            HELPER = helper

            @DECORATOR
            def body(x):
                return HELPER(x)
            return body


        make = {"closure": make_over_a_closure_variable, "global": make_over_a_global,
                "helper": make_over_a_helper}[os.environ["PLACE"]]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            bodies = [make(name) for name in os.environ["NAMES"].split()]
            print("RESULTS", *[body(0.0) for body in bodies], flush=True)
        dispatchers = [getattr(body, "as_func", body)._numbox_dispatcher for body in bodies]
        aliases = {getattr(body, "_numbox_jit_alias", None) or body._numbox_proxy_alias for body in bodies}
        print("ALIASES", len(aliases), flush=True)
        print("LOADED", *["loaded" if sum(d.stats.cache_hits.values()) else "compiled" for d in dispatchers])
        print("WARNINGS", " ".join(sorted({w.category.__name__ for w in caught})))
        print("DONE ok", flush=True)
    ''').lstrip("\n"), encoding="utf-8")
    return probe


@pytest.mark.parametrize("body", ["proxy", "cres"])
@pytest.mark.parametrize("place", ["global", "closure", "helper"])
def test_cached_bodies_that_differ_in_a_function_of_math_or_numpy_have_an_alias_and_a_cache_entry_each(
        tmp_path, body, place):
    """Cached bodies that differ only in a builtin function or a ufunc that they read by a bare name share no code.

    The body reads the function itself, or it calls a helper that reads the function and that has no fingerprint. The
    alias holds the function, so the bodies have an alias and a cache entry each. The first three runs each create one
    body, over ``math.sin``, then over ``math.cos``, then over ``math.sin`` again. Each body returns its own value, and
    the third run loads the entry of the first. The fourth run creates four bodies and loads the two that earlier runs
    cached. The fifth run loads the two ufunc bodies in the other order. No run warns of an alias collision.
    """
    probe = _write_named_value_scenario(tmp_path)
    env = _probe_env(tmp_path, "nbcache")
    env.update(BODY=body, PLACE=place)
    for names, results, loaded in (
        ("math.sin", "0.0", "compiled"),
        ("math.cos", "1.0", "compiled"),
        ("math.sin", "0.0", "loaded"),
        ("numpy.cos numpy.sin math.cos math.sin", "1.0 0.0 1.0 0.0", "compiled compiled loaded loaded"),
        ("numpy.sin numpy.cos", "0.0 1.0", "loaded loaded"),
    ):
        env["NAMES"] = names
        fields = _fields(_run_probe(probe, env))
        assert fields["RESULTS"] == results, f"over {names}, a body ran the code of another\n{fields}"
        assert fields["ALIASES"] == str(len(names.split())), fields
        assert fields["LOADED"] == loaded, fields
        assert fields["WARNINGS"] == "", fields


def _write_library_name_scenario(tmp_path):
    """Write a probe whose cached bodies read a library through one of its names, and return the probe.

    The first body reads ``math.sin``. The second reads a name that its globals lack and that Python finds in
    ``builtins``. The third reads a numba type that a module of numbox holds. With ``ASSIGN=yes``, the program assigns
    another value to each name before it decorates the bodies, as in ``math.sin = math.cos``. ``BODY`` selects
    ``@proxy`` or ``cres``. The probe prints the value of each body for the argument ``-1.5``, the aliases, and whether
    numba loaded each body from the cache.
    """
    probe = tmp_path / "library_name.py"
    probe.write_text(textwrap.dedent('''
        """Cached bodies that read a library through one of its names.

        The decorator of a @proxy function must not be above line 8 of its file.
        """
        import builtins
        import math
        import os
        import warnings

        from numba.core.types import float64

        from numbox.core.proxy.proxy import proxy
        from numbox.utils import clock
        from numbox.utils.highlevel import cres

        if os.environ["BODY"] == "cres":
            DECORATOR = cres(float64(float64), cache=True)
        else:
            DECORATOR = proxy(float64(float64), jit_options={"cache": True})
        builtins.numbox_probe_op = math.sin
        if os.environ["ASSIGN"] == "yes":
            builtins.numbox_probe_op = math.cos
            math.sin = math.cos
            clock.int64 = float64


        @DECORATOR
        def through_math(x):
            return math.sin(x)


        @DECORATOR
        def through_builtins(x):
            return numbox_probe_op(x)


        @DECORATOR
        def through_a_type(x):
            return clock.int64(x) + 0.5


        bodies = [through_math, through_builtins, through_a_type]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            print("RESULTS", *[round(body(-1.5), 6) for body in bodies], flush=True)
        dispatchers = [getattr(body, "as_func", body)._numbox_dispatcher for body in bodies]
        print("ALIASES", *[getattr(body, "_numbox_jit_alias", None) or body._numbox_proxy_alias for body in bodies])
        print("LOADED", *["loaded" if sum(d.stats.cache_hits.values()) else "compiled" for d in dispatchers])
        print("WARNINGS", " ".join(sorted({w.category.__name__ for w in caught})))
        print("DONE ok", flush=True)
    ''').lstrip("\n"), encoding="utf-8")
    return probe


@pytest.mark.parametrize("body", ["proxy", "cres"])
def test_a_cached_body_is_not_loaded_after_a_program_assigns_to_a_name_of_a_library_that_it_reads(tmp_path, body):
    """A cached body that reads a name of a library gets another alias and cache entry after an assignment to the name.

    The first run caches three bodies. The second run assigns to the names before it decorates the same bodies, as
    in ``math.sin = math.cos``. numba compiles the value that a name holds into the body, so the second run must not
    load the code of the first. Each body has another alias in the second run, compiles again and returns the value of
    the assigned function or type. The third and the fourth run load the entries of the first and of the second.
    """
    probe = _write_library_name_scenario(tmp_path)
    env = _probe_env(tmp_path, "nbcache")
    env["BODY"] = body
    as_the_libraries_are, after_the_assignments = "-0.997495 -0.997495 -0.5", "0.070737 0.070737 -1.0"
    aliases = {}
    for assign, results, loaded in (
        ("no", as_the_libraries_are, "compiled compiled compiled"),
        ("yes", after_the_assignments, "compiled compiled compiled"),
        ("no", as_the_libraries_are, "loaded loaded loaded"),
        ("yes", after_the_assignments, "loaded loaded loaded"),
    ):
        env["ASSIGN"] = assign
        fields = _fields(_run_probe(probe, env))
        assert fields["RESULTS"] == results, f"with ASSIGN={assign}, a body ran code compiled for another value\n{fields}"
        assert fields["LOADED"] == loaded, fields
        assert fields["WARNINGS"] == "", fields
        assert aliases.setdefault(assign, fields["ALIASES"]) == fields["ALIASES"], "an alias differs between two runs"
    for unchanged, assigned in zip(aliases["no"].split(), aliases["yes"].split()):
        assert unchanged != assigned, "a body kept its alias after the assignment"


def test_the_fingerprint_of_a_body_does_not_depend_on_which_submodules_of_numba_are_loaded(tmp_path):
    """The fingerprint that numbox hashes into an alias is the same before and after numba loads ``numba.np.linalg``.

    numba loads that module when it first compiles a function, and the package ``numba.np`` then holds it as
    ``linalg``. The module holds NumPy as ``np``. A body that reads ``nb.float64`` and ``np.linalg.norm`` uses the names
    ``np`` and ``linalg``, but it reads neither on ``numba``. A walk that followed those names from ``numba`` would fold
    ``nb.np.linalg.np`` only in a process that has compiled a function, and the body would have two aliases.
    """
    probe = tmp_path / "loaded_submodules.py"
    probe.write_text(textwrap.dedent('''
        import importlib
        import sys

        import numba as nb
        import numpy as np

        from numbox.core.proxy.proxy import _body_fingerprint


        def body(x):
            return nb.float64(np.linalg.norm(x)) + nb.types.float64(x[0])


        print("LOADED_BEFORE", "yes" if "numba.np.linalg" in sys.modules else "no")
        before = _body_fingerprint(body)
        importlib.import_module("numba.np.linalg")
        print("SAME", "yes" if _body_fingerprint(body) == before else "no")
        print("FOLDED", "yes" if "nb.float64=numbatype(" in before and "nb.types.float64=numbatype(" in before else "no")
        print("DONE ok", flush=True)
    ''').lstrip("\n"), encoding="utf-8")
    fields = _fields(_run_probe(probe, _probe_env(tmp_path, "nbcache")))
    if fields["LOADED_BEFORE"] == "yes":
        pytest.skip("this numba loads numba.np.linalg before it compiles a function")
    assert fields["SAME"] == "yes", "the fingerprint changed after numba.np.linalg was loaded"
    assert fields["FOLDED"] == "yes", "the fingerprint lacks a type that the body reads directly on numba"


def _write_linked_helper_scenario(tmp_path, offset):
    """Write four cached bodies that each call one function that numba links into them, and return the probe.

    The first body calls a ``@guvectorize`` function, the second a ``@stencil`` function and the third a method of a
    jitclass. The fourth body calls that method as well. It stores the module ``linked_helpers`` in a local variable
    and reads the jitclass on that variable. Each of the three linked functions calls the global ``K`` of
    ``linked_helpers`` and adds ``offset``, which that file holds as a literal. ``OP`` names the function that ``K``
    holds, and ``BODY`` selects ``@proxy`` or ``cres``. A second call rewrites only ``linked_helpers.py``. The result
    is the same as an edit to that file.
    """
    (tmp_path / "linked_helpers.py").write_text(textwrap.dedent(f'''
        """Three functions that numba links into a caller. Each calls the global ``K`` and adds a literal."""
        import importlib
        import os

        from numba import guvectorize, stencil
        from numba.core.types import float64
        from numba.experimental import jitclass

        _MODULE, _, _NAME = os.environ["OP"].rpartition(".")
        K = getattr(importlib.import_module(_MODULE), _NAME)


        @guvectorize([(float64[:], float64[:])], "(n)->(n)", nopython=True)
        def kernel(x, out):
            for i in range(x.shape[0]):
                out[i] = K(x[i]) + {offset}


        @stencil
        def window(a):
            return K(a[0]) + {offset}


        @jitclass([])
        class Op:
            def __init__(self):
                pass

            def apply(self, x):
                return K(x) + {offset}
    ''').lstrip("\n"), encoding="utf-8")
    probe = tmp_path / "linked_body_probe.py"
    if probe.exists():
        return probe
    (tmp_path / "linked_bodies.py").write_text(textwrap.dedent('''
        """Four cached bodies. Each calls one function of ``linked_helpers`` that numba links into it."""
        import os

        import numpy as np
        from numba.core.types import float64

        from numbox.core.proxy.proxy import proxy
        from numbox.utils.highlevel import cres

        import linked_helpers
        from linked_helpers import Op, kernel, window

        if os.environ["BODY"] == "cres":
            DECORATOR = cres(float64(float64), cache=True)
        else:
            DECORATOR = proxy(float64(float64), jit_options={"cache": True})


        @DECORATOR
        def through_guvectorize(x):
            out = np.empty(1)
            kernel(np.full(1, x), out)
            return out[0]


        @DECORATOR
        def through_stencil(x):
            return window(np.full(3, x))[1]


        @DECORATOR
        def through_jitclass(x):
            return Op().apply(x)


        @DECORATOR
        def through_jitclass_on_a_local_module(x):
            helpers = linked_helpers
            return helpers.Op().apply(x)
    ''').lstrip("\n"), encoding="utf-8")
    probe.write_text(textwrap.dedent('''
        import warnings

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            import linked_bodies
            bodies = [getattr(linked_bodies, name) for name in (
                "through_guvectorize", "through_stencil", "through_jitclass", "through_jitclass_on_a_local_module")]
            print("RESULTS", *[body(0.0) for body in bodies], flush=True)
        dispatchers = [getattr(body, "as_func", body)._numbox_dispatcher for body in bodies]
        print("ALIASES", *[getattr(body, "_numbox_jit_alias", None) or body._numbox_proxy_alias for body in bodies])
        print("LOADED", *["loaded" if sum(d.stats.cache_hits.values()) else "compiled" for d in dispatchers])
        print("WARNINGS", " ".join(sorted({w.category.__name__ for w in caught})))
        print("DONE ok", flush=True)
    ''').lstrip("\n"), encoding="utf-8")
    return probe


@pytest.mark.parametrize("body", ["proxy", "cres"])
def test_cached_bodies_follow_a_function_that_numba_links_into_them(tmp_path, body):
    """A cached body gets another alias and another cache entry when a function that numba links into it changes.

    The linked function is a ``@guvectorize`` function, a ``@stencil`` function or a method of a jitclass, and another
    file than the body's defines it. One body stores the module of that file in a local variable and reads the jitclass
    on that variable. numba's key for the body holds nothing of that file. The alias holds the code of the linked
    function and the function that its global ``K`` holds. The second run binds ``K`` to ``math.cos``, and the third
    run follows an edit to the literal that the linked function adds. Each run returns the value that the code of that
    run computes. The fourth run restores the first state and loads the entries of the first run.
    """
    env = _probe_env(tmp_path, "nbcache")
    env["BODY"] = body
    aliases = []
    for op, offset, results, loaded in (
        ("math.sin", 0.0, "0.0 0.0 0.0 0.0", "compiled"),
        ("math.cos", 0.0, "1.0 1.0 1.0 1.0", "compiled"),
        ("math.cos", 10.0, "11.0 11.0 11.0 11.0", "compiled"),
        ("math.sin", 0.0, "0.0 0.0 0.0 0.0", "loaded"),
    ):
        probe = _write_linked_helper_scenario(tmp_path, offset)
        env["OP"] = op
        fields = _fields(_run_probe(probe, env))
        assert fields["RESULTS"] == results, f"over {op} and {offset}, a body ran the code of an earlier run\n{fields}"
        assert fields["LOADED"] == " ".join([loaded] * 4), fields
        assert fields["WARNINGS"] == "", fields
        aliases.append(fields["ALIASES"].split())
    assert aliases[3] == aliases[0], aliases
    for position in range(4):
        assert len({run[position] for run in aliases}) == 3, f"an alias did not follow its linked function: {aliases}"


@pytest.mark.parametrize("body", ["proxy", "cres"])
def test_a_body_that_another_body_overtakes_while_it_compiles_leaves_no_cache_entry(tmp_path, body):
    """A cached body leaves no cache entry if a body with its alias and another value is decorated while it compiles.

    The first run decorates the body that reads ``Right`` while the body that reads ``Left`` compiles. numbox empties
    the cache index for the second body before the first body saves its entry, so numbox empties the index again after
    the compile. The second run creates only the body that reads ``Right``. It would otherwise load the entry of the
    other body.
    """
    probe = _write_left_out_value_scenario(tmp_path)
    env = _probe_env(tmp_path, "nbcache")
    env.update(BODY=body, ORDER="Left", NESTED="Right")
    fields = _fields(_run_probe(probe, env))
    assert (fields["NESTED"], fields["RESULTS"]) == ("1.0", "0.0"), fields
    env.update(ORDER="Right", NESTED="")
    fields = _fields(_run_probe(probe, env))
    assert fields["RESULTS"] == "1.0", f"the body loaded the entry of the body that reads Left\n{fields}"


@pytest.mark.parametrize("body", ["proxy", "intrinsic", "cres"])
def test_cached_bodies_that_differ_in_a_module_attribute_keep_their_own_code(tmp_path, body):
    """Two cached bodies with one source that read different functions through a module each run their own code.

    numba's key for a body holds its bytecode and closure, and both are equal for the two bodies. numbox adds the
    body's alias to the key, and the alias holds what the attribute holds. Without the alias in the key, the second
    body would load the code that numba cached for the first, in the run that fills the cache and in each later run.
    """
    probe = _write_module_attribute_scenario(tmp_path)
    env = _probe_env(tmp_path, "nbcache")
    env.update(BODY=body, PICK="floor")
    for run in ("cold", "warm"):
        fields = _fields(_run_probe(probe, env))
        assert fields["JITTED"] == "2.0 3.0", f"on the {run} run, a jitted caller ran the other body\n{fields}"
        if body != "cres":
            assert fields["PYTHON"] == "2.0 3.0", f"on the {run} run, a call from Python ran the other body\n{fields}"
        assert "AliasCollisionWarning" not in fields["WARNINGS"], fields["WARNINGS"]


def test_a_cached_body_and_its_cached_caller_follow_a_module_attribute_across_runs(tmp_path):
    """A cached ``@proxy`` body compiles again after a module attribute that it calls holds another function.

    The body's file is the same in every run, and so is numba's key for the body. The body's alias holds what the
    attribute holds, and numbox's part of the key holds the alias, so the run after the change finds no entry for the
    body and compiles it. The cached caller refers to the alias of the run that cached it. numbox discards the
    caller's entry with a warning, and the caller loads from the cache in the run after that.
    """
    probe = _write_module_attribute_scenario(tmp_path)
    env = _probe_env(tmp_path, "nbcache")
    env.update(BODY="proxy", PICK="floor")
    assert _warm(probe, env)["PICKED"] == "2.0 2.0"
    warm = _warm(probe, env)
    assert (warm["PICKED"], warm["STATS_call_picked"]) == ("2.0 2.0", "served"), warm

    env["PICK"] = "ceil"
    changed = _fields(_run_probe(probe, env))
    assert changed["PICKED"] == "3.0 3.0", f"the body or its caller kept the function of the earlier run\n{changed}"
    assert changed["STATS_call_picked"] == "compiled", changed
    assert "attr_callers.call_picked-" in changed["WARNINGS"], f"the discard went unannounced: {changed['WARNINGS']}"
    again = _fields(_run_probe(probe, env))
    assert (again["PICKED"], again["STATS_call_picked"]) == ("3.0 3.0", "served"), again

    env["PICK"] = "floor"
    back = _fields(_run_probe(probe, env))
    assert back["PICKED"] == "2.0 2.0", back


def _rewrite(path, old, new):
    """Replace ``old`` with ``new`` in ``path``, and move the file's modification time 10 seconds forward.

    ``_write_binding`` moves the time in the same way, so that numba detects the edit.
    """
    before = path.stat()
    path.write_text(path.read_text(encoding="utf-8").replace(old, new), encoding="utf-8")
    os.utime(path, (before.st_mtime + 10,) * 2)


def _write_two_proxy_scenario(tmp_path):
    """Write two bindings in separate files, one cached caller of both, and the probe script; return the probe's path.

    The caller's object imports both aliases. Each binding's ``@proxy`` line is on line 9, and ``proxy`` requires line
    8 or later. An edit to both bodies renames both aliases, so the caller's object refers to two names that the
    process does not register. A warning that named only the first stale alias would then name too few.
    """
    (tmp_path / "bind_a.py").write_text(textwrap.dedent('''
        """binding a."""
        from numba import types
        from numbox.core.proxy.proxy import proxy

        SIG = types.float64(types.float64)


        @proxy(SIG, jit_options={"cache": True})
        def scale(x):
            return x * 2.0
    '''), encoding="utf-8")
    (tmp_path / "bind_b.py").write_text(textwrap.dedent('''
        """binding b."""
        from numba import types
        from numbox.core.proxy.proxy import proxy

        SIG = types.float64(types.float64)


        @proxy(SIG, jit_options={"cache": True})
        def shift(x):
            return x + 10.0
    '''), encoding="utf-8")
    (tmp_path / "two_caller.py").write_text(textwrap.dedent('''
        """One cached caller of both proxies, in a file the edits never touch."""
        from numba import njit

        from bind_a import scale
        from bind_b import shift


        @njit(cache=True)
        def call_both(x):
            return scale(x) + shift(x) + 1.0
    '''), encoding="utf-8")
    probe = tmp_path / "two_probe.py"
    probe.write_text(textwrap.dedent('''
        import warnings

        import bind_a
        import bind_b

        print("ALIAS_a", bind_a.scale._numbox_proxy_alias, flush=True)
        print("ALIAS_b", bind_b.shift._numbox_proxy_alias, flush=True)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            from two_caller import call_both
            print("RESULT", call_both(5.0), flush=True)
        stale = [w for w in caught if w.category.__name__ == "StaleProxyCacheWarning"]
        print("N_STALE_WARNINGS", len(stale), flush=True)
        for w in stale:
            print("WARN", str(w.message).replace(chr(10), " "), flush=True)
        print("DONE ok", flush=True)
    '''), encoding="utf-8")
    return probe


def test_a_multi_alias_object_names_every_stale_alias_no_undercount(tmp_path):
    """A cached object that imports two stale aliases causes one ``StaleProxyCacheWarning``, which names both.

    ``_stale_proxy_aliases`` returns every stale alias that the object imports, and ``_guarded_rebuild`` joins them in
    one message. An implementation that stopped at the first stale symbol would name only one. The test reads the old
    aliases from the first run's output and asserts nothing about compilation counts.
    """
    probe = _write_two_proxy_scenario(tmp_path)
    env = _probe_env(tmp_path, "nbcache")

    warm = _fields(_run_probe(probe, env))
    old_a, old_b = warm["ALIAS_a"], warm["ALIAS_b"]

    for name, old, new in (("bind_a.py", "x * 2.0", "x * 3.0"), ("bind_b.py", "x + 10.0", "x + 20.0")):
        _rewrite(tmp_path / name, old, new)

    fields = _fields(_run_probe(probe, env))
    assert fields["ALIAS_a"] != old_a and fields["ALIAS_b"] != old_b, "an edited body kept its alias"
    assert fields["N_STALE_WARNINGS"] == "1", (
        f"the single stale object should draw exactly one warning, got {fields['N_STALE_WARNINGS']}"
    )
    warned = fields["WARN"]
    for retired in (old_a, old_b):
        assert retired in warned, f"the warning undercounted -- it did not name {retired}: {warned}"


def test_the_discard_can_be_escalated_to_an_error(tmp_path):
    """A warnings filter can turn ``StaleProxyCacheWarning`` into an error, and the stale load then fails.

    The warning is a class of the public module ``numbox.core.proxy.proxy``, so a filter can select it without catching
    every ``RuntimeWarning``. The error is raised before numbox discards the entry, so the stale entry stays on disk for
    inspection.
    """
    probe = _write_scenario(tmp_path)
    env = _probe_env(tmp_path, "nbcache")
    _warm(probe, env)

    strict = tmp_path / "strict_probe.py"
    strict.write_text(textwrap.dedent('''
        import warnings

        from numbox.core.proxy.proxy import StaleProxyCacheWarning

        warnings.filterwarnings("error", category=StaleProxyCacheWarning)
        from cached_callers import call_scale
        print("RESULT", call_scale(5.0), flush=True)
    '''), encoding="utf-8")

    _edit_body(tmp_path)
    r = _run_probe(strict, env)
    assert r.returncode != 0, f"the stale entry was healed despite the filter\n{_report(r)}"
    assert "StaleProxyCacheWarning" in r.stderr, f"escalated to something unnamed\n{_report(r)}"


def _write_optional_binding(tmp_path):
    """Write a fake library whose ``scale`` attribute exists only if ``SYMBOL_PRESENT`` is ``1``, and a binding over it.

    The two tests below share the binding. One calls it through its dispatcher, whose code refers to the alias. The
    other reads ``.as_func`` as a compile-time constant, whose code refers to the companion alias. One helper writes
    the binding for both, so the two tests compare the same binding.
    """
    (tmp_path / "fakelib.py").write_text(textwrap.dedent('''
        """Stands in for a C library whose symbol is present in one process and gone in the next."""
        import os


        class _Lib:
            pass


        lib = _Lib()
        if os.environ["SYMBOL_PRESENT"] == "1":
            lib.scale = object()
    '''), encoding="utf-8")
    (tmp_path / "optional_binding.py").write_text(textwrap.dedent('''
        """A binding that exists only when its C symbol does."""
        from numba import types
        from numbox.core.proxy.proxy import proxy_if_available

        from fakelib import lib

        SIG = types.float64(types.float64)


        @proxy_if_available(lib, SIG, jit_options={"cache": True})
        def scale(x):
            return x * 2.0
    '''), encoding="utf-8")


def test_a_cached_caller_of_a_binding_that_disappeared_is_not_loaded(tmp_path):
    """A cached caller of a ``proxy_if_available`` binding whose symbol has disappeared is not loaded.

    In a process without the symbol, numbox registers a trap under the alias that the cached caller refers to, so the
    alias resolves. A call would run the trap, which raises inside a ``@cfunc``. numba discards the exception there and
    returns zero, and the caller would compute with the zero and exit with status 0. numbox does not load the entry.
    The caller reaches no numbox function in this process, so numba looks its entry up under a key without the mark
    and finds none. numbox warns of the entry under the other key, and the compilation fails with the same
    ``TypingError`` as with an empty cache.
    """
    _write_optional_binding(tmp_path)
    (tmp_path / "optional_caller.py").write_text(textwrap.dedent('''
        from numba import njit

        from optional_binding import scale


        @njit(cache=True)
        def call_scale(x):
            return scale(x) + 1.0
    '''), encoding="utf-8")
    probe = tmp_path / "optional_probe.py"
    probe.write_text(textwrap.dedent('''
        import warnings

        import optional_binding  # noqa: F401

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            from optional_caller import call_scale
            try:
                print("RESULT", call_scale(5.0), flush=True)
            except Exception as exc:
                print("RAISED", type(exc).__name__, flush=True)
        print("WARNINGS", " | ".join(f"{w.category.__name__}" for w in caught))
        print("DONE ok", flush=True)
    '''), encoding="utf-8")

    env = _probe_env(tmp_path, "nbcache")
    env["SYMBOL_PRESENT"] = "1"
    assert _warm(probe, env)["RESULT"] == "11.0"

    env["SYMBOL_PRESENT"] = "0"
    fields = _fields(_run_probe(probe, env))
    assert "RESULT" not in fields, f"the vanished binding was called and returned {fields.get('RESULT')}"
    assert fields["RAISED"] == "TypingError", f"failed in an unexpected way: {fields['RAISED']}"
    assert "StaleProxyCacheWarning" in fields["WARNINGS"], f"the entry went unannounced: {fields['WARNINGS']}"


def test_a_const_reference_caller_of_a_binding_that_disappeared_is_not_loaded(tmp_path):
    """A cached caller that reads a vanished binding's ``.as_func`` as a constant is not loaded.

    The caller's cached object imports the companion alias of the binding's numba entry point. In a process without
    the binding, nothing registers that name. The module-level variable holds ``None`` there, so the caller reaches
    no numbox function, and numba looks its entry up under a key without the mark. numbox warns of the entry under
    the other key with a ``StaleProxyCacheWarning``. The compilation then fails with the ``TypingError`` that the same
    source gives with an empty cache. In strict mode, numbox raises ``StaleProxyCacheError`` instead. The entry stays
    in the cache, and it loads again in a process that has the binding.

    The caller guards the constant with a conditional expression, so its module imports where the binding is absent.
    If the cached entry loaded there, the caller would return the vanished binding's result, 11.0, and a body that
    called a real C symbol would crash the process with a segmentation fault and an empty stderr. This body calls no
    C symbol, so a regression shows as a result that the test can assert on, not as a crash.
    """
    _write_optional_binding(tmp_path)
    (tmp_path / "const_optional_caller.py").write_text(textwrap.dedent('''
        """A cached caller reading the binding's ``.as_func`` through a guard demoted to a conditional expression,
        so the module imports and the caller is defined even where the binding is not."""
        from numba import njit

        from optional_binding import scale

        SCALE_AS_FUNC = scale.as_func if hasattr(scale, "as_func") else None


        @njit(cache=True)
        def const_scale(x):
            return SCALE_AS_FUNC(x) + 1.0
    '''), encoding="utf-8")
    probe = tmp_path / "const_optional_probe.py"
    probe.write_text(textwrap.dedent('''
        import warnings

        import optional_binding  # noqa: F401

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            from const_optional_caller import const_scale
            try:
                print("RESULT", const_scale(5.0), flush=True)
            except Exception as exc:
                print("RAISED", type(exc).__name__, flush=True)
        hits = sum(const_scale.stats.cache_hits.values())
        misses = sum(const_scale.stats.cache_misses.values())
        print("STATS", "served" if hits and not misses else "compiled" if misses and not hits else f"{hits}/{misses}")
        print("WARNINGS", " | ".join(f"{w.category.__name__}" for w in caught))
        print("DONE ok", flush=True)
    '''), encoding="utf-8")

    env = _probe_env(tmp_path, "nbcache")
    env["SYMBOL_PRESENT"] = "1"
    assert _warm(probe, env)["RESULT"] == "11.0"

    env["SYMBOL_PRESENT"] = "0"
    warm = _fields(_run_probe(probe, env))

    cold_env = _probe_env(tmp_path, "nbcache_absent_cold")
    cold_env["SYMBOL_PRESENT"] = "0"
    cold = _fields(_run_probe(probe, cold_env))
    assert cold.get("RAISED") == "TypingError", f"a cold cache did not reach the clean typing error: {cold}"

    assert "RESULT" not in warm, f"the vanished binding was called and returned {warm.get('RESULT')}"
    assert warm.get("RAISED") == "TypingError", f"the warm run failed in another way than the cold one: {warm}"
    assert "StaleProxyCacheWarning" in warm["WARNINGS"], f"the entry went unannounced: {warm}"

    # The failed compilation wrote nothing, so the entry is still on disk for the strict run.
    strict_env = dict(env)
    strict_env["NUMBOX_PROXY_CACHE_STRICT"] = "1"
    strict = _fields(_run_probe(probe, strict_env))
    assert strict.get("RAISED") == "StaleProxyCacheError", f"strict mode did not stop at the stale entry: {strict}"

    env["SYMBOL_PRESENT"] = "1"
    back = _fields(_run_probe(probe, env))
    assert (back.get("RESULT"), back["STATS"], back["WARNINGS"]) == ("11.0", "served", ""), (
        f"the entry did not load again where the binding is present\n{back}"
    )


def test_the_mach_o_reader_strips_the_leading_underscore(tmp_path):
    """The Mach-O reader returns an imported alias without the leading underscore that Mach-O adds to every C symbol.

    The scenarios above reach the Mach-O reader only on macOS, so this test calls it on a Mach-O object that llvmlite's
    LLVM emits on any platform. A reader that kept the underscore would compare ``_numbox_pxy_...`` with the prefix,
    match nothing, and pass every stale object. That result cannot be distinguished from the result for an object
    with no alias to check. The test skips if llvmlite cannot emit Mach-O here.
    """
    emit = tmp_path / "emit_macho.py"
    emit.write_text(textwrap.dedent('''
        import platform
        import sys

        from llvmlite import binding as ll
        from llvmlite import ir

        arch = {"aarch64": "arm64", "AMD64": "x86_64"}.get(platform.machine(), platform.machine())
        triple = f"{arch}-apple-darwin"
        try:
            ll.initialize_all_targets()
            ll.initialize_all_asmprinters()
            target = ll.Target.from_triple(triple)
        except Exception as exc:
            print("SKIP", triple, exc)
            sys.exit(0)

        mod = ir.Module(name="fixture")
        mod.triple = triple
        fnty = ir.FunctionType(ir.DoubleType(), [ir.DoubleType()])
        callee = ir.Function(mod, fnty, name="numbox_pxy_probe_0123456789abcdef")
        fn = ir.Function(mod, fnty, name="caller")
        builder = ir.IRBuilder(fn.append_basic_block("entry"))
        builder.ret(builder.call(callee, [fn.args[0]]))

        tm = target.create_target_machine(reloc="static", codemodel="large")
        obj = tm.emit_object(ll.parse_assembly(str(mod)))
        with open(sys.argv[1], "wb") as f:
            f.write(obj)
        print("OK", len(obj))
    '''), encoding="utf-8")

    obj_path = tmp_path / "fixture.o"
    r = subprocess.run([sys.executable, str(emit), str(obj_path)], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    if r.stdout.startswith("SKIP"):
        pytest.skip(f"llvmlite cannot emit Mach-O here: {r.stdout.strip()}")

    obj = obj_path.read_bytes()
    assert obj[:4] == b"\xcf\xfa\xed\xfe", f"not a 64-bit little-endian Mach-O: {obj[:4]!r}"
    found = _undefined_symbols(obj)
    assert "numbox_pxy_probe_0123456789abcdef" in found, f"the aliased import was not found: {sorted(found)}"
    assert "_numbox_pxy_probe_0123456789abcdef" not in found, "the leading underscore was left on"


def test_the_reader_recognises_the_objects_numba_actually_caches(tmp_path):
    """The symbol reader parses the objects that numba caches on this platform and finds the aliases they import.

    The other tests reach the reader only through a stale entry, so they observe the cache check only through the
    absence of a crash. A reader that recognized no format would return no symbols, find no stale alias and pass every
    object, as if the check were not installed. The only evidence would be a crash on the platform whose format
    stopped matching, with no message that names the cause.

    The format is not obvious from the platform. On Windows the ELF reader matches, because numba's JIT emits ELF
    objects there as well, so a ``get_object_format`` result of COFF does not describe the bytes of the object. The
    test therefore records what the reader receives during a warm run. It needs no stale entry and no edit, so it
    still tests the reader if the crash scenario no longer occurs.
    """
    probe = _write_scenario(tmp_path)
    env = _probe_env(tmp_path, "nbcache")
    _warm(probe, env)

    reader = tmp_path / "reader_probe.py"
    reader.write_text(textwrap.dedent('''
        """Re-run the warm callers with the format reader recording every object it is asked about."""
        import numbox.core.proxy.proxy as proxy_mod

        seen = []
        read_symbols = proxy_mod._undefined_symbols


        def recording(object_code):
            found = read_symbols(object_code)
            seen.append((object_code[:4].hex(), any(s.startswith(proxy_mod._ALIAS_PREFIX) for s in found)))
            return found


        proxy_mod._undefined_symbols = recording

        from cached_callers import call_scale
        print("RESULT", call_scale(5.0), flush=True)
        print("INSPECTED", len(seen), flush=True)
        print("WITH_ALIAS", sum(1 for _magic, found_alias in seen if found_alias), flush=True)
        print("MAGIC", ",".join(sorted({magic for magic, _found_alias in seen})) or "-", flush=True)
        print("DONE ok", flush=True)
    '''), encoding="utf-8")

    fields = _fields(_run_probe(reader, env))
    assert fields["RESULT"] == _OLD_BODY["call_scale"], f"the warm caller did not run: {fields['RESULT']}"
    assert int(fields["INSPECTED"]) > 0, (
        "no alias-bearing object reached the reader, so nothing here was tested: the callers were recompiled "
        "rather than served, or the guard is not installed"
    )
    assert int(fields["WITH_ALIAS"]) > 0, (
        f"the reader parsed no alias out of any object numba cached here, so it passes every stale entry "
        f"untouched: leading magic bytes {fields['MAGIC']}"
    )


def test_strict_mode_raises_on_a_stale_alias_before_healing(tmp_path):
    """In strict mode, loading an entry with a stale alias raises ``StaleProxyCacheError``, and the entry stays on disk.

    By default, numbox discards a stale entry and warns, and numba compiles the caller again. A user who investigates
    a cache problem needs the process to stop at the first stale entry, name it, and leave it on disk. The strict run
    must therefore exit with ``StaleProxyCacheError`` on stderr. A second run without strict mode then finds the same
    entry stale and repairs it with a warning. If strict mode had compiled the entry again, that run would load the
    new body without a warning.
    """
    probe = _write_scenario(tmp_path)
    _warm(probe, _probe_env(tmp_path, "nbcache"))
    _edit_body(tmp_path)

    strict_env = _probe_env(tmp_path, "nbcache")
    strict_env["NUMBOX_PROXY_CACHE_STRICT"] = "1"
    r = _run_probe(probe, strict_env)
    assert r.returncode != 0, f"strict mode healed the stale entry instead of aborting\n{_report(r)}"
    assert "StaleProxyCacheError" in r.stderr, f"the abort was not the named strict error\n{_report(r)}"

    healed = _run_probe(probe, _probe_env(tmp_path, "nbcache"))
    assert healed.returncode == 0, f"the entry strict left behind did not heal with the knob off\n{_report(healed)}"
    fields = _fields(healed)
    assert _results(fields) == _NEW_BODY, _results(fields)
    assert "StaleProxyCacheWarning" in fields["WARNINGS"], (
        f"strict recompiled the entry after all -- nothing was left stale to heal: {fields['WARNINGS']}"
    )


def test_strict_mode_is_quiet_on_a_healthy_warm_cache(tmp_path):
    """Strict mode raises nothing on an unedited warm cache.

    Every caller imports an alias that resolves, and every object parses, so no entry is stale or unreadable. The
    strict run loads every caller from the cache, as the default does, and stderr holds no error.
    """
    probe = _write_scenario(tmp_path)
    _warm(probe, _probe_env(tmp_path, "nbcache"))

    strict_env = _probe_env(tmp_path, "nbcache")
    strict_env["NUMBOX_PROXY_CACHE_STRICT"] = "1"
    r = _run_probe(probe, strict_env)
    assert r.returncode == 0, f"strict mode falsely rejected a healthy warm cache\n{_report(r)}"
    fields = _fields(r)
    assert _stats(fields) == dict.fromkeys(_HEALED, "served"), f"a healthy strict run recompiled: {_stats(fields)}"
    assert _results(fields) == _OLD_BODY, _results(fields)
    assert "Error" not in r.stderr, f"strict emitted an error on a healthy cache\n{_report(r)}"


def test_strict_mode_raises_when_a_payload_cannot_be_read(tmp_path, monkeypatch):
    """In strict mode, a payload that the check cannot unpack raises ``UnvalidatedProxyCacheError``.

    By default, numbox loads such a payload unchecked, as ``test_an_unrecognised_cache_payload_is_handed_on_untouched``
    shows. This test passes the same payloads with ``NUMBOX_PROXY_CACHE_STRICT`` set.
    """
    from numbox.core.proxy.proxy import UnvalidatedProxyCacheError, _guarded_rebuild

    class _Impl:
        filename_base = "unreadable"

    def original(self, target_context, payload):
        return "loaded"

    rebuild = _guarded_rebuild(original, lambda payload: payload[0])
    monkeypatch.setenv("NUMBOX_PROXY_CACHE_STRICT", "1")
    for payload in ({"keyword": "style"}, object(), ()):
        with pytest.raises(UnvalidatedProxyCacheError):
            rebuild(_Impl(), None, payload)


def test_strict_mode_still_loads_a_well_formed_object_with_no_stale_alias(tmp_path, monkeypatch):
    """An object that parses, holds the alias prefix and imports no alias loads with and without strict mode.

    Such an object cannot be distinguished from a valid function with no proxied callee that holds an alias-like
    string, as in ``test_strict_mode_does_not_abort_on_a_healthy_object_embedding_the_prefix`` below. Strict mode
    therefore raises only for a payload whose read raises.
    ``test_the_reader_recognises_the_objects_numba_actually_caches`` checks instead that the reader parses the objects
    that numba emits.
    """
    from numbox.core.proxy.proxy import _guarded_rebuild

    class _Impl:
        filename_base = "prefix-without-import"

    def original(self, target_context, payload):
        return "loaded"

    # The blob holds the alias prefix, so the check does not return early. The blob is neither ELF nor Mach-O, so the
    # reader treats it as COFF, which it does not read, and finds no imported alias.
    blob = b"numbox_pxy_scale_deadbeefdeadbeef" + b"\x00" * 64
    payload = ("libname", "object", (blob,))
    rebuild = _guarded_rebuild(original, lambda p: p)

    assert rebuild(_Impl(), None, payload) == "loaded", "the default must load such an object untouched"
    monkeypatch.setenv("NUMBOX_PROXY_CACHE_STRICT", "1")
    assert rebuild(_Impl(), None, payload) == "loaded", "strict must not abort on a cleanly-read prefix-bearing object"


def test_strict_mode_does_not_abort_on_a_healthy_object_embedding_the_prefix(tmp_path):
    """A cached function with no proxied callee, whose object holds the alias prefix in a string, loads in strict mode.

    The cache check is installed only in a process that imports numbox, so the runner imports it. A user who debugs
    the proxy cache enables strict mode, and such a user is the most likely to have jitted code that handles
    ``numbox_pxy_`` strings. The function returns a character of the literal, so the literal stays in the object
    instead of being optimized away.
    """
    (tmp_path / "prefix_literal_mod.py").write_text(textwrap.dedent('''
        from numba import njit


        @njit(cache=True)
        def has_literal(i):
            label = "numbox_pxy_scale_deadbeefdeadbeef"
            return label[i]
    '''), encoding="utf-8")
    runner = tmp_path / "prefix_literal_run.py"
    runner.write_text(textwrap.dedent('''
        import numbox.core.proxy.proxy  # noqa: F401 -- importing numbox is what installs the cache guard
        from prefix_literal_mod import has_literal
        print("RESULT", has_literal(0), flush=True)
        print("DONE ok", flush=True)
    '''), encoding="utf-8")

    env = _probe_env(tmp_path, "nbcache")
    assert _warm(runner, env)["RESULT"] == "n"

    strict_env = dict(env)
    strict_env["NUMBOX_PROXY_CACHE_STRICT"] = "1"
    r = _run_probe(runner, strict_env)
    assert r.returncode == 0, f"strict mode false-aborted on a healthy non-proxy cache\n{_report(r)}"
    assert _fields(r)["RESULT"] == "n", _report(r)


@pytest.mark.parametrize("value,expected", [
    (None, False), ("", False), ("0", False), ("false", False), ("FALSE", False), ("no", False),
    ("off", False), ("OFF", False), (" 0 ", False),
    ("1", True), ("true", True), ("yes", True), ("on", True), ("2", True), ("anything", True),
])
def test_strict_cache_mode_reads_the_env_truthily(value, expected, monkeypatch):
    """``_strict_cache_mode`` is off for an unset or empty value and for ``0``, ``false``, ``no`` and ``off``.

    Any other value turns it on, and letter case and surrounding white space are ignored. The off values are
    documented, and a user relies on them to disable strict mode for one run with ``=0``. If a change dropped one of
    them, ``export NUMBOX_PROXY_CACHE_STRICT=0`` could enable strict mode, and stale entries would raise errors instead
    of being repaired. The rest of the suite sets the variable only to ``1``, so this test checks each off value.
    """
    from numbox.core.configurations import _strict_cache_mode

    if value is None:
        monkeypatch.delenv("NUMBOX_PROXY_CACHE_STRICT", raising=False)
    else:
        monkeypatch.setenv("NUMBOX_PROXY_CACHE_STRICT", value)
    assert _strict_cache_mode() is expected


def test_an_unrecognised_cache_payload_is_handed_on_untouched(tmp_path):
    """A payload whose shape the check cannot unpack loads unchecked.

    The shape of the payload is what a numba release is most likely to change, so a shape that the check cannot read
    must skip the check and not prevent the load. Every numba version in the supported range passes a tuple.
    """
    from numbox.core.proxy.proxy import _guarded_rebuild

    class _Impl:
        filename_base = "unreadable"

    def original(self, target_context, payload):
        return "loaded"

    rebuild = _guarded_rebuild(original, lambda payload: payload[0])
    for payload in ({"keyword": "style"}, object(), ()):
        assert rebuild(_Impl(), None, payload) == "loaded", f"{type(payload).__name__} payload broke the load"


def test_a_guvectorize_caller_heals_too(tmp_path):
    """numbox also repairs a cached ``@guvectorize`` caller of an edited proxied body.

    numba caches a gufunc's wrapper library through ``CodeLibraryCacheImpl``, whose payload differs from the payload of
    ``CompileResultCacheImpl``: an ``@njit`` entry holds the serialized library inside a compile result, and the
    gufunc's payload is the library itself. Only this test exercises the second implementation. The gufunc compiles at
    import, not at its first call, so the warning capture wraps the import.
    """
    _write_binding(tmp_path / _EDITED, "scale", "x * 2.0")
    (tmp_path / "gufunc_caller.py").write_text(textwrap.dedent('''
        """A cached gufunc calling the proxied body, in a file the edit never touches."""
        from numba import guvectorize
        from numba.core.types import float64

        from proxied_binding import scale


        @guvectorize([(float64[:], float64[:])], "(n)->(n)", cache=True, nopython=True)
        def gu_scale(x, out):
            for i in range(x.shape[0]):
                out[i] = scale(x[i]) + 1.0
    '''), encoding="utf-8")
    probe = tmp_path / "gufunc_probe.py"
    probe.write_text(textwrap.dedent('''
        import warnings

        import numpy as np

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            from gufunc_caller import gu_scale
            result = gu_scale(np.array([5.0]))[0]
        print("RESULT_gu_scale", result, flush=True)
        print("WARNINGS", " | ".join(f"{w.category.__name__}: {w.message}".replace("\\n", " ") for w in caught))
        print("DONE ok", flush=True)
    '''), encoding="utf-8")

    env = _probe_env(tmp_path, "nbcache")
    assert _warm(probe, env)["RESULT_gu_scale"] == "11.0"

    _edit_body(tmp_path)
    fields = _fields(_run_probe(probe, env))
    assert fields["RESULT_gu_scale"] == "16.0", f"the gufunc served a stale body: {fields['RESULT_gu_scale']}"
    assert "StaleProxyCacheWarning" in fields["WARNINGS"], f"the discard was not announced: {fields['WARNINGS']}"
