"""A short hash that names generated code after the subject it serves and the user functions it calls.

:func:`digest` hashes the ``repr`` of a subject, such as a type, with the fingerprints of a list of functions. It also
folds numbox's default jit options and the versions of numba and numbox. Two functions with the same source but
different closure values or globals have different hashes, whereas a hash of the bare code object would be the same for
both. numbox names the anchors of the SQLite aggregate, window and table-valued functions with the hash. Any cache that
combines a type or an identifier with user callbacks can use it the same way.
"""
import hashlib

from types import FunctionType

import numba
from numba.core.serialize import cloudpickle

import numbox
from numbox.core.configurations import jit_options
from numba.core.dispatcher import Dispatcher
from numba.np.ufunc.dufunc import DUFunc

from numbox.utils.fingerprint import (
    _FOLD_NAMED_FOR_DIGEST, _Unfingerprintable, _canon_value, _fingerprint_function, _fingerprint_function_best_effort,
)


def _fingerprint_or_none(describe, value):
    """Return the text that ``describe`` gives ``value``, or None if ``value`` has no fingerprint.

    ``describe`` is ``_canon_value`` or ``_fingerprint_function``. With ``fold_named``, each of them raises if the
    function reads, as a module attribute, a function or a type without a fingerprint. The callers that name a struct,
    a kernel or a derive then compile without a cache. A digest only names code and cannot disable caching. It asks
    first with ``_FOLD_NAMED_FOR_DIGEST``, under which an ``@intrinsic`` that a module attribute holds is left out
    instead of raising, and then, if ``describe`` still raises, without ``fold_named``. That call leaves every such
    attribute out. Its text still holds the data that the function reads as module attributes.
    """
    for fold_named in (_FOLD_NAMED_FOR_DIGEST, False):
        try:
            return describe(value, set(), fold_named)
        except (_Unfingerprintable, RecursionError):
            continue
    return None


def digest(subject, fns):
    """Return a hash of 16 hexadecimal digits that changes when ``subject`` or one of the functions ``fns`` changes.

    The hash covers ``repr(subject)``, numba's version, numbox's version, numbox's default jit options and each entry
    of ``fns``. numbox's version is the empty string in a checkout or an editable install, so in those cases the hash
    does not change with the version. A released package holds its version, and the hash folds it. Each entry of ``fns``
    is folded as follows:

    - a dispatcher or a ``@vectorize`` function: the fingerprint of its Python function and the options it compiles
      under. If the Python function has no fingerprint, the options are folded with the weaker fingerprint below for a
      dispatcher, and with a cloudpickle of the object for a ``@vectorize`` function;
    - a Python function: its fingerprint, or the weaker fingerprint if the function reads a value that has none;
    - any other callable, such as a ``functools.partial``, a builtin or a callable object: a cloudpickle of it.

    numbox compiles a struct, a kernel or a derive without a cache when its function calls a helper without a
    fingerprint through a module, as in ``helpers.step(x)``. A digest only names code. For such a function, the hash
    therefore folds the function's fingerprint without the helper. That fingerprint holds the data that
    the function reads as module attributes, and each dispatcher among them that has a fingerprint. It leaves out
    every other function, class and type that the function reads as a module attribute. An edit to the helper therefore
    leaves the hash unchanged. An ``@intrinsic`` of the user's that a module attribute holds is the exception. The hash
    leaves out only the intrinsic and folds the rest of the function's full fingerprint. An edit to the intrinsic still
    leaves the hash unchanged.

    For a Python function or a dispatcher, the hash is the same in every process. The weaker fingerprint puts the name
    of a value's type in place of each value without a fingerprint, so an edit to such a value leaves the hash
    unchanged. It holds the module attributes that the function reads, with the same placeholder for a function, a type
    or data without a fingerprint. It leaves out a class of the user's own that the function reads as a module
    attribute, as the full fingerprint does. An ``@intrinsic`` of the user's gets no such name: the weaker fingerprint
    walks the function that the decorator wraps in the same way. A cloudpickle can differ in every process, as it does
    for an object whose class is defined in the script that runs.
    """
    h = hashlib.sha256()
    h.update(repr(subject).encode("utf-8"))
    h.update(numba.__version__.encode("utf-8"))
    # numbox.__version__ is "" in a checkout and in an editable install, because the packaging takes the version from
    # this attribute and the repository leaves it empty. The release workflow writes the version into
    # numbox/__init__.py before it builds the package, so a released package folds its version here.
    h.update((numbox.__version__ or "").encode("utf-8"))
    # A change of numbox's default jit options, such as NUMBOX_JIT_OPTIONS turning the cache off, changes the digest
    # and so the name of the anchor. numba's own cache key leaves out the jit options; numbox adds them to the key of
    # the code it keys (numbox.core.cache_key).
    h.update(repr(sorted(jit_options.items())).encode("utf-8"))
    for fn in fns:
        if isinstance(fn, (Dispatcher, DUFunc)):
            # _canon_value folds the fingerprint of the Python function with the options that the function compiles
            # under; for a @proxy function it folds the alias, which covers both. The Python function alone would give
            # one hash for two dispatchers of one body compiled with different options, such as nogil, fastmath,
            # error_model or boundscheck.
            text = _fingerprint_or_none(_canon_value, fn)
            if text is not None:
                h.update(text.encode("utf-8"))
                continue
            # The body has no fingerprint. The options are folded separately, so that a change of an option still
            # changes the digest. The weaker fingerprint below is then computed for a dispatcher's Python function,
            # and a @vectorize function, which has no py_func, is pickled.
            h.update(repr(sorted((getattr(fn, "targetoptions", None) or {}).items())).encode("utf-8"))
        py = getattr(fn, "py_func", fn)
        if isinstance(py, FunctionType):
            text = _fingerprint_or_none(_fingerprint_function, py)
            if text is None:
                # The function reads a value without a fingerprint as a global, a closure value or a default. The
                # best-effort fingerprint still folds the constants, closure values, defaults and globals that have one.
                # It sorts the elements of sets, so the result does not depend on PYTHONHASHSEED. It puts the name of
                # the type in place of each value without a fingerprint, except an @intrinsic of the user's, whose
                # definition function it walks in the same way. It folds the module attributes that the function reads,
                # with the same placeholder for a function, a type or data without a fingerprint. It leaves out a class
                # of the user's own, as the full fingerprint does. An edit to a value without a fingerprint therefore
                # leaves the digest unchanged. A SQLite registration named after the digest then loads the code compiled
                # before the edit.
                text = _fingerprint_function_best_effort(py, fold_module_attrs=True)
            h.update(text.encode("utf-8"))
            continue
        # A callable without code, such as a functools.partial, a builtin or a callable object, is hashed as a
        # cloudpickle of the object, which holds its bound state. cloudpickle assigns a random uuid4 identifier to a
        # class defined in __main__, so the pickle of such an object, and the digest, differ in every process. Only
        # these callables, and a @vectorize function without a fingerprint, take that path.
        h.update(cloudpickle.dumps(py))
    return h.hexdigest()[:16]
