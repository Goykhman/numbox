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
    _Unfingerprintable, _canon_value, _declared_types_best_effort, _fingerprint_function,
    _fingerprint_function_best_effort,
)


def _fingerprint_or_none(describe, value):
    """Return the text that ``describe`` gives ``value`` with ``fold_named=True``, or None if ``value`` has none.

    ``describe`` is ``_canon_value`` or ``_fingerprint_function``. The text is the fingerprint that names the cached
    code of a struct method, a formula or a derive. Each of the two functions raises for a function that reads a value
    without a fingerprint, and for a nesting too deep to walk. A struct, a kernel or a derive then compiles without a
    cache. A digest only names code and cannot disable caching, so :func:`digest` hashes such a function with the
    weaker fingerprint.
    """
    try:
        return describe(value, set(), True)
    except (_Unfingerprintable, RecursionError):
        return None


def digest(subject, fns):
    """Return a hash of 16 hexadecimal digits that changes when ``subject`` or one of the functions ``fns`` changes.

    The hash covers ``repr(subject)``, numba's version, numbox's version, numbox's default jit options and each entry
    of ``fns``. numbox's version is the empty string in a checkout or an editable install, so in those cases the hash
    does not change with the version. A released package holds its version, and the hash folds it. Each entry of ``fns``
    is folded as follows:

    - a dispatcher or a ``@vectorize`` function: the fingerprint of its Python function, with the options that it
      compiles under and the types that it was declared with. If the function has no fingerprint, the options and the
      declared types that have a text are folded with the weaker fingerprint of the Python function, below;
    - a Python function: its fingerprint, or the weaker fingerprint if the function has none;
    - any other callable, such as a ``functools.partial``, a builtin or a callable object: a cloudpickle of it.

    The fingerprint is the one that names the cached code of a struct method, a formula or a derive. A function has
    none if it reads a value without a fingerprint, whether as a global, a closure value, a default or a module
    attribute, as in ``helpers.step(x)``. numbox compiles a struct, a kernel or a derive without a cache in that case. A
    digest only names code, so the hash folds the weaker fingerprint of such a function.

    The weaker fingerprint holds what the fingerprint holds for every value that has one. It describes a function
    without a fingerprint that the entry calls as it describes the entry: by the function's code and by what the
    function reads. That holds for a Python function, a jitted function, a ``@vectorize`` function and a ``cres``
    function, and for each of them in a tuple, a list, a dict or the value of an enum member. It also holds for the
    kernel of a ``@guvectorize`` or ``@stencil`` function and for the methods of a jitclass. A jitted function keeps its
    options and each of its declarations that has a text. An ``@intrinsic`` of the user's is described by the function
    that the decorator wraps. An edit to any of these functions therefore changes the hash.

    Any other value without a fingerprint gets the name of its type, so an edit to such a value leaves the hash
    unchanged. A numba type that a function reads by a bare name is such a value, and so is an object of a class of the
    user's own. A set or a frozen set that holds a value without a fingerprint is such a value too, because a set has no
    order that is the same in every process. A dict that holds a value without a fingerprint is described by its items
    only if every key has a fingerprint and no two keys have the same one. The weaker fingerprint then takes the items
    in the order of the fingerprints of their keys. Any other such dict gets the name of its type. A dict whose keys are
    numba types is such a dict. The hash therefore does not change with an edit to a function that only such a set or
    such a dict holds. A table of implementations that the definition of an ``@intrinsic`` reads is an example, if it is
    a set or if its keys are numba types. The weaker fingerprint leaves out a class of the user's own that a function
    reads as a module attribute, as the fingerprint does.

    Neither function has a name after a program has exchanged two names of a library, as in
    ``math.sin, math.cos = math.cos, math.sin``. A function that reads one of the two names directly then has no
    fingerprint, and its weaker fingerprint holds the name of the value's type. The hash therefore differs from the hash
    before the exchange, and it is the same after any other exchange of two such functions.

    For a Python function, a dispatcher or a ``@vectorize`` function, the hash is the same in every process. A
    cloudpickle can differ in every process, as it does for an object whose class is defined in the script that runs.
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
            # The function has no fingerprint. Its options and the types that it was declared with are folded here, so
            # that a change of either still changes the digest. The weaker fingerprint below describes its Python
            # function.
            h.update(repr(sorted((getattr(fn, "targetoptions", None) or {}).items())).encode("utf-8"))
            h.update(_declared_types_best_effort(fn).encode("utf-8"))
        py = getattr(fn, "py_func", fn)
        if isinstance(fn, DUFunc) and isinstance(getattr(fn, "__wrapped__", None), FunctionType):
            # A @vectorize function has no py_func. numba compiles its scalar function, which is hashed below as the
            # Python function of a dispatcher is. The marker gives the two kinds different digests for one scalar
            # function.
            h.update(b"dufunc")
            py = fn.__wrapped__
        if isinstance(py, FunctionType):
            text = _fingerprint_or_none(_fingerprint_function, py)
            if text is None:
                # The function reads a value without a fingerprint. The weaker fingerprint still folds every constant,
                # closure value, default, global and module attribute that has one. It walks a function without a
                # fingerprint that this function calls, and the definition function of an @intrinsic of the user's, as
                # it walks this function. It walks the values in a tuple, a list or an enum without a fingerprint, and
                # the items of a dict whose keys it can put in order. Any other value without a fingerprint gets the
                # name of its type. A set is such a value, because a set has no order that is the same in every process,
                # so the result does not depend on PYTHONHASHSEED. An edit to a value that gets the name of its type
                # leaves the digest unchanged, and a SQLite registration named after the digest then loads the code
                # compiled before the edit. A class of the user's own is left out, as in the full fingerprint.
                text = _fingerprint_function_best_effort(py, fold_module_attrs=True)
            h.update(text.encode("utf-8"))
            continue
        # A callable without code, such as a functools.partial, a builtin or a callable object, is hashed as a
        # cloudpickle of the object, which holds its bound state. cloudpickle assigns a random uuid4 identifier to a
        # class defined in __main__, so the pickle of such an object, and the digest, differ in every process. Only
        # these callables take that path.
        h.update(cloudpickle.dumps(py))
    return h.hexdigest()[:16]
