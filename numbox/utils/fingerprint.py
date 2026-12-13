"""Fingerprints of Python functions and values: texts that describe them and are the same in every process.

numbox hashes fingerprints into the names of the code that it generates and caches, so that a change to a user's
function produces new code. ``_fingerprint_function`` folds a function's module and qualified name, and its code objects
with their bytecode, constants and names. It also folds the function's default values and closure values, the values of
the globals that it reads, and the data and dispatchers that it reads as module attributes. It descends into the
functions and dispatchers among those values, and it stops at a cycle. Python finds a name that the function's globals
lack, such as ``abs``, in ``builtins``. The walk folds such a name as an attribute of that module. Two functions with
the same source but different captured values therefore have different fingerprints, whereas a hash of the bare code
object would be the same for both. ``_canon_value`` returns the text for one value and raises ``_Unfingerprintable`` for
a value that has no text that means the same thing in another process. The caller decides how to proceed in that case:
some callers compile the code without a cache, and ``@proxy`` and ``digest`` name the code with
``_fingerprint_function_best_effort``, which never raises. ``make_structref``, ``compile_kernel``, the work builder,
``@proxy`` and ``digest`` use the module, which also resolves the jit options that their names fold.

With ``fold_named``, the walk also folds a function or a class that a module attribute holds. A function that numba
compiles from the function's own content, such as a ``@register_jitable`` function, gets the text that ``_canon_value``
gives it. A function or a class that numba compiles from an implementation of its own, such as ``numpy.sin``, gets the
name that ``_named_value_text`` gives it. Such a value adds nothing where the function reads it directly on a module of
the value's own package that holds it under the value's own name, as in ``np.sin(x)``. ``make_structref``,
``compile_kernel``, the work builder and ``digest`` pass ``fold_named`` and hash the text into the name of cached code.
``@proxy`` and ``cres`` pass ``_FOLD_NAMED_FOR_ALIAS`` and hash the text into an alias. With that value, such a function
or class, a ufunc, a builtin function and a numba type also have a text where a function reads them in a global, a
closure variable or a default.

``_type_identity`` and ``_signature_identity`` return the texts for a numba type and a numba signature.
"""
import builtins
import contextvars
import ctypes
import dis
import enum
import hashlib
import os
import struct
import sys
import sysconfig

from collections import deque
from functools import lru_cache
from importlib.machinery import ModuleSpec
from inspect import CO_VARARGS, CO_VARKEYWORDS
from types import BuiltinFunctionType, CodeType, FunctionType, MethodType, ModuleType
from typing import Any, Callable, Collection, Iterable, Optional, Sequence

import numpy as np

from numba.core.compiler import Compiler
from numba.core.dispatcher import Dispatcher
from numba.core import extending as _numba_extending
from numba.core.extending import _Intrinsic
from numba.core.itanium_mangler import mangle_type_or_value
from numba.core.types import ExternalFunction, Type
from numba.core.types.function_type import CompileResultWAP
from numba.core.types.functions import Dispatcher as DispatcherType
from numba.core.typing.templates import Signature, builtin_registry
from numba.experimental.jitclass.base import JitClassType
from numba.np.ufunc.dufunc import DUFunc
from numba.np.ufunc.gufunc import GUFunc
from numba.stencils.stencil import StencilFunc

from numbox.core.cache_key import _ADDRESS, _main_script_name, _module_name
from numbox.core.configurations import jit_options as _default_jit_options


class _Unfingerprintable(Exception):
    """The error for a value that has no fingerprint, no text that means the same thing in every process.

    The caller decides how to proceed.
    """


def _safe_repr(obj: object) -> str:
    """Return ``repr(obj)``, or ``<TypeName repr-failed>`` if ``repr`` raises.

    The fallbacks for a value without a fingerprint use it. ``compile_kernel``, for example, names a formula without a
    fingerprint by its ``repr`` and compiles it without a cache; a ``__repr__`` that raises must not make
    ``compile_kernel`` fail.
    """
    try:
        return repr(obj)
    except Exception:  # noqa: BLE001 - fallback must not crash on a raising __repr__
        return f"<{type(obj).__name__} repr-failed>"


def _dtype_key(dtype: np.dtype) -> str:
    """Return a text for the NumPy dtype ``dtype`` that preserves the layout of a structured dtype.

    For a plain dtype the text is ``dtype.str``. ``dtype.str`` gives ``|V<itemsize>`` for every structured dtype and
    drops the names, types, order and offsets of the fields, so two arrays of one size and different layouts would have
    the same text. The text of a structured dtype therefore holds its ``str``, its ``descr`` and its itemsize.

    NumPy defines no ``descr`` for a dtype whose fields overlap or are not in the order of their offsets, such as the
    dtype of ``array[["b", "a"]]``. The ``str`` of such a dtype lists the names, the formats and the offsets of the
    fields, so the text holds a fixed word in place of the ``descr``.

    A subarray dtype, such as ``np.dtype((np.float64, (2,)))``, also has the ``str`` ``|V<itemsize>``, which every
    subarray dtype of that size shares. Its text holds the text of the dtype of its elements and its shape.
    """
    if dtype.subdtype is not None:
        base, shape = dtype.subdtype
        return f"subarray({_dtype_key(base)};{shape})"
    if dtype.names is not None:
        try:
            descr = dtype.descr
        except ValueError:
            descr = "undefined"
        return f"struct({dtype!s};descr={descr};itemsize={dtype.itemsize})"
    return dtype.str


# The @proxy aliases that no longer identify the body they were created for. numbox.core.proxy.proxy adds them. The
# set is defined here, because proxy imports this module, so that _canon_value can read it without importing proxy.
# It holds both aliases of a collision, the shared alias and the process-local alias assigned to the second body, and
# the alias under which an absent-binding trap is registered.
#
# _canon_value does not fold a retired alias, so that a collision does not make the caches of other bodies wrong. The
# order in which a process builds two colliding bodies determines the alias assigned to each body. A third body that
# captures one of them would fold proxy(<alias>), and in a process that built the pair in the other order, that alias
# names the other body. The colliding bodies are protected, because their own aliases are retired and the cache guard
# discards a cached caller of a retired alias. A body derived from one of them is not protected. It is published under
# a new alias that resolves and is in no set of retired aliases, so its cache entries in other processes can be wrong,
# and the collision would affect every body that captures a colliding one. Because the retired alias is not folded, the
# walk of the derived body reaches the captured dispatcher, which has no fingerprint. The derived body is then compared
# with _opaque_values_match, like any other pair that the fingerprint cannot separate, and its own alias is retired in
# turn.
#
# A derived body fingerprinted before the collision that retires its dependency is not covered. It folded an alias
# that still identified a body, and it is already published under an alias of its own. Covering it would require
# recording the aliases that each fingerprint folded and retiring their dependents transitively.
_ABSENT_ALIASES: set[str] = set()


# The value of fold_named with which @proxy and cres ask for the fingerprint that they hash into an alias. The walk
# folds the same values as with fold_named. _canon_value also returns the text of _identity_text for a value that it
# otherwise raises for. It does so wherever the walk meets the value: in a global, a closure variable, a default or a
# tuple, of the function or of a function that it calls. A struct, a kernel or a derive compiles without a cache when
# its function reads such a value in one of these places, so its fingerprint needs no text for the value. A function
# behind an alias is cached under the alias, so two functions that differ only in such a value need two aliases.
_FOLD_NAMED_FOR_ALIAS = "alias"


def _parameters(code: CodeType) -> tuple[str, ...]:
    """Return the names of the parameters of the code ``code`` in their order."""
    count = (code.co_argcount + code.co_kwonlyargcount + bool(code.co_flags & CO_VARARGS)
             + bool(code.co_flags & CO_VARKEYWORDS))
    return code.co_varnames[:count]


def _parameter_names(func: FunctionType) -> str:
    """Return the names of the parameters of ``func`` in their order, as a text."""
    return "[" + ",".join(_parameters(func.__code__)) + "]"


def _defined_in_supplied_package(func: FunctionType) -> bool:
    """Return whether the module of ``func`` belongs to NumPy, numba, numbox or the standard library."""
    home = func.__module__
    return type(home) is str and _in_supplied_package(home)


# repr raises ValueError for an int of more decimal digits than sys.get_int_max_str_digits() allows. A process can set
# that limit as low as 640 digits, and an int of at most 2048 bits has at most 617. _canon_value writes a larger int
# with hex, which has no limit, so that the text of an int does not depend on the limit of the process.
_MAX_REPR_INT_BITS = 2048


# This variable holds the enum classes that the walk for one alias has met, in the order of the walk. Its value is None
# outside such a walk. The text of an enum class holds the qualified name of the class and its members, so two classes
# with one name and the same members have one text. numba can compile two such classes as two types: it compiles
# ``K.A is FIXED.A`` to a comparison if ``K`` and ``FIXED`` hold one class, and to ``False`` if they hold two. Two
# bodies that differ only in which of two such classes a variable holds then have one alias and different code. The
# code is not always different: numba compiles a member of an IntFlag or a StrEnum that a variable holds as an integer
# or a string. The list holds the classes of every kind of enum. Therefore numbox also reports such a pair of bodies.
#
# _canon_value appends each enum class that it meets to this list, and numbox.core.proxy.proxy._body_fingerprint adds
# the list to the values that @proxy and cres compare between two bodies with one alias. A context variable holds the
# list, because the list belongs to one walk in one thread, and the walk reaches _canon_value through most functions
# of this module. _canon_value records a class only in a call for an alias. A walk of another kind can run inside the
# walk for an alias: the walk reads a module attribute, the read can import a module, and the module can compute a
# fingerprint or a digest while it is imported. Such a walk runs once in a process, so its classes would be in the
# list of the first registration of a body and missing from the list of the second.
#
# The list follows the walk, and the walk takes the elements of a dict or a set in the order of their iteration. An
# equal dict or set with another order of iteration therefore gives another list, and numbox then reports one body
# that is registered twice as two bodies. A text that _container_text takes from its record adds no class to the list.
# _container_text therefore does not record a container in which the walk met an enum class, and the list holds the
# classes of such a container once for each place that holds it.
#
# The list also holds each array whose address numba compiles (see _read_by_address). The text of an array holds the
# values of the array and no address, so two such arrays with equal values have one text. Two bodies that differ only
# in which of the two arrays a variable holds then have one alias, and each body reads the array that it holds.
# _canon_value appends such an array as it appends an enum class, and everything above holds for the array too. numba
# compiles the same code for two bodies that read only the shape of two such arrays. The walk cannot distinguish the
# two cases, so numbox reports such a pair of bodies too.
_ENUM_CLASSES_MET: contextvars.ContextVar = contextvars.ContextVar("numbox_enum_classes_met", default=None)


class _Path(set):
    """A ``_Path`` is the set of the ids of the functions that one walk of ``_canon_value`` is inside.

    ``_fingerprint_function`` makes a new ``_Path`` each time that the walk enters a function, and so detects a
    function that reaches itself. ``texts`` is the record of the container texts that the walk has computed with this
    ``_Path`` (see ``_container_text``). A walk that enters one function twice makes two ``_Path`` objects, and each has
    a record of its own. The record maps the id of a container and the mode of the walk to the text of the container
    and to the container itself. The record holds the container, so Python cannot give the id of the container to
    another object while the walk uses the record.
    """

    def __init__(self, ids: Iterable[int] = ()) -> None:
        super().__init__(ids)
        self.texts = {}


# A walk writes sha256(<hash>) for a container whose text is longer than sha256(<hash>). This is that length.
_HASHED_LENGTH = len("sha256()") + 2 * hashlib.sha256().digest_size


def _container_text(value: Any, seen: set[int], fold_named: bool | str) -> str:
    """Return the text of a tuple, a list, a set, a frozen set or a dict, for ``_canon_value``.

    The text of a container holds the text of each value in it. A program can build values that share a container, and
    the content of a shared container would be written once for each path to it. Forty tuples, each of which holds the
    one before it twice, have 2**40 paths to the first. The function therefore returns ``sha256(<hash>)``, with the
    SHA-256 of the text, for a text that is longer than ``sha256(<hash>)``, which has 72 characters. It returns a
    shorter text unchanged, so a value that holds no long container has the text that it had without the rule.

    The function applies the rule at every place that holds the container, including the first place. The text of a
    container therefore depends on the content of the container, on the mode of the walk and on the functions that the
    walk is inside. It does not depend on the order of the walk, or on whether two places hold one object or two equal
    objects.

    ``seen`` carries the record of the texts that the walk has computed with it (see :class:`_Path`). The function
    returns the recorded text of a container that the walk meets again in the same mode. ``_fingerprint_function``
    makes a new ``_Path``, with an empty record, each time that the walk enters a function. Each time that the walk
    enters a function, it therefore computes the text of a container once for each mode, however many containers share
    the container. A caller that passes a plain set starts a walk, and the function starts a record for it.

    The record only avoids the second computation. The container, the mode and the functions that the walk is inside are
    the same at both places, so the walk would compute the recorded text again. The exception is a container whose
    content changes between the two places. The walk can run code of the program, such as the ``__getattr__`` of a
    module. If such code changes the container or a value that the container holds, the function still returns the
    text that it computed at the first place.

    Each entry into a function starts a record of its own, because the result for a container can depend on the
    functions that the walk is inside. ``_fingerprint_function`` writes ``recursive(<name>)`` for such a function. Data
    on a module can also have a text inside a function and none outside it, and ``_fingerprint_module_attrs`` then
    raises in one place and leaves the data out in the other.

    The record holds no function, no enum class and no enum member. The walk enters a function each time that it meets
    the function, and each entry computes the containers that the function reads again. A tuple that holds one function
    twice, where that function reads the next such tuple, therefore doubles the time with each level. The walk also
    computes the text of an enum class, with the values of its members, each time that it meets the class.

    The function does not record a container in which the walk for an alias met an enum class or an enum member. The
    class can be in the container, in a container inside it, or among the values that a function inside it reads. The
    walk appends each such class to a list, and numbox compares the lists of two bodies with one alias pair by pair
    (see ``_ENUM_CLASSES_MET``). A text from the record would add no class for its place. The walk therefore computes
    such a container once for each place that holds it. The walk for an alias appends an array whose address numba
    compiles to the same list, so the function does not record a container in which the walk met such an array either.
    """
    if not isinstance(seen, _Path):
        seen = _Path(seen)
    key = (id(value), fold_named)
    if key in seen.texts:
        return seen.texts[key][0]
    met = _ENUM_CLASSES_MET.get()
    classes_before = 0 if met is None else len(met)
    if isinstance(value, (tuple, list)):
        text = f"{_sequence_name(value)}[" + ",".join(_canon_value(v, seen, fold_named) for v in value) + "]"
    elif isinstance(value, (set, frozenset)):
        text = f"{type(value).__name__}[" + ",".join(sorted(_canon_value(v, seen, fold_named) for v in value)) + "]"
    else:
        items = sorted((_canon_value(k, seen, fold_named), _canon_value(v, seen, fold_named)) for k, v in value.items())
        text = "dict[" + ",".join(f"{k}:{v}" for k, v in items) + "]"
    if len(text) > _HASHED_LENGTH:
        # A qualified name can hold a character that UTF-8 does not encode, so the hash is taken with surrogatepass.
        text = f"sha256({hashlib.sha256(text.encode('utf-8', 'surrogatepass')).hexdigest()})"
    if met is None or len(met) == classes_before:
        seen.texts[key] = (text, value)
    return text


def _sequence_name(value: Any) -> str:
    """Return the name of the type of a tuple or a list, with the names of the fields of a named tuple.

    numba compiles a read of a field, as in ``cfg.a``, to a read of the element at the position of the field. Two
    named tuples with the same elements therefore compile to different code if their classes have the same name and
    a different order of the fields.
    """
    fields = getattr(type(value), "_fields", None)
    if isinstance(fields, tuple) and all(type(field) is str for field in fields):
        return f"{type(value).__name__}({','.join(fields)})"
    return type(value).__name__


# The NaN that float("nan") returns has these bits. math.nan and numpy.nan have the same bits.
_FLOAT_NAN_BITS = bytes.fromhex("7ff8000000000000")


def _nan_bits(value: Any) -> str:
    """Return the bits of a float or a complex as a part of its text, if it holds a NaN other than ``float("nan")``.

    ``repr`` writes every NaN as ``nan``. A NaN has a sign and a payload, and numba compiles both into the code. The
    text of a value that holds a NaN is therefore its ``repr`` and this part, which holds the eight bytes of a float
    or the sixteen bytes of a complex. The part is empty for a value whose only NaNs have the bits of ``float("nan")``,
    so the text of that NaN is ``nan``. It is also empty for a value without a NaN and for a value of any other type.

    The function finds the type from ``type(value)``, not from the ``__class__`` that an instance reports. It reads the
    value with the methods of the base type, so it runs no code of a class that inherits from ``float`` or ``complex``.
    """
    own = type(value)
    if issubclass(own, float):
        parts = (float.__float__(value),)
    elif issubclass(own, complex):
        parts = (complex.real.__get__(value), complex.imag.__get__(value))
    else:
        return ""
    packed = [struct.pack(">d", part) for part in parts]
    if any(part != part and bits != _FLOAT_NAN_BITS for part, bits in zip(parts, packed)):
        return ";bits=" + b"".join(packed).hex()
    return ""


def _member_content(member: enum.Enum) -> str:
    """Return the part of the text of an enum member that holds the number or the string that the member is.

    A member of an ``IntEnum``, an ``IntFlag``, a ``StrEnum`` or another enum class that inherits from ``int``,
    ``float``, ``complex``, ``str`` or ``bytes`` is also a value of that type. numba compiles a member of an ``IntEnum``
    by its ``value``. It compiles a member of a ``StrEnum``, or of an enum class that inherits from ``float``, as the
    string or the number that the member is. On Python 3.11 and later it does the same for a member of an ``IntFlag``.
    A class can store a ``value`` in ``__new__`` that differs from that number or string, so the text of a member
    holds both. The part is empty for a member of any other enum class.

    The function does not use the ``repr`` of the member, because the class can replace it. A class with
    ``enum.global_enum``, for example, writes a member as its module and its name. The function calls ``hex`` for an
    int and the ``__repr__`` of the base type for any other value. Neither call runs code of the class, and ``hex``
    has no limit on the length of an int. The part also holds the bits of a NaN, as ``_nan_bits`` describes.
    """
    own = type(member)
    for base in (int, float, complex, str, bytes):
        if issubclass(own, base):
            content = hex(member) if base is int else base.__repr__(member) + _nan_bits(member)
            return f";{base.__name__}={content}"
    return ""


def _strides_text(array: np.ndarray) -> str:
    """Return the strides of an array as a part of its text, unless they are the strides of C order.

    numba compiles the strides and the memory order of an array that a function reads in a global. The text of an
    array therefore holds the strides beside the dtype, the shape and the hash of the values.

    The part is empty if the stride of the last dimension is the size of an element, and the stride of every other
    dimension is the stride of the next dimension times the length of the next dimension. A C-ordered array that
    NumPy creates has those strides, unless it has no elements. A Fortran-ordered array, a slice with a step and a
    view with a dimension that NumPy added, such as ``v[None, :]``, can have other strides. An array without elements
    can also have other strides.
    """
    usual, step = [], array.itemsize
    for length in reversed(array.shape):
        usual.append(step)
        step *= length
    if array.strides == tuple(reversed(usual)):
        return ""
    return f";strides={array.strides}"


# numba writes the values of an array that a function reads in a global into the code if the array is C- or
# Fortran-contiguous and has at most this many bytes. The number is size_limit in BaseContext.make_constant_array, in
# numba/core/base.py.
_FROZEN_ARRAY_BYTES = 10**6


def _read_by_address(array: np.ndarray) -> bool:
    """Return whether numba compiles the address of ``array`` into a function that reads the array in a global.

    numba writes the values of an array into the code if the array is C- or Fortran-contiguous and has at most
    ``_FROZEN_ARRAY_BYTES`` bytes. A function that reads any other array holds the address of the array, and it reads
    the values that the array holds when the function runs. The text of an array holds no address, because a
    fingerprint must be the same in every process. numba does not cache a function that holds such an address. Two
    functions of one process that read two such arrays with equal values have one text and are two functions, so
    numbox compares such arrays between two bodies with one alias (see ``_ENUM_CLASSES_MET``).
    """
    return array.nbytes > _FROZEN_ARRAY_BYTES or not (array.flags.c_contiguous or array.flags.f_contiguous)


def _canon_value(value: Any, seen: set[int], fold_named: bool | str = False) -> str:
    if fold_named == _FOLD_NAMED_FOR_ALIAS and isinstance(value, (enum.EnumMeta, enum.Enum)):
        # The class is recorded here, before any text is returned: the next test returns the text of a member that is
        # also a number or a string.
        met = _ENUM_CLASSES_MET.get()
        if met is not None:
            met.append(value if isinstance(value, enum.EnumMeta) else type(value))
    if isinstance(value, enum.Enum):
        content = _member_content(value)
        if content:
            # A member that is also a number or a string. The tests for a number and for a string below would write it
            # by its repr, or by hex alone if it is a long int. Its text has the form of the text of any other member,
            # with the number or the string added. The name and the value are read as attributes of the member. A
            # class can define either as a property, and an error that such a property raises is not caught.
            member = f"{type(value).__qualname__}.{value.name}={_canon_value(value.value, seen, fold_named)}"
            return f"enummember({member}{content})"
    if isinstance(value, int) and value.bit_length() > _MAX_REPR_INT_BITS:
        return hex(value)
    if value is None or isinstance(value, (bool, int, float, complex, str, bytes)):
        # repr writes every NaN as nan, so the text of a float or a complex with a NaN also holds its bits.
        return repr(value) + _nan_bits(value)
    if isinstance(value, np.generic):
        return f"npscalar({_dtype_key(value.dtype)};{value.tobytes().hex()})"
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise _Unfingerprintable(f"object-dtype ndarray {value.dtype.str}")
        data = np.ascontiguousarray(value)
        try:
            raw = hashlib.sha256(data.tobytes()).hexdigest()
        except (ValueError, TypeError) as e:
            raise _Unfingerprintable(f"unhashable ndarray {value.dtype.str}") from e
        if fold_named == _FOLD_NAMED_FOR_ALIAS and _read_by_address(value):
            # The text below holds no address, so the array is recorded for the comparison of two bodies with one
            # alias, as an enum class is.
            met = _ENUM_CLASSES_MET.get()
            if met is not None:
                met.append(value)
        return f"ndarray({_dtype_key(data.dtype)};{value.shape};{raw}{_strides_text(value)})"
    if isinstance(value, np.dtype):
        # A dtype object, as DT in np.zeros(n, dtype=DT). numba compiles in the type that it stands for, and _dtype_key
        # keeps the layout of a structured dtype. A module attribute that holds one gets the same text.
        return f"npdtype({_dtype_key(value)})"
    if isinstance(value, (tuple, list, set, frozenset, dict)):
        return _container_text(value, seen, fold_named)
    if isinstance(value, enum.EnumMeta):
        # An enum class, as Color in Color.RED.value. numba compiles in the value of the member that the code names,
        # so the text holds the name and the value of each member. The members are sorted by name, because their order
        # in the class does not affect the compiled code. The text has no module, so a class of the main script has
        # the same text in a worker process. The text does not identify the class: two classes with one qualified name
        # and the same members have one text. The comment on _ENUM_CLASSES_MET describes how @proxy and cres tell
        # them apart.
        members = ",".join(f"{name}={_canon_value(member.value, seen, fold_named)}"
                           for name, member in sorted(value.__members__.items()))
        return f"enumclass({value.__qualname__};{members})"
    if isinstance(value, enum.Enum):
        # A member of an enum that is neither a number nor a string. A test above returns the text of any other
        # member.
        return f"enummember({type(value).__qualname__}.{value.name}={_canon_value(value.value, seen, fold_named)})"
    if isinstance(value, ModuleType):
        # A spawn worker imports the main script as __mp_main__. The text names the script __main__ there too, so a
        # function that reads its own module as a value has one text in the program and in its workers.
        return f"module({_main_script_name(value.__name__)})"
    if isinstance(value, Dispatcher):
        proxy_alias = getattr(value, "_numbox_proxy_alias", None)
        if proxy_alias is not None and proxy_alias not in _ABSENT_ALIASES:
            # A @proxy function: its alias is a hash of the body's fingerprint, the signature and the jit options, so it
            # identifies all three. A walk of the function's wrapper would reach the @intrinsic that the wrapper calls,
            # which has no fingerprint. A retired alias identifies nothing, so the function falls through to that walk.
            return f"proxy({proxy_alias})"
        topts = _canon_value(dict(getattr(value, "targetoptions", {}) or {}), seen)
        declared = _declared_types_text(value) if fold_named else ""
        return f"dispatcher({_fingerprint_function(value.py_func, seen, fold_named)};{topts}{declared})"
    if isinstance(value, DUFunc):
        # A @vectorize function: numba links its compiled loop and compiles in the globals and closure values of the
        # scalar body, so the text folds that body with the options it compiles under.
        wrapped = getattr(value, "__wrapped__", None)
        topts = _canon_value(dict(getattr(value, "targetoptions", {}) or {}), seen)
        body = _fingerprint_function(wrapped, seen, fold_named) if isinstance(wrapped, FunctionType) else _safe_repr(wrapped)
        declared = _declared_types_text(value) if fold_named else ""
        return f"dufunc({body};{topts}{declared})"
    if isinstance(value, FunctionType):
        # A plain Python function. If numba compiles calls of it through an @overload, the text folds the Python
        # function, not the overload's implementation, so an edit to the implementation leaves the text unchanged.
        # The text holds the options that @register_jitable was given, because numba compiles the function with them.
        return f"function({_fingerprint_function(value, seen, fold_named)}{_jitable_text(value) or ''})"
    if isinstance(value, ExternalFunction):
        # numba's own key for this type, the symbol and the signature. Both are strings and types, so the text is the
        # same in the next process, and it separates two bindings that a factory made for different C symbols.
        return f"externalfunction({value.symbol};{value.sig})"
    if isinstance(value, CompileResultWAP):
        # A first-class function value. numbox tags the two kinds that it creates, cres values and the .as_func of a
        # @proxy function, with what identifies them across processes. The wrapper itself holds only an address and a
        # mangled name with a per-process counter. A value built with numba directly has no tag and falls through to
        # the raise of _Unfingerprintable at the end of the function.
        proxy_alias = getattr(value, "_numbox_proxy_alias", None)
        if proxy_alias is not None and proxy_alias not in _ABSENT_ALIASES:
            return f"proxyfunc({proxy_alias})"
        py_func = getattr(value, "_numbox_py_func", None)
        if py_func is not None:
            # numba compiled the function for one signature, with the options and the locals of the dispatcher that
            # cres keeps on the wrapper. Each of them changes the code, so the text holds all three.
            compiled = getattr(value, "_numbox_dispatcher", None)
            topts = _canon_value(dict(getattr(compiled, "targetoptions", {}) or {}), seen)
            declared = _declared_locals_text(compiled) + _pipeline_text(compiled) if fold_named else ""
            body = _fingerprint_function(py_func, seen, fold_named)
            return f"cresfunc({body};{value.cres.signature};{topts}{declared})"
    if isinstance(value, ctypes._CFuncPtr):
        return f"cfuncptr({_ctypes_func_key(value)})"
    # Any other value has no fingerprint, among them a builtin function, a ufunc, a numba type, a class that is not an
    # enum, an @intrinsic and a CompileResultWAP that numbox did not tag. numba compiles a call of an @intrinsic with
    # the code that its definition function generates, which can read any object through a module, so no text
    # describes it fully. For an alias, some of these values get a text. They are the values that every process
    # identifies by a name or by a type.
    if fold_named == _FOLD_NAMED_FOR_ALIAS:
        identity = _identity_text(value)
        if identity is not None:
            return identity
    raise _Unfingerprintable(type(value).__name__)


# The type of a NumPy function that is not a ufunc, such as numpy.sum. NumPy 1.25 and later define a type for such a
# function. An earlier NumPy defines it as a plain Python function, and this name is then the function type.
_ARRAY_FUNCTION_TYPE = type(np.sum)

# The type of a function that NumPy compiles with Cython, such as numpy.random.default_rng or numpy.random.seed. Cython
# defines the type in a module that is named after the version of Cython, so the type is read from such a function.
# If a program has replaced numpy.random.default_rng before numbox is imported, this name holds another type, and the
# walk has no text for a function that NumPy compiles with Cython.
_CYTHON_FUNCTION_TYPE = type(np.random.default_rng)

# These are the top-level packages whose functions and classes numba compiles from an implementation that numba or
# numbox supplies. numba does not compile the value's own body. numba discards a cache index that another version of
# numba wrote. numbox's version is part of the key of every entry that numbox caches. An entry that one implementation
# compiled is therefore never loaded for another. The standard library is another such package, and
# _in_supplied_package recognizes it by its location.
_SUPPLIED_PACKAGES = frozenset({"numpy", "numba", "numbox"})


def _standard_library_folders() -> frozenset[str]:
    """Return the directories that hold the top-level modules of the interpreter's standard library."""
    folders = set()
    for key in ("stdlib", "platstdlib"):
        root = sysconfig.get_path(key)
        if root:
            root = os.path.normcase(os.path.realpath(root))
            folders.update((root, os.path.join(root, "lib-dynload")))
    return frozenset(folders)


_STANDARD_LIBRARY_FOLDERS = _standard_library_folders()


@lru_cache(maxsize=None)
def _is_standard_library_file(origin: str, top: str) -> bool:
    """Return whether ``origin`` is the file of the standard library's top-level module or package named ``top``."""
    folder, file_name = os.path.split(os.path.normcase(os.path.realpath(origin)))
    if file_name.partition(".")[0] == "__init__" and os.path.basename(folder) == os.path.normcase(top):
        folder = os.path.dirname(folder)
    return folder in _STANDARD_LIBRARY_FOLDERS


def _in_supplied_package(module_name: str) -> bool:
    """Return whether the module named ``module_name`` belongs to NumPy, numba, numbox or the standard library.

    Only the first part of the name is tested. It names the standard library if ``sys.stdlib_module_names`` lists it
    and the loaded module of that name is built in, frozen, or a file in the interpreter's standard-library directory.
    ``sys.stdlib_module_names`` lists the standard library without its test packages and without ``__main__``.

    The name alone is not enough, because a user's module can have the name of a standard-library module, such as
    ``code`` or ``statistics``. Python then loads the user's module under that name. Its file is in another directory,
    so it does not belong to the standard library, and numbox folds its functions by their content. A standard-library
    module that Python loads from another place does not belong either, as in an application that PyInstaller bundled.
    Its Python functions are then folded by their content as well.
    """
    top = module_name.partition(".")[0]
    if top in _SUPPLIED_PACKAGES:
        return True
    if top not in sys.stdlib_module_names:
        return False
    module = sys.modules.get(top)
    spec = vars(module).get("__spec__") if type(module) is ModuleType else None
    origin = spec.origin if type(spec) is ModuleSpec else None
    if type(origin) is not str:
        return False
    return origin in ("built-in", "frozen") or _is_standard_library_file(origin, top)


def _home_of(described: Any) -> Optional[str]:
    """Return the name of the module that is expected to hold ``described`` under the value's own name, or None.

    For a function or a class, that is its ``__module__``. A function of ``numpy.random`` or of ``random``, such as
    ``numpy.random.normal`` or ``random.gauss``, is a method bound to a generator object that the module creates. For
    such a method, that is the module of the class of that object, which is ``numpy.random.mtrand`` or ``random``. The
    same rule applies to a bound builtin method, which records no module itself. The class must have the metaclass
    ``type``, so the lookup runs no code of another metaclass. A ``__module__`` that is not exactly a ``str`` gives
    None.

    The function does not test that the module holds the value. ``_named_value_text`` tests that.
    """
    kind = type(described)
    home = None if kind is MethodType else getattr(described, "__module__", None)
    if home is None and (kind is MethodType or kind is BuiltinFunctionType):
        owner_class = type(described.__self__)
        if type(owner_class) is type:
            home = owner_class.__module__
    return home if type(home) is str else None


def _is_supplied(value: Any) -> bool:
    """Return whether ``value`` is a function or a class of NumPy, numba, numbox or the standard library.

    ``value`` qualifies if it meets two conditions. It is a plain Python function, a method bound to an object, a
    NumPy function that is not a ufunc, a function that NumPy compiles with Cython, or a class whose type is ``type``.
    ``_in_supplied_package`` accepts the module that ``_home_of`` returns for it. ``numpy.sum``, ``numpy.ones``,
    ``numpy.random.seed``, ``numpy.float32``, ``numba.carray``, ``heapq.nlargest``, ``random.gauss`` and ``float``
    qualify. numba compiles a call of such a value from an implementation that numba or numbox supplies, so the value's
    own body does not affect the compiled code. A function or a class of any other package does not qualify, and
    neither does a class with another metaclass, such as an enum.

    The tests are on the exact type, as in ``_named_value_text``.
    """
    kind = type(value)
    if (kind is not FunctionType and kind is not MethodType and kind is not _ARRAY_FUNCTION_TYPE
            and kind is not _CYTHON_FUNCTION_TYPE and kind is not type):
        return False
    home = _home_of(value)
    return home is not None and _in_supplied_package(home)


def _named_value_text(value: Any) -> Optional[str]:
    """Return the text that names a function or a class by its module and name, or None.

    numba compiles a call of a NumPy ufunc, a builtin function, or a function or class that ``_is_supplied`` accepts by
    the value's identity, and the module and the name identify the value in every process. A ufunc has a name if NumPy
    holds it under the ufunc's own name, such as ``numpy.sin``. Any other value has one if the module that
    ``_home_of`` returns for it holds it under the value's own name, such as ``math.sqrt``, ``len``, ``numpy.sum``,
    ``numpy.float32`` or ``numpy.random.normal``. The lookup reads the module's ``__dict__`` and compares by identity.
    A ufunc that the user built, a method of an object that the user created, and a value that was replaced in its
    module therefore have no name, and neither has a value of any other type. The tests are on the exact type, so the
    lookup reads no ``__name__`` from an object that only reports one of these types as its ``__class__``, and a
    ``__module__`` of a subclass of ``str`` is not hashed. The lookup likewise accepts only an entry of
    ``sys.modules`` whose type is exactly the module type. A module that ``importlib.util.LazyLoader`` has not loaded
    yet has another type, and reading its ``__dict__`` would run the module.

    A numba dispatcher is named after its Python function, and an ``@intrinsic`` after its definition function, by the
    same rule. ``_is_supplied`` must accept that function, and the module must hold the dispatcher or the intrinsic
    under the function's name, as ``numbox.utils.lowlevel`` holds ``array_data_p`` and ``numbox.utils.clock`` holds
    ``monotonic_ns``. ``_fingerprint_module_attrs`` uses that name only for a dispatcher that has no fingerprint and for
    an intrinsic, which never has one.
    """
    if type(value) is np.ufunc:
        if vars(np).get(value.__name__) is value:
            return f"ufunc(numpy.{value.__name__})"
        return None
    if isinstance(value, Dispatcher):
        described = value.py_func
    elif isinstance(value, _Intrinsic):
        described = getattr(value, "_defn", None)
    else:
        described = value
    if type(described) is BuiltinFunctionType:
        tag = "builtin"
    elif _is_supplied(described):
        tag = "class" if type(described) is type else "named"
    else:
        return None
    home, name = _home_of(described), getattr(described, "__name__", None)
    if home is None or type(name) is not str:
        return None
    module = sys.modules.get(home)
    if type(module) is ModuleType and vars(module).get(name) is value:
        return f"{tag}({home}.{name})"
    return None


def _is_held_by_its_own_package(holder: Any, value: Any) -> bool:
    """Return whether the module named ``holder`` belongs to the top-level package of ``value``.

    ``value`` is a function, a class, a dispatcher or an ``@intrinsic`` that ``_named_value_text`` names, or the name of
    a module. A package holds its own functions, classes and submodules in the same way in every process that imports
    it, unless a program assigns to one of its names. ``numpy.add``, ``numpy.sum``, ``numpy.strings.add``,
    ``math.sqrt`` and ``numpy.linalg`` are such attributes. ``_fingerprint_module_attrs`` decides from this test, and
    from how the code reads the attribute, whether the attribute adds anything to a fingerprint. Its docstring gives
    the rule. The top-level package is the part of a dotted name before the first dot, so ``numpy_extras.ops`` is not a
    module of ``numpy``.
    """
    if type(value) is str:
        home = value
    elif type(value) is np.ufunc:
        home = "numpy"
    else:
        # numba copies the module and the name of an @intrinsic's definition function onto the intrinsic, so _home_of
        # reads them from the intrinsic itself.
        home = _home_of(value.py_func if isinstance(value, Dispatcher) else value)
    return type(holder) is str and home is not None and holder.partition(".")[0] == home.partition(".")[0]


def _process_stable(described: Any) -> Any:
    """Return ``described``, a numba type or a numba signature, or raise ``_Unfingerprintable`` for an unstable text.

    numba's text for some types names an object of the process by its address. The type of a jitclass instance, a
    deferred type and a type that holds a dispatcher are such types. ``_type_identity`` hashes that text, so no other
    process computes the same digest. Code named after such a digest would compile in every process and leave new
    cache files each time. The caller therefore gets no fingerprint and compiles without a cache.
    """
    if _ADDRESS.search(str(described)):
        raise _Unfingerprintable(f"{described} names an object by its address")
    return described


def _held_type_text(value: Any) -> str:
    """Return the text for a numba type or a NumPy dtype object that a module attribute holds.

    numba compiles such a value in as the type that it stands for, as in ``helpers.T(x)`` or
    ``np.empty(n, helpers.DT)``. The text of a numba type holds the digest that ``_type_identity`` returns for it. The
    text of a dtype object holds the text that ``_dtype_key`` returns for it.
    """
    if isinstance(value, np.dtype):
        return f"npdtype({_dtype_key(value)})"
    return f"numbatype({_type_identity(_process_stable(value))[0]})"


def _identity_text(value: Any) -> Optional[str]:
    """Return the text for a value that numba compiles by its identity and that every process identifies, or None.

    A numba type gets the text of ``_held_type_text``. A builtin function, a NumPy ufunc, a function or a class of
    NumPy, numba, numbox or the standard library, and an ``@intrinsic`` of numba or numbox get the name that
    ``_named_value_text`` gives them, such as ``builtin(math.sin)``. ``_fingerprint_module_attrs`` folds the same
    texts for such a value that a module attribute holds. The result is None for a numba type that names an object of
    the process by its address, for a value without a name, and for any other value.
    """
    if isinstance(value, Type):
        try:
            return _held_type_text(value)
        except _Unfingerprintable:
            return None
    return _named_value_text(value)


def _declared_types_text(value: Any) -> str:
    """Return the text for the types that a dispatcher or a ``@vectorize`` function was declared with, or ``""``.

    numba compiles a call of a dispatcher from the dispatcher's Python function, its options and the types of the
    arguments. Two declarations add types of their own, and both change the code of a caller without changing the Python
    function. The ``locals`` option gives a type to a local variable, and the text holds the type of each entry. numba
    matches an entry to a variable by name, so renaming the variable drops its declared type without a change to the
    bytecode. The text therefore also holds the names of the function's variables when it has ``locals``. A dispatcher
    that was declared with signatures compiles only those, and numba converts the arguments of a call to the types of
    the signature that fits best, so the text holds the signatures of such a dispatcher. A ``@vectorize`` function that
    was declared with signatures has only those loops, and the text holds NumPy's type string of each loop, such as
    ``d->f``. numba compiles the identity of a ``@vectorize`` function into a caller of its ``reduce``, which uses the
    identity as the initial value of the result. The text therefore holds the identity of a function that has one.
    A dispatcher can compile with a ``pipeline_class`` other than numba's default. The pipeline is code that determines
    what numba compiles. The text names the class and its module, and holds none of its code.

    A dispatcher or a ``@vectorize`` function that still compiles on demand has the signatures of the calls made so
    far. They differ from process to process, and a call always compiles for its own argument types, so the text
    holds none of them. The text then holds only the ``locals`` and the pipeline class of a dispatcher, or the
    identity of a ``@vectorize`` function. A function with none of them keeps the text that it had before numbox folded
    these declarations.

    Raises ``_Unfingerprintable`` for a declared type that ``_process_stable`` rejects, and for a pipeline that is not
    a class.
    """
    if isinstance(value, DUFunc):
        loops = ";loops=[" + ",".join(value.types) + "]" if getattr(value, "_frozen", False) else ""
        identity = getattr(value, "identity", None)
        return loops if identity is None else f"{loops};identity={identity!r}"
    return _declared_locals_text(value) + _pipeline_text(value) + _declared_signatures_text(value)


def _nested_code(code: CodeType, name: str) -> Optional[CodeType]:
    """Return the code of the function named ``name`` that the code defines at any depth, or None."""
    for const in code.co_consts:
        if isinstance(const, CodeType):
            found = const if const.co_name == name else _nested_code(const, name)
            if found is not None:
                return found
    return None


# The code of the @overload function that numba's register_jitable defines for each function that it registers. It is
# None if a later version of numba names that function differently. _jitable_text then returns None for every
# registered function.
_JITABLE_OVERLOAD_CODE = _nested_code(_numba_extending.register_jitable.__code__, "ov_wrap")
# The jit options that numba gives every @overload. The text of a function leaves them out.
_OVERLOAD_DEFAULTS = dict(getattr(_numba_extending, "_overload_default_jit_options", {}))


def _jitable_text(value: FunctionType) -> Optional[str]:
    """Return the text of the registration that numba holds for a plain Python function, or None if it has no text.

    numba compiles a call of a plain function through an ``@overload`` that is registered for the function.
    ``@register_jitable`` registers one whose implementation is the function itself, with jit options and an ``inline``
    setting. numba compiles the function with both. The text therefore holds the options that differ from numba's
    defaults. numba passes the options to ``jit``, so they can hold ``locals`` and a ``pipeline_class``. The text
    describes those two as the text of a dispatcher does: :func:`_locals_text` and :func:`_pipeline_class_text` write
    them. The text also holds the setting, unless the setting is ``"never"``. The text is empty for a function that
    ``@register_jitable`` registered without options. It is also empty for a function without a registration, because
    numba compiles no call of it.

    The function returns None if numba holds a registration of another kind for the function, or more than one. An
    ``@overload`` that the user wrote has an implementation of its own, and no text describes it. None is also the
    result for an option or a setting without a text. Examples are a function passed as the ``inline`` setting, a
    deferred type in ``locals`` and a pipeline that is not a class.
    """
    registered = [typ for key, typ in builtin_registry.globals if key is value]
    if not registered:
        return ""
    templates = [template for typ in registered for template in getattr(typ, "templates", (None,))]
    template = templates[0] if len(templates) == 1 else None
    wrapper = getattr(template, "_overload_func", None)
    if not isinstance(wrapper, FunctionType) or wrapper.__code__ is not _JITABLE_OVERLOAD_CODE:
        return None
    inline = template._inline.value
    # An option that is the default object itself is left out. An option that only equals the default stays in the text.
    given = {name: option for name, option in template._jit_options.items()
             if _OVERLOAD_DEFAULTS.get(name, _OVERLOAD_DEFAULTS) is not option}
    local_types, pipeline = given.pop("locals", None), given.pop("pipeline_class", None)
    try:
        options = f";jitable={_canon_value(given, set())}" if given else ""
        options += _locals_text(local_types, value) + _pipeline_class_text(pipeline)
    except _Unfingerprintable:
        return None
    if inline == "never":
        return options
    return f"{options};inline={inline}" if type(inline) is str else None


def _declared_locals_text(value: Any) -> str:
    """Return the text for the ``locals`` that a dispatcher was declared with, or ``""`` if it has none.

    :func:`_declared_types_text` describes the text. Raises ``_Unfingerprintable`` for a type that ``_process_stable``
    rejects.
    """
    return _locals_text(getattr(value, "locals", None), getattr(value, "py_func", None))


def _locals_text(local_types: Optional[dict], func: Optional[FunctionType]) -> str:
    """Return the text for the ``locals`` that numba compiles the Python function ``func`` with, or ``""`` for none.

    The text holds the type of each entry and the names of the variables of ``func``. Raises ``_Unfingerprintable``
    for a type that ``_process_stable`` rejects.
    """
    if not local_types:
        return ""
    # numba's SSA pass adds a name to the dispatcher's own locals for each variable that it renames when it compiles
    # the function: the variable's name, a dot and a number. The text omits those names, as the cache key does in
    # cache_key.py, so the text is the same before and after a compile.
    given = [name for name in sorted(local_types) if name.rpartition(".")[0] not in local_types]
    entries = (f"{name}:{_type_identity(_process_stable(local_types[name]))[0]}" for name in given)
    code = func.__code__
    return ";locals=[" + ",".join(entries) + "];variables=[" + ",".join(code.co_varnames + code.co_cellvars) + "]"


def _pipeline_text(value: Any) -> str:
    """Return the text for the pipeline class that a dispatcher compiles with, or ``""`` for numba's default.

    :func:`_declared_types_text` describes the text. Raises ``_Unfingerprintable`` for a pipeline that is not a class.
    """
    return _pipeline_class_text(getattr(getattr(value, "_compiler", None), "pipeline_class", None))


def _declared_signatures_text(value: Any) -> str:
    """Return the text for the signatures that a dispatcher was declared with, or ``""`` if it compiles on demand.

    :func:`_declared_types_text` describes the text. Raises ``_Unfingerprintable`` for a type that ``_process_stable``
    rejects.
    """
    if getattr(value, "_can_compile", True):
        return ""
    signatures = (_signature_identity(_process_stable(sig))[0] for sig in value.nopython_signatures)
    return ";signatures=[" + ",".join(signatures) + "]"


def _pipeline_class_text(pipeline: Any) -> str:
    """Return the text for a ``pipeline_class`` that numba compiles a function with, or ``""`` for numba's default.

    ``pipeline`` is None where no pipeline was given. The text names the class and its module. Two classes with one
    name in one module have one text. Raises ``_Unfingerprintable`` for a pipeline that is not a class, such as a
    ``functools.partial``.
    """
    if pipeline is None or pipeline is Compiler:
        return ""
    if not isinstance(pipeline, type):
        raise _Unfingerprintable("a pipeline that is not a class")
    return f";pipeline={_module_name(pipeline)}.{pipeline.__qualname__}"


def _declared_types_best_effort(value: Any) -> str:
    """Return the text of the types that a dispatcher or a ``@vectorize`` function was declared with, for the weaker
    fingerprint, or ``""``.

    numba compiles a call of such a function with those types, so the weaker fingerprint holds them, as the full
    fingerprint does with ``fold_named``. ``digest`` folds the text for a function that it hashes with the weaker
    fingerprint. The alias of a ``@proxy`` function already identifies its options, so the text is empty for such a
    function. A declaration without a text is left out, and the text keeps the others, as
    :func:`_declared_types_with_a_text` describes.
    """
    if not isinstance(value, (Dispatcher, DUFunc)):
        return ""
    proxy_alias = getattr(value, "_numbox_proxy_alias", None)
    if proxy_alias is not None and proxy_alias not in _ABSENT_ALIASES:
        return ""
    return _declared_types_with_a_text(value)[0]


def _declared_types_with_a_text(value: Any) -> tuple[str, bool]:
    """Return the text of each declaration of a dispatcher that has a text, and whether every declaration has one.

    :func:`_declared_types_text` raises if one of the ``locals``, the pipeline and the signatures has no text. The
    weaker fingerprint keeps the text of the others. A function that was declared with ``locals`` and with a pipeline
    that is not a class therefore keeps its ``locals``. Each declaration of a ``@vectorize`` function has a text.
    """
    if isinstance(value, DUFunc):
        return _declared_types_text(value), True
    texts, complete = [], True
    for declaration in (_declared_locals_text, _pipeline_text, _declared_signatures_text):
        try:
            texts.append(declaration(value))
        except _Unfingerprintable:
            complete = False
    return "".join(texts), complete


def _ctypes_func_key(value: Any) -> str:
    """Return the identity of a ctypes function pointer: its library's name, its symbol and its call shape.

    A pointer that is reached as an attribute of a loaded library carries the library and the symbol name, and both
    mean the same thing in the next process. The text holds the string with which the library was opened, not the file
    that the loader resolved. Two handles on one library, opened under a soname and under an absolute path, therefore
    give different texts. The difference can cause a recompile but never a wrong result; for a ``@proxy`` body, the
    cache guard discards a cached caller of the old alias when numba loads that caller.

    ``_Unfingerprintable`` is raised for a pointer without a library or a symbol name, because nothing else about it
    means the same thing in the next run. A pointer built from a raw address is the common case: two such pointers
    differ only in an address, which ASLR randomizes in each process. A prototype built over a library, as in
    ``proto(("floor", lib))``, and a Windows lookup by ordinal raise as well, because ctypes names neither. A text that
    held the address would differ in every process, which the fingerprint exists to prevent, so the function raises and
    the caller decides how to treat such a pointer. The call shape comes from :func:`_ctypes_call_shape`.
    """
    name = getattr(value, "__name__", None)
    objects = getattr(value, "_objects", None)
    lib = objects.get("0") if isinstance(objects, dict) else None
    # Only a library has _name. For a Python callback, _objects["0"] is its CThunkObject, which has none; folding None
    # would assign the same text to every callback with the same __name__.
    lib_name = getattr(lib, "_name", None)
    if name is None or not isinstance(lib_name, str) or not lib_name:
        raise _Unfingerprintable("ctypes function pointer with no library and symbol name")
    return f"{lib_name}:{name};{_ctypes_call_shape(value)}"


def _ctypes_call_shape(value: Any) -> str:
    """Return the call shape of a ctypes function pointer: its result type, argument types and calling convention.

    numba types and lowers a call through the pointer from these three, so two pointers that agree on the symbol or
    the address but differ in them describe two calls and compile to two bodies. Every part is a type name or a flag
    word, so the text means the same thing in the next process. :func:`_ctypes_func_key` folds it with the symbol.
    :func:`_opaque_values_match` compares it, with the address, for a pointer that has no process-stable identity, to
    determine whether the same address is called in the same way. An unset ``argtypes`` gives ``<unset>`` and an empty
    one gives an empty list, because numba rejects a call through the first and accepts a call through the second. The
    flags are folded because numba selects the calling convention from them on Windows. A symbol reached through
    ``CDLL`` and the same symbol reached through ``WinDLL`` describe two different calls, and an alias shared by both
    would pair a caller with a body compiled for the wrong convention.
    """
    restype = getattr(getattr(value, "restype", None), "__name__", None)
    argtypes = getattr(value, "argtypes", None)
    args = "<unset>" if argtypes is None else ",".join(getattr(a, "__name__", "?") for a in argtypes)
    return f"{restype}({args});flags={getattr(type(value), '_flags_', None)}"


def _parameters_text(code: CodeType) -> str:
    """Return the text of the parameters of the code ``code``: their names, the positional-only count and each cell.

    The names and the number of positional-only parameters determine how a call by keyword binds the arguments.
    ``def pick(a, b): return a - b`` and ``def pick(b, a): return b - a`` have the same bytecode, and ``pick(a=2, b=3)``
    returns -1 with the first and 1 with the second. A parameter that nested code reads is a cell variable. Python 3.10
    fills such a cell from the argument of the same name when a call starts, so the bytecode does not show which
    argument fills each cell. Two codegen functions that read ``a`` and ``b`` of an intrinsic's definition therefore
    have the same bytecode on 3.10, and so do the two definitions. The text maps each such cell, by its index in
    ``co_cellvars``, to the position of its argument. A local variable that is not a parameter is not named in the text.
    """
    names = _parameters(code)
    cells = code.co_cellvars
    filled = ",".join(f"{cells.index(name)}:{position}" for position, name in enumerate(names) if name in cells)
    return f"params={','.join(names)};posonly={code.co_posonlyargcount};cells={filled};"


def _fingerprint_codeobj(code: CodeType, seen: set[int]) -> str:
    # co_consts holds the docstring as well, so an edit to the docstring alone changes the fingerprint.
    consts = ",".join(
        _fingerprint_codeobj(c, seen) if isinstance(c, CodeType) else _canon_value(c, seen)
        for c in code.co_consts
    )
    return (
        f"code({code.co_code.hex()};flags={code.co_flags};argc={code.co_argcount};"
        f"kwonly={code.co_kwonlyargcount};names={','.join(code.co_names)};{_parameters_text(code)}"
        f"consts=[{consts}])"
    )


def _referenced_global_names(code: CodeType) -> set[str]:
    names = set(code.co_names)
    for c in code.co_consts:
        if isinstance(c, CodeType):
            names |= _referenced_global_names(c)
    return names


# The opcodes that read, write or delete a name in the global namespace. An attribute access (LOAD_ATTR, LOAD_METHOD,
# STORE_ATTR) and an import use other opcodes, although their names are in co_names too.
_GLOBAL_NAME_OPS = frozenset({
    "LOAD_GLOBAL", "STORE_GLOBAL", "DELETE_GLOBAL",
    "LOAD_NAME", "STORE_NAME", "DELETE_NAME",
})


def _loaded_global_names(code: CodeType) -> set[str]:
    """Return the names that ``code`` and its nested code objects read, write or delete in the global namespace.

    The names come from the opcodes, which tell a ``LOAD_GLOBAL c1`` from a ``LOAD_ATTR c1``. ``co_names``, which
    :func:`_referenced_global_names` reads, also holds attribute names: ``a.c1`` and ``cfg.SCALE`` put ``c1`` and
    ``SCALE`` in ``co_names`` through ``LOAD_ATTR``, though neither is a global. A caller that folded the values of the
    globals named in ``co_names`` would fold a module global that only shares its name with a record field or an
    attribute. That would change the fingerprint when only that global changes or, if the value has no fingerprint,
    make the fingerprint fail; the work builder would then compile the derive without a cache. Module attributes such as
    ``cfg.SCALE`` are still folded, through the full ``co_names``, and ``cfg`` itself is a global here.
    """
    names: set[str] = set()
    for instr in dis.get_instructions(code):
        if instr.opname in _GLOBAL_NAME_OPS and isinstance(instr.argval, str):
            names.add(instr.argval)
    for c in code.co_consts:
        if isinstance(c, CodeType):
            names |= _loaded_global_names(c)
    return names


def _attribute_names(code: CodeType) -> set[str]:
    """Return the names that ``code`` and its nested code objects use in another way than as a global.

    ``cfg.SCALE`` and ``m.config`` give ``SCALE`` and ``config``. The names come from the opcodes that take a name and
    that :func:`_loaded_global_names` does not count: an attribute that the code reads, stores or deletes, and an
    import. A name that the code only loads as a global, such as ``np`` in ``np.sqrt(x)``, is not in the result. The
    code reads no attribute of that name on any object.
    """
    names: set[str] = set()
    for instr in dis.get_instructions(code):
        if instr.opcode in dis.hasname and instr.opname not in _GLOBAL_NAME_OPS and isinstance(instr.argval, str):
            names.add(instr.argval)
    for c in code.co_consts:
        if isinstance(c, CodeType):
            names |= _attribute_names(c)
    return names


def _read_through_builtins(func: FunctionType, names: Iterable[str]) -> dict[str, Any]:
    """Return what the ``builtins`` module holds under each of ``names`` that the globals of ``func`` do not hold.

    ``names`` are names that the code of ``func`` loads as globals. numba reads such a name in the function's globals
    and, if they do not hold it, on the ``builtins`` module (``numba.core.interpreter.Interpreter.get_global_value``).
    ``abs`` in ``abs(x)`` is such a name in a module that defines no ``abs``.
    """
    held = vars(builtins)
    return {name: held[name] for name in names if name not in func.__globals__ and name in held}


def _attribute_paths(code: CodeType) -> set[str]:
    """Return the dotted paths that ``code`` and its nested code objects read on a global or a closure variable.

    ``pkg.sub.SCALE * x`` gives ``pkg.sub`` and ``pkg.sub.SCALE``, and ``helpers.op(x)`` gives ``helpers.op``. The
    paths come from the opcodes: the load of a global or of a closure variable, and the attribute loads that follow
    it directly. An attribute that the code reads in another way is not in the result, for example one that it reads
    after it has stored the module in a local variable.
    """
    paths: set[str] = set()
    path = None
    for instr in dis.get_instructions(code):
        if instr.opname in ("LOAD_GLOBAL", "LOAD_NAME", "LOAD_DEREF") and isinstance(instr.argval, str):
            path = instr.argval
        elif instr.opname in ("LOAD_ATTR", "LOAD_METHOD") and path is not None and isinstance(instr.argval, str):
            path = f"{path}.{instr.argval}"
            paths.add(path)
        elif instr.opname != "EXTENDED_ARG":
            path = None
    for c in code.co_consts:
        if isinstance(c, CodeType):
            paths |= _attribute_paths(c)
    return paths


def _has_module_getattr(module: ModuleType) -> bool:
    """Return whether ``module`` or its class defines a ``__getattr__`` (PEP 562)."""
    return "__getattr__" in getattr(module, "__dict__", {}) or hasattr(type(module), "__getattr__")


def _direct_module_reads(namespace: dict, paths: Sequence[str]) -> dict[int, dict[str, Any]]:
    """Return what code reads directly on each module, as in ``helpers.K`` or ``pkg.sub.SCALE``.

    ``namespace`` maps the names of the code's variables to their values, and ``paths`` holds the dotted paths that
    the code reads, as :func:`_attribute_paths` returns them. The result maps the ``id`` of each module on one of the
    paths to the attributes that the code reads on it, with their values. numba compiles the value of such an attribute
    into the code. An attribute name that the code uses only on another object is not in the result.

    A module that has a module-level ``__getattr__`` (PEP 562) can provide an attribute that it does not hold, and some
    such modules store the attribute in the module at the first access. What the module holds then depends on what the
    process has run so far, for example on whether numba compiled a function that reads the attribute or loaded that
    function from its cache. This function therefore reads each attribute of such a module as numba does when it
    compiles the code: from the module if the module holds it, and with ``getattr`` otherwise, which runs the
    ``__getattr__``. It does so only for the paths that the code reads. ``co_names`` also holds the names of attributes
    that the code reads on other objects, and a ``__getattr__`` called with such a name can import a submodule or emit
    a deprecation warning, as numpy's does. A path whose ``__getattr__`` raises ends there, and so does a path that
    names an attribute that a module without a ``__getattr__`` does not hold.
    """
    reads: dict[int, dict[str, Any]] = {}
    for path in sorted(paths):
        root, *attrs = path.split(".")
        value = namespace.get(root)
        for attr in attrs:
            if not isinstance(value, ModuleType):
                break
            lazy = _has_module_getattr(value)
            mod_dict = getattr(value, "__dict__", {})
            if lazy and attr in reads.get(id(value), ()):
                held = reads[id(value)][attr]
            elif attr in mod_dict:
                held = mod_dict[attr]
            elif lazy:
                try:
                    held = getattr(value, attr)
                except Exception:
                    break
            else:
                break
            reads.setdefault(id(value), {})[attr] = held
            value = held
    return reads


def _read_attributes(module: ModuleType, referenced: set[str], reads: dict[int, dict[str, Any]]) -> list:
    """Return the attributes of ``module`` that code may read, as pairs of name and value in the order of the names.

    ``referenced`` holds the names in the code's ``co_names``, and ``reads`` is the result of
    :func:`_direct_module_reads` for the code. For a module with a module-level ``__getattr__``, the result holds what
    ``reads`` has for the module. For any other module, it holds each name of ``referenced`` that the module holds.
    """
    if _has_module_getattr(module):
        return sorted(reads.get(id(module), {}).items())
    mod_dict = getattr(module, "__dict__", {})
    return [(attr, mod_dict[attr]) for attr in sorted(referenced) if attr in mod_dict]


# The types of the module attributes whose values the fingerprint folds as data. These are the values that numba
# compiles into the code as constants. _fingerprint_module_attrs says what else it folds: a dispatcher, a @vectorize
# function and, with fold_named, the functions and classes that a module attribute holds.
_FROZEN_DATA_TYPES = (bool, int, float, complex, str, bytes,
                      np.generic, np.ndarray, tuple, list, set, frozenset, dict)
# numba compiles a call of a value of one of these types from the value's own content. A Python function is such a value
# too.
_FUNCTION_TYPES = (Dispatcher, _Intrinsic, DUFunc, GUFunc, StencilFunc, CompileResultWAP, ExternalFunction,
                   ctypes._CFuncPtr)


def _has_fingerprint(value: Any, seen: set[int]) -> bool:
    """Return True if ``_canon_value`` gives ``value`` a text without ``fold_named``."""
    try:
        _canon_value(value, seen)
    except (_Unfingerprintable, RecursionError):
        return False
    return True


def _holds_a_function(value: Any) -> bool:
    """Return True if ``value`` is a function, or a tuple or an enum that holds a function at any depth.

    numba compiles a call of a function that code takes from a tuple, an enum class or an enum member, so the search
    enters those three. It does not enter a list, a set or a dict, because numba compiles no read of one of them. The
    definition of an ``@intrinsic`` can read such a container while numba compiles. A function that calls an
    ``@intrinsic`` of the user's has no fingerprint, so the search does not need to enter the container for that read. A
    function is a Python function or a value of one of ``_FUNCTION_TYPES``. The search enters each value once. A tuple
    that other tuples share is therefore walked once.
    """
    pending, entered = [value], set()
    while pending:
        item = pending.pop()
        if type(item) is FunctionType or isinstance(item, _FUNCTION_TYPES):
            return True
        if id(item) in entered:
            continue
        entered.add(id(item))
        if isinstance(item, tuple):
            pending.extend(item)
        elif isinstance(item, enum.EnumMeta):
            pending.extend(member.value for member in item.__members__.values())
        elif isinstance(item, enum.Enum):
            pending.append(item.value)
    return False


def _fingerprint_module_attrs(referenced: set[str], namespace: dict, seen: set[int],
                              fold_named: bool | str = False,
                              opaque_text: Optional[Callable[[Any], str]] = None,
                              paths: Sequence[str] = (),
                              builtin_reads: Optional[dict[str, Any]] = None,
                              attribute_names: Optional[Collection[str]] = None) -> str:
    """Return the text for the module attributes that a function reads, such as ``cfg.SCALE``, or an empty string.

    ``_fingerprint_function`` folds the globals that a function reads, but not a value that it reads through a module,
    as in ``import cfg`` and ``cfg.SCALE``, the chained ``cfg.sub.SCALE``, or a module captured in a closure. The module
    itself gives ``module(<name>)``, and ``SCALE`` is not a global, yet numba compiles its value into the code. Without
    this text, a change of the value would leave the fingerprint unchanged.

    ``referenced`` holds the names in the function's ``co_names`` and in those of its nested code. ``namespace`` maps
    the names through which the function reaches a module to their values: its globals, its closure variables and, with
    ``fold_named``, its default arguments. The function walks each module among those values, and each submodule reached
    through a referenced name. It folds every referenced name of such a module whose value is data, a dispatcher or a
    ``@vectorize`` function. Data is ``None``, a number, a string, bytes, a NumPy scalar or array, a tuple, list, set or
    dict, and an enum class or a member of one. Without ``fold_named``, the function leaves out any other value, and any
    of these values that has no fingerprint.

    ``builtin_reads`` maps each name that the function's code loads as a global and that the function's globals lack
    to the value that the ``builtins`` module holds under it, as :func:`_read_through_builtins` returns them. numba
    reads such a name on that module. The function therefore folds each of them as an attribute that the code reads
    directly on ``builtins``, under the prefix ``<builtins>``, by the rules below. ``abs`` and ``len`` add nothing.
    ``IOError`` adds the name of ``OSError``, the class that it holds. A name that a program assigned to adds the value
    that it holds, as ``<builtins>.abs=builtin(math.sin)`` after ``builtins.abs = math.sin``.

    With ``fold_named``, the function folds three more kinds of value.

    The first kind is a value that numba compiles from the value's own content: a plain Python function, which numba
    compiles from its body if it is ``@register_jitable``, a ``cres`` value, an ``ExternalFunction`` and a ctypes
    function pointer. Such a value gets the text that ``_canon_value`` gives it when a function reads it as a global. If
    it has no such text, the function raises ``_Unfingerprintable``, as a global read does. A dispatcher and a
    ``@vectorize`` function follow the same rule: without ``fold_named`` one that has no fingerprint is left out, and
    with ``fold_named`` it raises. A ``@guvectorize`` function, a ``@stencil`` function and an ``@intrinsic`` never have
    a fingerprint. Without ``fold_named`` they are left out, and with it they raise. A struct method, a formula or a
    derive then compiles without a cache. Its code is therefore never loaded from a cache after ``helpers.op``, or the
    function that it holds, has changed. ``digest`` cannot disable caching. If this function raises, ``digest`` computes
    the weaker fingerprint instead. Code named after a digest is therefore still loaded after a change that the weaker
    fingerprint does not hold.

    A dispatcher of NumPy, numba, numbox or the standard library that has no fingerprint, and an ``@intrinsic`` of one
    of them, does not raise if ``_named_value_text`` names it. ``numbox.utils.lowlevel.array_data_p``, which calls an
    ``@intrinsic``, and the ``@intrinsic`` ``numbox.utils.clock.monotonic_ns`` are two such values. Such a value is
    folded by that name, as a value of the second kind, so code that calls it through its module stays cached.

    The second kind is a value that numba compiles from an implementation of its own: a NumPy ufunc, a builtin
    function, and a function or a class that ``_is_supplied`` accepts, such as ``numpy.sum`` or ``numpy.float32``. It
    is folded by the name that ``_named_value_text`` gives it, as ``helpers.op=ufunc(numpy.sin)``. ``helpers.op`` can
    hold ``numpy.sin`` in one process and ``numpy.cos`` in the next, and without the name both have the same text. In
    the same way, the function folds the name of a module that an attribute holds, which gives
    ``helpers.lib=module(math)``.

    An attribute of a module in the value's own top-level package is the exception. ``numpy.add``, ``math.sqrt`` and
    the submodule ``numpy.linalg`` are such attributes, and so is a module that holds itself, as the main script does
    after ``THIS = sys.modules[__name__]``. A package holds such an attribute in the same way in every process, unless
    a program assigns to the name, as in ``math.sin = math.cos``. numba compiles the value that the name holds when it
    compiles the code. Whether the function folds such an attribute depends on how the code reads it. If the code
    reads it directly on the module, as in ``math.sin(x)``, the attribute adds nothing only while it is the binding
    that names its value, as ``math.sin`` is for ``builtin(math.sin)`` and ``numpy.linalg`` for
    ``module(numpy.linalg)``. Otherwise the function folds the name of the value. ``np.abs`` therefore gives
    ``np.abs=ufunc(numpy.absolute)`` in every process, and ``math.sin`` gives ``math.sin=builtin(math.cos)`` after
    that assignment. If the walk reaches the attribute by its name alone, the function does not fold it in either
    case. The code may use that name only on another object, and a submodule that holds such an attribute is loaded in
    some processes and not in others, as ``numpy.strings`` is with its ``add``. The function therefore does not detect
    such an assignment for code that reads the attribute after it has stored the module in a local variable, or on a
    module that it takes as a default argument. The function decides whether a module belongs to the value's package
    from the names of the two modules. It reads the name of the main script as ``__main__`` in both, as
    :func:`~numbox.core.cache_key._main_script_name` gives it. A ``spawn`` worker imports the script as
    ``__mp_main__``, and it therefore folds what the program folds.

    A value of the second kind has no name while its own module does not hold it under its own name. This is the case
    after a program has exchanged two names, as in ``math.sin, math.cos = math.cos, math.sin``, and for a method of an
    object that the user created. numba compiles a call of such a value by the value's identity, and the function has no
    text that identifies it. If the code reads the value directly on a module, the function raises
    ``_Unfingerprintable`` with ``fold_named=True`` and for an alias. A struct method, a formula or a derive then
    compiles without a cache. ``@proxy``, ``cres`` and ``digest`` then compute the weaker fingerprint, which holds a
    placeholder for the value. The placeholder holds the name of the value's type, so an alias and a digest change with
    the exchange. If the walk reaches the value by its name alone, the function leaves it out.

    The third kind is a numba type or a NumPy dtype object, such as ``numba.float32`` or ``np.dtype("float32")``.
    numba compiles in the type that it stands for, and the function folds the text that ``_held_type_text`` gives it,
    as ``helpers.T=numbatype(...)``. A module of NumPy, numba, numbox or the standard library holds the same type
    under a name in every process, unless a program assigns another type to the name. The function folds a type that
    such a module holds only if the code reads the attribute directly on the module, as in ``numba.float64(x)``. A type
    has no name of its own, so the function folds it there in every process, and not only after an assignment. A
    numba type that ``_process_stable`` rejects raises ``_Unfingerprintable``.

    The walk matches names and does not check which attributes the code reads. It folds an attribute of a walked module
    whenever the function's code uses the attribute's name on any object. A function that calls ``values.sum()`` while a
    module that it reads holds a function named ``sum`` folds that function too. The fingerprint then changes with a
    function that the code never calls, and the code compiles without a cache if that function has no fingerprint.
    Neither case loads stale code. The walk matches the names of data in a module of NumPy, numba, numbox or the
    standard library in the same way. numba compiles ``m.timezone`` into the code as a constant after the code has
    stored ``time`` in a local variable, and ``time.timezone`` differs between two processes with another ``TZ``. The
    cost is data under a name that the code uses only on another object. A function that reads ``sys.maxsize`` and the
    ``flags`` of an array has ``sys.flags`` in its text, which then changes with the flags of the interpreter. The walk
    has only the names in the code. It does not fold an attribute that the code reads with ``getattr`` or ``hasattr``,
    as in ``getattr(time, "timezone")``, although numba compiles such a read as it compiles ``time.timezone``. numba
    takes the name of such a read from a string among the constants, in a global, in a closure variable, in a default or
    in an argument of a calling function. The names in the code therefore do not tell which attribute such a call reads.
    The walk also does not fold an attribute that another function reads on a module that it takes as an argument, as
    ``m.K`` in a function that is called as ``helper(config, x)``. numba compiles that read as it compiles
    ``config.K``. The caller's code holds the module without the name, and the code of the other function holds the
    name without the module.

    From a module of NumPy, numba, numbox or the standard library, the walk enters another module only under a name that
    the code uses as an attribute name, as ``linalg`` in ``np.linalg`` or ``config`` in ``m.config`` after
    ``m = numba``. ``attribute_names`` holds those names, as :func:`_attribute_names` returns them, and with None every
    referenced name counts as one. A package holds a submodule only in a process that has loaded it, and numba loads
    some of its submodules when it first compiles a function. ``numba.np.linalg`` is one of them, and it holds NumPy as
    ``np``. A function that reads ``numba.float64`` and ``np.linalg.norm`` loads ``np`` as a global and reads no
    attribute of that name, so it cannot read ``numba.np``. A walk that followed the name ``np`` from ``numba`` would
    fold ``numba.np.linalg.np`` only in a process that has compiled a function, so the text would depend on what the
    process has run. The walk still follows a name that the code reads as an attribute of another object, so the text of
    such a function can differ between two such processes. Its code is then cached once for each text.

    A module that has a module-level ``__getattr__`` (PEP 562) is the exception. ``paths`` holds the dotted paths that
    the code reads, as :func:`_attribute_paths` returns them. The walk folds only the attributes of such a module that
    the code reads directly on it, as in ``pkg.helper(x)``. It reads them as numba does when it compiles the code, so
    the ``__getattr__`` runs for an attribute that the module does not hold yet. :func:`_direct_module_reads` gives the
    reason. The walk does not fold an attribute that the code reads on such a module in another way, for example after
    it has stored the module in a local variable. numba still compiles the value of such an attribute into the code, so
    the cache must be cleared after that value changes.

    Some values have no text with ``fold_named`` either. These are a class that ``_is_supplied`` does not accept and
    that is not an enum, such as a jitclass or a named tuple. Data without a fingerprint, such as a tuple that holds a
    numba type, has none either, and neither has a value of any kind that this docstring does not name. numba compiles
    such a value into nopython code that reads it. The function leaves such a value out, so a change of the value leaves
    the fingerprint unchanged. A struct method, a formula or a derive that reads such a value through a module therefore
    keeps its cache, and its cached code is loaded after the value has changed. A fingerprint also never holds the
    implementation of an ``@overload``.

    The fingerprint for an alias, ``_FOLD_NAMED_FOR_ALIAS``, is the exception. ``@proxy`` and ``cres`` compare the
    values that two bodies with one alias read, so the function must not leave such a value out silently. It raises
    ``_Unfingerprintable`` for such a value if the code reads the attribute directly on the module, as in
    ``helpers.K(x)``. The caller then computes the weaker fingerprint, which records the value.
    :func:`_direct_module_reads` finds these attributes from ``paths``. The rule also applies to a module of NumPy,
    numba, numbox or the standard library, as for ``numba.typed.List`` or for a class that a program assigned to a name
    of such a module. The function leaves out such a value in two cases. In the first, the code only uses the
    attribute's name on another object. In the second, the code reads the attribute on a module that it reached in
    another way, for example through a default argument or a local variable.

    For an alias, a jitclass that a module holds is not such a value. numba links each method of a jitclass into the
    code that calls it. For an alias, the function therefore folds the class as it folds a value of the first kind. It
    raises ``_Unfingerprintable`` wherever the code uses the attribute's name, and the weaker fingerprint then holds
    the code of each method. A body that reads the class on a module in a local variable or in a default argument
    therefore gets another alias after an edit to a method. The function leaves a jitclass out in every other mode.

    Data can hold a function, as a tuple of dispatchers or an enum member does. numba compiles a call of a function that
    the code takes from a tuple or an enum, as in ``helpers.OPS[0](x)``. The function raises ``_Unfingerprintable`` for
    a tuple or an enum without a text that holds a function, as it does for an attribute that holds a function without a
    text itself. :func:`_holds_a_function` finds the function. The function also raises for any data that has a text
    without ``fold_named`` and none with it. Such data holds a function that has a text only without ``fold_named``. One
    example is a function that calls a helper without a fingerprint through a module. Another is a jitted function that
    was declared with a pipeline or with ``locals`` that have no text. Other data without a text is treated as any other
    value without a text. A tuple of numba types is such data. A list, a set or a dict of functions that read a numba
    type by a bare name is such data too. :func:`_holds_a_function` gives the reason.

    ``compile_kernel``, ``make_structref``, the work builder and ``digest`` pass ``fold_named`` and hash the text into
    the name of cached code. The work builder also names the wrapper that it generates for a derive after that text,
    so the alias of such a wrapper changes with that text. ``@proxy`` and ``cres`` pass ``fold_named`` as well and
    hash the text of a user's function into an alias. Two bodies that differ only in such an attribute therefore have
    an alias each. numba's key for the code of a body holds neither the attribute nor the alias. numbox adds the alias
    to that key (see ``numbox.core.cache_key``), so numba does not load for one body the code that it compiled for
    the other.

    With ``opaque_text``, the function does not raise for a value without a fingerprint, and it does not leave out data
    without one. It folds the text that ``opaque_text`` returns for such a value. ``_fingerprint_function_best_effort``
    passes the function that computes the text of a global. That function walks a helper, a tuple, a list or an enum
    without a text, and a dict whose keys it can put in order. It returns a placeholder for the type of any other value.
    """
    attrs: list[str] = []
    mods_seen: set[int] = set()

    def _walk(prefix: str, mod: ModuleType) -> None:
        # A module reached twice, through a cycle of imports, is walked once.
        if id(mod) in mods_seen:
            return
        mods_seen.add(id(mod))
        _fold(prefix, mod, _read_attributes(mod, referenced, reads), reads.get(id(mod), ()))

    def _fold(prefix: str, mod: ModuleType, held_attributes: list, direct: Collection[str]) -> None:
        mod_dict = getattr(mod, "__dict__", {})
        holder = _main_script_name(mod_dict["__name__"]) if "__name__" in mod_dict else None
        in_library = type(holder) is str and _in_supplied_package(holder)

        def _adds_nothing(attr: str, value: Any, text: str) -> bool:
            # A package holds its own functions, classes and submodules in the same way in every process. Such an
            # attribute therefore adds nothing. A program can assign another value of the package to the attribute,
            # as in math.sin = math.cos. The walk detects that only where the code reads the attribute directly on
            # the module. Such an attribute adds nothing only while it is the binding that the text names, as
            # math.sin is for builtin(math.sin). A submodule that the walk reaches by its name alone in a package of
            # the user's own adds nothing either: the walk enters it and does not fold its name.
            if not _is_held_by_its_own_package(holder, value):
                return False
            return attr not in direct or text.endswith(f"({holder}.{attr})")

        def _without_text(attr: str, value: Any, in_every_mode: bool = False) -> None:
            # The walk has no text for the value. numba compiles the value into code that reads the attribute, so two
            # functions that differ only in the value compile to different code. The walk detects that the code reads
            # the attribute only if the code reads it directly on the module. For an alias, the walk does not leave
            # such a value out: @proxy and cres compare the values of two bodies that compute one alias. The walk
            # leaves the value out in the other modes, unless the caller sets in_every_mode.
            if attr in direct and (in_every_mode or fold_named == _FOLD_NAMED_FOR_ALIAS):
                if opaque_text is not None:
                    attrs.append(f"{prefix}.{attr}={opaque_text(value)}")
                else:
                    raise _Unfingerprintable(f"{type(value).__name__} read as {prefix}.{attr}")

        for attr, value in held_attributes:
            if isinstance(value, ModuleType):
                if in_library and attr not in direct and attribute_names is not None and attr not in attribute_names:
                    # A package of a library holds a submodule only in a process that has loaded it. numba loads some of
                    # its submodules when it first compiles a function. numba.np.linalg is one of them, and it holds
                    # NumPy as np. A function that reads numba.float64 and np.linalg.norm loads np as a global and reads
                    # no attribute of that name. Such a function cannot read numba.np. The walk therefore follows a
                    # library into another module only under a name that the code uses as an attribute name, as config
                    # in m.config. It also follows a module that the code reads directly on the library.
                    continue
                # helpers.lib can hold math in one process and cmath in the next, and the walk of either module folds
                # nothing for lib.sqrt. The walk therefore folds the name of the module, as the fingerprint does for a
                # global that holds a module. It reads the name from the module's __dict__, as it reads every other
                # attribute.
                if fold_named:
                    held_dict = getattr(value, "__dict__", {})
                    held = _main_script_name(held_dict["__name__"]) if "__name__" in held_dict else None
                    if type(held) is str and not _adds_nothing(attr, held, f"module({held})"):
                        attrs.append(f"{prefix}.{attr}=module({held})")
                _walk(f"{prefix}.{attr}", value)
                continue
            # The tests are identity tests. A membership test would compare the types with ==, which calls the
            # __eq__ of a metaclass.
            if fold_named and (type(value) is np.ufunc or type(value) is BuiltinFunctionType or _is_supplied(value)):
                named = _named_value_text(value)
                if named is None:
                    # numba compiles a call of such a value by the value's identity, and the walk has nothing else
                    # that identifies it. A function of a library has no name after a program has exchanged two
                    # names, as in math.sin, math.cos = math.cos, math.sin. The walk therefore does not leave out
                    # such a value that the code reads directly, in any mode.
                    _without_text(attr, value, in_every_mode=True)
                elif not _adds_nothing(attr, value, named):
                    attrs.append(f"{prefix}.{attr}={named}")
                continue
            if fold_named and (type(value) is FunctionType or isinstance(value, _FUNCTION_TYPES) or (
                    fold_named == _FOLD_NAMED_FOR_ALIAS and isinstance(value, JitClassType))):
                # numba compiles a call of such a value from the value's own content, so the walk folds the value as
                # a global read does. The walk raises for a value without a fingerprint. A jitted function or an
                # @intrinsic that numbox or numba supplies is the exception: it has a name. For an alias, a jitclass
                # is such a value too, because numba links its methods into the code that calls them. A jitclass is
                # a value without a text in the other modes, and the walk leaves it out below.
                try:
                    canon = _canon_value(value, seen, fold_named)
                except (_Unfingerprintable, RecursionError):
                    canon = _named_value_text(value) if isinstance(value, (Dispatcher, _Intrinsic)) else None
                    if canon is None:
                        if opaque_text is not None:
                            attrs.append(f"{prefix}.{attr}={opaque_text(value)}")
                            continue
                        raise
                    if _adds_nothing(attr, value, canon):
                        continue
                attrs.append(f"{prefix}.{attr}={canon}")
                continue
            if fold_named and isinstance(value, (Type, np.dtype)):
                # numba compiles in the type that such a value stands for. A module of NumPy, numba, numbox or the
                # standard library holds the same type under a name in every process, unless a program assigns another
                # type to the name. The walk therefore folds a type that such a module holds only if the code reads
                # the attribute directly on the module.
                if not in_library or attr in direct:
                    try:
                        attrs.append(f"{prefix}.{attr}={_held_type_text(value)}")
                    except _Unfingerprintable:
                        if opaque_text is None:
                            raise
                        attrs.append(f"{prefix}.{attr}={opaque_text(value)}")
                continue
            if not (value is None or isinstance(value, _FROZEN_DATA_TYPES)
                    or isinstance(value, (Dispatcher, DUFunc, enum.EnumMeta, enum.Enum))):
                _without_text(attr, value)
                continue
            try:
                canon = _canon_value(value, seen, fold_named)
            except (_Unfingerprintable, RecursionError):
                # Data without a text can hold a function. numba compiles a call of a function that the code takes from
                # a tuple or an enum, as in helpers.OPS[0](x). The walk therefore raises for a tuple or an enum that
                # holds a function, as it does for an attribute that holds a function without a text itself. It also
                # raises for any data that has a text without fold_named. Such data holds a function that only
                # fold_named leaves without a text. Other data without a text is treated as any other value without a
                # text. A tuple of numba types is such data, and so is a list of functions that read a numba type by a
                # bare name. With opaque_text, the walk folds the text that opaque_text gives each kind of data.
                if opaque_text is not None:
                    attrs.append(f"{prefix}.{attr}={opaque_text(value)}")
                    continue
                if fold_named and (_has_fingerprint(value, seen) or _holds_a_function(value)):
                    raise
                _without_text(attr, value)
                continue
            attrs.append(f"{prefix}.{attr}={canon}")

    builtin_reads = builtin_reads or {}
    reads = _direct_module_reads({**builtin_reads, **namespace}, paths)
    for name in sorted(namespace):
        val = namespace[name]
        if isinstance(val, ModuleType):
            _walk(name, val)
    # numba reads each of these names on the builtins module, so each is an attribute that the code reads directly
    # on that module. The prefix is not a Python name, so it cannot be the name of a variable that holds a module.
    _fold("<builtins>", builtins, sorted(builtin_reads.items()), builtin_reads)
    return f";module_attrs=[{';'.join(sorted(attrs))}]" if attrs else ""


def _compiled_functions(value: Any) -> list:
    """Return the Python functions that numba compiles for ``value`` and links into a caller of ``value``.

    ``value`` is a ``@vectorize`` function, a ``@guvectorize`` function, a ``@stencil`` function or a jitclass. A
    jitclass has one function for each method, each static method and each accessor of a property. numba keeps the
    function of each kind under a name of its own. An item of the result is ``None`` if the installed version of numba
    does not have that name.
    """
    if isinstance(value, DUFunc):
        return [getattr(value, "__wrapped__", None)]
    if isinstance(value, GUFunc):
        return [getattr(getattr(value, "gufunc_builder", None), "py_func", None)]
    if isinstance(value, StencilFunc):
        return [getattr(getattr(getattr(value, "kernel_ir", None), "func_id", None), "func", None)]
    class_type = getattr(value, "class_type", None)
    dispatchers = [*getattr(class_type, "jit_methods", {}).values(),
                   *getattr(class_type, "jit_static_methods", {}).values()]
    for accessors in getattr(class_type, "jit_props", {}).values():
        dispatchers.extend(accessors.values())
    return [getattr(dispatcher, "py_func", None) for dispatcher in dispatchers]


def _reachable_aliases(func: FunctionType) -> tuple[str, ...]:
    """Return, sorted, each place where code compiled from ``func`` holds a numbox function that it can call by name.

    A jitted caller calls a ``@proxy`` function through the function's alias. It calls a ``cres`` value or an
    ``.as_func`` that it reads as a constant through the name of the value's numba entry point. numba compiles the
    value of a global into the caller and does not record it in the key of the caller's cache entry.
    ``numbox.core.cache_key`` therefore marks the key of a caller for which the result is not empty.
    ``numbox.core.proxy.proxy`` saves the result beside the entry of such a caller and compares it at each load.

    Each item of the result is text of the form ``<alias> as <name> in <function>``. ``<function>`` is the module and
    the qualified name of the function that holds the numbox function, which is ``func`` or a function that ``func``
    reaches. :func:`~numbox.core.cache_key._module_name` gives the module, so a function of the main script has the same
    ``<function>`` in a worker process that ``multiprocessing`` starts with ``spawn``. ``<name>`` is the global, the
    closure variable or the parameter whose default holds the numbox function. An element of a tuple or a list has its
    position after the name, as in ``TABLE[0]``. An attribute of a module has the attribute after the name, as in
    ``helpers.op``. The values of a dict and the elements of a set have ``[]`` after the name, because their order can
    differ between two runs of one program.

    An item names the place because the aliases alone do not describe what the caller calls. Two globals that
    exchange their functions between two runs hold the same aliases in both. So does a global that holds a ``cres``
    function in one run and, in the next, a jitted function that calls the same ``cres`` function.

    The walk starts at ``func`` and follows what numba treats as a constant. Those are the globals that the code loads,
    the closure variables and the default arguments. numba reads a name that the function's globals lack on the
    ``builtins`` module, so the walk reads such a name there as well. Among those values, the walk follows the elements
    of a tuple, list, set or dict and the attributes of a module that the code names. The walk enters the Python
    function of each dispatcher and each plain function that it reaches, because numba links their code into the caller.
    It also enters the functions that :func:`_compiled_functions` returns for each ``@vectorize``, ``@guvectorize`` or
    ``@stencil`` function and for each jitclass that it reaches. It does not enter a function of NumPy, numba, numbox or
    the standard library. It does not enter the body behind an alias either, because the caller does not hold that body.
    It does not enter the implementation of an ``@overload`` or the definition of an ``@intrinsic``, so the result holds
    no numbox function that the caller reaches only through one of them.

    The walk looks into a module once for each function that reads through it. It takes the variables of the function
    in the order of their names. It looks into the modules that the variables hold before it looks into a module that
    one of those modules holds. A module that the function reaches in two ways therefore has the same ``<name>`` in
    every process, and two modules that hold each other end the walk.

    For each function, the walk reads a tuple, a list, a set or a dict again only if it found a numbox function in
    that container. numba runs the walk for each function that it caches. The time of the walk therefore does not grow
    with the number of paths that lead to a container without a numbox function. The walk reads a container that holds
    a numbox function at each place where it meets the container, because each place is an item of the result. It does
    not read a container again from inside that container. A container that holds itself therefore ends the walk.

    In a module, the walk matches the names in ``co_names``, as ``_fingerprint_module_attrs`` does, and does not
    check which attributes the code reads. The result can therefore hold an alias that the compiled code never calls.
    If such an alias changes, numbox discards an entry that was still right, and numba compiles the caller once more.
    Unlike ``_fingerprint_module_attrs``, the walk also follows a name from a module of NumPy, numba, numbox or the
    standard library into another module. A result that lacked an alias could leave a stale caller in the cache.
    A module that has a module-level ``__getattr__`` (PEP 562) is the exception. The walk reads only the attributes
    of such a module that the function's code reads directly on it, as in ``pkg.helper(x)``. It reads them as numba
    does when it compiles the code, so the ``__getattr__`` runs for an attribute that the module does not hold yet.
    :func:`_direct_module_reads` gives the reason.

    The result names each numbox function with the variable that holds it. It does not name the jitted function or the
    module that a variable holds. A later run can therefore bind a variable to another jitted function, or to another
    module, and leave the result as it was. The result is the same in both runs in these cases, among others. Both
    jitted functions reach their numbox functions through one function that both call, and each item names the function
    that holds the numbox function. The walk reaches both jitted functions in another way too. A module is such a way.
    The walk reads each attribute of a module whose name is in ``co_names``, so it reads ``fast.op`` for a function that
    has a global ``op`` and reads a module ``fast``. numba alone does not follow such a variable either.

    The walk looks into a module under the first name that leads to it. The result is therefore also the same if the
    walk has looked into both modules before it reaches the variable that a later run binds to another module. It has
    done so if other variables hold the two modules, or a container that holds both, and it takes those variables
    first.
    """
    found: set[str] = set()
    entered: set[int] = set()
    # A module-level __getattr__ can return a new object at each call. The walk keeps what it has read until it
    # returns, so that no such object is freed during the walk and gives its id to another function.
    kept: list[dict] = []

    def enter(function: Any) -> None:
        if not isinstance(function, FunctionType) or id(function) in entered:
            return
        entered.add(id(function))
        if function is not func and _defined_in_supplied_package(function):
            return
        code = function.__code__
        loaded = _loaded_global_names(code)
        variables = _read_through_builtins(function, loaded)
        variables.update((name, function.__globals__[name]) for name in loaded if name in function.__globals__)
        defaults = function.__defaults__ or ()
        variables.update(zip(code.co_varnames[code.co_argcount - len(defaults):code.co_argcount], defaults))
        variables.update(function.__kwdefaults__ or {})
        for name, cell in zip(code.co_freevars, function.__closure__ or ()):
            try:
                variables[name] = cell.cell_contents
            except ValueError:
                continue
        referenced = _referenced_global_names(code)
        reads = _direct_module_reads(variables, _attribute_paths(code))
        kept.append(reads)
        where = f"{_module_name(function)}.{function.__qualname__}"
        looked_into: set[int] = set()
        modules: deque = deque()
        # The containers that the walk is reading and those in which it found no numbox function.
        without: set[int] = set()

        def held(value: Any, name: str):
            """Yield the alias and the name of each numbox function in ``value``.

            The generator enters each function in ``value``. It queues each module in ``value`` that the walk has not
            yet looked into for ``function``. It yields nothing for a container in ``without``.
            """
            if isinstance(value, CompileResultWAP):
                alias = getattr(value, "_numbox_jit_alias", None)
                if alias is not None:
                    yield alias, name
            elif isinstance(value, Dispatcher):
                alias = getattr(value, "_numbox_proxy_alias", None)
                if alias is not None:
                    yield alias, name
                else:
                    enter(value.py_func)
            elif isinstance(value, FunctionType):
                enter(value)
            elif isinstance(value, (DUFunc, GUFunc, StencilFunc, JitClassType)):
                for function in _compiled_functions(value):
                    enter(function)
            elif isinstance(value, (tuple, list, set, frozenset, dict)):
                if id(value) in without:
                    return
                without.add(id(value))
                if isinstance(value, (tuple, list)):
                    places = ((f"{name}[{position}]", element) for position, element in enumerate(value))
                else:
                    elements = value.values() if isinstance(value, dict) else value
                    places = ((f"{name}[]", element) for element in elements)
                holds_one = False
                for place, element in places:
                    for item in held(element, place):
                        holds_one = True
                        yield item
                if holds_one:
                    without.discard(id(value))
            elif isinstance(value, ModuleType) and id(value) not in looked_into:
                looked_into.add(id(value))
                modules.append((name, value))

        for name in sorted(variables):
            for alias, place in held(variables[name], name):
                found.add(f"{alias} as {place} in {where}")
        while modules:
            name, module = modules.popleft()
            for attr, value in _read_attributes(module, referenced, reads):
                for alias, place in held(value, f"{name}.{attr}"):
                    found.add(f"{alias} as {place} in {where}")

    enter(func)
    return tuple(sorted(found))


def _fingerprint_function(func: FunctionType, seen: set[int], fold_named: bool | str = False) -> str:
    # A function that the walk has already entered, through recursion or a cycle, is folded by its qualified name.
    if id(func) in seen:
        return f"recursive({func.__qualname__})"
    # The walk is now inside func as well, so the new path has a record of its own (see _Path).
    seen = _Path(seen | {id(func)})
    code = func.__code__
    cells = []
    closure_vals = {}
    for name, cell in zip(code.co_freevars, func.__closure__ or ()):
        try:
            contents = cell.cell_contents
        except ValueError as e:
            raise _Unfingerprintable("empty closure cell") from e
        cells.append(f"{name}={_canon_value(contents, seen, fold_named)}")
        closure_vals[name] = contents
    # The values of globals are folded for the names that the opcodes read as globals. Module attributes are looked up
    # for every name in co_names, which includes attribute names such as SCALE in cfg.SCALE.
    referenced = _referenced_global_names(code)
    global_names = _loaded_global_names(code)
    hashed_globals = []
    for name in sorted(global_names):
        if name in func.__globals__:
            hashed_globals.append(f"{name}={_canon_value(func.__globals__[name], seen, fold_named)}")
    modattr_ns = {n: func.__globals__[n] for n in referenced if n in func.__globals__}
    if fold_named:
        # The function reads a module that it takes as a default argument through the parameter's name, as m.K in
        # "def f(y, m=helpers)". A parameter hides a global of the same name, so its value replaces the global's.
        defaults = func.__defaults__ or ()
        modattr_ns.update(zip(code.co_varnames[code.co_argcount - len(defaults):code.co_argcount], defaults))
        modattr_ns.update(func.__kwdefaults__ or {})
    modattr_ns.update(closure_vals)
    module_attrs = _fingerprint_module_attrs(referenced, modattr_ns, seen, fold_named, paths=_attribute_paths(code),
                                             builtin_reads=_read_through_builtins(func, global_names),
                                             attribute_names=_attribute_names(code))
    return (
        f"func({_module_name(func)}:{func.__qualname__};{_fingerprint_codeobj(code, seen)};"
        f"defaults={_canon_value(func.__defaults__ or (), seen, fold_named)};"
        f"kwdefaults={_canon_value(func.__kwdefaults__ or {}, seen, fold_named)};"
        f"closure=[{';'.join(cells)}];globals=[{';'.join(hashed_globals)}]{module_attrs})"
    )


def _opaque_values_match(old: Sequence[Any], new: Sequence[Any]) -> bool:
    """Return whether two lists of values that a fingerprint does not identify hold the same values, pair by pair.

    The lists come from two walks that gave the same fingerprint. Each holds the values without a fingerprint that
    :func:`_fingerprint_function_best_effort` appended. For an alias, each also holds the enum classes that the walk
    met, which ``numbox.core.proxy.proxy._body_fingerprint`` appends. The two bodies then differ, if at all, only in
    these values, so equal values mean one body, and different values mean two bodies that the fingerprint cannot
    separate. Two values match if they are the same object, if they compare equal, or, for two ctypes function
    pointers, if they hold the same address and have the same call shape. Two enum classes match only if they are one
    class, and an array matches only itself. The comparison has to hold only within one process, so unlike the
    fingerprint it may compare addresses.
    """
    if len(old) != len(new):
        return False
    for a, b in zip(old, new):
        # The two values are usually the same object: a reloaded module binds the same @intrinsic object again, and a
        # factory called twice captures the same object. Equality is tried next, for values that define it.
        if a is b:
            continue
        if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            # numba can compile the address of an array, and two arrays with equal values are then two values. The
            # equality below would treat two equal arrays of one element as one value. It would also treat an array
            # and a value whose __eq__ returns True as one value.
            return False
        # A ctypes function pointer defines no equality beyond identity, so the address that it holds is compared
        # together with its call shape. The address alone does not identify the body: one symbol reached through two
        # prototypes describes two calls that numba types and lowers differently. If the two pointers were taken as one
        # value, the second body would receive the alias of the first body, and no collision would be reported.
        # _ctypes_call_shape is also what the fingerprint folds for a pointer that it can name, so both paths separate
        # two pointers by the same rule.
        if isinstance(a, ctypes._CFuncPtr) and isinstance(b, ctypes._CFuncPtr):
            if (ctypes.cast(a, ctypes.c_void_p).value == ctypes.cast(b, ctypes.c_void_p).value
                    and _ctypes_call_shape(a) == _ctypes_call_shape(b)):
                continue
            return False
        try:
            if bool(a == b):
                continue
        except Exception:  # nosec B112 - an object that cannot answer == is not a match
            pass
        return False
    return True


def _is_user_intrinsic(value: Any) -> bool:
    """Return whether ``value`` is an ``@intrinsic`` whose definition is a Python function outside a supplied package.

    The intrinsic that ``@proxy`` generates for a wrapper is excluded: its definition holds the alias of the body, and
    after a collision that alias names another body in another process.
    """
    # The type is tested first. The walk meets every value that a function reads. Reading an attribute of an object with
    # a __getattr__ of its own, such as a config dict or a module that imports on access, can raise.
    if not isinstance(value, _Intrinsic):
        return False
    defn = getattr(value, "_defn", None)
    if not isinstance(defn, FunctionType):
        return False
    return not _defined_in_supplied_package(defn) and not getattr(value, "_numbox_proxy_template", False)


# The weaker fingerprint enters a value of one of these types if the value has no text. It enters a dict only if it can
# put the items of the dict in order.
_ENTERED_CONTAINERS = (tuple, list, dict, enum.EnumMeta, enum.Enum)


def _fingerprint_function_best_effort(func: FunctionType, opaque: Optional[list] = None,
                                      walked: Optional[dict] = None, fold_module_attrs: bool = False,
                                      for_alias: bool = False) -> str:
    """Return a fingerprint of ``func`` that never raises: a placeholder stands for each value without a fingerprint.

    ``_fingerprint_function`` raises at the first value without a fingerprint, so a body that only reads such a
    global, such as an ``@intrinsic``, has no fingerprint. This function substitutes ``<opaque:TypeName>`` for each
    such value. Bodies that differ in a constant, a closure value, a default or a global that has a fingerprint
    therefore still have different fingerprints. Every placeholder comes from a type name, never from an address, so
    the result is the same in every process. Without ``fold_module_attrs``, the function omits the module attributes
    that ``func`` reads, so a change to such an attribute does not change the result.

    With ``fold_module_attrs``, the function folds the module attributes that ``func`` reads in the same way as
    ``_fingerprint_function`` folds them with ``fold_named``. A module attribute whose value has no fingerprint gets the
    text that a global without a fingerprint gets. For each value that ``func`` reads, the function computes the value's
    text with ``fold_named``. A helper that ``func`` calls is therefore folded with the module attributes that the
    helper reads. ``@proxy``, ``cres`` and ``digest`` pass ``fold_module_attrs``. ``make_structref`` and the work
    builder do not.

    With ``fold_module_attrs``, a function that ``func`` calls and that has no text does not get one placeholder: the
    function walks it as it walks ``func``. It also walks each element of a tuple or a list without a text. It walks the
    value of each member of an enum class without a text, and the value of an enum member without a text. numba compiles
    a function that calls a helper that a tuple or an enum holds. numba compiles no read of a list or a dict, but the
    definition of an ``@intrinsic`` can take a function from either while numba compiles and compile it into the caller.
    A value with a text keeps that text when the walk finds the value in a function or in one of these containers.

    The function walks each key and each value of a dict without a text only if it can take the items in an order that
    is the same in every process. It computes the text of each key without ``fold_named`` and takes the items in the
    order of those texts. A dict gets one placeholder and is appended to ``opaque`` if a key has no such text or if two
    keys have the same text. A dict whose keys are numba types is such a dict. A set and a frozen set without a text get
    one placeholder each and are appended to ``opaque`` as well, because a set has no order that is the same in every
    process.

    ``walked`` is the record of one walk: of ``func``, of each function that the walk enters, and of the definition of
    each ``@intrinsic`` of the user's. It maps the id of each value that the walk has entered to the number of the value
    and to the value itself. The numbers follow the order in which the walk meets the values. The record holds the
    value, so Python cannot give the id of the value to another object during the walk. The walk records each tuple,
    list, dict, enum class and enum member that it enters. A container that the walk meets again, or that holds itself,
    is folded as ``container-ref(<its number>)``. The walk therefore enters each container once, however many paths lead
    to it. The function passes ``walked`` to itself when it enters a function, and no other caller passes it.

    The text of a helper that the function walks holds every value in the helper that has a text, and ``opaque`` holds
    the values in the helper that have none. ``opaque`` does not hold a helper that is a jitted function, a
    ``@vectorize`` function or a ``cres`` function. The text of such a helper also holds the helper's options, and each
    of the ``locals``, the signatures and the pipeline class of the helper that has a text. Such a helper is appended to
    ``opaque`` only if one of the three has none. numba compiles a call of a plain Python function through the
    ``@overload`` that is registered for it. The text of such a helper holds the options of ``@register_jitable``, as
    :func:`_jitable_text` returns them. A plain function with an ``@overload`` of another kind is appended to
    ``opaque``, because no text describes the implementation of the overload. The walk records the Python function of
    each such helper in ``walked``. A Python function that the walk meets again, or that reaches itself, has its number
    in place of its body.

    With ``fold_module_attrs``, a ``@guvectorize`` function, a ``@stencil`` function and a jitclass do not get one
    placeholder either. The function walks each function that :func:`_compiled_functions` returns for the value, as it
    walks a helper, so the text holds the code of the kernel or of each method and what that code reads. No text
    describes how numba compiles the value itself, such as the layout of a ``@guvectorize`` function or the fields of a
    jitclass. The value is therefore appended to ``opaque``, before the values that its functions read. The walk records
    the value in ``walked``, and a value that the walk meets again is folded as ``gufunc-ref(<its number>)``,
    ``stencil-ref(<its number>)`` or ``jitclass-ref(<its number>)``. If :func:`_compiled_functions` cannot find one of
    the functions, the value gets one placeholder.

    With ``for_alias``, the function computes the text of each value with ``_FOLD_NAMED_FOR_ALIAS``. A value that
    ``_identity_text`` describes, such as ``math.sin`` or ``numba.float64`` read in a global, then gets that text and no
    placeholder, and it is not appended to ``opaque``. The same holds in the definition function of an ``@intrinsic`` of
    the user's and in each function that ``func`` calls. ``@proxy`` and ``cres`` pass ``for_alias``.

    With ``for_alias``, one more rule holds, because ``@proxy`` and ``cres`` compare the values in ``opaque`` to
    distinguish two bodies with one alias. The rule is for a value for which the walk of the module attributes has no
    text, such as a class of the user's own. If ``func`` reads the attribute directly on the module, as in
    ``helpers.K(x)``, the value gets a placeholder and is appended to ``opaque``. Without ``for_alias`` such a value is
    left out.

    ``@proxy`` names a body without a fingerprint with this function, and ``digest`` hashes such a function with it.
    ``make_structref`` and the work builder use it too, but they compile such code without a cache. Two different
    bodies that differ only in values without a fingerprint have the same result. If ``opaque`` is a list, the values
    replaced by a placeholder are appended to it in the order of the walk. A caller with two equal fingerprints can then
    call :func:`_opaque_values_match` to determine whether they come from one body or from two that the fingerprint
    cannot separate.

    An ``@intrinsic`` of the user's whose definition is a Python function gets no placeholder. The function walks its
    definition function in the same way, with placeholders for the values in it that have no fingerprint, such as a
    numba type read by a bare name. With ``fold_module_attrs``, it folds the module attributes that the definition
    reads, as it folds those of ``func``. The walk leaves out what a definition reads through an object, so the
    intrinsic itself is appended to ``opaque`` as well. An intrinsic of NumPy, numba, numbox or the standard library
    gets the placeholder, or its name with ``for_alias``, so the alias of a numbox binding that reads ``_call_lib_func``
    does not depend on the code of that intrinsic. The walk records each intrinsic of the user's in ``walked``. An
    intrinsic that the walk meets again, or that reaches itself, is folded as ``intrinsic-ref(<its number>)``. The walk
    therefore enters each definition once, and the text grows with the number of intrinsics, not with the number of
    paths between them.
    """
    seen: set[int] = set()
    if walked is None:
        walked = {}

    def _record(value: Any) -> None:
        # walked holds the value beside its number. Python therefore cannot give the id of the value to another
        # object while the walk runs.
        walked[id(value)] = (len(walked), value)

    def _canon_user_intrinsic(value: Any) -> str:
        if id(value) in walked:
            return f"intrinsic-ref({walked[id(value)][0]})"
        _record(value)
        # The best-effort rules leave out what the definition reads through an object, as in cfg.K, and without
        # fold_module_attrs also what it reads through a module. Two intrinsics with one text can therefore compile
        # to different code. The intrinsic itself is appended to opaque as well, and _opaque_values_match
        # distinguishes two such intrinsics.
        if opaque is not None:
            opaque.append(value)
        # A chain of intrinsics, each of whose definitions reads the next, is walked by recursion. A chain of a few
        # hundred exceeds the recursion limit, and the intrinsic at which it does gets the placeholder of its type.
        try:
            defn = _fingerprint_function_best_effort(value._defn, opaque, walked,
                                                     fold_module_attrs=fold_module_attrs, for_alias=for_alias)
        except RecursionError:
            return f"<opaque:{type(value).__name__}>"
        options = _canon({"prefer_literal": value._prefer_literal, **value._ctor_kwargs})
        return f"intrinsic-besteffort({defn};params={_parameter_names(value._defn)};{options})"

    def _canon(value: Any) -> str:
        if _is_user_intrinsic(value):
            return _canon_user_intrinsic(value)
        if isinstance(value, _ENTERED_CONTAINERS) and id(value) in walked:
            # The walk has entered this container, because it found no text for it. The walk computes no text for the
            # container again and folds the container's number.
            return f"container-ref({walked[id(value)][0]})"
        # The text of a value is computed in one mode: with _FOLD_NAMED_FOR_ALIAS for an alias, with fold_named if
        # fold_module_attrs is set, and without fold_named otherwise. With fold_named, a helper that the function calls
        # is folded with the module attributes that the helper reads. With fold_module_attrs, a value without a text in
        # that mode is entered below. The value's text without fold_named is not used instead, because that text leaves
        # out the functions and the types that a helper reads as module attributes. The entered text holds them.
        first = _FOLD_NAMED_FOR_ALIAS if for_alias else bool(fold_module_attrs)
        try:
            return _canon_value(value, seen, first) + _declared_types_best_effort(value)
        except (_Unfingerprintable, RecursionError):
            pass
        if fold_module_attrs:
            try:
                entered = _canon_entered(value)
            except RecursionError:
                # The walk of the value exceeded Python's recursion limit, so the value gets the placeholder of its
                # type. walked keeps the values that the walk entered below this level. The walk folds a later meeting
                # with one of them as a reference, and the text then holds no content for that value.
                entered = None
            if entered is not None:
                return entered
        if opaque is not None:
            opaque.append(value)
        return f"<opaque:{type(value).__name__}>"

    def _canon_entered(value: Any) -> Optional[str]:
        # A function without a text does not get one placeholder. The walk enters it, as it enters func itself. The text
        # then holds every value in it that has a text, and opaque holds only the values in it that have none. A helper
        # that reads math.sin through a module beside a class of the user's own therefore keeps math.sin in the text.
        # Two bodies whose jitted helpers are different objects with the same code and the same values match. The walk
        # also enters a tuple, an enum class and an enum member, because numba compiles a function that calls a helper
        # that one of them holds, as in OPS[0](x) or Op.ADD.value[0](x). It enters a list too, and a dict whose items
        # _canon_dict can put in order, because the definition of an @intrinsic can take a function from either and
        # compile it into the caller. _canon_value enters a set as well. The walk gives a set one placeholder, because a
        # set has no order that is the same in every process. _canon_linked enters a @guvectorize function, a @stencil
        # function and a jitclass.
        if isinstance(value, dict):
            return _canon_dict(value)
        if isinstance(value, _ENTERED_CONTAINERS):
            # walked records the container before the walk enters it. _canon folds a container that walked holds as a
            # reference, so the walk enters each container once. It meets a container that holds itself again while it
            # walks that container. A list that a program appended to itself holds itself. An enum class holds itself if
            # a program assigns a value that holds the class to the _value_ of a member. Sixty tuples, each of which
            # holds the one before it twice, have 2**60 paths to the first, and the walk enters each tuple once.
            _record(value)
            return _canon_container(value)
        if isinstance(value, (GUFunc, StencilFunc, JitClassType)):
            return _canon_linked(value)
        if isinstance(value, Dispatcher):
            kind, helper = "dispatcher", getattr(value, "py_func", None)
        elif isinstance(value, DUFunc):
            kind, helper = "dufunc", getattr(value, "__wrapped__", None)
        elif isinstance(value, CompileResultWAP):
            kind, helper = "cresfunc", getattr(value, "_numbox_py_func", None)
        else:
            kind, helper = "function", value
        if type(helper) is not FunctionType:
            return None
        # A jitted helper is not appended to opaque, so its text must separate it from every helper that compiles to
        # different code. The text has the form that _canon_value gives a helper with a fingerprint. The body of the
        # Python function comes first, then what numba compiled it with. A Python function that the walk meets again,
        # or that reaches itself, has the number of its first meeting in place of its body. The rest of the text
        # stays, because two dispatchers of one Python function can differ in it. The walk can meet the helper first
        # in func or in the definition of an intrinsic. It folds the module attributes that the helper reads in both
        # cases.
        met_before = id(helper) in walked
        if met_before:
            body = f"ref({walked[id(helper)][0]})"
        else:
            _record(helper)
            body = _fingerprint_function_best_effort(helper, opaque, walked, True, for_alias)
        if kind == "function":
            # numba compiles a call of a plain function through the @overload that is registered for it. The text
            # holds the options of the overload that @register_jitable registers. The implementation of another
            # @overload has no text, and two functions with the same code can have two implementations. Such a
            # function is therefore appended to opaque as well. That happens at every meeting, because the walk can
            # have met the code of the function before, as the Python function of a jitted helper.
            registration = _jitable_text(value)
            if registration is None and opaque is not None:
                opaque.append(value)
            return f"function-besteffort({body}{registration or ''})"
        # cres keeps the dispatcher that it compiled on the wrapper. That dispatcher was declared with the signature
        # of the cres function.
        compiled = getattr(value, "_numbox_dispatcher", None) if kind == "cresfunc" else value
        options = _canon(dict(getattr(compiled, "targetoptions", {}) or {}))
        declared, complete = _declared_types_with_a_text(compiled)
        if not complete and opaque is not None:
            # The helper was declared with a type that names an object of the process by its address, or it
            # compiles with a pipeline that is not a class. No text describes either, so the helper itself is appended
            # to opaque. The text keeps the declarations that have a text.
            opaque.append(value)
        return f"{kind}-besteffort({body};{options}{declared})"

    def _canon_container(value: Any) -> str:
        if isinstance(value, (tuple, list)):
            return f"{_sequence_name(value)}[" + ",".join(_canon(v) for v in value) + "]"
        if isinstance(value, enum.EnumMeta):
            members = (f"{name}={_canon(member.value)}" for name, member in sorted(value.__members__.items()))
            return f"enumclass({value.__qualname__};{','.join(members)})"
        return f"enummember({type(value).__qualname__}.{value.name}={_canon(value.value)}{_member_content(value)})"

    def _canon_dict(value: dict) -> Optional[str]:
        # Two dicts with the same items can differ in the order in which a program filled them, and a dict that a
        # program fills from a set has another order in each process. The walk therefore enters a dict only if it can
        # take the items in the order of the texts of their keys: each key has a text, and no two keys have the same
        # text. The caller gives any other dict one placeholder, as it gives a set. The texts of the keys only decide
        # the order. The walk computes them without fold_named, because more values have a text in that mode. A
        # function that calls a function without a text through a module is one of them.
        items = list(value.items())
        try:
            keys = [_canon_value(key, seen) for key, _ in items]
        except _Unfingerprintable:
            return None
        if len(set(keys)) < len(keys):
            return None
        _record(value)
        ordered = sorted(zip(keys, items), key=lambda pair: pair[0])
        return "dict[" + ",".join(f"{_canon(key)}:{_canon(held)}" for _, (key, held) in ordered) + "]"

    def _canon_linked(value: Any) -> Optional[str]:
        # numba links the kernel of a @guvectorize or @stencil function, and each method of a jitclass, into the code
        # that calls it. _compiled_functions returns these functions, and _reachable_aliases enters them too. The walk
        # enters each of them as it enters a helper, so the text holds their code and what they read. No text describes
        # how numba compiles the value itself, such as the layout of a @guvectorize function, the options of a @stencil
        # function or the fields of a jitclass. The value is therefore appended to opaque as well. A value that the walk
        # meets again has the number of its first meeting in place of its functions. If numbox cannot find one of the
        # functions, the value keeps the one placeholder of its type.
        kind = "gufunc" if isinstance(value, GUFunc) else "stencil" if isinstance(value, StencilFunc) else "jitclass"
        if id(value) in walked:
            return f"{kind}-ref({walked[id(value)][0]})"
        functions = _compiled_functions(value)
        if any(type(function) is not FunctionType for function in functions):
            return None
        _record(value)
        if opaque is not None:
            opaque.append(value)
        bodies = []
        for function in functions:
            if id(function) in walked:
                bodies.append(f"ref({walked[id(function)][0]})")
            else:
                _record(function)
                bodies.append(_fingerprint_function_best_effort(function, opaque, walked, True, for_alias))
        return f"{kind}-besteffort({','.join(bodies)})"

    def _canon_const(const: object) -> str:
        # A nested function, such as the codegen function of an @intrinsic, a lambda or a generator expression, is
        # folded in the same way as the function itself. Two of them that differ only in a name that they use, such as
        # builder.fadd and builder.fsub, compile to different code. Python 3.12 and later inline a list, set or dict
        # comprehension into the function, so its names are already the function's own.
        if isinstance(const, CodeType):
            inner = ",".join(_canon_const(c) for c in const.co_consts)
            return (
                f"code({const.co_code.hex()};flags={const.co_flags};argc={const.co_argcount};"
                f"kwonly={const.co_kwonlyargcount};names={','.join(const.co_names)};{_parameters_text(const)}"
                f"consts=[{inner}])"
            )
        return _canon(const)

    code = func.__code__
    cells = []
    closure_vals = {}
    for name, cell in zip(code.co_freevars, func.__closure__ or ()):
        try:
            contents = cell.cell_contents
        except ValueError:
            cells.append(f"{name}=<empty-cell>")
            continue
        cells.append(f"{name}={_canon(contents)}")
        closure_vals[name] = contents
    global_names = _loaded_global_names(code)
    hashed_globals = [
        f"{name}={_canon(func.__globals__[name])}"
        for name in sorted(global_names)
        if name in func.__globals__
    ]
    module_attrs = ""
    if fold_module_attrs:
        # The module attributes that the function reads are folded in the same way as _fingerprint_function folds them
        # with fold_named. An attribute whose value has no fingerprint gets the text that _canon gives it, in the same
        # way as a global without a fingerprint.
        referenced = _referenced_global_names(code)
        namespace = {n: func.__globals__[n] for n in referenced if n in func.__globals__}
        defaults = func.__defaults__ or ()
        namespace.update(zip(code.co_varnames[code.co_argcount - len(defaults):code.co_argcount], defaults))
        namespace.update(func.__kwdefaults__ or {})
        namespace.update(closure_vals)
        try:
            module_attrs = _fingerprint_module_attrs(referenced, namespace, seen,
                                                     _FOLD_NAMED_FOR_ALIAS if for_alias else True, _canon,
                                                     _attribute_paths(code),
                                                     _read_through_builtins(func, global_names),
                                                     _attribute_names(code))
        except (_Unfingerprintable, RecursionError):
            module_attrs = ";module_attrs=<opaque>"

    def _kwdefaults_text() -> str:
        items = sorted((_canon(k), _canon(v)) for k, v in (func.__kwdefaults__ or {}).items())
        return "dict[" + ",".join(f"{k}:{v}" for k, v in items) + "]"

    return (
        f"besteffort({_module_name(func)}:{func.__qualname__};{_canon_const(code)};"
        # Each default, a keyword-only one included, is folded on its own, so an @intrinsic bound as a default, as in
        # "def step(x, sc=sc)", is walked as a closure value is. When every default has a text, the result is the text
        # of the tuple and of the dict.
        f"defaults=tuple[{','.join(_canon(d) for d in func.__defaults__ or ())}];"
        f"kwdefaults={_kwdefaults_text()};"
        f"closure=[{';'.join(cells)}];globals=[{';'.join(hashed_globals)}]{module_attrs})"
    )


# ---- numba types and signatures ----

def _type_identity(ty: Type) -> tuple[str, bool]:
    """Return ``(digest, cacheable)`` for the numba type ``ty``: a SHA-256 that is the same in every process, and
    whether code typed with ``ty`` may be cached.

    A dispatcher type, or a container type that holds one, is not cacheable. A Record type is hashed by its ``str``, a
    dispatcher type by the fingerprint of its Python function, and any other type by numba's mangled name for it.
    """
    cacheable = True
    ty_str = str(ty)
    if isinstance(ty, DispatcherType):
        # A dispatcher type holds the address of its Python function, which differs from one process to the next. A
        # signature that holds one misses numba's on-disk index in every process, and numba appends a new data entry
        # each time, so the cache files grow without bound.
        cacheable = False
        try:
            body = "dispatcher(" + _fingerprint_function(ty.dispatcher.py_func, set()) + ")"
        except (_Unfingerprintable, RecursionError):
            body = "dispatcher-besteffort(" + _fingerprint_function_best_effort(ty.dispatcher.py_func) + ")"
    elif "Record(" in ty_str:
        # numba mangles a Record type with its _code, a counter of the order in which the process creates types, so
        # the mangled name differs between a fresh process and one that has created other types first. The str of a
        # Record describes its fields, so the str is hashed instead.
        body = "structural(" + ty_str + ")"
    else:
        body = mangle_type_or_value(ty)
    if cacheable and "CPUDispatcher(" in ty_str:
        # A dispatcher inside a container type, such as a tuple, makes the type uncacheable as well.
        cacheable = False
    return hashlib.sha256(body.encode("utf-8")).hexdigest(), cacheable


def _signature_identity(sig: Signature) -> tuple[str, bool]:
    """Return ``(text, cacheable)`` for the numba signature ``sig``: the digests of its return and argument types, and
    whether all of them are cacheable, as :func:`_type_identity` returns them."""
    ret_hash, ret_ok = _type_identity(sig.return_type)
    arg_ids = [_type_identity(a) for a in sig.args]
    text = ret_hash + "(" + ",".join(h for h, _ok in arg_ids) + ")"
    cacheable = ret_ok and all(ok for _h, ok in arg_ids)
    return text, cacheable


# ---- Effective jit flags ----
#
# The compile_kernel digest and the make_graph kernel fingerprint fold the jit options, so that a change of an option
# changes the name of the compiled code. The two functions below are defined here rather than in compile_kernel, so that
# builder can use them without importing compile_kernel, whose import sweeps orphaned anchors. The NUMBA_* settings
# that those names fold come from numbox.core.cache_key.

def _effective_flags(jit_options: dict | None) -> dict:
    """Return numbox's default jit options updated with ``jit_options``, without ``cache``.

    ``cache`` determines only whether the code is written to disk, not what numba emits, so a name that folded it would
    give identical binaries different names. Every other option, such as ``fastmath``, ``error_model`` or
    ``boundscheck``, can change the code and is kept.
    """
    opts = {**_default_jit_options, **(jit_options or {})}
    return {k: v for k, v in opts.items() if k != "cache"}


def _flags_canon(flags: dict) -> tuple[str, bool]:
    """Return ``(text, canonical)`` for the jit options ``flags``.

    ``canonical`` is False if the value of an option has no fingerprint, such as a ``pipeline_class`` or ``locals``
    that hold numba types; the text is then the ``repr`` of the sorted items. The caller must then compile without a
    cache, because a name that does not include an option cannot distinguish the binaries that the option produces.
    """
    try:
        return _canon_value(flags, set()), True
    except (_Unfingerprintable, RecursionError):
        return repr(sorted(flags.items(), key=repr)), False
