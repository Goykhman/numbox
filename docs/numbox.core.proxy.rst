numbox.core.proxy
=================

Overview
++++++++

When one numba function calls another, numba links a copy of the callee's compiled code into the caller. For a few
small functions, the cost of these copies is negligible. For a function that many jitted callers share, each caller's
compiled code embeds its own copy of the callee, and each cached caller stores that copy on disk.

:func:`~numbox.core.proxy.proxy.proxy` separates the caller from the callee. The decorated function, called the proxied
function below, is compiled when its module is imported, for the signature passed to the decorator. A caller's compiled
code holds a declaration of the compiled function and a call to it, not a copy. The compiled function therefore exists
in one place.

The drawback is that LLVM cannot inline the call. The decorator is therefore suited to functions whose work takes longer
than the call itself. numbox uses it mainly for its bindings: a binding is a proxied function that wraps one C function,
such as the bindings to libc and to SQLite in :doc:`numbox.core.bindings`. Any function that many cached callers share
is a candidate.

Using the decorator
+++++++++++++++++++

Decorate the function with its signature. The signature is required, because the body is compiled at import time,
before any call could supply argument types. `Where the function may start`_ explains the length of the module docstring
below. The following example is saved as ``mymodule.py``:

.. code-block:: python

    """A module with a proxied function and a cached caller.

    The @proxy line must be on line 8 of the file or later; this docstring makes the room.
    """
    from numba import float64, njit
    from numbox.core.proxy.proxy import proxy


    @proxy(float64(float64), jit_options={"cache": True})
    def scale(x):
        return 2.0 * x


    @njit(cache=True)
    def total(xs):
        acc = 0.0
        for x in xs:
            acc += scale(x)
        return acc

After the decoration, the name ``scale`` refers to a numba dispatcher for a small wrapper that numbox generates around
the compiled body. The wrapper is named ``__scale``, so expect that name, not ``scale``, in numba's messages. Python
code calls ``scale`` as before. Jitted code such as ``total`` calls the body by a name that numbox registers in every
process, the alias that `Caching`_ describes. When ``total`` is cached, its cache entry holds that name instead of a
copy of the body's code. A call succeeds when numba can convert the argument to the signature's type, such as an ``int``
for a ``float64``. A call from Python with any other type raises numba's ``TypeError: No matching definition for
argument type(s)``; from jitted code, such a call fails to compile, and numba reports a failed cast to the signature's
type.

The body is cached only on request. The second argument, ``jit_options``, is passed to ``njit`` for the body and for
the generated wrapper. Pass ``{"cache": True}`` as above, or pass ``numbox.core.configurations.jit_options``, the
setting numbox's own bindings use. That setting enables caching unless the ``NUMBOX_JIT_OPTIONS`` environment variable
disables it. It also disables caching when numba can write no cache for numbox's own files, and your function is then
not cached either (:doc:`numbox.core.configurations`). Under ``NUMBA_OPT=0``, a debugging setting, numba does not cache
a caller of a proxied function and warns that the caller uses dynamic globals; the caller then compiles on every run.

A function that you define inside another function, such as a factory that makes one proxied function for each value it
receives, has its body cached but its wrapper compiled in every process. The wrappers of two such functions share a name
and a line, and a wrapper that numba loads from the cache keeps the symbol name that it had in the process that cached
it. Both could therefore have one symbol name in a process that loaded one of them from the cache and compiled the
other. A jitted function that received the first function as a first-class function value could then run the body of the
second function. The wrapper is small and compiles quickly, but the compile time grows with the number of such functions
that a process makes. A function at module level is treated the same way if the process already decorated a function of
the same name in the same module that is not nested in another function, as when a module defines a function twice. The
wrappers of the two functions share a name too. :func:`~numbox.core.cache_key.explain_cache_key` raises a ``ValueError``
for the dispatcher of such a function. If the body is cached, pass the function's ``.as_func`` to see the key of the
body.

.. _proxy_where_the_function_may_start:

Where the function may start
----------------------------

The function's first decorator line must be on line 8 of its file or later. That line is the ``@proxy`` line, or the
topmost decorator when others are stacked above it, because Python records the line of a decorated function as the line
of its first decorator. numbox compiles the generated wrapper as though it were defined at that line of your file, so
that numba caches the wrapper with your module and detects your edits. The wrapper of a function defined inside another
function is not cached, as described above, and is also compiled as though it were defined at that line. The wrapper's
own source has seven lines of helper code above its decorator. That decorator therefore cannot be above line 8. A
function nearer the top is refused at import with a ``ValueError`` that says where to move it. In the example, the
module docstring moves the ``@proxy`` line to line 8 or later.

Other decorators may be stacked above ``@proxy``. A decorator between ``@proxy`` and ``def`` runs first, so numba
compiles whatever that decorator returns in place of your function. Put a decorator there only if it returns the
function unchanged.

A proxied function cannot take ``*args`` or ``**kwargs``. Such a function fails at import.

Default arguments
-----------------

For a function with default arguments, pass ``@proxy`` a list of signatures. The first is the main signature. Each
further signature describes a call that omits trailing defaulted parameters. In such a signature, each omitted parameter
appears as numba's ``Omitted`` type, constructed with the default value:

.. code-block:: python

    """A proxied function with a default argument.

    The @proxy line must be on line 8 of the file or later; this docstring makes the room.
    """
    from numba import float64, njit
    from numba.types import Omitted
    from numbox.core.proxy.proxy import proxy


    @proxy([float64(float64, float64), float64(float64, Omitted(1.3))])
    def shift(x, y=1.3):
        return x + y


    @njit
    def use(x):
        return shift(x) + shift(x, 2.0)   # 2.3 + 3.0 for x = 1.0

Exceptions
----------

If the body raises an exception, a call to ``scale``, from Python or from jitted code, does not propagate it. The call
reaches the body through its C entry point, of the kind that ``@cfunc`` builds. That entry point cannot propagate a
Python exception to its caller. Python prints the exception to stderr below a line that begins
``Exception ignored in:``. The call returns a zero of the signature's return type. If the body can raise, pass the
function as a value, as the next section shows, or report failure through the return value.

.. _proxy_passing_as_value:

Passing the function as a value
+++++++++++++++++++++++++++++++

Jitted code that takes a function as an argument needs a function value, not a dispatcher. The dispatcher's attribute
``.as_func`` is such a value for the main signature: a `first-class function value
<https://numba.readthedocs.io/en/stable/reference/types.html#functions>`_. When you pass ``.as_func``, an exception
raised in the body propagates. The receiving function also remains cacheable. The following example is saved in a second
file, ``callers.py``:

.. code-block:: python

    from numba import njit

    from mymodule import scale


    @njit(cache=True)
    def apply(f, x):
        return f(x)


    apply(scale.as_func, 3.0)

Read ``.as_func`` in Python and pass the value to the jitted function as an argument. Jitted code cannot read an
attribute of a dispatcher, and ``scale.as_func`` inside a jitted function fails to compile. The value has only the main
signature, so a call through it must pass every parameter: ``shift.as_func`` takes two arguments, and the default for
``y`` applies only to calls of ``shift`` itself.

An exception raised inside the body propagates out of a call made through ``.as_func``. To keep that propagation, let
numba infer the type of the parameter that receives the value, as ``apply`` does. The value then keeps its own type,
which numba prints as ``DeriveFunctionType[float64(float64)]``, and the exception propagates.

If the parameter is declared as a plain numba function type instead, numba converts the value to a plain function
value when Python code passes it to the jitted function. The jitted function calls the body through its C entry point.
An exception is then discarded, as it is for a call to the dispatcher. Such a declaration is
``@njit(float64(FunctionType(float64(float64)), float64))``, with ``FunctionType`` from ``numba.types``.

Do not pass the dispatcher itself, as in ``apply(scale, 3.0)``. numba derives the type of that parameter from the
dispatcher object. The type's name includes the memory address of the function that the dispatcher wraps, an address
that differs in every process. A cached ``apply`` then recompiles on every run and adds a cache entry each time.
``.as_func`` has the same type in every process, so ``apply`` compiles once and loads from the cache after that.

Below numba 0.68.0, a tuple that mixes ``.as_func`` with a function value of another type, such as a ``@cfunc``, an
``@njit`` function compiled for a signature, numba's own ``CompileResultWAP`` or an ``.as_func`` of another signature,
can fail with an ``AssertionError`` that has no message. numba 0.68.0 accepts such a tuple. A lazily compiled ``@njit``
function that takes as many arguments as an ``.as_func`` cannot share a tuple with it on any numba version: the call
raises a ``TypeError``. The :ref:`work page <derive_mixed_function_values>` lists this limit alongside related ones.
For reference, the value's class is :class:`~numbox.utils.derive_wap.DeriveWAP` and its numba type is
:class:`~numbox.utils.derive_wap.DeriveFunctionType`.

.. _proxy_optional_c_symbols:

Optional C symbols
++++++++++++++++++

A binding to a C library can name a symbol that older versions of the library lack.
:func:`~numbox.core.proxy.proxy.proxy_if_available` takes the loaded library and first checks it for an attribute with
the decorated function's name. The function must therefore be named after the C symbol. The following example is saved
as ``mybindings.py``:

.. code-block:: python

    """A binding to a C symbol that may be absent.

    The decorator line must be on line 8 of the file or later; this docstring makes the room.
    """
    from numba import float64
    from numba.types import ExternalFunction
    from numbox.core.bindings.utils import load_lib
    from numbox.core.proxy.proxy import proxy_if_available

    lib = load_lib("m")
    _cos = ExternalFunction("cos", float64(float64))


    @proxy_if_available(lib, float64(float64))
    def cos(x):
        return _cos(x)

:func:`~numbox.core.bindings.utils.load_lib` opens the library in global symbol mode, so that compiled code can resolve
its symbols; a ``ctypes.CDLL`` opened without that mode is not visible to the compiled code. The body calls the C
function through numba's ``ExternalFunction``, which names the symbol and its C signature. numbox's own bindings call a
private helper instead, ``_call_lib_func``, which serves only the symbols in numbox's table
``numbox.core.bindings.signatures``. Every libm has ``cos``, so ``proxy_if_available`` never returns a stub in this
example. The example uses ``cos`` in place of a symbol such as ``sqlite3_changes64``, which SQLite added in
version 3.37. numbox guards that symbol in the same way.

If the symbol is present, the result is an ordinary proxied function. If it is absent, the result is a stub: a Python
call raises ``NotImplementedError``, and a jitted caller fails to compile with a ``TypingError`` that names the binding
and says that its C symbol is missing. The stub has no ``.as_func``, so code that passes the function as a value checks
for it first:

.. code-block:: python

    from callers import apply
    from mybindings import cos

    if hasattr(cos, "as_func"):
        apply(cos.as_func, 0.0)

.. _proxy_caching:

Caching
+++++++

After a caller is cached, three things can change: the proxied function, when you edit it; numbox, when you upgrade it;
and the C library that a binding calls. numbox repairs the first two cases automatically and reports the third.

After you edit a proxied function
---------------------------------

Cached callers in other files still refer to the old version. On the next run, numbox recompiles each of them and
warns once per stale cache entry::

    StaleProxyCacheWarning: numbox: discarding a stale numba cache entry and recompiling: pipeline.vec_scale-7.py312
    references numbox alias(es) this process cannot call (the compiled body, signature or jit_options changed
    since the caller was cached, the binding is no longer available, or two functions in this process share the
    alias): numbox_pxy_scale_e653de386ea6678b

The first name in the warning is the caller's cache entry: its module, its function, the line of its decorator and the
Python version, here a caller ``vec_scale`` in a module ``pipeline``. In later runs, numbox issues no such warning. You
do not need to clear the cache. numba itself recompiles the callers in the same file as the proxied function, because it
detects that the file has changed. The repair covers callers decorated with ``@njit``, ``@vectorize``, ``@guvectorize``
and ``@cfunc``. It covers a caller that calls the function and a caller that holds ``.as_func`` as a module-level
constant; see `Holding the function as a module-level constant`_.

The name at the end of the warning is the alias of the compiled body: a symbol that numbox registers in each process,
through which callers reach the body. numbox computes the alias from the body's code and the values it captures
(closure variables, defaults, the globals it reads and the values it reads as attributes of a module, such as
``helpers.op``), from the function's module and name, and from its signature and jit options. The same body therefore
has the same alias in every process. Python names the module of the main script ``__main__``, and a worker process
that ``multiprocessing`` starts with ``spawn`` imports the script as ``__mp_main__``. numbox uses ``__main__`` in both:
in the names that it writes itself, and wherever numba's text of the signature or Python's text of the jit options
holds ``__mp_main__``. A function of the script therefore normally has one alias in the program and in its workers. It
has another alias in a worker if something else that the alias holds differs there. numbox does not replace the name
in numba's text of a numba type that the function reads, for example. That text names the script's module for
``types.NamedTupleClass`` of a class of the script, so a function that reads such a type has another alias in a
worker. A program that imports the script as a module computes another alias for the function. A function that reads a
value without a fingerprint can also have another alias in a process that received the function by pickle. :ref:`The
utils page gives the reason for a digest <utils_weaker_fingerprint_in_a_worker>`, and it is the same for an alias. Any
change to those inputs renames the alias. A caller that holds ``.as_func`` as a module-level constant refers to the
alias with ``_jit`` appended, and the warning then shows that name.

numba's cache key for a caller :ref:`does not include the callees <cache_key_leaves_out>`, so numbox checks each cache
entry as numba loads it, and discards and recompiles an entry that refers to an alias this process has not registered.
Without the check, the entry would load with the old alias, and the process would end in a segmentation fault or an
``LLVM ERROR: Symbol not found`` abort. The check does not depend on import order: a caller imports the module of the
function it calls, that module imports ``numbox.core.proxy.proxy``, and the check is installed when that module is
imported.

.. _proxy_after_upgrade:

After you upgrade numbox
------------------------

numbox's version is part of the cache key of every proxied function, as :doc:`numbox.core.cache_key` explains. The first
run after an upgrade therefore compiles each proxied body and each cached wrapper once more and caches them again. The
alias does not include the version, so cached callers load as before. A release that changes the code of one of numbox's
bindings renames that binding's alias. A release that changes how aliases are computed renames every alias, including
the aliases of your own proxied functions. numbox repairs each affected cached caller in the first run after such a
release and issues one warning of the kind shown above per caller. The recompilation and the repairs are one-time costs.
A caller that holds a numbox binding as a module-level constant is repaired in the same way.

An upgrade from numbox 0.7.10 or earlier compiles every cached caller of a proxied function once more. numbox warns once
for each cache entry of a caller that is cached under numba's key alone. `After an upgrade from, or a downgrade to,
numbox 0.7.10 or earlier`_ gives the reason.

.. _proxy_alias_collision:

If numbox warns of an alias collision
-------------------------------------

An :class:`~numbox.core.proxy.proxy.AliasCollisionWarning` means that two different proxied functions computed the
same alias. The alias can include a captured value only if the value is the same in every process. A numba
``ExternalFunction`` is the same in every process, and so is a C function reached as an attribute of the loaded
library, such as ``lib.strlen``. A ctypes function built from a raw integer address is not the same in every process,
because address space layout randomization changes the address from one process to the next. numbox therefore excludes
such a function from the alias. Two bodies that differ only in such a value then have the same alias, because numbox
cannot distinguish them.

The remedy is to reach the C function as an attribute of the loaded library rather than through a pointer built from
an address. Until you apply it, numbox assigns the second body a name that is used only in this process and stops using
the shared alias. Cached callers of either body then recompile in every process instead of running the wrong body.
Registering the same body twice is not a collision. After a module reload, or when a function that builds proxied
functions is called twice with equal arguments, the alias is pointed at the new compilation and numbox keeps using it.

The alias holds the name and the members of an enum class, and does not identify the class. Two enum classes with the
same qualified name and the same members therefore have one text in the alias. numba can compile them as two types: in
compiled code, ``K.A is FIXED.A`` is ``False`` if ``K`` and ``FIXED`` hold two such classes. numbox compares the enum
classes that two bodies with one alias read, as it compares the values that the alias leaves out. Two bodies are a
collision if they differ only in the enum class that a variable holds and the two classes have one text. That holds
for every kind of enum, including where numba compiles the same code for both bodies. A module reload creates the
classes of the module again, and a function that defines a class creates one at each call. A body that reads such an
enum class or such a named tuple class is therefore also a collision when it is registered again, although both
bodies compile to the same code. numbox compares the bodies of one process only. If a later run binds the variable to
the other class, a cached body keeps the code of the earlier run. Delete the cache files of the function after such a
change.

The alias holds the dtype, the shape, the strides and a hash of the values of a NumPy array, and it holds no address.
numba writes the values of an array that a function reads in a global into the code if the array is C- or
Fortran-contiguous and has at most 10**6 bytes. A function that reads any other array holds the address of the array,
and it reads the values that the array holds when it runs. numbox therefore compares such arrays between two bodies with
one alias, as it compares enum classes. Two bodies are a collision if they differ only in which of two such arrays a
variable holds and the two arrays have the same description. That holds also where numba compiles the same code for both
bodies, as it does for two bodies that read only the shape of the array. A module reload creates the arrays of the
module again, and a function that creates such an array creates one at each call. A body that reads such an array is
therefore also a collision when it is registered again.

numba's cache key for a body holds the body's bytecode and a pickle of the values in its closure, and numbox adds the
alias. Two cached bodies with one alias therefore have one key if they differ only in a value that a global or a module
attribute holds. numbox compiles the second such body of a process without numba's cache, because numba would otherwise
load the code of the first for it. numbox also empties the cache index of the function. A later process can create the
two bodies in the other order, and it would otherwise load the entry of the first body for the other. The index also
holds the entries of the other bodies defined at the same source lines, such as the other products of a factory. numba
compiles those again in every process that creates the two bodies. Two bodies that differ in a value that each captures
have a key each, and numba caches both. numbox treats two cached :func:`~numbox.utils.highlevel.cres` functions in the
same way, without a warning. :func:`~numbox.core.cache_key.explain_cache_key` raises a ``ValueError`` that names the
shared entry for a function that numbox compiled without numba's cache for this reason. A caller that holds
``.as_func`` as a module-level constant is treated differently, as `If two functions share an alias`_ explains.

The same warning can also report a ``proxy_if_available`` symbol whose availability differs between two decorations in
the same process; the message says which body callers reach.

If a C symbol disappears
------------------------

Suppose a caller of a ``proxy_if_available`` binding was cached where the library has the symbol, and later runs where
it does not. numbox does not load the caller's cache entry, and it warns with a ``StaleProxyCacheWarning``. The
compilation then fails with the same ``TypingError`` as a compilation with an empty cache. A caller that holds the
binding's ``.as_func`` as a module-level constant is treated in the same way. The entry stays in the cache, and numba
loads it again in a run in which the library has the symbol.

Strict mode
-----------

Set ``NUMBOX_PROXY_CACHE_STRICT`` to make a stale entry fail instead of being repaired, for example to make a test run
fail or to keep the entry on disk for inspection. Any value except ``0``, ``false``, ``no``, ``off`` or the empty
string, in upper or lower case, enables strict mode. numbox then raises
:class:`~numbox.core.proxy.proxy.StaleProxyCacheError` wherever it would issue a ``StaleProxyCacheWarning``, and it
leaves the entry on disk. A test run can also turn the warning itself into an error with pytest's
``-W error::numbox.core.proxy.proxy.StaleProxyCacheWarning``.

If numbox cannot check a cache entry
------------------------------------

The check reads the compiled code in each cache entry to find the aliases it refers to. If the check cannot read an
entry, because a numba release changed the entry's layout or the file is damaged, numbox loads the entry unchecked and
warns once per process with :class:`~numbox.core.proxy.proxy.UnvalidatedProxyCacheWarning`. In strict mode the load
raises :class:`~numbox.core.proxy.proxy.UnvalidatedProxyCacheError` instead.

.. _proxy_module_level_constant:

Holding the function as a module-level constant
+++++++++++++++++++++++++++++++++++++++++++++++

numba reads a module-level variable as a compile-time constant, so jitted code can read ``.as_func`` from one, although
it cannot read ``scale.as_func`` itself. The following example is saved as ``constant.py``:

.. code-block:: python

    from numba import njit

    from mymodule import scale

    SCALE = scale.as_func


    @njit(cache=True)
    def twice(x):
        return SCALE(x) + SCALE(x)

An exception raised in the body propagates, as it does when ``.as_func`` is passed as an argument, and ``twice`` is
cacheable. The compiled code of ``twice`` holds a declaration of the body's numba entry point and a call to it, under
the body's alias with ``_jit`` appended. It holds no copy of the body. LLVM therefore cannot inline the call, and a call
costs the same as a call through an argument. Choose between the two forms according to whether the caller should take
the function as a parameter.

A function that ``numba.pycc`` compiles ahead of time is the exception. It holds a copy of the body, because the loader
of an ahead-of-time module cannot resolve a name that numbox registers at run time. ``numba.pycc`` compiles only the
exported function that way. A jitted function that the exported function calls is compiled in the same way as for the
running process, and if it holds ``.as_func`` as a module-level constant, the module fails to import with an undefined
symbol. Read ``.as_func`` in the exported function and pass it to the jitted function as an argument.

numbox's check covers this form. After you edit the body, numbox discards the cache entry of ``twice``, and numba
compiles ``twice`` again, with the warning shown under `After you edit a proxied function`_. The same happens after a
numbox upgrade that changes a binding which the caller holds.

A binding that ``proxy_if_available`` may find absent is covered as well. Of the two guarded forms below, the first
defines the caller only where the binding exists, and the second defines it everywhere:

.. code-block:: python

    from numba import njit

    from mybindings import cos

    if hasattr(cos, "as_func"):
        COS = cos.as_func

        @njit(cache=True)
        def use(x):
            return COS(x)              # the caller exists only where the binding does


    MAYBE_COS = cos.as_func if hasattr(cos, "as_func") else None


    @njit(cache=True)
    def use_const(x):
        return MAYBE_COS(x)            # fails to compile where the binding is absent

Where the symbol is missing, a call of ``use_const`` fails to compile with a ``TypingError``. If ``use_const`` was
cached while the symbol was present, numbox does not load that cache entry, and it first warns with a
``StaleProxyCacheWarning``. A run with a warm cache and a run with an empty cache therefore fail with the same error.
In strict mode, numbox raises :class:`~numbox.core.proxy.proxy.StaleProxyCacheError` instead of the warning.

.. _proxy_shared_alias:

If two functions share an alias
-------------------------------

``twice`` must call the function that ``SCALE`` holds, and the compiled code of ``twice`` refers to that function only
by name. numbox therefore never registers a ``_jit`` name a second time. The first function in a process that computes
an alias receives the name. Each later function that computes the same alias receives a name of its own, which is used
only in that process. Two functions compute one alias in four cases:

- a module is reloaded, which compiles its proxied functions again;
- a function that builds proxied functions is called twice with equal arguments;
- one function is decorated twice with the same signature and options;
- two bodies differ only in a value that the alias leaves out or does not identify. Examples are a named tuple class
  of your own, the fields of a jitclass, an enum class with the same name and the same members as another, an array
  whose address numba compiles, and a value that is not the same in every process. `If numbox warns of an alias
  collision`_ describes the last three.

In a process where two functions share an alias, numbox does not load a cached caller that holds either function as a
module-level constant. Another process may create the two functions in the other order, so the alias does not identify
the function that a cached caller was compiled against. numbox discards the entry with the ``StaleProxyCacheWarning``
shown above, and numba compiles the caller again. Both occur in every such process, and strict mode raises
:class:`~numbox.core.proxy.proxy.StaleProxyCacheError` there. A caller that takes ``.as_func`` as an argument is not
affected, and its cache entry loads in every process.

The alias holds a builtin function, a NumPy ufunc, a numba type, and a function or a class of NumPy, numba, numbox or
the standard library, if the function or a function that it calls reads one by a bare name or as an attribute of a
module of your own. Two functions that differ only in such a value, as in ``K = math.sin`` and ``K = math.cos``,
therefore have an alias and a cache entry each, whether one process creates both or each of two processes creates one.
If the function reads such a value directly on a module of one of these libraries, as in ``math.sin(x)`` or
``np.sum(x)``, the value adds nothing to the alias while that module holds it under the value's own name. After a
program has assigned to the name, the alias holds the value that the name holds. The alias of a function that calls
``math.sin(x)`` therefore changes after a program runs ``math.sin = math.cos``. A function or a class of one of these
libraries has a name only while its own module holds it under its own name. After a program has exchanged two names, as
in ``math.sin, math.cos = math.cos, math.sin``, neither function has a name, and the alias holds only the kind of the
value. numbox then compares the functions that two bodies read, as described below. A name that the function's module
does not define and that Python finds in ``builtins``, such as ``abs`` in ``abs(x)``, follows the same rule. The alias
also holds a numba type that the function reads directly on such a module, as in ``numba.float64(x)``.
:ref:`numbox.utils.fingerprint <utils_fingerprint>` lists what the alias holds, and describes the exception for a module
that defines a module-level ``__getattr__``.

The alias also holds how a jitted function, a ``@vectorize`` function, a ``cres`` function or a ``@register_jitable``
function that the body calls was compiled. For a jitted function, that is its options and the types that it was declared
with. It is also the name of its pipeline class, if the function compiles with a ``pipeline_class`` other than numba's
default. For a ``@vectorize`` function, it is also the identity. For a ``cres`` function, it is the signature, the
options and the ``locals``. For a ``@register_jitable`` function, it is the options that ``@register_jitable`` was
given. The alias does not hold the implementation of an ``@overload`` that you wrote for a plain Python function.

For a ``@guvectorize`` function, a ``@stencil`` function and a jitclass that the body calls, the alias holds the code of
the kernel or of each method, and what that code reads. An edit to the code of such a function in another file therefore
gives the body another alias and another cache entry. The alias does not hold how numba compiles the value itself. For a
``@guvectorize`` function, it leaves out the signatures, the layout and the options that the decorator was given, such
as ``fastmath``. For a ``@stencil`` function, it leaves out the options, such as ``cval``. For a jitclass, it leaves out
the fields.

numbox detects a shared alias only in a process that creates both functions, and only when the process creates the
second. Two cached functions can differ only in a value that the alias leaves out and that a global or a module
attribute holds, while each process creates one of them. Both processes then use one cache entry, and the second process
runs the code that the first compiled. The first of the two functions also runs that code in a later process that
creates both, because it loads the entry before the process creates the second. numba alone loads the entry in the same
way, because its key holds no global. If you change such a value, delete the cache files of the function. numbox
compares the values that the two functions, and the functions that they call, read by a bare name or directly on a
module, as in ``helpers.K``. It also compares each plain Python function that they call, if the function has no
fingerprint and has an ``@overload`` of your own. It compares a ``@register_jitable`` function without a fingerprint in
the same way, if one of the options has no fingerprint, such as a function passed as ``inline``. numbox compares only
some kinds of value that the two functions read in another way, for example after the code has stored the module in a
local variable. Among those kinds are a ``@guvectorize`` function, a ``@stencil`` function, a jitclass, an
``@intrinsic`` function and a ctypes function pointer. numbox does not detect two functions that differ only in a value
of another kind that they read in such a way, for example a class. It also does not detect two functions that differ
only in the ``@overload`` implementation of a plain function with a fingerprint, or only in such an option of a
``@register_jitable`` function with a fingerprint. The same holds for two functions that differ only in the code of two
pipeline classes with one name in one module. numbox detects an assignment to a name of NumPy, numba, numbox or the
standard library, such as ``math.sin = math.cos``, only for a function that reads the name directly on the module, as in
``math.sin(x)``. It does not detect two functions that differ only in such an assignment if they read the name in
another way, for example on a module that they take as a default argument, as in ``def f(x, m=math)``. numbox also does
not detect two functions that differ only in a module attribute that they read with ``getattr`` or ``hasattr``, as in
``getattr(config, "SCALE")``. The same holds if they pass the module to a function as an argument, as in
``scale(config, x)``, and that function reads the attribute on its parameter, as in ``m.SCALE``.

.. _proxy_rebound_global:

If a global holds another function in a later run
-------------------------------------------------

``SCALE`` can hold a different function from the one it held in the run that cached ``twice``. That happens when
``SCALE`` is imported from a module that selects the function from a setting, and a later run selects another function.
numba treats a global as a constant, and a function loaded from the cache `keeps the value from the run that compiled it
<https://numba.readthedocs.io/en/stable/developer/caching.html#caching-limitations>`_. numba alone therefore loads the
entry of ``twice`` for as long as the file that defines ``twice`` is unchanged. The entry refers to the first function
by name, and a run that still creates the first function registers that name.

numbox records, beside the cache entry of a function, each numbox function that the function could reach when the entry
was written, and the variable that held it. The record covers a proxied function that the code calls, and a ``cres``
function or an ``.as_func`` that it holds as a constant. numbox looks for them in the globals that the code reads, in
its closure variables and default arguments, in the tuples, lists, sets and dicts among those values, and in the
attributes of the modules among them. In a module it reads each attribute whose name the code uses anywhere, as a global
or as an attribute of any value. It looks in the same places of each function that the code calls and that numba
compiles into the caller. Such a function is a jitted function, a ``@vectorize``, ``@guvectorize`` or ``@stencil``
function, a plain Python function, or a method of a jitclass. If a later run finds another function in one of these
variables, or a numbox function in another variable, numbox discards the entry, and numba compiles the caller again::

    StaleProxyCacheWarning: numbox: discarding a stale numba cache entry and recompiling: pipeline.twice-9.py312 was
    cached while its globals held other numbox functions (no longer held: numbox_pxy_scale_e653de386ea6678b_jit as
    SCALE in pipeline.twice; held now: numbox_pxy_shift_41c07be2a95d3f16_jit as SCALE in pipeline.twice)

Each item of the two lists names a numbox function by its alias, then the variable that holds the function, then the
function whose code reads the variable. An element of a tuple or a list is shown with its position, as in ``TABLE[0]``,
and an attribute of a module is shown with its name, as in ``helpers.op``. Because the record names the variable, numbox
also discards the entry after two globals have exchanged their functions. It does the same after a global that held a
numbox function is bound to a jitted function that calls the same numbox function. A function of the main script is
named with ``__main__``, even in a worker process that ``multiprocessing`` starts with ``spawn``.

A module that defines a module-level ``__getattr__`` can store an attribute when the attribute is first read. What
such a module holds then depends on what the process has run before. numbox reads only the attributes of such a module
that the code reads directly on it, as in ``pkg.helper(x)``. It reads them as numba does when it compiles the code, so
the ``__getattr__`` runs for an attribute that the module does not hold yet. numbox does this each time numba looks the
function up in its cache. An import that the ``__getattr__`` delays therefore also runs in a process that loads the
function from the cache.

The new entry replaces the old one. A program that selects the function from a setting therefore compiles its cached
callers once after each change of the setting, and loads them from the cache while the setting stays the same. numbox
discards an entry in the same way if its record is missing or cannot be read, because nothing then shows which
functions the entry calls.

The setting can also select between a numbox function and another kind of function, such as an ``@njit`` function.
numbox ends the cache key of a function with a mark while the function can reach a numbox function, as the cache_key
page explains under :ref:`The mark for a function that reaches a numbox function <cache_key_mark>`. The entries of the
two cases are therefore cached under different keys. The first run after such a change finds no entry under the key that
it looks up, and numba compiles the caller. numbox warns if the caller has an entry under the other key. If the global
now holds a numbox function, the warning names it::

    StaleProxyCacheWarning: numbox: recompiling instead of loading a stale numba cache entry: pipeline.twice-9.py312
    was cached before its globals held a numbox function, or by numbox 0.7.10 or earlier (held now:
    numbox_pxy_scale_e653de386ea6678b_jit as SCALE in pipeline.twice)

The new entry then replaces the entry without the mark. If the global now holds no numbox function, the warning says
that the entry was cached while the globals held one. The entry with the mark then stays in the cache together with the
new entry. From that run onward, the cache holds one entry for each of the two cases. numba loads the caller in both
cases for as long as the global selects the same numbox function. A program that starts with the ``@njit`` function
therefore compiles its cached callers three times in all, and a program that starts with the numbox function compiles
them twice.

In strict mode, numbox raises :class:`~numbox.core.proxy.proxy.StaleProxyCacheError` in place of each of these warnings,
and it leaves the cache unchanged.

A process that has not imported numbox computes no mark. It finds no entry with the mark, so it does not load code
that calls a numbox function, which it could not call. It compiles the caller and saves an entry of its own.

The check has three limits. numbox finds no function that the code reaches in a way that is not listed above, such as
through the implementation of an ``@overload`` that you wrote. It finds no function that the code reads on a module with
a module-level ``__getattr__`` in another way than directly, for example after the code has stored the module in a local
variable. The third limit is what the record names. It names each numbox function with the variable that holds it and
the function whose code reads the variable. It does not name the jitted function or the module that a variable holds.
numbox therefore notices that a later run bound a global to another jitted function, or to another module, only if the
record differs between the two runs. The record is the same in both runs in cases such as these:

- The two jitted functions call their numbox functions through one helper that both call. The record names the helper.
- The two jitted functions have the same module and qualified name and call the same numbox functions. Two functions
  that an ``if`` branch and its ``else`` branch define under one name can be such a pair. For the same reason, two
  closures that one factory returned leave the record unchanged when a later run exchanges them between the caller's
  variables.
- numbox finds both jitted functions in another of the places listed above as well. An attribute of a module is such a
  place. In a caller that calls a global named ``op`` and reads a constant on the module ``fast``, numbox also reads
  ``fast.op``, because the code uses the name ``op``.
- numbox finds both modules in another place before it reaches the global. It reads the attributes of a module once for
  each function, under the first name that leads to the module, and it takes the variables of a function in the order
  of their names. Such a place is a variable whose name comes first. It holds one of the modules, or a dict that holds
  both, such as the one that ``globals()`` returns.

In each of these cases numba loads the entry, as it does without numbox, and the caller calls the functions as the
earlier run held them.

.. _proxy_after_0_7_10:

After an upgrade from, or a downgrade to, numbox 0.7.10 or earlier
------------------------------------------------------------------

numbox 0.7.10 and earlier cached every function under a key without the mark and kept no record. An entry that one of
those releases wrote does not show which functions it calls. In the first run after an upgrade, numba therefore compiles
each cached function of yours that can reach a numbox function once more. That covers every cached caller of a proxied
function, such as a numbox binding, and every cached caller that holds a ``cres`` function or an ``.as_func`` as a
constant. numbox issues the second warning shown above once for each cache entry of such a function that lies under
numba's key alone, as the entries of a ``numba.njit`` function do. A function has one cache entry for each signature
that numba compiled, and a ``@guvectorize`` function has further entries for its wrapper. The new entry replaces the old
one, and later runs load it without a warning. numbox does not warn for a keyed function, such as one decorated with
:func:`~numbox.core.cache_key.numbox_njit`. A keyed function compiles again after every upgrade, as the cache_key page
explains under :ref:`after you upgrade numbox <cache_key_after_upgrade>`. In strict mode, that first run raises
:class:`~numbox.core.proxy.proxy.StaleProxyCacheError` instead. Delete the cache files before a strict run, or run once
without ``NUMBOX_PROXY_CACHE_STRICT``.

numba cannot save the new entries in a cache directory that is read-only at run time. Each run with such a directory
compiles those callers again and repeats the warning. Build such a cache again with the new release. The configurations
page lists what a run must share with the build under :ref:`If the cache directory is read-only at run time
<read_only_cache_directory>`.

The same run replaces an entry that numbox 0.7.9 or earlier wrote for a caller that holds a function value as a
module-level constant. Those releases linked a copy of the body into a caller of this form. Such an entry holds that
copy and names no alias, so numbox's check finds nothing in it to test. Under those releases, the caller kept running
the body as it was when the entry was written, even after an edit to the body.

One case requires a manual step. numba still loads an entry of an earlier release in a run in which numbox finds no
numbox function that the caller can reach, because the key of such a run has no mark either. That happens in two
situations:

- the global held a numbox function when the earlier release cached the caller, and it now holds a function that is not
  a numbox function;
- the caller reaches the function in a way that is not among those that `If a global holds another function in a later
  run`_ lists.

The caller then calls the function that it reached in the run that cached it. A process that has not imported numbox
cannot call that function, and it can end in a segmentation fault when numba loads such an entry. In both situations,
delete the caller's cache files once after the upgrade. numba compiles the caller again, and numbox checks the new entry
from then on. The names of the files are the module, the function, the line of its decorator and the Python version,
here ``constant.twice-8.py312.nbi`` and ``constant.twice-8.py312.1.nbc``. They are:

- in a subdirectory of ``NUMBA_CACHE_DIR`` named after the source's directory, if that variable is set;
- otherwise in the ``__pycache__`` directory beside the caller's source;
- or in numba's user cache directory, if numba could not write that ``__pycache__``; the configurations page explains
  :ref:`where numba writes the cache <where_the_cache_lands>`.

Saving the caller's source file again has the same effect, because numba compiles a function again when its file has a
newer modification time. A caller decorated with :func:`~numbox.core.cache_key.numbox_njit` needs neither step. Its
cache key includes numbox's version, so it compiles again after every upgrade.

After a downgrade, the earlier release computes no mark. It therefore finds no entry that a release after numbox 0.7.10
wrote for a caller that could reach a numbox function. It compiles the caller and saves an entry without the mark,
unless the cache already holds one. If you upgrade again, the first situation above applies to that entry.

The cache already holds an entry without the mark if a release after numbox 0.7.10 cached the caller in a run in which
the global held a function that is not a numbox function. The earlier release loads that entry whatever the global
holds, as it loads an entry of its own, and the caller calls the function of that run. Delete the caller's cache files
before the downgrade if the global has held both kinds of function.

An entry that numbox 0.7.10 itself wrote has no mark, so this release changes nothing for a downgrade from numbox 0.7.10
to numbox 0.7.9 or earlier. For a caller that holds ``.as_func``, the older release does not register the name that the
entry refers to, so its check discards the entry, warns once and compiles the caller again. A caller that holds a
``cres`` function as a constant is not safe after such a downgrade, as the utils page explains under :ref:`holding the
value as a module-level constant <cres_module_level_constant>`.

Modules
+++++++

numbox.core.proxy.proxy
-----------------------

.. automodule:: numbox.core.proxy.proxy
   :members:
   :show-inheritance:
   :undoc-members:
