numbox.utils
============

The rest of numbox depends on the modules of ``numbox.utils``. A program can also use several of these modules directly.
:func:`~numbox.utils.highlevel.make_structref` defines a numba StructRef in one call.
:func:`~numbox.utils.highlevel.cres` compiles a function into a value that jitted code can take as an argument, an
instance of :class:`~numbox.utils.derive_wap.DeriveWAP`. ``lowlevel``, ``meminfo``, ``cstrings`` and ``pysqlite_bridge``
pass pointers between Python, jitted code and C libraries. ``preprocessing``, ``digest`` and ``fingerprint`` let numbox
cache the code that it generates at run time and distinguish one version of that code from another. ``timer`` times
calls made from Python.

numbox.utils.highlevel
----------------------

Dynamically defining StructRef
''''''''''''''''''''''''''''''

Defining a numba
`StructRef <https://numba.readthedocs.io/en/stable/extending/high-level.html#implementing-mutable-structures>`_, a
mutable structure that Python code and jitted code share by reference, requires writing a lot of boilerplate code.
:func:`~numbox.utils.highlevel.make_structref` defines a StructRef type in one call, and the code it generates supports
caching. It needs a type class: an empty subclass of numba's ``StructRef``, registered with numba's ``@register``. numba
uses the type class as the class of the struct's numba type. If the type class is defined in the script that you run,
every run after the first fails, as `shown below <If the second run fails with "No conversion"_>`_. Define the type
class in a separate module that your program imports instead, such as ``type_classes.py``::

    from numba.experimental.structref import register
    from numba.core.types import StructRef


    @register
    class DataStructTypeClass(StructRef):
        pass

Then define the struct in a different module, ``main.py``::

    from numba.core.types import float32, unicode_type
    from numpy import isclose
    from numbox.utils.highlevel import make_structref
    from type_classes import DataStructTypeClass


    def derive_output(struct_):
        if struct_.control == "double":
            return struct_.value * 2
        else:
            return struct_.value


    data_struct = make_structref(
        "DataStruct",
        {"value": float32, "control": unicode_type},
        DataStructTypeClass,
        struct_methods={
            "derive_output": derive_output
        }
    )


    if __name__ == "__main__":
        data_1 = data_struct(3.14, "double")
        data_2 = data_struct(2.17, "something else")
        assert isclose(data_1.derive_output(), 6.28)
        assert isclose(data_2.derive_output(), 2.17)

``make_structref`` returns the struct's class, here ``data_struct``. Calling the class builds a struct, in Python or in
jitted code. Each function in ``struct_methods`` becomes a method that Python and jitted code can call, and the method
receives the struct as its first argument. In a third file, ``run.py``, a cached jitted function builds a struct and
calls its method:

.. code-block:: python

    from numba import njit

    from main import data_struct


    @njit(cache=True)
    def use(value):
        return data_struct(value, "double").derive_output()


    print(use(3.14))   # 6.28000020980835

The fields may also be given as a sequence of names, such as ``("value", "control")``. numba then infers the field types
from the arguments of each call to the class, so two calls can build structs whose fields have different types. Each
struct needs a type class of its own: a second ``make_structref`` call with the same class, in the same process, raises
``KeyError: "duplicate registration for <class 'type_classes.DataStructTypeClass'>"``.

If the second run fails with "No conversion"
''''''''''''''''''''''''''''''''''''''''''''

The type class must be defined in a module that the script imports, not in the script itself. numba pickles the struct's
numba type into its cache, along with the compiled constructor. The pickler stores a class from the running script by
value. In the next run, numba therefore loads a copy of the type class from the cache, not the class that the script has
just defined. The two classes have the same name, but numba cannot convert one to the other, and every run after the
first fails at the ``make_structref`` call:

.. code-block:: text

    numba.core.errors.TypingError: Failed in nopython mode pipeline (step: nopython frontend)
    No conversion from numba.DataStructTypeClass(('value', float32), ('control', unicode_type)) to
    numba.DataStructTypeClass(('value', float32), ('control', unicode_type)) for '$26return_value.5', defined at None

    File ".../numbox-structref/DataStruct_b62da08f4520823e.py", line 45:
    def make_datastruct(value, control):
        return DataStruct(value, control)
        ^

The ``No conversion`` error means that the cached constructor returns a struct of the copied class. numbox writes each
struct's generated code to a file of its own, the struct's cache anchor, which the message quotes (:ref:`where the
generated code is written <utils_generated_code_location>`). Move the type class to an imported module, as
``type_classes.py`` above, and then delete the struct's cache files, which still hold the copy. Their names start with
the anchor's name, here ``DataStruct_b62da08f4520823e``. They are in the ``__pycache__`` directory beside the anchor or,
when ``NUMBA_CACHE_DIR`` is set, in a directory under it whose name starts with ``numbox-structref_``.

If a method cannot find a global name
'''''''''''''''''''''''''''''''''''''

A method's source is copied into the generated code, which runs in a namespace of its own, not in the method's module. A
module or a function that the method reads as a global, such as ``np`` or a jitted helper, is therefore not defined in
that namespace. The first call of the method fails with a ``TypingError`` whose text includes
``NameError: name 'np' is not defined``. Pass each such global to ``make_structref`` in its ``ns`` argument, as in
``ns={"np": np}``. The values in ``ns`` that a method reads become part of the method's fingerprint, and so do the
attributes that it reads through a module in ``ns``, as in ``helpers.SCALE``. The section on
`numbox.utils.fingerprint`_ describes the fingerprint. A new value therefore changes the generated code, which is
compiled again.

After you edit a struct's method
''''''''''''''''''''''''''''''''

``make_structref`` detects the edit: the next run generates new code and compiles it. A cached jitted function in
another file that calls the method, such as ``use`` in ``run.py``, does not detect the edit. Its cache entry holds the
compiled code of the method, and numba checks the entry only against the caller's own file
(`numba's caching limitations <https://numba.readthedocs.io/en/stable/user/jit.html#cache>`_). The caller then returns
the result of the old method, and numba gives no warning. After you edit a method, delete the cache files of each cached
caller in another file. numba names them after the caller's module, the function's name, the line of its first decorator
and the Python version: for ``use``, ``run.use-6.py312.nbi`` and ``run.use-6.py312.1.nbc`` under Python 3.12. The
configurations page describes :ref:`where numba writes them <where_the_cache_lands>`.

Compiling a function into a value
'''''''''''''''''''''''''''''''''

A cached jitted function that takes a dispatcher as an argument compiles again in every run, as the section on
`numbox.utils.derive_wap`_ below explains. :func:`~numbox.utils.highlevel.cres` avoids that. It compiles a function for
one signature when it is decorated, as ``njit`` does when it is given a signature. It returns a first-class function
value instead of a dispatcher, and a cached function that takes the value as an argument loads from the cache in the
next run. The same section shows how jitted code calls such a value and in which cases an exception raised in it
propagates to the caller. A derive is the function that computes the value of a node in a numbox calculation graph, and
a ``cres`` value can serve as one (:doc:`work page <numbox.core.work>`).

A binding is a jitted function that calls one function of a C library. :func:`~numbox.utils.highlevel.cres_if_available`
builds one for a C function that older versions of the library lack. It takes the library, as the ``ctypes.CDLL`` handle
that ``numbox.core.bindings.utils.load_lib`` returns, and the signature of the decorated function. If the library has a
symbol named after the decorated function, it returns what ``cres`` returns; if not, it returns a stub that raises
``NotImplementedError`` when called. numbox's own bindings use the decorator :func:`~numbox.core.proxy.proxy.proxy`
instead. It compiles a function once, at import, so that every jitted caller calls the one compiled copy, and its
variant ``proxy_if_available`` makes the same check (:ref:`optional C symbols <proxy_optional_c_symbols>`).


.. automodule:: numbox.utils.highlevel
   :members:
   :show-inheritance:
   :undoc-members:

numbox.utils.derive_wap
-----------------------

A `first-class function value <https://numba.readthedocs.io/en/stable/reference/types.html#functions>`_ is numba's form
of a compiled function as data: jitted code can take one as an argument, read one from a global variable, and call it.

:func:`~numbox.utils.highlevel.cres` returns such a value, and so does the ``.as_func`` attribute of a function
decorated with :func:`~numbox.core.proxy.proxy.proxy` (:ref:`passing the function as a value <proxy_passing_as_value>`).
Both are instances of :class:`~numbox.utils.derive_wap.DeriveWAP`. WAP stands for numba's wrapper address protocol:
``WrapperAddressProtocol`` is numba's base class for the Python objects that jitted code can call as first-class
functions. numbox assigns a ``DeriveWAP`` the numba type :class:`~numbox.utils.derive_wap.DeriveFunctionType`, a
subclass of numba's own ``FunctionType``. This page calls numba's type the plain ``FunctionType``.

An exception raised in the body of a ``DeriveWAP`` propagates out of a call in jitted code, as it does out of a call to
an ordinary ``@njit`` function. The file ``ops.py`` defines a ``cres`` value whose body raises ``ValueError`` for a
negative input:

.. code-block:: python

    from numba import float64

    from numbox.utils.highlevel import cres


    @cres(float64(float64), cache=True)
    def checked_sqrt(x):
        if x < 0.0:
            raise ValueError("negative input")
        return x ** 0.5

A second file, ``callers.py``, passes the value to a cached jitted function:

.. code-block:: python

    from numba import njit

    from ops import checked_sqrt


    @njit(cache=True)
    def apply(f, x):
        return f(x)


    print(apply(checked_sqrt, 4.0))   # 2.0
    try:
        apply(checked_sqrt, -1.0)
    except ValueError as error:
        print(error)                  # negative input

``apply`` loads from the cache in the next run, because the value's numba type,
``DeriveFunctionType[float64(float64)]``, is the same in every process. The type of a dispatcher includes the memory
address of the Python function it wraps, and that address differs from one process to the next. A cached ``apply``
that is passed a dispatcher therefore misses the cache in every run, compiles again and adds a cache entry each time.

How the value carries its entry point
'''''''''''''''''''''''''''''''''''''

numba stores a first-class function value as three addresses. The first is the function's numba entry point, the start
of its code in numba's own calling convention. The second is its C entry point, a wrapper of the kind that ``@cfunc``
builds, and the third is the address of the Python object. When the value holds a numba entry point, a call from jitted
code goes through it, and an exception raised in the body propagates to the caller. Without one, the call goes through
the C entry point, which cannot propagate an exception. numba then prints the exception to stderr as ignored, and the
call returns zero (`numba issue 8246 <https://github.com/numba/numba/issues/8246>`_).

numba records the numba entry point only for a dispatcher. A ``DeriveWAP`` records the numba entry point of the function
that ``cres`` or ``@proxy`` compiled. When Python code passes the value to a jitted function as an argument, numbox sets
the value's numba entry point to the recorded address. When jitted code reads the value as a constant, numbox declares
the numba entry point by its symbol name instead, as `described below <Holding the value as a module-level constant_>`_.
For a ``cres`` value, :func:`~numbox.utils.lowlevel.get_func_tuple` shows that the numba entry point is set. numba's own
``_get_jit_address`` returns 0 for the same value, because it resolves an address only for a dispatcher.

Where an exception is still dropped
'''''''''''''''''''''''''''''''''''

A call drops the exception whenever the value reaches jitted code without a numba entry point. That happens in three
cases:

- a ``@cfunc``, passed as a function value;
- a ``CompileResultWAP``, numba's own function value for a compile result, as in
  ``CompileResultWAP(njit(sig)(f).get_compile_result(sig))``, with ``CompileResultWAP`` from
  ``numba.core.types.function_type``;
- a ``DeriveWAP`` passed from Python to a parameter declared with the plain ``FunctionType``, as in
  ``@njit(float64(FunctionType(float64(float64)), float64))`` with ``FunctionType`` from ``numba.types``. numba converts
  the value to the plain ``FunctionType`` during the call from Python. The converted value holds the C entry point but
  no numba entry point.

In the last case, the exception propagates if numba infers the parameter's type, or if the signature declares the
parameter as ``DeriveFunctionType(float64(float64))``. Inside jitted code, by contrast, a ``DeriveWAP`` passed to a
parameter of the plain ``FunctionType`` still holds its numba entry point. numba stores values of both types as the same
three addresses, so numbox converts the value there without changing it. For a ``@cfunc``, compile the function with
``cres`` instead. For a ``CompileResultWAP``, call :func:`~numbox.utils.derive_wap.rewrap_derive` from Python to convert
the value to a ``DeriveWAP``. :func:`~numbox.core.work.work.make_work` calls ``rewrap_derive`` for every derive that it
receives from Python. A tuple that mixes ``DeriveWAP`` values with other function values is subject to further limits,
which the :ref:`work page <derive_mixed_function_values>` lists.

.. _cres_module_level_constant:

Holding the value as a module-level constant
''''''''''''''''''''''''''''''''''''''''''''

numba reads a module-level variable as a compile-time constant, so jitted code can also call the value as a global. A
third file, ``constant.py``, shows this form:

.. code-block:: python

    from numba import njit

    from ops import checked_sqrt


    @njit(cache=True)
    def twice(x):
        return checked_sqrt(x) + checked_sqrt(x)


    print(twice(4.0))   # 4.0

An exception raised in the body propagates as it does through an argument, and numba caches ``twice`` too. numbox
registers the body's numba entry point under an alias, a symbol name that is the same in every process. ``twice`` holds
a declaration of that name and a call to it. It therefore holds no address that changes between processes and no copy of
the body, and LLVM cannot inline the call. numba itself refuses to cache a caller that holds one of numba's own function
values as a constant, and it warns that the caller uses dynamic globals.

A function that ``numba.pycc`` compiles ahead of time holds a copy of the body instead, because the loader of an
ahead-of-time module cannot resolve a name that numbox registers at run time. ``numba.pycc`` compiles only the exported
function that way. A jitted function or a ``cres`` function that the exported function calls is compiled in the same
way as for the running process, and if it holds a ``cres`` value as a module-level constant, the module fails to import
with an undefined symbol. Read the value in the exported function and pass it to a jitted function as an argument, in
the way that ``apply`` takes it in the example above.

numbox computes the alias as it does for a proxied function: from the function's code and the values it captures, from
its module and name, and from the signature and the options passed to ``cres``. After you edit ``checked_sqrt`` in
``ops.py``, the alias changes. numbox then discards the cache entry of ``twice`` with a
:class:`~numbox.core.proxy.proxy.StaleProxyCacheWarning`, and numba compiles ``twice`` again. The proxy page shows the
warning under :ref:`Caching <proxy_caching>` and describes strict mode there.

``twice`` always calls the function that ``checked_sqrt`` names. If a second ``cres`` function in the process computes
the same alias, numbox registers it under a name of its own. Two ``cres`` functions compute one alias in four cases. The
first three are a module reload, a function that calls ``cres`` and runs twice with equal arguments, and one function
that is passed to ``cres`` twice with the same signature and options. The fourth is two functions that differ only in a
value that the alias leaves out, such as a class of your own. In a process where two functions share an alias, numbox
does not load a cached caller that holds either as a constant, and numba compiles that caller again with the same
warning. The proxy page explains the rule under :ref:`If two functions share an alias <proxy_shared_alias>`. If such a
function is passed as an argument instead, in the way that ``apply`` takes it in the example above, the caller's cache
entry loads in every process.

If the global that ``twice`` reads holds another function in a later run, numba compiles ``twice`` again, and numbox
warns. The other function can be a ``cres`` function or a function that is not a numbox function, such as an ``@njit``
function. The proxy page describes the record that numbox keeps for this under
:ref:`If a global holds another function in a later run <proxy_rebound_global>`.

numba compiles a cached caller such as ``twice`` once more in the first run after an upgrade from numbox 0.7.10 or
earlier, and numbox warns once for each of the caller's cache entries. The proxy page gives the reason, and the one case
in which you must delete the cache files yourself, under :ref:`After an upgrade from, or a downgrade to, numbox 0.7.10
or earlier <proxy_after_0_7_10>`.

After a downgrade, an earlier release does not find a cache entry that a release after numbox 0.7.10 wrote while the
global held a ``cres`` function. It does find an entry that was written while the global held a function that is not a
numbox function, and it loads that entry whatever the global holds now. Delete the cache files of ``twice`` before the
downgrade if the global has held both kinds of function. Also delete them before a downgrade from numbox 0.7.10 to
numbox 0.7.9 or earlier. A cache entry that numbox 0.7.10 wrote refers to the alias, and the older release does not
register it. If the process imports ``numbox.core.proxy.proxy``, as every use of a numbox binding does, the older
release discards the entry with a warning and compiles ``twice`` again. In any other process, numba loads the entry, and
the process ends in a segmentation fault without a message.

Only a value that ``cres`` or ``@proxy`` made has an alias. A ``DeriveWAP`` that you construct from a compile result,
or that :func:`~numbox.utils.derive_wap.rewrap_derive` returns, has none. For such a value held as a constant, numbox
links the body's compiled code into the caller, and the caller's cache entry holds its own copy of the body. After an
edit to the body in another file, the cached caller may keep running the old body without a warning. Compile the
function with ``cres`` instead, or delete the caller's cache files after every edit of the body.

.. automodule:: numbox.utils.derive_wap
   :members:
   :show-inheritance:
   :undoc-members:

numbox.utils.preprocessing
--------------------------

Several numbox functions generate Python source at run time and compile it:
:func:`~numbox.utils.highlevel.make_structref`, :func:`~numbox.core.variable.compile_kernel.compile_kernel`, the work
builder for each :class:`~numbox.core.work.builder.Derived` node, and the SQLite registrations
:func:`~numbox.core.bindings.sqlite.udf_helpers.register_aggregate`,
:func:`~numbox.core.bindings.sqlite.udf_helpers.register_window` and
:func:`~numbox.core.bindings.sqlite.tvf.register_tvf`. numba caches a function only if it can find the function's source
file. ``@njit(cache=True)`` on a function ``g`` compiled from a string raises
``RuntimeError: cannot cache function 'g': no locator available for file '<string>'``.

numbox therefore writes each piece of generated code to an anchor of its own. It compiles the code in memory under the
anchor's file name, so numba finds the file and stores the compiled code in cache files named after the anchor.
``make_structref`` and the SQLite registrations write the anchor even with caching disabled, because numba quotes the
code from it in its messages. ``compile_kernel`` and the work builder write one only when caching is enabled. ``@proxy``
works differently. numbox compiles the code that it generates for a proxied function as though that code were part of
your own file. That is why the function's first decorator must be on line 8 of its file or later
(:ref:`where the function may start <proxy_where_the_function_may_start>`).

.. _utils_generated_code_location:

Where the generated code is written
'''''''''''''''''''''''''''''''''''

The anchors are under ``NUMBA_CACHE_DIR`` when that variable is set, and otherwise under numba's user cache directory,
which the configurations page gives for each platform (:ref:`where numba writes the cache <where_the_cache_lands>`).
Each kind of code has a subdirectory of its own there: ``numbox-structref``, ``numbox-compile-kernel``,
``numbox-derive``, ``numbox-sqlite-udaf`` and ``numbox-sqlite-tvf``. An anchor's name ends in a digest that covers the
generated code and the functions of yours that the code calls. A new version of the generated code, or of a function of
yours that it calls, therefore has an anchor of its own. For the struct of the example above, the anchor is a file such
as ``numbox-structref/DataStruct_b62da08f4520823e.py``.

numba names the cache files of the functions in an anchor after the anchor, as in
``DataStruct_b62da08f4520823e.make_datastruct-43.py312.nbi``. They are in the ``__pycache__`` directory beside the
anchor. When ``NUMBA_CACHE_DIR`` is set, they are in a directory under it instead, whose name starts with the name of
the anchor's subdirectory, such as ``numbox-structref_38dbc719b23e...``.

numba quotes generated code from its anchor in its messages. A typing error in a struct's method therefore names a file
such as ``numbox-structref/DataStruct_6ed7f92aca43a51f.py`` and a line in it. Open the file to read the code around
that line; the source of your methods is near its end.

:func:`~numbox.core.work.builder.make_graph` writes no anchor for the kernel it generates. It compiles the kernel under
a name that contains a digest, as though the kernel were part of numbox's own module ``numbox.core.work.builder``. numba
therefore caches the kernel beside that module. Its cache files have names such as
``builder._make_<digest>-2.py312.nbi``, in the ``__pycache__`` directory beside ``builder.py`` or, when
``NUMBA_CACHE_DIR`` is set, in a directory under it whose name starts with ``work_``. If numba cannot write there, as in
a read-only installation, the kernel compiles without a cache after a warning whose remedy is the one for numbox's own
modules (:ref:`where numba writes the cache <where_the_cache_lands>`).

numbox never deletes an anchor, so the anchor and the cache files of every version of the generated code remain on disk.
You can delete them between runs
(`numba's notes on clearing the cache <https://numba.readthedocs.io/en/stable/developer/caching.html#cache-clearing>`_).
numbox writes an anchor again when it needs one, and numba compiles again whatever it can no longer load from the cache.

If numbox warns that numba cannot cache generated code
''''''''''''''''''''''''''''''''''''''''''''''''''''''

With caching enabled, numbox writes the anchor and asks numba whether it can cache a function of that file before the
code is compiled. If either step fails, the code compiles without a cache, after one warning such as this one:

.. code-block:: text

    RuntimeWarning: numba cannot cache DataStruct_b62da08f4520823e.py here ([Errno 13] Permission denied:
    '.../numbox-structref/DataStruct_b62da08f4520823e.py.tmp-c483cpcq'); it compiles without a cache. Set
    NUMBA_CACHE_DIR to a writable directory, or compile without a cache to silence this warning: "cache" off in the jit
    options this code was given, or in its cache argument where it takes one, or NUMBOX_JIT_OPTIONS='{"cache": false}'
    where the options are the package's

It means that numbox could not write the anchor, so the struct works but compiles again in every process. The
parenthesized text is the underlying error; the list below gives the right ``NUMBA_CACHE_DIR`` for each:

- If the path is too long for the file system, set ``NUMBA_CACHE_DIR`` to a shorter path.
- If the directory's path is not valid UTF-8, set ``NUMBA_CACHE_DIR`` to a UTF-8 path. numba hashes the path as
  UTF-8 to name a directory of its own.
- If the file system does not accept names as long as the ones numba writes for this code, set
  ``NUMBA_CACHE_DIR`` to a directory on a file system that does.
- For any other error, such as the permission error above, set ``NUMBA_CACHE_DIR`` to a directory that you can
  write.

The derives of the work builder fall back to compiling without a cache in the same cases, but numbox gives no warning
for them. To silence the warning, compile the code without a cache: pass ``jit_options={"cache": False}`` to
``make_structref`` or to ``make_graph``, or ``cache=False`` to ``compile_kernel``.
``NUMBOX_JIT_OPTIONS='{"cache": false}'`` disables caching in numbox's default jit options, the numba options that
numbox compiles with. That silences the warning for every numbox function that compiles under those options, the SQLite
registrations included, since they take no options of their own.

Names longer than 40 bytes
''''''''''''''''''''''''''

The names of an anchor and of its cache files contain the names of the struct and of its fields and methods. Most file
systems allow a name of at most 255 bytes, and a long struct name would overflow that. numbox therefore shortens a name
longer than 40 bytes in UTF-8 before it puts the name into these file names. It keeps as many whole characters as fit in
31 bytes, and it adds an underscore and eight hexadecimal digits of a digest of the whole name, as
:func:`~numbox.utils.preprocessing.bounded_stem` computes. A struct named
``MeasurementsFromTheSecondCalibrationRunOfTheDetector`` has an anchor such as
``MeasurementsFromTheSecondCalibr_67d21543_d1964660f30366df.py``. Its first suffix, ``_67d21543``, comes from shortening
the name; the second, ``_d1964660f30366df``, is the code digest that ends every anchor's name. The struct's
``__name__``, ``__qualname__`` and ``repr`` keep the full name, and the struct caches like any other.

.. _utils_cache_anchor:

Cache-anchor mechanism
''''''''''''''''''''''

Each version of the generated code needs a file of its own, because numba's cache cannot distinguish between some
versions. numba checks each cache entry against a stamp of its source file, so an edit to a file of yours invalidates
the entries of the functions in it. It names the cache files after the source file, the function's qualified name and
the line of its first decorator. It keys each entry in those files on the function's signature, the target machine, and
hashes of the function's bytecode and closure values.

That key hashes the function's bytecode but not the tables of constants and names kept beside it, nor the function's
default values. An edit that changes only a literal, a default value or a name can therefore leave the key unchanged.
Python 3.14 writes the integers 0 to 255 into the bytecode itself, so on 3.14 an edit that changes such an integer does
change the key.

If one shared file held every version of a struct's code, that file would never change, so its stamp would never
invalidate an entry. Two versions that differ only by such an edit would then have the same cache files and the same
key. The second would load the binary compiled for the first. The digest in the anchor's name prevents this: each
version of the code has a file of its own, so it also has cache files of its own.

This is also how a new value in ``ns`` changes the generated code. The generated struct code gives each method a
compiled helper, a jitted function that the method calls. numbox names the helper after the method and the method's
fingerprint. A change outside the method's source, such as a new value in ``ns``, therefore changes the helper's name.
The new name changes the generated code, and numbox writes the new code to a new anchor.


.. automodule:: numbox.utils.preprocessing
   :members:
   :show-inheritance:
   :undoc-members:

numbox.utils.digest
-------------------

:func:`~numbox.utils.digest.digest` returns a hash of 16 hexadecimal digits for a subject and a list of functions. The
subject is an object whose ``repr`` identifies the code that you generate, such as a type or a tuple of types. Use the
hash to name a cache entry or a generated file for code that you build around functions passed in by a user. numbox does
so for SQLite's aggregate, window and table-valued functions. The hash changes when the subject's ``repr`` changes, when
the fingerprint of one of the functions changes, when numbox's default jit options change, or when numba's version
changes. The section on `numbox.utils.fingerprint`_ below describes what a fingerprint covers. A dispatcher in the list
is hashed together with the options it compiles under:

.. code-block:: python

    from numba import njit

    from numbox.utils.digest import digest


    def plus_one(x):
        return x + 1


    print(len(digest("state", [plus_one])))   # 16
    fast = digest("state", [njit(fastmath=True)(plus_one)])
    print(fast == digest("state", [njit(plus_one)]))   # False: the options differ

For a Python function, a dispatcher or a ``@vectorize`` function, the hash is the same in every process. ``digest``
computes a weaker fingerprint for a function that reads
`a value without a fingerprint <When a function reads a value without a fingerprint_>`_. The SQLite registrations then
do not detect some edits, as explained `below <If a SQLite function keeps returning old results_>`_.

.. _utils_weaker_fingerprint_in_a_worker:

The weaker fingerprint can differ between two processes of one program. It describes a function, a tuple, a list or a
dict that it reaches a second time by a reference to the first place, so it depends on which reads reach one object.
numba pickles a jitted function together with the values that the function reads by a bare name. A worker process that
receives a jitted function therefore holds a copy of each of those values. If the function also reaches one of them in
another way, such as through a module, the worker reaches two objects where the program reaches one. The worker then
computes another digest than the program. A SQLite registration in the worker compiles its callbacks once more, under
another anchor.

If the digest differs in every process
''''''''''''''''''''''''''''''''''''''

A ``functools.partial``, a builtin and a callable object have no code for the fingerprint to read, so ``digest`` hashes
a pickle of the object instead. The pickle is the same in every process when the object's class is defined in an
imported module. When the class is defined in the script that you run, the pickle holds the class itself. It also holds
an identifier that cloudpickle, the pickler that numba uses, draws at random in each process. The pickle then differs in
every process, and so does the digest. A cache named after the digest therefore misses on every run. Define such a class
in a module that the script imports.

.. automodule:: numbox.utils.digest
   :members:
   :show-inheritance:
   :undoc-members:

.. _utils_fingerprint:

numbox.utils.fingerprint
------------------------

numbox fingerprints the Python functions that you pass to it, to determine whether code that it generated and cached
earlier still matches them. It does so for struct methods, ``compile_kernel`` formulas, the work builder's derives and
the body of a ``@proxy`` function, and ``digest`` does so for the callbacks of the SQLite registrations. A fingerprint
is a text that describes a function. numbox hashes it into the name of the generated code, so a new fingerprint produces
new code, which is compiled again. The fingerprint of a function is built from:

- its module and qualified name. The module of the main script is ``__main__``, even in a worker process that
  ``multiprocessing`` starts with ``spawn``, which imports the script as ``__mp_main__``;
- its bytecode, its literals, the names it uses, the names of its parameters and how many of them are positional-only,
  and the same for each function or comprehension defined inside it;
- the position of each of its parameters that a function defined inside it reads;
- its default values and the values in its closure;
- the value of each global that it reads by name;
- the value that the ``builtins`` module holds under a name that the function reads and that its module does not
  define, such as ``abs`` in ``abs(x)``. The rules for a module attribute apply to the value. A function or a class
  that ``builtins`` holds under the value's own name, such as ``abs`` or ``len``, adds nothing, and ``abs`` adds
  ``math.sin`` after a program has run ``builtins.abs = math.sin``;
- for each named tuple among these values, the names of its fields besides its elements. numba compiles ``cfg.a`` to a
  read of the element at the position of ``a``, so two tuples whose classes order the fields differently have two
  fingerprints;
- the value of each module attribute that it reads, such as ``cfg.SCALE``, when the value is a number, a string,
  an array, an enum class or another kind of data, or a dispatcher;
- each function or class that it reads as a module attribute, as in ``helpers.op(x)``. The item holds one of two
  things:

  - the function's own fingerprint, for a function that numba compiles from the function's own content. These are a
    Python function, such as a ``@register_jitable`` helper, a ``cres`` function, a numba ``ExternalFunction`` and a
    ctypes function pointer;
  - the module and name, such as ``numpy.sum``, for a function or a class that numba compiles from an implementation
    of its own. These are a builtin function, a NumPy ufunc, and a function or a class of NumPy, numba, numbox or
    the standard library. The value has a name if its module provides it under the value's own name. ``numpy.sum``
    read as ``helpers.op`` adds its name. A value that the function reads directly on a module of the value's own
    top-level package adds nothing while that module holds it under the value's own name, so ``numpy.sum`` read as
    ``np.sum`` adds nothing. Under any other name, it adds the name of the value. ``np.abs`` adds ``numpy.absolute``,
    the name of the ufunc that NumPy holds as ``abs``, and ``math.sin`` adds ``math.cos`` after a program has run
    ``math.sin = math.cos``. The name of a module that an attribute holds is included in the same way, such as
    ``math`` read as ``helpers.lib``, and ``numba.core.types``, the module that numba holds as ``numba.types``;

- the type that a numba type or a NumPy dtype object stands for, for each one that it reads as a module attribute,
  as in ``helpers.T(x)`` where ``helpers.T`` holds ``numba.float32`` or ``np.dtype("float32")``. A type that a module
  of NumPy, numba, numbox or the standard library holds is included if the function reads it directly on that module,
  as in ``numba.float64(x)``;
- the same for each attribute that it reads through a module among its default arguments, as in
  ``def f(x, m=helpers)``;
- for each function or dispatcher among these values, that function's own fingerprint, and the options that a dispatcher
  compiles under. For a ``cres`` function, it holds the signature and the options that the function was compiled with.
  For a ``@register_jitable`` function, it holds the options that ``@register_jitable`` was given. The fingerprint of a
  struct method, a formula, a derive and the body of a ``@proxy`` or ``cres`` function also holds the ``locals`` of a
  dispatcher or of a ``cres`` function, the names of its variables when it has ``locals``, the signatures that a
  dispatcher was declared with, and the identity of a ``@vectorize`` function. It also holds the name and the module of
  the pipeline class of a dispatcher that compiles with a ``pipeline_class`` other than numba's default. The fingerprint
  that ``digest`` computes for a callback holds them too. The weaker fingerprint holds each of them that has a text.

The fingerprint leaves out a class of your own, such as a jitclass or a named tuple, that the function reads as a module
attribute, as in ``helpers.Pair(x, y)``. It also leaves out data without a fingerprint that the function reads as a
module attribute, such as a tuple of numba types read as ``helpers.TYPES``. A change to such a class or to such data
does not change the fingerprint. Delete the cache files of the code that depends on it after it changes. An enum class
is the exception: the fingerprint holds the names and the values of its members, because numba compiles the value of a
member into the code. It does not identify the class, so two enum classes with the same name and the same members have
one fingerprint. A tuple or an enum that holds a function is not left out either, such as a tuple of jitted functions
read as ``helpers.OPS``. A struct method, a formula or a derive that reads such a tuple or enum without a fingerprint as
a module attribute has no fingerprint. Neither does one that reads an ``@intrinsic`` of your own that way. The next
section explains both cases. A fingerprint never holds the implementation of an ``@overload``. It holds none of the
options of a ``@register_jitable`` function if one of them has no fingerprint, such as a function passed as ``inline``.
It holds the name of a pipeline class and none of its code, so an edit to the class does not change the fingerprint.

The fingerprint finds a module attribute by its name in the code of the function that reads the module. It therefore
leaves out an attribute in two cases. In the first, the function reads the attribute only with ``getattr`` or
``hasattr``, as in ``getattr(config, "SCALE")``. In the second, the function passes the module to another function as
an argument, as in ``scale(config, x)``. That function reads the attribute on its parameter, as in ``m.SCALE``. numba
compiles both reads as it compiles ``config.SCALE``. Read the attribute directly on the module, as ``config.SCALE``.
Otherwise, delete the cache files of the code that depends on the attribute after the attribute changes.

The fingerprint from which numbox computes the alias of a ``@proxy`` function or of a ``cres`` function holds more
values. It also holds some values that the function reads by a bare name: in a global, a closure variable or a default,
of the function or of a function that it calls. These values are a builtin function, a NumPy ufunc, a numba type, an
``@intrinsic`` of numba or numbox, and a function or a class of NumPy, numba, numbox or the standard library. The
fingerprint holds the module and name of such a value, or the type that it stands for, as it does for a module
attribute. Two such functions that differ only in ``K = math.sin`` and ``K = math.cos`` therefore have two aliases. For
a struct method, a formula, a derive and a ``digest`` callback, such a value in one of those places has no fingerprint,
as the next section explains.

numbox reads these values when it computes the fingerprint. A program that rebinds one of them later in the same
process, before numba compiles the code, caches code that the fingerprint does not describe.

A fingerprint describes a tuple, a list, a set or a dict by the fingerprints of the values in it. If that description is
longer than 72 characters, the fingerprint holds the SHA-256 of the description instead. A container that many
containers share therefore adds at most 72 characters at each place that holds it. Without the hash, the fingerprint
would hold the content of the container once for each path that leads to it. numbox also does not compute the
description of a container once for each path that leads to it through other containers. Forty tuples, each of which
holds the one before it twice, have 2**40 paths to the first. The time for a function that reads the last of them grows
with the number of tuples, not with the number of paths. numbox describes a function, an enum class and an enum member
again each time that it meets one: a function together with the containers that it reads, and an enum class together
with the values of its members. A tuple that holds one function twice, where that function reads the next such tuple,
therefore doubles the time with each level. numbox also computes the description of some containers once for each place
that holds them when it computes the alias of a ``@proxy`` or ``cres`` function. These are the containers from which it
reaches an enum class, an enum member or an array whose address numba compiles, directly or through a function in the
container. Two equal containers have the same description, whether they are one object or two.

A fingerprint describes a number or a string by its ``repr``. ``repr`` writes every NaN as ``nan``, and numba compiles
the sign and the payload of a NaN into the code. The description of a ``float`` or a ``complex`` with a NaN therefore
also holds its bits, unless every NaN in it has the bits of ``float("nan")``. A fingerprint describes a member of an
enum by the qualified name of its class, the name of the member and its ``value``. A member of an ``IntEnum``, an
``IntFlag`` or a ``StrEnum`` is also a number or a string, and its description holds that number or string as well.
numba compiles a member of an ``IntEnum`` by its ``value``, and a member of a ``StrEnum`` as the string that it is. The
description does not use the ``repr`` of a member. A class decorated with ``enum.global_enum`` writes a member as its
module and its name, without the value. The description does not identify the class of the member. Two members with the
same name and the same values, in two classes with the same qualified name, have one description.

A fingerprint describes a NumPy array by its dtype, its shape and a hash of its values. numba also compiles the strides
and the memory order of an array that a function reads in a global. The description therefore also holds the strides of
an array, unless they are the strides of a C-ordered array of that shape. A C-ordered array that NumPy creates has those
strides, unless it has no elements, and its description then holds no strides. A Fortran-ordered array, a transposed
array, a slice with a step, a reversed array, a broadcast array and a view with a dimension that NumPy added, such as
``v[None, :]`` or ``np.atleast_2d(v)``, can have other strides. An array without elements can also have other strides.
numbox hashes a copy of the values of an array. A fingerprint therefore takes time and memory in proportion to the
number of elements of the array. That also holds for a view that repeats a few values, such as the result of
``np.broadcast_to``. The description holds the values of an array and not its address. numba compiles the address of an
array that is neither C- nor Fortran-contiguous or that has more than 10**6 bytes, and a function that reads such an
array reads the values that the array holds when the function runs. numba does not cache a function that holds such an
address. numbox compares such arrays between two ``@proxy`` bodies with one alias (:ref:`If numbox warns of an alias
collision <proxy_alias_collision>`).

The strides of an array can differ between two processes of one program. A worker process that receives a jitted
function by ``pickle`` can also receive a copy of an array that the function reads by a bare name. ``pickle`` does not
keep the strides of every array, so the copy can have other strides than the array has in the program. numba compiles
the strides of the copy in the worker, and the worker then computes another fingerprint for the function than the
program computes.

A fingerprint does not describe whether an array is read-only. numba compiles that flag for an array that a function
reads in some ways, for example through an attribute of a module. An edit to the flag alone does not change a
fingerprint, and a cached function can keep the code that numba compiled before the edit. Delete the cache files of the
code that reads such an array after an edit to the flag alone. Two ``@proxy`` bodies that differ only in that flag of an
array compute the same alias. numbox does not compare the flag between two such bodies, so a caller of one body can run
the code of the other.

A fingerprint describes data. It does not describe the code of a class. numba can call a method of a class while it
compiles a function that reads an instance of the class in a global. For example, it evaluates the condition ``X == 3``
of a branch with the ``__eq__`` of the class of ``X``. An edit to a method of an enum class therefore does not change
the fingerprint. Neither does an edit to a method of a class of your own that inherits from ``int``, ``float``,
``complex`` or ``str``. An instance of such a class that is not an enum member is described by its ``repr``. Two such
instances with one ``repr`` have one fingerprint, even if numba compiles two numbers for them. Delete the cache files of
the code that reads such an instance after an edit that the ``repr`` does not show. numbox reads the ``name`` and the
``value`` of an enum member to describe the member. A class can define either as a property. numbox does not catch an
error that such a property raises: the call that needs the fingerprint raises it.

An edit to any of these changes the fingerprint. Such edits include those that leave numba's own key unchanged: a new
literal or default value, a renamed attribute or global, and a new value of a global. Renaming a local variable does not
change the fingerprint if the variable is not a parameter, no nested function reads it, and the function is not declared
with numba's ``locals``. Moving the function to another line does not change it either. Most other edits change it, even
an edit to the docstring, which changes nothing that the function computes. The following example uses ``digest`` to
show the effect of two edits on the fingerprint:

.. code-block:: python

    from numbox.utils.digest import digest


    def scale(x):
        factor = 2.0
        return factor * x


    before = digest("example", [scale])


    def scale(x):
        k = 2.0  # a local variable renamed, on other lines: the same fingerprint
        return k * x


    print(digest("example", [scale]) == before)   # True


    def scale(x):
        k = 3.0  # a new literal: a new fingerprint
        return k * x


    print(digest("example", [scale]) == before)   # False

When a function reads a value without a fingerprint
'''''''''''''''''''''''''''''''''''''''''''''''''''

Some values have no form that means the same thing in another process, so numbox cannot fingerprint them. The ones that
jitted code reads most often are a numba type used as a global, such as ``float64`` or ``intp``, numba's ``prange`` and
a class, such as ``np.float64``. A NumPy dtype object, such as ``np.dtype("float64")``, has one, and so has an enum
class. A builtin function imported by name, such as ``sqrt`` after ``from math import sqrt``, has none, and neither has
an ``@intrinsic``, a ``@guvectorize`` function or a ``@stencil`` function. No jitted helper of
``numbox.utils.lowlevel``, such as ``array_data_p``, ``load_at``, ``store_at`` or ``get_str_from_p_as_int``, has a
fingerprint. numbox's bindings, such as ``strlen``, do, so a function that calls a binding keeps its fingerprint. A
jitted function that reads a value without a fingerprint has none itself. A struct method, a formula or a derive that
calls a jitted function without a fingerprint has none either. It can import the function by name, call it through a
module, as in ``helpers.step(x)``, or take it from a tuple or an enum member that a module holds, as in
``helpers.OPS[0](x)``. The jitted helpers of numbox and the intrinsics of numba and numbox are the exception, if their
module holds them under their own name: when they are called through their module, as in ``lowlevel.array_data_p(a)`` or
``clock.monotonic_ns()``, the caller keeps its fingerprint. A struct method, a formula or a derive also has no
fingerprint if it reads, through a module attribute, a numba type that names an object of the process by its address,
such as the type of a jitclass instance. The same holds if it calls a dispatcher that was declared with such a type. A
builtin function, a NumPy ufunc, and a function or a class of NumPy, numba, numbox or the standard library has no
fingerprint while its own module does not hold it under its own name. This is the case after a program has exchanged two
names, as in ``math.sin, math.cos = math.cos, math.sin``. A struct method, a formula or a derive that reads such a value
directly on a module, as in ``math.sin(x)``, then has none either. ``digest`` computes the weaker fingerprint for a
callback of that shape, which holds the name of the value's type in place of the value. The digest therefore changes
with the exchange.

When a struct method, a ``compile_kernel`` formula or a derive reads such a value, numbox cannot distinguish one version
of the function from another. The code that depends on the function then compiles without an on-disk cache: it compiles
again in every process and never runs a stale version, and numbox gives no warning. Look for the struct's cache files to
find out whether it compiles without a cache. A struct that compiles without a cache has none named after its anchor. To
keep such a struct cached, do not import a value that never changes, such as a numba type or a builtin function, by
name. Reach it through its module instead, as in ``math.sqrt`` after ``import math`` or ``numba.float64`` after
``import numba``. A type that the method reads on a module of numba has a fingerprint, and a builtin function that the
method reads on the function's own module adds nothing. The method then reads no value without a fingerprint, and it
has a fingerprint of its own.

numbox finds the module attributes that a function reads by their names. It looks up every attribute name in the
function's code, such as ``sum`` in ``values.sum()``, in each module that the function uses. A function that calls
``values.sum()`` and reads ``helpers.SCALE`` therefore folds ``helpers.sum`` as well, if that module has an attribute
named ``sum``. The fingerprint then changes with a value that the function never reads. If that value is a function
without a fingerprint, the function has none either.

A module of NumPy, numba, numbox or the standard library differs in two ways. First, numbox enters another module from
such a module only under a name that the function uses as an attribute name, as ``linalg`` in ``np.linalg.norm(x)``. A
library holds some of its submodules only after it has loaded them, and numba loads some of its own when it first
compiles a function. One of them holds NumPy as ``np``. A function that calls ``np.linalg.norm(x)`` after
``import numpy as np`` loads ``np`` as a global and reads no attribute of that name. A fingerprint that followed that
name from a module of numba would depend on what the process has run before. numbox still follows a name that the
function reads as an attribute of another object, so the fingerprint of such a function can differ between two such
processes. Its code is then cached once for each fingerprint. Second, a program can assign to a name of such a module,
as in ``math.sin = math.cos``. numbox detects the assignment only for a function that reads the name directly on the
module, as in ``math.sin(x)``. The fingerprint leaves out the assignment for a function that reads the name in another
way, for example after it has stored the module in a local variable, or on a module that it takes as a default argument,
as in ``def f(x, m=math)``. Delete the cache files of the code that depends on such a name if a program starts or stops
assigning to it.

Data that such a module holds follows the rule for a module of your own: numbox includes it under every attribute name
in the function's code. ``time.timezone`` is in the fingerprint of a function that reads ``m.timezone`` after
``m = time``, and numba compiles that value into the code. A function that reads ``sys.maxsize`` and the ``flags`` of an
array therefore has ``sys.flags``, the flags of the interpreter, in its fingerprint. Such a function is compiled once
more in a process that was started with other flags, for example with ``PYTHONHASHSEED=0``.

A module that defines a module-level ``__getattr__`` is the exception. Such a module can store an attribute when the
attribute is first read, so what it holds depends on what the process has run before. NumPy is such a module. numbox
folds only the attributes of such a module that the function reads directly on it, as in ``pkg.SCALE * x``. It reads
them as numba does when it compiles the function, so the ``__getattr__`` runs for an attribute that the module does not
hold yet. The fingerprint leaves out a value that the function reads on such a module in another way, for example after
it has stored the module in a local variable. A change to such a value does not change the fingerprint. Delete the cache
files of the code that depends on such a value after it changes. For a ``@proxy`` function, numbox computes from the
fingerprint the name under which callers reach the compiled body. That fingerprint holds more of these values, as the
list above says. It also holds what a function without a fingerprint reads, if the body calls that function. Such a
function can be the kernel of a ``@guvectorize`` or ``@stencil`` function, or a method of a jitclass. The proxy page
explains what happens when the body reads a value that this fingerprint still leaves out (:ref:`if numbox warns of an
alias collision <proxy_alias_collision>`).

If a SQLite function keeps returning old results
''''''''''''''''''''''''''''''''''''''''''''''''

A SQLite aggregate, window or table-valued function can keep running code compiled from an earlier version of its
callbacks. This happens when a callback reads a value without a fingerprint: ``digest`` then computes a weaker
fingerprint for the callback. The weaker fingerprint still covers the callback's code, the values of the globals it
reads by name and the values it reads as module attributes, such as ``config.SCALE`` or ``helpers.op``. It covers a
function without a fingerprint that the callback calls in the same way as the callback: by the function's code and by
the values that the function reads. Such a function can be a Python function, a jitted function, a ``@vectorize``
function or a ``cres`` function. The callback can read it by name, in a tuple, in the value of an enum member or as a
module attribute, as in ``helpers.step(x)``. Such a function can also be the kernel of a ``@guvectorize`` or
``@stencil`` function, a method of a jitclass that the callback reads by name, or the function that the decorator of an
``@intrinsic`` of your own wraps. The weaker fingerprint also covers such a function in a list or a dict. numba compiles
no read of either, but the function of an ``@intrinsic`` can take a function from a table of implementations while numba
compiles and compile it into the callback. The weaker fingerprint covers a dict only if every key of the dict has a
fingerprint and no two keys have the same one, as in a dict whose keys are strings. It then takes the items in the order
of the fingerprints of their keys, which is the same in every process. An edit to a function that the weaker fingerprint
covers therefore gives the registration a new anchor, and numba compiles the callbacks again.

The weaker fingerprint puts the name of the value's type in place of every other value without a fingerprint, whether
the callback or one of those functions reads it. A numba type that a function reads by a bare name is such a value, and
so is an object of a class of your own. A set or a frozen set that holds a value without a fingerprint is such a value
too, because a set has no order that is the same in every process. A dict that holds a value without a fingerprint is
such a value as well, if one of its keys has no fingerprint or two of its keys have the same one. A dict whose keys are
numba types is such a dict. These limits include a set of implementations that the function of an ``@intrinsic`` reads
while numba compiles, and a table of implementations whose keys are numba types. Two intrinsics that a factory makes
over different values with a fingerprint, such as two numbers, give two anchors. Two intrinsics that it makes over two
numba types, such as ``float32`` and ``float64``, share one anchor, because a numba type has no fingerprint, and the
second of them in a process runs the code compiled for the first. The weaker fingerprint leaves out a class of your own
that a function reads as a module attribute, as the full fingerprint does. It holds no part of the fields of a jitclass
or of the arguments of ``@guvectorize`` and ``@stencil``, such as the layout. A later change to such a value leaves the
anchor's name unchanged. The registration then loads the code compiled before the change, and numbox gives no warning.

A struct method, a formula or a derive that reads a value without a fingerprint compiles without a cache. A SQLite
registration stays cached, so these limits apply to it.

For a SQLite callback, the weaker fingerprint is the common case. A step callback receives the number of SQL arguments
as ``argc`` and the address of SQLite's array of pointers to the argument values as ``argv_pp``, as the docstring of
:func:`~numbox.core.bindings.sqlite.udf_helpers.register_aggregate` lists. The usual way to read the arguments,
``carray(_cast_int_to_void_p(argv_pp), (argc,), dtype=np.intp)``, calls numbox's ``_cast_int_to_void_p``, an
``@intrinsic``, before numba's ``carray`` makes an array of the address. ``digest`` therefore always computes the weaker
fingerprint for a callback that reads its arguments this way.

The weaker fingerprint covers a value that the callback reads by name, as in ``from config import SCALE``, and a value
that it reads as a module attribute, as in ``config.SCALE``, if the value has a fingerprint. Delete the registration's
anchor and its cache files after a change that the weaker fingerprint does not cover, such as a change of a numba type
that a callback reads by a bare name. The anchor is ``numbox-sqlite-udaf/udaf_<name>_<digest>.py`` for an aggregate,
``numbox-sqlite-udaf/wudaf_<name>_<digest>.py`` for a window function and ``numbox-sqlite-tvf/tvf_<name>_<digest>.py``
for a table-valued function. Its cache files start with the same name
(:ref:`where the generated code is written <utils_generated_code_location>`).

.. automodule:: numbox.utils.fingerprint
   :members:
   :show-inheritance:
   :undoc-members:

numbox.utils.lowlevel
---------------------

This module holds the small helpers that numbox uses to work with raw memory, most of them jitted functions that Python
code can call as well. :func:`~numbox.utils.lowlevel.load_at` and :func:`~numbox.utils.lowlevel.store_at` read and write
a value of a numba type at an address held as an ``intp``. :func:`~numbox.utils.lowlevel.load_unaligned` and
:func:`~numbox.utils.lowlevel.store_unaligned` do the same at an address that may be misaligned.
:func:`~numbox.utils.lowlevel.array_data_p` returns the address of an array's data as an ``intp``, the type that
numbox's bindings take for a pointer:

.. code-block:: python

    import numpy as np
    from numba import int32

    from numbox.utils.lowlevel import array_data_p, load_at, store_at

    a = np.zeros(2, dtype=np.int32)
    p = array_data_p(a)
    store_at(p + 4, int32(7))
    print(a, load_at(p + 4, int32))   # [0 7] 7

Called on a value, a numba type converts it, so ``int32(7)`` is a 32-bit integer and ``store_at`` writes four bytes.

:func:`~numbox.utils.lowlevel.get_str_from_p_as_int` copies a NUL-terminated C string into a ``str``, one character per
byte. For the UTF-8 bytes of ``"caf\u00e9"``, it returns the five characters ``'caf\xc3\xa9'``. For a returned string
``s``, ``s.encode("latin-1").decode("utf-8")`` recovers the text. :func:`~numbox.utils.lowlevel.cast` reinterprets a
structref as another structref type over the same memory. :func:`~numbox.utils.lowlevel.get_func_tuple` returns the
three addresses that a first-class function value holds, which the section on `numbox.utils.derive_wap`_ describes. The
functions that take a context and a builder, such as :func:`~numbox.utils.lowlevel.extract_struct_member`, are for code
that you write inside an ``@intrinsic``.

.. automodule:: numbox.utils.lowlevel
   :members:
   :show-inheritance:
   :undoc-members:

numbox.utils.meminfo
--------------------

Passing a reference through a pointer
'''''''''''''''''''''''''''''''''''''

Some code can hold a structref only as an integer. A C library that keeps a ``void *`` for its caller is one example,
and the slot that holds the state of numbox's SQLite aggregates is another. :func:`~numbox.utils.meminfo.export_meminfo`
returns the address of the structref's MemInfo, numba's reference-counted header for its memory, as an ``intp``.
``export_meminfo`` also takes a reference, which keeps the structref alive.
:func:`~numbox.utils.meminfo.borrow_structref`, called from jitted code or from Python, converts the address back to a
structref of the type that you pass to it. :func:`~numbox.utils.meminfo.release_meminfo` releases the reference that
``export_meminfo`` took. The following example uses ``main.py`` from the highlevel section:

.. code-block:: python

    from numba import njit, typeof

    from main import data_struct
    from numbox.utils.meminfo import borrow_structref, export_meminfo, get_nrt_refcount, release_meminfo

    d = data_struct(3.14, "double")
    DataStructType = typeof(d)


    @njit
    def read_value(p):
        return borrow_structref(DataStructType, p).value


    p = export_meminfo(d)
    print(get_nrt_refcount(d))   # 2: one reference for d, one for p
    print(read_value(p))         # 3.140000104904175
    release_meminfo(p)
    print(get_nrt_refcount(d))   # 1

The structref stays alive while the exported reference is held, even after Python releases its own reference.
``borrow_structref`` adds a reference for the structref that it returns. numba releases that reference when the
structref goes out of scope, so a borrow does not change the reference count. Release each exported address once, and do
not use it afterward, because the structref's memory may then be freed. ``export_meminfo`` also accepts a NumPy array,
and the address then keeps the array alive until it is released. ``borrow_structref`` can rebuild a structref from an
address, but it cannot rebuild an array.

After upgrading from numbox 0.7.5 or earlier on numba 0.65 or earlier
''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''

Delete, once, the cache files of each ``cache=True`` function that calls ``export_meminfo`` with an array and was
compiled before the upgrade. numba ignores cache files that another version of numba wrote, so the step is needed only
while numba stays at the same version. Such a function keeps loading its old code from the cache, because numba's key
for it leaves out the code of the functions it calls. In that old code, ``export_meminfo`` takes no reference. An
optimization pass of numba 0.65 and earlier, ``removerefctpass``, removed the reference count change from
``export_meminfo``. The pass removes every reference count change from a function that seems not to need one. The
address that ``export_meminfo`` returns to its caller then no longer keeps the array alive, and the array's memory can
be freed while the address is in use. numbox 0.7.6 and later mark ``export_meminfo`` so that the pass does not remove
its reference count change. numba 0.66 removed the pass.

.. automodule:: numbox.utils.meminfo
   :members:
   :show-inheritance:
   :undoc-members:

numbox.utils.cstrings
---------------------

Allocating C strings for the bindings layer
'''''''''''''''''''''''''''''''''''''''''''

numbox's bindings, such as those in ``numbox.core.bindings.libc`` and ``numbox.core.bindings.sqlite``, take every text
argument as an ``intp`` pointer to a NUL-terminated C string. From Python, :func:`~numbox.utils.cstrings.c_string`
creates such a string. It copies the UTF-8 encoding of a ``str`` into a new C buffer, yields the buffer's address, and
frees the buffer when the ``with`` block ends:

.. code-block:: python

    from numbox.core.bindings.libc import strlen
    from numbox.utils.cstrings import c_string

    with c_string("caf\u00e9") as p:
        print(strlen(p))   # 5: U+00E9 takes two bytes in UTF-8

The address is valid only inside the block. For several strings at once, open them in one ``with`` statement, as in
``with c_string("pear") as a, c_string("apple") as b:``. When their number is known only at run time, enter each one
into a `contextlib.ExitStack <https://docs.python.org/3/library/contextlib.html#contextlib.ExitStack>`_. ``c_string``
raises ``ValueError`` for a string that contains a NUL character, because the C string would end at that character.

:func:`~numbox.utils.lowlevel.get_unicode_data_p` also returns an address for a ``str``, without making a copy. That
address points into the string's own memory, where CPython stores one, two or four bytes per character, as the widest
character of the string needs. The bytes there are the text's UTF-8 only for ASCII text. CPython stores ``"caf\u00e9"``
with one byte per character, so its last character is the single Latin-1 byte ``0xE9``, not the two UTF-8 bytes
``0xC3 0xA9``.

From jitted code
''''''''''''''''

``c_string`` works only in Python. numba does not compile a ``with`` statement that uses ``c_string`` as its context
manager. It raises ``UnsupportedBytecodeError`` with the message
``The 'with (context manager) as (variable):' construct is not supported``. For jitted code, encode the text in Python,
add a NUL byte, and pass the bytes as a ``uint8`` array. :func:`~numbox.utils.lowlevel.array_data_p` gives the array's
address inside the jitted function:

.. code-block:: python

    import numpy as np
    from numba import njit

    from numbox.core.bindings.libc import strlen
    from numbox.utils.lowlevel import array_data_p


    @njit
    def c_length(buf):
        return strlen(array_data_p(buf))


    buf = np.frombuffer("caf\u00e9".encode("utf-8") + b"\0", dtype=np.uint8)
    print(c_length(buf))   # 5

.. automodule:: numbox.utils.cstrings
   :members:
   :show-inheritance:
   :undoc-members:

numbox.utils.pysqlite_bridge
----------------------------

Bridging Python ``sqlite3`` connections to the bindings layer
'''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''

numbox's SQLite bindings take a connection as the ``sqlite3 *`` handle of SQLite's C API. A connection that Python's
`sqlite3 <https://docs.python.org/3/library/sqlite3.html>`_ module opens keeps that handle in a private field of its C
structure. :func:`~numbox.utils.pysqlite_bridge.extract_connection_ptr` reads the field with ``ctypes`` and returns the
handle as an ``int``, so Python code and the bindings can use one connection:

.. code-block:: python

    import sqlite3

    from numbox.core.bindings.sqlite.conn import sqlite3_changes
    from numbox.utils.pysqlite_bridge import extract_connection_ptr

    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE t(x INTEGER)")
    conn.execute("INSERT INTO t VALUES (1), (2), (3)")
    db_p = extract_connection_ptr(conn)
    print(sqlite3_changes(db_p))   # 3, the rows that the last INSERT changed

``conn`` owns the handle. The handle is a plain ``int``, so it holds no reference to ``conn``. Keep ``conn`` open and
referenced for as long as any code uses the handle: after ``conn.close()``, or once ``conn`` is garbage-collected, the
handle points to freed memory.

numbduck is a related package that makes DuckDB's C API callable from jitted code. Its
`pybridge <https://github.com/Goykhman/numbduck/blob/main/numbduck/pybridge.py>`_ module reads a DuckDB connection's
handle the same way, and ``extract_connection_ptr`` follows its approach.

If extract_connection_ptr raises RuntimeError
'''''''''''''''''''''''''''''''''''''''''''''

Before it reads the field, the function checks with :func:`~numbox.utils.pysqlite_bridge.libraries_coordinated` that
numbox's bindings and Python's ``sqlite3`` module report the same SQLite version. The two can use different copies of
SQLite on macOS, where the system's copy is mapped into every process and can take precedence over the copy that
Python uses. A handle from one copy passed to the other can crash the process, so the function raises ``RuntimeError``
instead, and the message names both versions. The module docstring below gives the remedy, which is to load Python's
copy first with ``DYLD_INSERT_LIBRARIES``.

After reading the handle, the function checks it by calling ``sqlite3_errmsg``, and it raises ``RuntimeError`` unless
the call returns ``not an error``. For a closed connection, the function raises ``RuntimeError`` with the message
``extracted null sqlite3* from sqlite3.Connection`` before that call. The function also raises ``RuntimeError`` for a
live connection whose last statement failed. After a failed ``SELEC 1``, the message is
``extracted connection pointer failed validation: b'near "SELEC": syntax error'``. The function works again once a
statement on the connection succeeds. The function raises ``TypeError`` for an argument that is not a
``sqlite3.Connection``.

.. automodule:: numbox.utils.pysqlite_bridge
   :members:
   :show-inheritance:
   :undoc-members:

numbox.utils.timer
------------------

The ``timer`` decorator, an instance of :class:`~numbox.utils.timer.Timer`, times calls made from Python, as the module
docstring below describes. It works on a jitted function too. The first call of a jitted function includes numba's
compilation, and ``Timer.times`` keeps only the last call's time, so read it after a later call. The wrapper that
``timer`` returns is a plain Python function, not a dispatcher, so jitted code cannot call it. A call from jitted code
to a timed function named ``total`` fails with numba's
``Untyped global name 'total': Cannot determine Numba type of <class 'function'>``.

.. automodule:: numbox.utils.timer
   :members:
   :show-inheritance:
   :undoc-members:
