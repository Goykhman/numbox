"""Tests for ``numbox.utils.digest``, the hash of 16 hexadecimal digits that names generated code.

The tests check that the digest has 16 digits and is the same for the same inputs. They check that it changes with the
subject, with a function that differs in a literal and in its name, and with numbox's default jit options. It also
changes with the options of a dispatcher or a ``@vectorize`` function. A callable without code is hashed as a
cloudpickle that holds its state. A function that reads a value without a fingerprint is hashed with the best-effort
fingerprint, which still folds closure values and module attributes. A body that reads a dtype object as a global has
a full fingerprint, which folds the data that a module attribute holds. All the digests are compared within one
process.
"""
import functools

from numba import njit, vectorize

from numbox.utils.digest import digest
from test.auxiliary_utils import collect_and_run_tests, open_libm


def test_digest_is_deterministic():
    def cb(x):
        return x + 1
    assert digest("StateType", (cb,)) == digest("StateType", (cb,))


def test_digest_length_is_16():
    def cb(x):
        return x
    assert len(digest("StateType", (cb,))) == 16


def test_digest_varies_with_subject():
    def cb(x):
        return x
    assert digest("AType", (cb,)) != digest("BType", (cb,))


def test_digest_varies_with_function_literal():
    # The two functions differ in co_consts and in their names; their bytecode is the same on Python 3.10 to 3.13. The
    # fingerprint folds both, so the test does not show which of the two changes the digest.
    def cb_one(x):
        return x + 1

    def cb_two(x):
        return x + 2

    assert digest("StateType", (cb_one,)) != digest("StateType", (cb_two,))


def test_digest_varies_with_jit_options(monkeypatch):
    from numbox.utils import digest as digest_mod

    def cb(x):
        return x
    before = digest("StateType", (cb,))
    monkeypatch.setitem(digest_mod.jit_options, "cache", not digest_mod.jit_options.get("cache", True))
    assert digest("StateType", (cb,)) != before


def test_digest_accepts_codeless_callable():
    # A callable without code, such as a builtin, a functools.partial or a callable object, is hashed as a cloudpickle
    # of the object, and digest does not raise for it.
    assert len(digest("StateType", (functools.partial(len),))) == 16


def test_digest_codeless_callable_captures_state():
    # The cloudpickle holds the object's state, so two partials with different arguments have different digests. A
    # hash of the code alone would produce one digest for both.
    one = digest("StateType", (functools.partial(len, "a"),))
    two = digest("StateType", (functools.partial(len, "ab"),))
    assert one != two


def test_digest_empty_inputs_deterministic():
    assert digest("", ()) == digest("", ())
    assert len(digest("", ())) == 16


def test_digest_unfingerprintable_function_captures_closure():
    # cb reads marker, which has no fingerprint, so digest hashes cb with the best-effort fingerprint. That fingerprint
    # still folds closure values, so two functions with the same source and different values of k differ.
    class Opaque:  # an instance of this class has no fingerprint
        pass
    marker = Opaque()

    def make(k):
        def cb(x):
            return (marker, k, x)  # marker and k are both closure values of cb
        return cb

    assert digest("StateType", (make(1),)) != digest("StateType", (make(2),))


def test_digest_folds_dispatcher_jit_flags():
    # numba compiles different code for each set of jit options, so dispatchers of one body with different options must
    # have different digests. digest folds each dispatcher's Python function together with the options that the
    # dispatcher compiles under.
    def cb(x):
        return x + 1

    variants = [
        njit(cb),
        njit(nogil=True)(cb),
        njit(fastmath=True)(cb),
        njit(error_model="numpy")(cb),
        njit(boundscheck=True)(cb),
    ]
    digests = [digest("StateType", (v,)) for v in variants]
    assert len(set(digests)) == len(digests)


def test_digest_of_dispatcher_is_deterministic_and_body_sensitive():
    def cb(x):
        return x + 1

    def other(x):
        return x + 2

    assert digest("StateType", (njit(cb),)) == digest("StateType", (njit(cb),))
    assert digest("StateType", (njit(cb),)) != digest("StateType", (njit(other),))


def test_digest_folds_dufunc_jit_flags():
    # numba compiles a @vectorize function's scalar body under the function's options, so the options must change the
    # digest. A cloudpickle of the function holds the options too, so this test also passes if digest pickles a DUFunc,
    # unlike the dispatcher test above. digest folds a DUFunc through _canon_value instead, because a cloudpickle can
    # differ in every process for an object from the script that runs.
    def cb(x):
        return x + 1

    plain = digest("StateType", (vectorize(cb),))
    checked = digest("StateType", (vectorize(boundscheck=True)(cb),))
    assert plain != checked
    assert plain == digest("StateType", (vectorize(cb),))


def test_digest_varies_with_a_named_function_that_a_module_attribute_holds():
    """The digest of a callback that calls ``helpers.op`` changes with the builtin function that the attribute holds.

    That holds for a Python function and for a dispatcher. With one digest for both, a SQLite registration in the next
    process would load the code that was compiled for the first function.
    """
    import math
    import types

    helpers = types.ModuleType("helpers")

    def callback(x):
        return helpers.op(x)

    for fn in (callback, njit(callback)):
        digests = []
        for op in (math.sin, math.cos):
            helpers.op = op
            digests.append(digest("subject", [fn]))
        assert digests[0] != digests[1]


def test_digest_changes_after_a_program_exchanges_two_names_of_a_library():
    """The digest of a callback that calls ``math.erf`` changes after ``math.erf, math.erfc = math.erfc, math.erf``.

    Neither function has a name after the exchange, because neither is held under its own name. The callback then has
    no full fingerprint, and the weaker fingerprint holds the name of the type of the value that ``math.erf`` holds.
    With one digest before and after, a SQLite registration in a process with the exchange would load the code that a
    process without it compiled.
    """
    import math

    def callback(x):
        return math.erf(x)

    for fn in (callback, njit(callback)):
        before = digest("subject", [fn])
        erf, erfc = math.erf, math.erfc
        math.erf, math.erfc = erfc, erf
        try:
            exchanged = digest("subject", [fn])
        finally:
            math.erf, math.erfc = erf, erfc
        assert exchanged != before
        assert digest("subject", [fn]) == before


def test_digest_of_a_callback_that_calls_a_function_with_a_pipeline_class_of_its_own_varies_with_a_named_function():
    """The digest of such a callback still changes with the builtin function that a module attribute holds.

    The callback calls ``helpers.op`` and a jitted function that compiles with a ``pipeline_class`` of its own. The
    fingerprint names the pipeline class, so the callback keeps the fingerprint that folds ``helpers.op``. The digest
    also changes with the name of the pipeline class.
    """
    import math
    import types

    from numba.core.compiler import Compiler

    helpers = types.ModuleType("helpers")

    def digests_for(pipeline_name):
        with_pipeline = njit(pipeline_class=type(pipeline_name, (Compiler,), {}))(lambda x: x)

        def callback(x):
            return helpers.op(x) + with_pipeline(x)

        digests = []
        for op in (math.sin, math.cos):
            helpers.op = op
            digests.append(digest("subject", [callback]))
        return digests

    first, again, renamed = digests_for("Own"), digests_for("Own"), digests_for("Other")
    assert first[0] != first[1] and first == again and first[0] != renamed[0]


def test_digest_of_a_table_function_that_reads_its_dtype_varies_with_data_that_a_module_attribute_holds():
    """The digest of a body that reads a dtype global and ``helpers.SCALE`` changes with the value of ``helpers.SCALE``.

    A table-valued function's body usually makes its output with ``np.zeros(n, dtype=DT)``. The dtype object has a
    fingerprint, so the body has a full one, and that folds the data that ``helpers.SCALE`` holds. With one digest for
    both values, the registration in the next process would load the code compiled for the first.
    """
    import textwrap
    import types

    import numpy as np

    dt = np.dtype([("v", np.float64)])
    helpers = types.ModuleType("helpers")
    ns = {"np": np, "DT": dt, "helpers": helpers}
    exec(textwrap.dedent("""
        def body(a):
            out = np.zeros(1, dtype=DT)
            out[0]["v"] = helpers.SCALE
            return out
    """), ns)  # nosec B102 - a fixed test snippet
    body = ns["body"]
    digests = []
    for scale in (2.0, 3.0):
        helpers.SCALE = scale
        digests.append(digest((dt, (0,)), [body]))
    assert digests[0] != digests[1]


def test_digest_of_a_callback_that_reads_an_intrinsic_through_a_module_still_folds_the_functions_beside_it():
    """A callback that calls ``helpers.scale`` and ``helpers.op`` changes its digest with the function in ``op``.

    ``helpers.scale`` holds an ``@intrinsic``, which has no fingerprint, so the callback has no full fingerprint.
    ``digest`` computes the weaker one. It names the builtin function that ``helpers.op`` holds, and it walks the
    definition of the intrinsic, so the digest also changes with a constant of the definition. With one digest in
    either pair, the registration in the next process would load the code compiled for the first of the two. The
    SQLite registrations hand ``digest`` the callback's dispatcher, so the test asks for the digest of the function, of
    its dispatcher and of a ``@vectorize`` function.
    """
    import math
    import types

    from numba.core import types as nb_types
    from numba.extending import intrinsic

    def make_scale(k):
        @intrinsic
        def scale(typingctx, x):
            def codegen(context, builder, sig, args):
                return builder.fmul(args[0], context.get_constant(nb_types.float64, k))
            return nb_types.float64(nb_types.float64), codegen
        return scale

    helpers = types.ModuleType("helpers")

    def callback(x):
        return helpers.scale(helpers.op(x))

    for fn in (callback, njit(callback), vectorize(callback)):
        digests = []
        for op, k in ((math.sin, 2.0), (math.cos, 2.0), (math.cos, 3.0)):
            helpers.op, helpers.scale = op, make_scale(k)
            digests.append(digest("subject", [fn]))
        assert len(set(digests)) == 3, fn
        helpers.scale = make_scale(3.0)
        assert digest("subject", [fn]) == digests[2], fn


def test_digest_names_an_intrinsic_of_numbox_that_a_module_attribute_holds():
    """A callback that calls ``helpers.op`` changes its digest with the intrinsic of numbox that ``op`` holds.

    An ``@intrinsic`` of the user's has no fingerprint. An intrinsic of numbox is named by its module and its name
    instead, so ``monotonic_ns`` and ``_cast_void_p_to_int`` give two digests, and the callback keeps its full
    fingerprint.
    """
    import types

    from numbox.utils import clock, lowlevel

    helpers = types.ModuleType("helpers")

    def callback(x):
        return helpers.op(x)

    digests = []
    for op in (clock.monotonic_ns, lowlevel._cast_void_p_to_int):
        helpers.op = op
        digests.append(digest("subject", [callback]))
    assert digests[0] != digests[1]


def test_digest_of_a_callback_that_calls_a_helper_without_a_fingerprint_through_a_module_holds_the_data_it_reads():
    """A callback that calls ``helpers.step``, which has no fingerprint, keeps ``helpers.SCALE`` in its digest.

    numbox compiles a struct or a kernel without a cache when such a helper leaves a function without a fingerprint.
    A digest only names code, so a SQLite registration stays cached. The registration in the next process would load
    the code compiled for the first value of ``helpers.SCALE`` if both values gave one digest. The digest does not
    depend on ``helpers.UNUSED``, which the callback does not read. A cloudpickle of a ``@vectorize`` callback would
    hold ``helpers.UNUSED``.
    """
    import types

    from numba import float64

    helpers = types.ModuleType("helpers")

    @njit
    def step(x):
        return float64(x)  # A numba type read by name has no fingerprint, so step has none.

    def callback(x):
        return helpers.step(x) * helpers.SCALE

    helpers.step = step
    for fn in (callback, njit(callback), vectorize(callback)):
        digests = []
        for scale, unused in ((2.0, 1), (2.0, 2), (3.0, 2)):
            helpers.SCALE, helpers.UNUSED = scale, unused
            digests.append(digest("subject", [fn]))
        assert digests[0] == digests[1] != digests[2]


def test_digest_of_a_callback_that_calls_a_helper_without_a_fingerprint_keeps_the_functions_beside_it():
    """A callback that calls ``helpers.step``, which has no fingerprint, changes its digest with what else it reads.

    ``digest`` computes the weaker fingerprint for the callback. That fingerprint walks the helper as it walks the
    callback, and it holds every other attribute that the callback reads. The digest changes with the builtin function
    that ``helpers.op`` holds. It also changes after a program has exchanged ``math.erf`` and ``math.erfc``, which the
    callback reads directly. With one digest in each pair, a SQLite registration would load the code that an earlier
    process compiled for the other function.
    """
    import math
    import types

    from numba import float64

    helpers = types.ModuleType("helpers")

    @njit
    def step(x):
        return float64(x)  # A numba type read by name has no fingerprint, so step has none.

    def callback(x):
        return helpers.step(x) + helpers.op(x) + math.erf(x)

    helpers.step = step
    for fn in (callback, njit(callback), vectorize(callback)):
        digests = []
        for op in (math.sin, math.cos):
            helpers.op = op
            digests.append(digest("subject", [fn]))
        assert digests[0] != digests[1], fn
        erf, erfc = math.erf, math.erfc
        math.erf, math.erfc = erfc, erf
        try:
            exchanged = digest("subject", [fn])
        finally:
            math.erf, math.erfc = erf, erfc
        assert exchanged != digests[1], fn
        assert digest("subject", [fn]) == digests[1], fn


def test_digest_of_a_callback_that_reads_a_function_with_a_pipeline_without_a_text_changes_with_an_exchange():
    """The digest changes after an exchange of two names of a library when the callback has no full fingerprint.

    The callback calls a jitted function that compiles with a pipeline that is not a class. Such a function has no
    full fingerprint, so ``digest`` computes the weaker fingerprint for the callback. That fingerprint holds the name
    of the type of the value that ``math.erf`` holds after ``math.erf, math.erfc = math.erfc, math.erf``. The same
    holds for a ``@vectorize`` callback.
    """
    import math

    from numba.core.compiler import Compiler

    with_pipeline = njit(pipeline_class=functools.partial(Compiler))(lambda x: x)

    def callback(x):
        return math.erf(x) + with_pipeline(x)

    for fn in (callback, njit(callback), vectorize(callback)):
        before = digest("subject", [fn])
        erf, erfc = math.erf, math.erfc
        math.erf, math.erfc = erfc, erf
        try:
            exchanged = digest("subject", [fn])
        finally:
            math.erf, math.erfc = erf, erfc
        assert exchanged != before, fn
        assert digest("subject", [fn]) == before, fn


def test_digest_changes_with_the_body_of_a_helper_that_has_a_text_only_without_its_declarations():
    """The digest of a callback that calls ``helpers.f`` changes with the body of ``helpers.f``.

    ``helpers.f`` was declared with a pipeline that is not a class, or with a ``locals`` entry whose type names an
    object of the process by its address. No text describes either declaration, so the callback has no full
    fingerprint. The weaker fingerprint holds the body of the helper. The same holds for a plain jitted function
    ``helpers.g`` that calls such a function. With one digest for both bodies, a SQLite registration in the next
    process would load the code compiled before the edit.
    """
    import types

    from numba import deferred_type
    from numba.core.compiler import Compiler

    def declare(kind, body):
        if kind == "a pipeline":
            return njit(pipeline_class=functools.partial(Compiler))(body)
        return njit(locals={"y": deferred_type()})(body)

    helpers = types.ModuleType("helpers")

    def calls_f(x):
        return helpers.f(x)

    def calls_g(x):
        return helpers.g(x)

    for kind in ("a pipeline", "a local type"):
        for callback in (calls_f, calls_g):
            for fn in (callback, njit(callback), vectorize(callback)):
                digests = []
                for constant in (1.0, 2.0, 1.0):
                    ns = {}
                    exec(f"def f(x):\n    y = x + {constant}\n    return y\n", ns)  # nosec B102 - a fixed test snippet
                    helpers.f = declare(kind, ns["f"])
                    exec("def g(x):\n    return f(x) * 3.0\n", ns)  # nosec B102 - a fixed test snippet
                    helpers.g = njit(ns["g"])
                    digests.append(digest("subject", [fn]))
                assert digests[0] != digests[1] and digests[0] == digests[2], (kind, fn)


def test_digest_of_a_vectorize_function_without_a_fingerprint_comes_from_its_scalar_function():
    """A ``@vectorize`` function without a full fingerprint gets the weaker fingerprint of its scalar function.

    The scalar function calls a jitted function that compiles with a pipeline that is not a class. A cloudpickle of the
    ``@vectorize`` function holds the loops that numba has compiled for it, so it changes with the first call. The
    weaker fingerprint does not change with the first call. The digest changes with the body of the scalar function and
    with the identity that the function was declared with, and it differs from the digest of a jitted function of the
    same body.
    """
    from numba.core.compiler import Compiler

    with_pipeline = njit(pipeline_class=functools.partial(Compiler))(lambda x: x + 1.0)

    def make(constant):
        def scalar(x):
            return with_pipeline(x) * constant
        return scalar

    two = vectorize(make(2.0))
    before = digest("subject", [two])
    assert two(1.5) == 5.0
    assert digest("subject", [two]) == before == digest("subject", [vectorize(make(2.0))])
    assert before != digest("subject", [vectorize(make(3.0))])
    assert before != digest("subject", [vectorize(identity=0)(make(2.0))])
    assert before != digest("subject", [njit(make(2.0))])


def test_digest_of_a_jitted_function_without_a_fingerprint_holds_the_types_that_it_was_declared_with():
    """Two jitted functions of one body without a fingerprint differ in their digests if their ``locals`` differ.

    The body reads an object without a fingerprint, so ``digest`` computes the weaker fingerprint of the body. numba
    compiles the two functions to different code, because ``locals`` gives the variable ``y`` another type. The digest
    therefore holds the ``locals`` beside the options.
    """
    from numba import float32, float64

    class Opaque:  # an instance of this class has no fingerprint
        pass
    marker = Opaque()

    def body(x):
        y = x
        return y, marker

    single, double = njit(locals={"y": float32})(body), njit(locals={"y": float64})(body)
    assert digest("subject", [single]) != digest("subject", [double])
    assert digest("subject", [single]) == digest("subject", [njit(locals={"y": float32})(body)])


def test_digest_of_a_jitted_function_without_a_fingerprint_holds_the_options_that_it_compiles_under():
    """Two jitted functions of one body without a fingerprint differ in their digests if their options differ.

    The body reads an object without a fingerprint, so ``digest`` computes the weaker fingerprint of the body, which
    holds no option. numba compiles the two functions to different code under ``fastmath``. The digest therefore holds
    the options beside the weaker fingerprint.
    """
    class Opaque:  # an instance of this class has no fingerprint
        pass
    marker = Opaque()

    def body(x):
        return x, marker

    plain, fast = njit(body), njit(fastmath=True)(body)
    assert digest("subject", [plain]) != digest("subject", [fast])
    assert digest("subject", [fast]) == digest("subject", [njit(fastmath=True)(body)])


def test_digest_of_a_function_without_a_fingerprint_holds_what_it_reads_on_a_module_in_a_default():
    """The weaker fingerprint holds an attribute that the function reads on a module that it takes as a default.

    numba compiles ``m.K`` into the code as a constant, even if ``m`` is a default argument. Each callback reads an
    object without a fingerprint, so ``digest`` computes the weaker fingerprint. One callback takes the module as a
    positional default and the other as a keyword-only default. Each digest changes with ``helpers.K``.
    """
    import types

    class Opaque:  # an instance of this class has no fingerprint
        pass
    marker = Opaque()
    helpers = types.ModuleType("helpers")

    def positional(x, m=helpers):
        return x * m.K, marker

    def keyword_only(x, *, m=helpers):
        return x * m.K, marker

    for callback in (positional, keyword_only):
        digests = []
        for value in (2.0, 3.0, 2.0):
            helpers.K = value
            digests.append(digest("subject", [callback]))
        assert digests[0] != digests[1] and digests[0] == digests[2], callback.__name__


def test_digest_of_a_jitted_function_with_a_pipeline_without_a_text_holds_its_locals():
    """Two jitted functions with a pipeline without a text differ in their digests if their ``locals`` differ.

    The functions compile with a pipeline that is not a class. No text describes such a pipeline, so the functions have
    no full fingerprint. The digest holds each declaration that has a text, here the ``locals``.
    """
    from numba import float32, float64
    from numba.core.compiler import Compiler

    def body(x):
        y = x
        return y

    def declare(local_type):
        return njit(locals={"y": local_type}, pipeline_class=functools.partial(Compiler))(body)

    assert digest("subject", [declare(float32)]) != digest("subject", [declare(float64)])
    assert digest("subject", [declare(float32)]) == digest("subject", [declare(float32)])


def test_digest_changes_with_what_a_helper_without_a_fingerprint_reads():
    """The digest of a callback changes with the body of a helper without a fingerprint and with what the helper reads.

    The helper calls ``tools.op``. It has no full fingerprint for one of three reasons: it calls an ``@intrinsic`` of
    the user's through a module, it compiles with a pipeline that is not a class, or it calls a numba type by a bare
    name. ``digest`` computes the weaker fingerprint for the callback, which walks the helper as it walks the callback.
    The digest therefore changes with a constant in the helper and with the function in ``tools.op``. If the digest were
    the same before and after such a change, a SQLite registration in the next process would load the code compiled
    before the change. The callback reads the helper by a bare name or as ``helpers.step``.
    """
    import math
    import types

    from numba import float64
    from numba.core import types as nb_types
    from numba.core.compiler import Compiler
    from numba.extending import intrinsic

    @intrinsic
    def same(typingctx, x):
        def codegen(context, builder, sig, args):
            return args[0]
        return nb_types.float64(nb_types.float64), codegen

    tools, helpers = types.ModuleType("tools"), types.ModuleType("helpers")
    tools.same = same
    reasons = {
        "an intrinsic through a module": (njit, "tools.same(tools.op(x)) + {constant}"),
        "a pipeline that is not a class": (njit(pipeline_class=functools.partial(Compiler)), "tools.op(x) + {constant}"),
        "a numba type by a bare name": (njit, "float64(tools.op(x)) + {constant}"),
    }

    callbacks = {"helpers": helpers}
    source = "def by_name(x):\n    return step(x)\n\n\ndef through_a_module(x):\n    return helpers.step(x)\n"
    exec(source, callbacks)  # nosec B102 - a fixed test snippet

    for reason, (declare, expression) in reasons.items():
        for callback in (callbacks["by_name"], callbacks["through_a_module"]):
            for fn in (callback, njit(callback)):
                digests = []
                for op, constant in ((math.sin, 1.0), (math.cos, 1.0), (math.sin, 2.0), (math.sin, 1.0)):
                    tools.op = op
                    ns = {"tools": tools, "float64": float64}
                    source = f"def f(x):\n    return {expression.format(constant=constant)}\n"
                    exec(source, ns)  # nosec B102 - a fixed test snippet
                    helpers.step = callbacks["step"] = declare(ns["f"])
                    digests.append(digest("subject", [fn]))
                assert len(set(digests[:3])) == 3 and digests[0] == digests[3], (reason, fn)


def test_digest_of_a_function_that_reads_a_deeply_nested_tuple_does_not_raise():
    """``digest`` returns a hash for a function whose global is nested deeper than the recursion limit allows.

    The full fingerprint walks the tuple by recursion and raises ``RecursionError``. ``digest`` then computes the weaker
    fingerprint. That fingerprint enters the tuple level by level until its walk raises ``RecursionError`` as well. It
    holds the name of the tuple's type in place of the level that the walk had reached.
    """
    import sys

    deep = ()
    for _ in range(2 * sys.getrecursionlimit()):
        deep = (deep,)

    def callback(x):
        return deep

    assert len(digest("subject", [callback])) == 16
    assert len(digest("subject", [njit(callback)])) == 16


def test_digest_changes_with_a_jitted_function_in_a_tuple_that_calls_a_helper_without_a_fingerprint():
    """The digest of a callback that calls ``helpers.OPS[0]`` changes with the body of the function in the tuple.

    The function in the tuple has no fingerprint for one of two reasons. It calls ``low.raw``, which has none, through a
    module, or it reads a numba type by a bare name. The tuple then has no fingerprint, and neither does the callback.
    The weaker fingerprint enters the tuple and walks the function in it as it walks the callback.
    """
    import types

    from numba import float64

    low = types.ModuleType("low")
    helpers = types.ModuleType("helpers")

    @njit
    def raw(x):
        return float64(x)  # A numba type read by name has no fingerprint, so raw has none.

    low.raw = raw

    def callback(x):
        return helpers.OPS[0](x)

    def calls_raw(factor):
        return njit(lambda x: factor * low.raw(x))

    def reads_a_type(factor):
        return njit(lambda x: factor * float64(x))

    for make in (calls_raw, reads_a_type):
        digests = []
        for factor in (2.0, 3.0):
            helpers.OPS = (make(factor),)
            digests.append(digest("subject", [callback]))
        assert digests[0] != digests[1], make.__name__


def test_digest_changes_with_a_jitted_function_that_an_enum_member_holds():
    """The digest of a callback that calls ``Op.ADD.value[0]`` changes with the body of the function in the member.

    numba compiles that call to a call of the function, so the code of the callback depends on the function's body. The
    function has no fingerprint for one of two reasons. It calls ``low.raw``, which has none, through a module, or it
    reads a numba type by a bare name. The enum class and the callback then have no full fingerprint. The weaker
    fingerprint enters the class and the member and walks the function. The callback reads the class by a bare name, the
    member by a bare name, or the class as a module attribute.
    """
    import enum
    import types

    from numba import float64

    low, helpers = types.ModuleType("low"), types.ModuleType("helpers")

    @njit
    def raw(x):
        return float64(x)  # A numba type read by name has no fingerprint, so raw has none.

    low.raw = raw

    def by_class(x):
        return ops.ADD.value[0](x)

    def by_member(x):
        return add.value[0](x)

    def on_a_module(x):
        return helpers.Op.ADD.value[0](x)

    def calls_raw(factor):
        return njit(lambda x: factor * low.raw(x))

    def reads_a_type(factor):
        return njit(lambda x: factor * float64(x))

    for make in (calls_raw, reads_a_type):
        digests = []
        for factor in (2.0, 3.0, 2.0):
            ops = helpers.Op = enum.Enum("Op", {"ADD": (make(factor), 1.0)})
            add = ops.ADD
            digests.append([digest("subject", [callback]) for callback in (by_class, by_member, on_a_module)])
        for first, edited, again in zip(*digests):
            assert first != edited and first == again, make.__name__


def test_digest_changes_with_an_implementation_that_the_definition_of_an_intrinsic_takes_from_a_list_or_a_dict():
    """The digest of a callback changes with a function that the definition of an ``@intrinsic`` takes from a table.

    The definition of an ``@intrinsic`` runs in Python while numba types a call. Here it takes an implementation from a
    list, a dict or a tuple and compiles it into the callback with ``compile_internal``, so the code of the callback
    depends on what the container holds. The implementation calls ``low.raw``, which has no fingerprint, through a
    module, so the container has none either. The weaker fingerprint enters a list and a dict as it enters a tuple, and
    it walks the implementation. If the digest stayed the same, a registration in the next process would load the code
    compiled before the edit.
    """
    import types

    from numba import float64
    from numba.core import types as nb_types
    from numba.extending import intrinsic

    low = types.ModuleType("low")

    @njit
    def raw(x):
        return float64(x)  # A numba type read by name has no fingerprint, so raw has none.

    low.raw = raw

    def make_callback(table, key):
        @intrinsic
        def dispatch(typingctx, x):
            chosen = table[key]

            def codegen(context, builder, sig, args):
                return context.compile_internal(builder, chosen, sig, args)
            return nb_types.float64(nb_types.float64), codegen

        def callback(x):
            return dispatch(x)
        return callback

    def implementation(constant):
        return lambda x: low.raw(x) + constant

    tables = {"a list": (lambda held: [held], 0), "a dict": (lambda held: {"impl": held}, "impl"),
              "a tuple": (lambda held: (held,), 0)}
    for kind, (make_table, key) in tables.items():
        digests = [digest("subject", [make_callback(make_table(implementation(constant)), key)])
                   for constant in (100.0, 200.0, 100.0)]
        assert digests[0] != digests[1] and digests[0] == digests[2], kind
    assert njit(make_callback([implementation(100.0)], 0))(1.0) == 101.0


def test_digest_of_a_callback_without_a_fingerprint_varies_with_what_a_module_attribute_holds():
    """The digest of a callback that reads a value without a fingerprint changes with a module attribute that it reads.

    A SQLite step callback usually calls numbox's ``_cast_int_to_void_p``, an ``@intrinsic``, to read its arguments, so
    ``digest`` computes the weaker fingerprint for it. The attribute holds a number, a ufunc or a ``@register_jitable``
    function. With one digest for both values, a SQLite registration in the next process would load the code that was
    compiled for the first.
    """
    import types

    import numpy as np
    from numba.extending import register_jitable

    from numbox.utils.lowlevel import _cast_int_to_void_p

    helpers = types.ModuleType("helpers")

    def callback(argv_pp):
        _cast_int_to_void_p(argv_pp)
        return helpers.op(helpers.SCALE)

    double, triple = register_jitable(lambda x: 2.0 * x), register_jitable(lambda x: 3.0 * x)
    pairs = {
        "a number": ((np.sin, 2.0), (np.sin, 3.0)),
        "a ufunc": ((np.sin, 2.0), (np.cos, 2.0)),
        "a jitable function": ((double, 2.0), (triple, 2.0)),
    }
    for fn in (callback, njit(callback)):
        for kind, values in pairs.items():
            digests = []
            for op, scale in values:
                helpers.op, helpers.SCALE = op, scale
                digests.append(digest("subject", [fn]))
            assert digests[0] != digests[1], f"the digest did not change with {kind} that a module attribute holds"


def test_digest_of_a_callback_without_a_fingerprint_keeps_an_attribute_value_without_one_out():
    """The digest of such a callback does not change with a module attribute whose value has no fingerprint.

    The weaker fingerprint puts the name of the value's type in place of the value, as it does for a global. The two
    values here are ctypes pointers built from two raw addresses, and no text that is the same in every process
    separates them. The utils page tells the user to delete the registration's anchor after such a change.
    """
    import ctypes
    import types

    import pytest

    from numbox.utils.lowlevel import _cast_int_to_void_p

    libm = open_libm()
    if libm is None:
        pytest.skip("No math library discoverable to take two distinct symbol addresses from")
    proto = ctypes.CFUNCTYPE(ctypes.c_double, ctypes.c_double)
    helpers = types.ModuleType("helpers")

    def callback(argv_pp):
        _cast_int_to_void_p(argv_pp)
        return helpers.fp(1.0)

    digests = []
    for symbol in (libm.floor, libm.ceil):
        helpers.fp = proto(ctypes.cast(symbol, ctypes.c_void_p).value)
        digests.append(digest("subject", [callback]))
    assert digests[0] == digests[1]


if __name__ == '__main__':
    collect_and_run_tests(__name__)
