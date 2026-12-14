# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""
Advance warnings for changes of the cuTensorNet Python API.
"""

import contextlib
import contextvars
import copy
import dataclasses
import inspect
import os
import warnings

import nvmath
from nvmath.internal.utils import check_or_create_one_of_options

# Warnings point at the first frame outside these files: the user code that triggered them.
_SKIP_FILE_PREFIXES = (
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    os.path.dirname(os.path.abspath(nvmath.__file__)),
    os.path.splitext(os.path.abspath(dataclasses.__file__))[0],
    # The generated dataclass __init__ ("<string>")
    "<string",
)


def warn_future(message):
    """
    Issue a FutureWarning attributed to the user code that triggered it.
    """
    warnings.warn(message, FutureWarning, skip_file_prefixes=_SKIP_FILE_PREFIXES)


def _is_set(obj, name):
    try:
        return name in object.__getattribute__(obj, "__dict__")
    except AttributeError:
        pass
    # Slotted classes: an unset slot raises AttributeError.
    try:
        object.__getattribute__(obj, name)
    except AttributeError:
        return False
    return True


class _InitSignature:
    """
    The signature of the class's __init__, for inspect and Sphinx (which would otherwise show __new__).
    """

    def __get__(self, obj, cls):
        signature = inspect.signature(cls.__init__)
        return signature.replace(parameters=list(signature.parameters.values())[1:])


class _WarnsFutureFrozen:
    """
    Base of the option, configuration and info dataclasses, which become frozen and keyword-only.
    """

    __signature__ = _InitSignature()

    def __new__(cls, *args, **kwargs):
        if args:
            names = [f.name for f in dataclasses.fields(cls) if f.init][: len(args)]
            keywords = ", ".join(f"{name}=..." for name in names)
            warn_future(
                f"{cls.__name__} will accept keyword arguments only in a future release; "
                f"pass the positional arguments as keywords: {cls.__name__}({keywords})."
            )
        return object.__new__(cls)

    def __setattr__(self, name, value):
        cls = type(self)
        if name in cls.__dataclass_fields__ and _is_set(self, name):
            warn_future(
                f"{cls.__name__} objects will be immutable in a future release, and assigning to "
                f"'{name}' will raise; use dataclasses.replace(obj, {name}=...) to create a modified copy."
            )
        object.__setattr__(self, name, value)


def make_warns_future_frozen(cls):
    """
    Give a generated dataclass the warnings of _WarnsFutureFrozen.
    """
    cls.__new__ = _WarnsFutureFrozen.__new__
    cls.__setattr__ = _WarnsFutureFrozen.__setattr__
    cls.__signature__ = _WarnsFutureFrozen.__dict__["__signature__"]
    return cls


def resolve_execution_device_id(options, execution):
    """
    The device for CPU operands: from ``execution``, else the deprecated ``options.device_id``, else 0.
    """
    from ..configuration import ExecutionCUDA  # configuration imports this module

    if execution is not None:
        execution = check_or_create_one_of_options((ExecutionCUDA,), execution, "execution options", default_name="cuda")
        if options.device_id is not None:
            raise ValueError("Specify the device either with 'execution' or with the deprecated 'options.device_id', not both.")
        return execution.device_id
    return 0 if options.device_id is None else options.device_id


_contract_return_info_warned = False
_contract_return_info_suppressed = contextvars.ContextVar("contract_return_info_suppressed", default=False)


@contextlib.contextmanager
def suppress_contract_return_info():
    token = _contract_return_info_suppressed.set(True)
    try:
        yield
    finally:
        _contract_return_info_suppressed.reset(token)


def warn_contract_return_info():
    global _contract_return_info_warned
    if _contract_return_info_warned or _contract_return_info_suppressed.get():
        return
    _contract_return_info_warned = True
    warn_future(
        "contract(..., return_info=True) will return (output, info) instead of (output, (path, info)) in a future "
        "release; the path is available as info.path. This notice is shown once. "
        "To silence it: warnings.filterwarnings('ignore', message='contract.*return_info')."
    )


def keyword_only_argument(where, name, positional, keyword):
    """
    The value of a parameter that becomes keyword-only, given positionally (deprecated) or as a keyword.
    """
    if positional is None:
        return keyword
    if keyword is not None:
        raise TypeError(f"{where} got '{name}' both positionally and as a keyword argument.")
    warn_future(
        f"Passing '{name}' positionally to {where} is deprecated and will raise in a future release; "
        f"pass {name}=... instead."
    )
    return positional


def replace_internal(obj, **changes):
    """
    Copy of a dataclass object with changed fields, for internal use: no validation, no warnings.
    """
    obj = copy.copy(obj)
    for name, value in changes.items():
        object.__setattr__(obj, name, value)
    return obj
