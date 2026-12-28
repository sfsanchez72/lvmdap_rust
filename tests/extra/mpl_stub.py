"""Import-only stand-in for matplotlib / mpl_toolkits, which the replay environment lacks.

lvmdap.dap_tools and lvmdap.cmaps_CLC import matplotlib at module level, and dap_core imports dap_tools. A
replay that needs those modules imports them through this stub. Replayed calls never plot: the Rust side refuses
plot paths. After `arm()`, any use of the stub is recorded in `USED`; a replay asserts it is empty, so no stub
behaviour can enter a comparison.
"""
import importlib.abc
import importlib.machinery
import sys
import types

USED = []
_ARMED = [False]


class _Any:
    def __init__(self, path):
        self._path = path

    def _note(self, what):
        if _ARMED[0]:
            USED.append(f"{self._path}{what}")

    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        self._note(f".{name}")
        return _Any(f"{self._path}.{name}")

    def __call__(self, *a, **k):
        self._note("()")
        return _Any(f"{self._path}()")

    def __getitem__(self, k):
        self._note(f"[{k!r}]")
        return _Any(f"{self._path}[{k!r}]")

    def __setitem__(self, k, v):
        self._note(f"[{k!r}]=")

    def __iter__(self):
        return iter(())

    def __mro_entries__(self, bases):
        return (object,)


class _Module(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        if _ARMED[0]:
            USED.append(f"{self.__name__}.{name}")
        return _Any(f"{self.__name__}.{name}")


class _Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    ROOTS = ("matplotlib", "mpl_toolkits")

    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in self.ROOTS:
            return importlib.machinery.ModuleSpec(name, self, is_package=True)
        return None

    def create_module(self, spec):
        m = _Module(spec.name)
        m.__path__ = []
        return m

    def exec_module(self, module):
        pass


def install():
    for root in _Finder.ROOTS:
        try:
            __import__(root)
            if not isinstance(sys.modules[root], _Module):
                return  # the real package is installed
        except ImportError:
            pass
    sys.meta_path.insert(0, _Finder())


def arm():
    _ARMED[0] = True
