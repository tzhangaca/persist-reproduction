"""Run an archived script without JIT if numba is absent. Algorithms are unchanged."""
import runpy, sys, types
from pathlib import Path

def main():
    try:
        import numba
    except ImportError:
        shim=types.ModuleType('numba')
        def njit(**kwargs):
            return lambda function: function
        shim.njit=njit
        sys.modules['numba']=shim
        print('numba unavailable, running undecorated Python functions',flush=True)
    path=Path(sys.argv[1]).resolve()
    sys.path.insert(0,str(path.parent))
    sys.argv=sys.argv[1:]
    runpy.run_path(str(path),run_name='__main__')
if __name__=='__main__':
    main()
