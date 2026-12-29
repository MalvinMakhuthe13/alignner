# Alignner package
from .cpu_threads import configure_env as _configure_env

_configure_env()        # before NumPy is imported, so the maths libraries read it
