"""The compiled backend: runs the rules of a model in Rust, without a second version of any rule.

``model.use_backend("fast")``, or ``build_model(spec, backend="fast")``, hands the time steps to
:class:`~lgca.fast.engine.FastBackend`. It runs every rule of the pipeline once on arrays that record what is done
to them (:mod:`lgca.fast.record`, :mod:`lgca.fast.state`), turns the record into a program
(:mod:`lgca.fast.program`) and lets the core, the package ``lgca_core`` (``rust/``), run it on all nodes. Built-in
rules, rules made of blocks and rules written in Python are all recorded the same way. What cannot be recorded runs
with NumPy as before: ``model.backend.report()`` tells which rules, and why.

Runs repeat by seed, but the random numbers are others than NumPy's: the same seed gives another run of the same
model.
"""

from .engine import FastBackend, available

__all__ = ["FastBackend", "available"]
