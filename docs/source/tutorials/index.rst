Tutorials
=========

These notebooks form the maintained learning path. They start with a complete
LGCA model and progress through collective movement, combined cues, population
dynamics, evolution and a reproducible student project. In the last two
lessons, cells and the molecules around them act on each other: growth limited
by oxygen, and aggregation toward a signal the cells secrete. Lessons 1 and 2
use standard models built by name with ``get_lgca``; from lesson 3 on, every
model is written out as a ``ModelSpec`` in visible notebook cells, so that you
can copy it, change it and sweep its parameters.

Run the lessons in order the first time. Afterwards, each notebook can serve
as the starting point of a project of your own.

Every lesson also runs without installing anything. The button "Try it in your
browser" at its top opens it in JupyterLite, where Python itself runs in the
browser, without an account; choose *Run > Run All Cells* there. The first
start takes a moment, because it downloads about 50 MB. Your changes stay in
your browser: download a notebook (*File > Download*) to keep it. The "Open in
Colab" badge opens the lesson on Google's computers instead, which needs a
Google account but runs sweeps on several cores. In both, the first cell
installs biolgca.

.. toctree::
   :maxdepth: 1
   :numbered:

   01_fundamentals
   02_collective_movement
   03_combining_interactions
   04_population_dynamics
   05_evolutionary_lgca
   06_student_project
   07_oxygen_limited_growth
   08_aggregation
