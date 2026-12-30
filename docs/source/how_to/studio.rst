biolgca Studio: models without programming
==========================================

biolgca Studio is the graphical interface of biolgca. You watch a model run,
stop it, change it and go on from the same cells; you put a model together
from rules, and you build an interaction of your own from blocks, without
writing a function. Everything you make is an ordinary biolgca model that also
runs from Python and the command line.

.. figure:: /_static/studio/model.png
   :alt: The window of biolgca Studio with the rules, the lattice and the measurements

   A model in Studio: its rules (left), the running lattice (middle) and
   measurements of every step (right).

Try it without installing anything
----------------------------------

`Open biolgca Studio in your browser <https://sisyga.github.io/biolgca/>`_. Everything runs on your own
computer: the page has no server that sees your models. The first visit
downloads about 26 MB. The page is a preview of version 3.0.

Models are kept in the browser until you clear its data; **Save** writes them to
a file, which the installed Studio opens too. Rules written in Python work only on
this page. For large lattices and long comparisons, install biolgca: a
comparison then uses several processor cores.

Start
-----

Once biolgca is installed (:doc:`../getting_started`):

.. code-block:: bash

   uv run biolgca studio

This opens the page in your browser; Ctrl+C in the terminal ends it.
``biolgca studio my_model.json`` opens a model of your own. In an environment
without JupyterLab, install the extra first: ``pip install "biolgca[gui]"``.

**The model runs on another computer** (a server without a screen): start
Studio there with ``uv run biolgca studio``. It prints an address and the
command for a tunnel. Run that command on your own computer, leave its
terminal open, and open the address in your own browser:

.. code-block:: bash

   ssh -N -L 8765:127.0.0.1:8765 user@server

The server listens only on its own machine and asks for the secret in the
address, as Jupyter does. ``--token SECRET`` (or the environment variable
``BIOLGCA_STUDIO_TOKEN``) keeps the address the same after a restart.

From a notebook or a script, :func:`lgca.studio.launch` does the same, also
with a :class:`~lgca.model.ModelSpec`:

.. code-block:: python

   from lgca.studio import launch

   studio = launch(spec)
   studio.stop()

The first ten minutes
---------------------

The welcome page offers a tour, lessons and the examples. On your own:

1. **Examples** opens the gallery. Choose *Flocking* and press **play** (or
   the space bar).
2. Drag the slider *Strength β* while the cells move. The run goes on, and a
   dashed line in the curves marks the change.
3. Turn the mouse wheel over the lattice to come closer, until you see the
   channels of a node. The footprints in the tool bar (*Step in slow motion*)
   take a time step apart: what each rule changes, and then the movement.
4. Drag the time line back to an earlier step. The curves mark that step and show
   its values. *Continue from here* goes on from there, for example with another
   parameter.
5. **Add a rule** opens the library. Rules act one after the other in each
   time step; drag their cards to change the order, or switch one off.

The tab *Setup* holds the lattice, the kinds of cells, where they start, the
fields (signals, oxygen, fibres) and the traits of individual cells. A change
of the rules keeps the cells on the lattice; a change of the setup starts the
model again.

Another lattice, for example 3D instead of 1D, takes the starting cells and the
fields along: a colony in the middle becomes a ball, a layer at the edge a wall,
and the channels are as full as before. Not every model does the same in every
dimension: a rule may need other parameters there.

See how cells and fields act on each other
------------------------------------------

*Network*, above the lattice (or the key N), shows the model as a network. Its
nodes are the cell types and the fields, with the number of cells and the mean
of the field at this step. Its links are read from the rules.

.. figure:: /_static/studio/network.png
   :alt: Network of the model "Cells that count each other" with two cell types and a signal

   *Cells that count each other*: both cell types release the signal; the signal
   triggers the change into glowing cells and holds back the way back.

A solid line is a change: cells become another type, or release or use up a
field. A dotted line is an influence on what cells do; it ends in an arrow if
it promotes something and in a bar if it lowers it. What cells do by
themselves, such as dividing, stands at their node. A crossed-out word belongs
to a parameter that is 0. Click a link to find its rule, click a node to see it
on the lattice, and drag the nodes to where you want them.

Choose a view and draw in it
----------------------------

The views above the lattice show the same cells in different ways. *Draw* (key
D) changes in each of them what it shows, and *Erase* (key E) takes it away:

.. list-table::
   :header-rows: 1
   :widths: 18 41 41

   * - View
     - Shows
     - A stroke
   * - Density
     - the number of cells at each node
     - sets this number
   * - Flux
     - the direction in which the cells of a node move: as colour, in 3D as
       arrows whose colour is the strength
     - places cells that move in the direction you pick
   * - Flow
     - the same as arrows, coloured by density (2D)
     - places cells that move the way you draw
   * - Configuration
     - every channel with its cells
     - fills or empties one channel; a wider brush fills all channels
   * - Types
     - the cell types in their colours
     - places cells of the type you pick
   * - Field, Trait
     - the value of a signal, or the mean trait of the cells
     - sets this value

.. figure:: /_static/studio/drawing.png
   :alt: The view Flow with a curved stream of cells drawn by hand

   Drawn in the view *Flow*: the cells move the way the stroke went.

In 3D, grey balls in *Flux* are nodes whose cells rest or move in opposite
directions. Where nodes are small on the screen, or the lattice is full, one
arrow shows the mean of several nodes; zoom in or cut the lattice open to see
single nodes. *Arrows* in *Configuration* shows every moving cell as an arrow.

A drawing changes the present run. To draw the start of the model, press *Draw*
in *Setup*, *Starting cells*: it empties the lattice, while *Draw on this* keeps
the cells that are there. Fields have a button of their own, *Draw it*. The
drawing is then the start of your model: *Restart* returns to it, and it is
saved and exported with the model.

Choose a design
---------------

The palette at the top right holds the designs: Studio in dark and light, some
that you may know from editors (Darcula, VS Code, Solarized and others), and
two painted ones, *Atelier* on warm paper and *Nocturne* on a night sky. The key
T changes between the dark and the light one of a pair. Pictures for print can
always be drawn on white: *View options*, *Background*, *White*.

Build your own interaction
--------------------------

*Add a rule*, then *Start with an empty rule*, or a template close to what you
want. The block builder opens beside the running lattice.

.. figure:: /_static/studio/builder.png
   :alt: The block builder with a rule for infection by contact

   A rule made of blocks, the same rule in words, and its parameters. The
   lattice at the right follows every change.

An interaction is a list of sentences about the cells at a node: *each cell
divides with probability p*, *each infected cell becomes a recovered cell with
probability p*, *each cell chooses its channel anew, guided by ...*. They act
from top to bottom, and each sees the cells as the one above left them. Into
the gaps go numbers, and numbers can be what a cell senses. This is what may
go into an interaction:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Blocks
     - What they say
   * - Cells
     - cells divide, die, appear, or become another cell type
   * - Movement
     - cells choose a direction, rest or start to move
   * - Cues for the direction
     - what guides that choice: neighbours, a signal, fibres, the way so far
   * - Traits
     - a value that each cell carries, inherits and changes
   * - Fields
     - cells release, take up or change a signal at their node
   * - Conditions
     - *if ... then*, comparisons, chance
   * - What a cell senses
     - the number of cells here or at the neighbours, crowding, the value of a
       field, a trait
   * - Numbers, directions
     - your own parameters, arithmetic, response curves, gradients, the
       movement of the neighbours

A rule cannot do more than this, and that is on purpose: cells know their own
node and its neighbours, and they act in one time step. With these limits the
rule is a lattice-gas cellular automaton and runs for every lattice.

Give the numbers that matter a name (*New parameter*). They become sliders,
and they can be varied in a comparison. Below the blocks, *In words* says what
the rule does, and *Python* shows the function that runs. It is made of the
operations described in :doc:`custom_interactions`, so it is also a way to
learn them; copy it when you want to go on in Python.

Compare parameter values
------------------------

*Compare parameter values*, below the measurements, runs the model for several
values of one parameter, several times each with different random numbers. Each
run is a dot, the line joins the means, and the band shows how well the runs
determine them: the 95% interval of the mean (from the *t* distribution) or
its standard error. With a second parameter the result is a phase diagram. A
click on a point puts its values into the model on the lattice. *Table* saves
the runs as CSV, one per row: the parameters, the seed, the steps, every
measurement at the end, and what ran it (NumPy or the compiled core, with its
version). All that the figure shows can be calculated again from it.

Save and go on
--------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Save as
     - To
   * - Project (``.biolgca.json``)
     - open it again in Studio, with view, colours and notes
   * - Model file (``.json``)
     - ``biolgca run model.json``, or :func:`lgca.model.load_model_spec`; see
       :doc:`model_specs_and_plugins`
   * - Python script
     - go on in Python: *This run* repeats what happened in the window, cell by
       cell; *The model* runs the model as it is now, from its start
   * - Picture, video, GIF
     - a figure or a talk
   * - Measurements (CSV), state and recording (NPZ)
     - your own analysis with NumPy and pandas, ``pd.read_csv(file, comment="#")``

The same seed gives the same cells if the same version of biolgca and the same
engine run the model. There are three: NumPy, the compiled core and the graphics
card, and each draws other random numbers. Studio takes the graphics card if
there is one and it can run the model, else the compiled core, else NumPy. The
word beside the speed says which of them runs the rules; click on it to choose
another. All files say which one ran the model. The script of
*This run* also repeats what you changed or drew on the way. If it needs the
compiled core and the computer has none, it says so.

A lattice can have up to 16.7 million nodes, for example 4000 × 4000 or
250 × 250 × 250. Studio in the browser has 4 GB of memory for everything. If a
model needs more, a message says so and the model you had stays: choose a
smaller lattice or fewer cells.

A rule from blocks is stored in the model file as data, in the parameters of a
registered operator (``blocks.birth_death`` and so on, :mod:`lgca.blocks`).
Its parameters can be varied like any other, ``sweep(spec, {"infection": [0.05,
0.1]})`` (:doc:`studying_a_model`). From a clone of the repository,
``docs/development/studio.md`` describes the format.

Rules that you wrote in Python (:doc:`custom_interactions`) appear in the
library when their module is named at the start:
``uv run biolgca studio --plugins my_rules``.
