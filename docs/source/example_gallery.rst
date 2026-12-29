Example gallery
===============

The maintained :doc:`tutorials/index` teach how to build and combine
interactions in visible notebook cells. This gallery is the catalogue to use
afterwards: complete, tested ``ModelSpec`` examples from :mod:`lgca.examples`.

The gallery is inspired by the tours of the old :download:`BioLGCA.ipynb
<../../notebooks/legacy/BioLGCA.ipynb>` and :download:`Evolutionary LGCA.ipynb
<../../notebooks/legacy/Evolutionary LGCA.ipynb>` notebooks, and by Morpheus's
habit of listing examples by the question they model. Each example has
its own source file under ``lgca/examples``: a tested recipe and starting
point, not a replacement for the explanatory notebooks.

The :doc:`zoo/index` holds published models built from these mechanisms and
reproduces the results of their papers.

Study one example file
----------------------

Each example file declares metadata, builds a ``ModelSpec`` in ``build_spec``,
and runs it with ``run_model``. Once you have worked through the tutorials,
the helpers of :mod:`lgca.examples` are useful for tests, scripts and new
projects.

Use :func:`lgca.examples.example_gallery` to browse model cards:

.. code-block:: python

   from lgca.examples import example_gallery

   for card in example_gallery():
       print(card.name, card.source_path, "-", card.question)

Open one file, build its spec, then run it:

.. code-block:: python

   from lgca.examples.chemotaxis import build_spec
   from lgca.model import run_model

   spec = build_spec()
   result = run_model(spec, showprogress=False)
   result.lgca.plot_density()

From the repository root, each teaching file can be run as a module:

.. code-block:: console

   python -m lgca.examples.random_walk

The same files also run directly from the examples folder:

.. code-block:: console

   cd lgca/examples
   python random_walk.py --steps 1

Use :func:`lgca.examples.save_example_spec` when you want a JSON or YAML config
that can be shared, edited and loaded again:

.. code-block:: python

   from lgca.examples import save_example_spec
   from lgca.model import load_model_spec, run_model

   path = save_example_spec("chemotaxis", "chemotaxis.json")
   spec = load_model_spec(path)
   result = run_model(spec, showprogress=False)

Use :func:`lgca.examples.run_example` only for a quick test run of an example
by its stable name:

.. code-block:: python

   from lgca.examples import run_example

   result = run_example("random_walk", steps=10, showprogress=False)

Model cards
-----------

random_walk
~~~~~~~~~~~

:Category: movement
:Question: How does unbiased cell movement spread a population?
:Concepts: movement, diffusion, density
:Source: ``lgca/examples/random_walk.py``

Start here if students are new to LGCA. The model has no directed cue and is
useful for checking how density spreads under unbiased reorientation and
propagation.

.. literalinclude:: ../../lgca/examples/random_walk.py
   :language: python
   :caption: lgca/examples/random_walk.py

alignment
~~~~~~~~~

:Category: collective motion
:Question: How do local alignment rules create coherent streams?
:Concepts: collective motion, flux, reorientation
:Source: ``lgca/examples/alignment.py``

Cells reorient towards the mean direction of their neighbours. Random headings
order into coherent streams within 100 steps; plot the result with
``result.lgca.plot_flux()`` or ``animate_flux()``.

.. literalinclude:: ../../lgca/examples/alignment.py
   :language: python
   :caption: lgca/examples/alignment.py

aggregation
~~~~~~~~~~~

:Category: collective motion
:Question: How does density-biased movement create clusters?
:Concepts: aggregation, density, rest channels
:Source: ``lgca/examples/aggregation.py``

As in the aggregation section of ``BioLGCA.ipynb``, cells move on a square
lattice at moderate density, with three rest channels.

.. literalinclude:: ../../lgca/examples/aggregation.py
   :language: python
   :caption: lgca/examples/aggregation.py

nematic_interaction
~~~~~~~~~~~~~~~~~~~

:Category: collective motion
:Question: How does axis alignment differ from polar alignment?
:Concepts: nematic alignment, orientation, flux
:Source: ``lgca/examples/nematic_interaction.py``

Use this after alignment: cells share an axis but not a direction, so lanes of
opposite traffic form while the mean velocity stays near zero.

.. literalinclude:: ../../lgca/examples/nematic_interaction.py
   :language: python
   :caption: lgca/examples/nematic_interaction.py

chemotaxis
~~~~~~~~~~

:Category: guidance
:Question: How does a signal field bias cell movement?
:Concepts: signal field, gradient sensing, reorientation
:Source: ``lgca/examples/chemotaxis.py``

A named signal field rises from left to right, and a chemotaxis term makes
cells climb its gradient: more than half of them gather near the right wall.

.. literalinclude:: ../../lgca/examples/chemotaxis.py
   :language: python
   :caption: lgca/examples/chemotaxis.py

persistent_movement
~~~~~~~~~~~~~~~~~~~

:Category: movement
:Question: How does directional memory change a single-cell trajectory?
:Concepts: persistent motion, single-cell initial state, reflecting boundary
:Source: ``lgca/examples/persistent_movement.py``

As in ``BioLGCA.ipynb``, one cell starts on a small reflecting lattice.

.. literalinclude:: ../../lgca/examples/persistent_movement.py
   :language: python
   :caption: lgca/examples/persistent_movement.py

contact_guidance
~~~~~~~~~~~~~~~~

:Category: guidance
:Question: How does an oriented scaffold bias movement?
:Concepts: contact guidance, director field, single-cell initial state
:Source: ``lgca/examples/contact_guidance.py``

The example builds the guiding director field explicitly, so students can see
how a state field couples to movement.

.. literalinclude:: ../../lgca/examples/contact_guidance.py
   :language: python
   :caption: lgca/examples/contact_guidance.py

go_and_grow
~~~~~~~~~~~

:Category: tumor growth
:Question: How does local birth expand a seeded population?
:Concepts: birth, rest channels, tumor growth
:Source: ``lgca/examples/go_and_grow.py``

The classical go-and-grow example of ``BioLGCA.ipynb``, written as a birth
model that starts from one cell in the centre.

.. literalinclude:: ../../lgca/examples/go_and_grow.py
   :language: python
   :caption: lgca/examples/go_and_grow.py

go_or_grow
~~~~~~~~~~

:Category: tumor growth
:Question: How does switching between motion and birth change expansion?
:Concepts: go-or-grow, phenotype switching, rest channels
:Source: ``lgca/examples/go_or_grow.py``

With the default positive ``kappa``, cells in sparse regions keep migrating
and rarely divide, so a colony grown from one node shrinks: an Allee effect
emerges from the switching rule. ``build_spec(kappa=-4.0)`` reverses the switch
and the same colony invades its surroundings.

.. literalinclude:: ../../lgca/examples/go_or_grow.py
   :language: python
   :caption: lgca/examples/go_or_grow.py

identity_go_and_grow
~~~~~~~~~~~~~~~~~~~~

:Category: evolution
:Question: How does an identity-based lineage grow from one seed?
:Concepts: identity-based LGCA, birth-death, lineage properties
:Source: ``lgca/examples/identity_go_and_grow.py``

The one-dimensional identity-based go-and-grow setup of ``BioLGCA.ipynb``.

.. literalinclude:: ../../lgca/examples/identity_go_and_grow.py
   :language: python
   :caption: lgca/examples/identity_go_and_grow.py

excitable_medium
~~~~~~~~~~~~~~~~

:Category: pattern formation
:Question: How can local excitation create propagating waves?
:Concepts: excitable medium, rest channels, wave propagation
:Source: ``lgca/examples/excitable_medium.py``

As in the wave-propagation demonstration of ``BioLGCA.ipynb``, the initial
condition marks two regions of the lattice.

.. literalinclude:: ../../lgca/examples/excitable_medium.py
   :language: python
   :caption: lgca/examples/excitable_medium.py

custom_rest_or_align
~~~~~~~~~~~~~~~~~~~~

:Category: custom dynamics
:Question: How do I write a cue of my own and combine it with a built-in one?
:Concepts: custom interaction, alignment, rest channels
:Source: ``lgca/examples/custom_rest_or_align.py``

Start here to write a rule of your own. One cue is a short function of the
lattice state, the other is built in, and both compete in one decision of the
cells; :doc:`/how_to/custom_interactions` lists what such a function can use.

.. literalinclude:: ../../lgca/examples/custom_rest_or_align.py
   :language: python
   :caption: lgca/examples/custom_rest_or_align.py

evolutionary_go_and_grow
~~~~~~~~~~~~~~~~~~~~~~~~

:Category: evolution
:Question: How does heritable birth-rate variation change growth?
:Concepts: identity-based LGCA, birth-death, evolution
:Source: ``lgca/examples/evolutionary_go_and_grow.py``

The proof-of-principle setup of ``Evolutionary LGCA.ipynb``.

.. literalinclude:: ../../lgca/examples/evolutionary_go_and_grow.py
   :language: python
   :caption: lgca/examples/evolutionary_go_and_grow.py

evolutionary_go_or_grow
~~~~~~~~~~~~~~~~~~~~~~~

:Category: evolution
:Question: How does switching affect evolutionary expansion?
:Concepts: identity-based LGCA, go-or-grow, evolution
:Source: ``lgca/examples/evolutionary_go_or_grow.py``

The one-dimensional go-or-grow setup of ``Evolutionary LGCA.ipynb``.

.. literalinclude:: ../../lgca/examples/evolutionary_go_or_grow.py
   :language: python
   :caption: lgca/examples/evolutionary_go_or_grow.py

multispecies_birth_death
~~~~~~~~~~~~~~~~~~~~~~~~

:Category: population dynamics
:Question: How do different birth and death rates change competing populations?
:Concepts: multispecies, birth, death
:Source: ``lgca/examples/multispecies_birth_death.py``

Two species with different birth rates compete for the capacity of the nodes,
which they share; the faster one ends up with most of the cells. The slow one is
down to a few cells after 1000 steps and extinct after about 1100 to 2100 steps.
The rates are explicit model assumptions.

.. literalinclude:: ../../lgca/examples/multispecies_birth_death.py
   :language: python
   :caption: lgca/examples/multispecies_birth_death.py

identity_tumor_growth
~~~~~~~~~~~~~~~~~~~~~

:Category: tumor growth
:Question: How can individual cell properties drive go-or-grow tumor expansion?
:Concepts: identity-based LGCA, go-or-grow, tumor growth
:Source: ``lgca/examples/identity_tumor_growth.py``

A seeded tumour invades by go-or-grow without volume exclusion. Every cell
carries its own switching steepness, which daughters inherit with random
changes.

.. literalinclude:: ../../lgca/examples/identity_tumor_growth.py
   :language: python
   :caption: lgca/examples/identity_tumor_growth.py

tumour_spheroid
~~~~~~~~~~~~~~~

:Category: tumor growth
:Question: How does the supply of oxygen layer a growing tumour spheroid into
   proliferating, quiescent and necrotic cells?
:Concepts: multispecies, fields, phenotype switch, hexagonal lattice, 3D lattice
:Source: ``lgca/examples/tumour_spheroid.py``

An advanced example with measured parameters: three classes of cells as the
species of one model, the oxygen they consume, and switches between the
classes that respond to it, on a hexagonal and a 3D Moore lattice. Its
notebook, :doc:`examples/tumour_spheroid`, runs it and compares it with
measurements.

Advanced examples
-----------------

These notebooks build larger models from the mechanisms of the gallery, with
parameters from measurements, and compare them with experiments.

.. toctree::
   :maxdepth: 1

   examples/tumour_spheroid

Suggested classroom workflow
----------------------------

1. Open ``lgca/examples/random_walk.py`` and identify the space, state, time,
   dynamics and analysis blocks.
2. Run ``from lgca.examples.random_walk import run`` followed by
   ``run(steps=10, showprogress=False)``.
3. Change one parameter, seed or lattice size in ``build_spec``.
4. Re-run and compare density, population or exported CSV observer output.
5. Save the same example with ``save_example_spec`` and inspect the JSON file.
6. Move to ``alignment`` or ``chemotaxis`` once the setup/run/inspect loop is
   familiar.
