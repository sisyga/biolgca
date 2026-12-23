Model zoo
=========

The zoo holds published LGCA models, and two new ones, written with the
rules of this version so that they can be read, rerun, changed and explored.
Each entry is a module of :mod:`lgca.zoo` with a notebook. The notebook
reproduces a result of the paper at a size that runs in about a minute and
states what differs from the paper. ``build_spec(full=True)`` gives the
paper's lattice and run length. The button "Try it in your browser" at the top
of a notebook runs it there without installing anything (:doc:`../tutorials/index`
says how). The browser uses one core, so a notebook with a sweep takes a few
minutes there, ``allee_effect`` and ``mutational_meltdown`` about 15.

.. code-block:: python

   from lgca import zoo

   for card in zoo.catalogue():
       print(card.title, "-", card.question)

   allee = zoo.load("allee_effect")
   spec = allee.build_spec(density=0.3)  # a lgca.model.ModelSpec
   zoo.parameter_table("allee_effect")  # the paper's symbols and their paths in the spec

``build_spec`` returns the model alone; the notebooks add what they measure.
Every spec can be saved as a model file. Entries that define rules of their own
(``jamming``, ``evolution_modes``) register them when their module is imported,
and a model file that names such a rule imports the entry itself, so
``biolgca run model.json`` works in a new Python process without ``--plugins``.

.. list-table::
   :header-rows: 1
   :widths: 22 38 25 15

   * - Entry
     - Question
     - Lattice and model
     - Reference
   * - :doc:`allee_effect`
     - Why do small tumour cell populations die out although every cell can
       divide?
     - square, classical with volume exclusion; go-or-grow
     - Böttger et al. 2015
   * - :doc:`evolving_front`
     - How does a population whose proliferation rate evolves invade empty
       space, and where do the fastest-dividing cells end up?
     - square strip, identity-based without volume exclusion (evolutionary
       LGCA); evolving division rate
     - Syga et al. 2026
   * - :doc:`phenotypic_plasticity`
     - How does the switch between migrating and dividing evolve in a growing
       tumour, and where do the strategies end up?
     - hexagonal and 1D, identity-based without volume exclusion; evolving
       go-or-grow switch
     - Syga et al. 2024
   * - :doc:`clonal_go_or_grow`
     - When driver mutations change both how fast cells divide and when
       they switch between migrating and dividing, which clones win in a
       growing tumour, and where?
     - hexagonal, identity-based without volume exclusion; go-or-grow with
       clones
     - new model
   * - :doc:`evolution_modes`
     - Does it matter for how a tumour evolves whether its cells keep
       moving through the crowded tissue or stop where it is full?
     - hexagonal, identity-based without volume exclusion; glands whose
       capacity stops division, driver mutations, contact inhibition
     - new model, after Noble et al. 2022
   * - :doc:`mutational_meltdown`
     - Rare strong drivers against frequent weak passengers: when does a
       tumour's own mutational load drive it extinct, and can invasion
       rescue it?
     - 1D, identity-based without volume exclusion (evolutionary LGCA);
       driver and passenger mutations
     - Syga 2024 (thesis)
   * - :doc:`excitable_media`
     - Do spiral waves survive when an excitable medium consists of a small
       number of discrete individuals?
     - hexagonal, two species, classical with volume exclusion; excitable
       birth and death
     - Syga et al. 2019
   * - :doc:`jamming`
     - How do cell–cell adhesion and confinement by the matrix decide whether
       cancer cells invade as a jammed sheet, a fluid sheet or single cells?
     - hexagonal, classical with volume exclusion; adhesion, alignment,
       matrix confinement and degradation
     - Ilina et al. 2020

The single mechanisms behind these models are in the :doc:`../example_gallery`
and the :doc:`../tutorials/index`.

.. toctree::
   :maxdepth: 1
   :hidden:

   allee_effect
   evolving_front
   phenotypic_plasticity
   clonal_go_or_grow
   evolution_modes
   mutational_meltdown
   excitable_media
   jamming
