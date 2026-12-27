"""Rules in Python to start from, and what a rule can use, for the editor of :mod:`lgca.studio.python_rules`."""

from __future__ import annotations

__all__ = ["TEMPLATES", "WORDS"]

GROWTH = '''\
@interaction(kind="birth_death", families=["classical", "nove"])
def growth(state, birth=0.2, death=0.02):
    """Cells divide where there is room, and die.

    Parameters
    ----------
    birth : float
        Probability per step that a cell divides on an empty node.
    death : float
        Probability per step that a cell dies.
    """
    crowding = np.clip(state.density / state.capacity, 0, 1)
    state.remove_cells(death)
    state.divide_cells(birth * (1 - crowding))
'''

GROUPS = '''\
@interaction(kind="birth_death", families=["classical", "nove"])
def group_growth(state, birth=0.3, death=0.03, half=3.0, steepness=2.0):
    """Cells need company to divide: small groups die out, large ones grow (Allee effect).

    Parameters
    ----------
    birth : float
        Highest probability per step to divide.
    death : float
        Probability per step to die.
    half : float
        Cells nearby (its node and the mean of the neighbours) at which half of the highest probability is reached.
    steepness : float
        How sharp the response to the number of cells is.
    """
    n = state.density
    nearby = n + state.neighbor_sum(n) / state.velocitychannels
    help_from_others = nearby**steepness / (half**steepness + nearby**steepness)
    room = np.clip(1 - n / state.capacity, 0, 1)
    state.remove_cells(death)
    state.divide_cells(birth * help_from_others * room)
'''

FOLLOW = '''\
@reorientation_term(coupling="flux")
def follow(state, memory=0.5):
    """Cells turn the way their neighbours move, and partly keep their own direction.

    The rule returns an arrow for every node. Cells prefer channels along it: P ~ exp(beta * arrow . direction).

    Parameters
    ----------
    memory : float
        Weight of the cells' own direction.
    """
    neighbours = state.neighbor_sum(state.flux)
    return neighbours + memory * state.flux
'''

SPACING = '''\
@reorientation_term(coupling="channels")
def keep_distance(state, comfortable=2.0):
    """Cells approach sparse neighbours and avoid crowded ones.

    The rule returns a score for every direction: P ~ exp(beta * score).

    Parameters
    ----------
    comfortable : float
        Cells per node that the cells like best.
    """
    ahead = state.neighbor_values(state.density)
    return -np.abs(ahead - comfortable)
'''

STOP = '''\
@interaction(kind="reorientation", families=["classical", "nove"])
def stop_and_go(state, stop=0.6, threshold=3.0):
    """Cells mix at random where there is room, and keep their channels in crowds with a given probability.

    Parameters
    ----------
    stop : float
        Probability that the cells of a crowded node do not turn in this step.
    threshold : float
        Cells per node from which on a node is crowded.
    """
    before = state.counts
    state.shuffle_cells()
    crowded = state.density >= threshold
    stays = crowded & (state.rng.random(state.dims) < stop)
    state.counts = np.where(stays[..., None, None], before, state.counts)
'''

COMPETITION = '''\
@interaction(kind="birth_death", families=["classical", "nove"])
def competition(state, birth=0.2, harm=0.1):
    """Cell types compete: every cell divides where there is room and is killed by cells of other types.

    Parameters
    ----------
    birth : float
        Probability per step to divide on an empty node.
    harm : float
        Probability per step to die at a node that is full of other types.
    """
    own = state.species_density             # cells per node and type
    others = state.density[..., None] - own
    state.remove_cells(np.clip(harm * others / state.capacity, 0, 1))
    room = np.clip(1 - state.density / state.capacity, 0, 1)
    state.divide_cells(birth * room)
'''

TEMPLATES = [
    {"title": "Growth with limited room", "summary": "Cells divide where there is room, and die.", "source": GROWTH},
    {"title": "Growth that needs a group", "summary": "Allee effect: lonely cells hardly divide.", "source": GROUPS},
    {"title": "Follow the neighbours", "summary": "A cue: an arrow at every node.", "source": FOLLOW},
    {"title": "Keep a comfortable distance", "summary": "A cue: a score for every direction.", "source": SPACING},
    {"title": "Stop in crowds", "summary": "Random numbers and a condition per node.", "source": STOP},
    {"title": "Competing cell types", "summary": "Cells are harmed by other types.", "source": COMPETITION},
]

# (what is inserted, what it is)
WORDS = [
    {"title": "What a rule sees", "words": [
        ("state.density", "cells per node"),
        ("state.species_density", "cells per node and type, [..., type]"),
        ("state.counts", "cells per channel, [..., type, channel]"),
        ("state.flux", "sum of the cells' directions, an arrow per node"),
        ("state.neighbor_sum(state.density)", "a sum over the neighbouring nodes"),
        ("state.neighbor_values(state.density)", "a value at the neighbour in every direction"),
        ("state.gradient(state.density)", "an arrow towards more"),
        ('state.field("signal")', "a field of the model"),
        ("state.capacity", "how many cells fit"),
        ("state.step", "number of the time step")]},
    {"title": "What a rule does", "words": [
        ("state.divide_cells(0.1)", "division with a probability"),
        ("state.remove_cells(0.1)", "death with a probability"),
        ("state.shuffle_cells()", "random directions"),
        ("state.switch_phenotype([[0.9, 0.1], [0, 1]])", "change of type (kind=\"phenotype_switch\")"),
        ('state.set_field("signal", 0.9 * state.field("signal"))', "a new field"),
        ("state.counts = np.where(True, state.counts, 0)", "any other new cells")]},
    {"title": "Chance and conditions", "words": [
        ("state.rng.random(state.dims)", "a random number per node"),
        ("np.where(state.density > 3, 0.1, 0.0)", "one value or the other"),
        ("np.exp(-state.density)", "functions of NumPy")]},
]
