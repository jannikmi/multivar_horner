"""search for optimal factorisations

NOTE: the search still uses mutable nodes. ``convert_tree()`` converts its result into the immutable data classes.
"""

from typing import Tuple

import numpy as np

from multivar_horner.classes.factorisation_data import (
    FactorisedNode,
    Node,
    ScalarFactor,
)
from multivar_horner.classes.factorisation_processing import create_polynomial_node
from multivar_horner.classes.helpers import PriorityQueue2D
from multivar_horner.global_settings import BOOL_DTYPE, UINT_DTYPE
from multivar_horner.helpers_fcts_numba import (
    compile_valid_options,
    count_num_ops_naive,
    factor_num_ops,
)


class FactorisationNode:
    """
    A node representing a factorisation of a polynomial:
    p = f_1 * p_1 + p_2
    its sub problems are polynomials as well ('divide and conquer' -> recursion)
    factorisation in this way results in building a binary "Horner Factorisation Tree"
    TODO factorisation is ambiguous: f = f1 f2 = f2 f1
        increases the amount of possible factorisations (relevant for search over all factorisations!)
        allow whole monomials as factors or remove ambiguity by uniquely identifying identical polynomials
        just important for optimal factorisation search. not a priority atm.
    """

    # prevent dynamic attribute assignment (-> safe memory)
    __slots__ = [
        "factor",
        "node1_fact",
        "node2",
        "factorized_rows",
        "non_factorized_rows",
        # only required for loading polynomials exported by version 3.3.0 or earlier:
        "value_idx",
        "num_ops",
    ]

    def __init__(self, factor, node1_fact, node2, factorized_rows, non_factorized_rows):
        self.factor: Tuple[int, int] = factor  # dimension, exponent
        self.node1_fact: BasePolynomialNode = node1_fact
        self.node2: BasePolynomialNode = (
            node2  # can be None if all monomials shared the factor
        )
        self.factorized_rows = factorized_rows
        self.non_factorized_rows = non_factorized_rows

    def __gt__(self, other):  # arbitrary, required for sorting in heap
        return True


class OptimalFactorisationNode(FactorisationNode):
    __slots__ = ["cost_estimate", "factorisation_measure", "fully_factorized"]

    node1_fact: "OptimalPolynomialNode"
    node2: "OptimalPolynomialNode"

    def __init__(self, factor, node1_fact, node2, factorized_rows, non_factorized_rows):
        super().__init__(
            factor, node1_fact, node2, factorized_rows, non_factorized_rows
        )
        self.cost_estimate: int = 0
        # IDEA: when different factorisations have the same cost estimate,
        # favour the one which is factorised the most already
        self.factorisation_measure = 0
        self.fully_factorized = False
        self.update_properties()

    def update_properties(self):
        # computing the factor and multiplying the factorised polynomial with it
        self.cost_estimate = (
            factor_num_ops(*self.factor) + 1 + self.node1_fact.cost_estimate
        )
        self.factorisation_measure = self.node1_fact.factorisation_measure

        if self.node2 is not None:
            self.cost_estimate += self.node2.cost_estimate
            self.factorisation_measure += self.node2.factorisation_measure
            self.fully_factorized = (
                self.node1_fact.fully_factorized and self.node2.fully_factorized
            )
        else:
            self.fully_factorized = self.node1_fact.fully_factorized

    def refine(self):
        assert not self.fully_factorized
        self.node1_fact.refine()
        if self.node2 is not None:
            self.node2.refine()
        self.update_properties()


class BasePolynomialNode:
    """
    The base class representing a multivariate polynomial as a child node in a factorisation tree for finding
        a good factorisation of a bigger multivariate polynomial

    TODO document
    """

    # prevent dynamic attribute assignment (-> safe memory)
    __slots__ = [
        "exponents",
        "unique_exponents",
        "num_monomials",
        "dim",
        "children",
        "has_children",
        "children_class",
        "factorisation_class",
        # only required for loading polynomials exported by version 3.3.0 or earlier:
        "num_ops",
        "value_idxs",
        "factors",
    ]

    def __init__(self, exponents, *args, **kwargs):
        self.exponents = exponents
        self.num_monomials = self.exponents.shape[0]
        self.dim = self.exponents.shape[1]

        self.unique_exponents = []

        #  all monomials are independent...
        # if np.all(np.sum(exponent_matrix, axis=0) == np.max(exponent_matrix, axis=0)):
        # NOTE: not useful (too expensive)

        for d in range(self.dim):
            dim_exponents = self.exponents[:, d]
            # sort in ascending order (used for finding the most common scalar factor)
            dim_exponents_unique = np.unique(dim_exponents)
            dim_exponents_unique.sort()
            # exponent 0 is never a valid factorisation option
            if dim_exponents_unique[0] == 0:
                self.unique_exponents.append(dim_exponents_unique[1:])
            else:
                self.unique_exponents.append(dim_exponents_unique)

        self.children = None
        self.has_children = False
        self.children_class = None
        self.factorisation_class = None
        self.post_init()

    def post_init(self):
        raise NotImplementedError

    def factorize(self, dim, exp):
        """
        factorize the polynomial represented by this node:
        find all the monomials 'benefiting' from this factorisation
        create and store a factorized representation of this polynomial
        'top down' approach
        """

        factorized_rows = self.exponents[:, dim] >= exp
        exponents1_fact = self.exponents[factorized_rows, :]
        # the factor has to be deducted from the exponents (="factored out")
        exponents1_fact[:, dim] -= exp

        node1_fact = self.children_class(exponents1_fact)

        # create a representation of the polynomial with all the remaining monomials
        non_factorized_rows = np.invert(factorized_rows)
        if not np.any(non_factorized_rows):
            # no monomials remain, do not create a polynomial representation
            node2 = None
        else:
            exponents2 = self.exponents[non_factorized_rows, :]
            node2 = self.children_class(exponents2)

            # if DEBUG:  # TODO move to tests, create unit tests
            #     assert exp > 0
            #     assert not np.any(exponents1_fact < 0)
            #     assert not np.any(exponents2 < 0)
            #     assert exponents1_fact.shape[1] == exponents2.shape[1] and len(exponents2.shape) == 2
            #     assert exponents1_fact.shape[0] + exponents2.shape[0] == self.num_monomials

        factor = (dim, exp)
        child = self.factorisation_class(
            factor, node1_fact, node2, factorized_rows, non_factorized_rows
        )
        self.store_child(child)

    def store_child(self, child: "BasePolynomialNode"):
        self.children = child  # allow only one factorisation

    def get_child(self):
        return self.children


class HeuristicFactorisationRoot(BasePolynomialNode):
    """only required for loading polynomials exported by version 3.3.0 or earlier"""

    __slots__ = []


class OptimalPolynomialNode(BasePolynomialNode):
    """
    A class representing a multivariate polynomial with all possible factorisation options.
    The different factorisation options are being stored sorted in a heap (self.children)
    An instance of this class is a node (=subproblem) in search tree for finding
    the optimal factorisation of a bigger multivariate polynomial
    """

    # prevent dynamic attribute assignment (-> safe memory)
    __slots__ = [
        "options",
        "cost_estimate",
        "factorisation_measure",
        "fully_factorized",
    ]

    def __init__(self, exponents, *args, **kwargs):
        self.options = None
        self.cost_estimate = 0
        self.factorisation_measure = 0
        self.fully_factorized = True

        # self.post_init() is being called at the end
        super().__init__(exponents, *args, **kwargs)

    def post_init(self):
        self.children_class = OptimalPolynomialNode
        self.factorisation_class = OptimalFactorisationNode
        self.get_all_options()
        self.estimate_cost()

    def __eq__(self, other):
        """
        TODO improvement:
        different orders of factorisations can lead to identical sub problems
        solving them independently leads to unnecessary computations
        -> before creating a new node check if it already exists (equality comparison required)
        equality test can be aborted when certain global properties of nodes do not match
        (cost_estimate, dimensions of exponent matrix...)
        only actually compare exponent matrices for equality after all previous tests passed
        ATTENTION: after changing a multiply used node all parents have to be updated!
        """
        raise NotImplementedError

    def store_child(self, child):
        self.children.put(child)

    def get_child(self):
        return self.children.get()  # return the currently most promising factorisation

    def estimate_cost(self):
        """
        :return: the estimated amount of multiplications needed when evaluating this polynomial in fully
            factorized form. true amount when fully factorized otherwise a lower bound.

        Every variable has to be multiplied at least as often as its highest exponent.
        This bound must never exceed the true amount, otherwise the search could discard the optimal factorisation.
        NOTE: not counting the amount of ADD operations, since it is independent of the factorisation
        NOTE: the multiplications with the coefficients are included, their amount does depend on the factorisation:
            e.g. x + x y = x (1 + y) requires one less

        TODO: improvement idea: more ops certainly needed when exponents appear multiple times in exponent vectors
         (monomials are unique) and can hence by definition not be fully factorized... but do not count multiple times
         -> derive rule.
        """
        if self.fully_factorized:
            # the actual operation count can be computed:
            self.cost_estimate = count_num_ops_naive(self.exponents)
        else:
            self.cost_estimate = np.sum(np.max(self.exponents, axis=0))

    def get_all_options(self):
        """
        :return: a list of all meaningful options (dim, exp) for factorisation

        NOTE: scalar factors (<-> exponents) which appear only in one monomial are not meaningful factors
            Picking them would only lead to separating this one monomial = equal to not factorising at all
            no decrease in #ops -> the heuristic would not change -> also no change in search
            monomials without any common exponents should not be factorized (can be computed without factorisation)
        """

        options = []
        if self.num_monomials <= 1:
            # there are no options when only one monomial is left in a node!
            return options

        for dim, dim_unique_exponents in enumerate(self.unique_exponents):
            usage_vector = np.zeros(dim_unique_exponents.shape, dtype=UINT_DTYPE)
            valid_option_vector = np.zeros(dim_unique_exponents.shape, dtype=BOOL_DTYPE)
            # TODO test
            compile_valid_options(
                dim,
                valid_option_vector,
                usage_vector,
                dim_unique_exponents,
                self.exponents,
            )

            for exp in dim_unique_exponents[valid_option_vector]:
                options.append((dim, exp))

        self.factorisation_measure = len(options)
        self.fully_factorized = len(options) == 0
        self.options = options

    def refine(self):
        """
        factorize further (grow tree)

        TODO improvement:
        initially compute good factorisation (with heuristic). use as upper bound for the #ops
        do not keep factorisations which have a higher or !equal! estimated #ops (<- save memory)
        when heap becomes empty, the heuristic solution is optimal
        apply to all layers, pass upper bound down the tree (reduce accordingly)
        NOTE: when searching all optimal solutions having the same #ops as the upper bound is allowed!
        ATTENTION: cost estimate is not counting additions (cf. estimate_cost() ) do not compare with total #ops!

        TODO improvement:
        while loop keep factorising until no other option has a lower heuristic or fully factorised
        -> check what the next lowest heuristic is. corner case: no other option available!
        """
        # TODO remove
        # print('\nrefining', self.fully_factorized, self.cost_estimate, self)
        if self.fully_factorized:
            # this check is required, because nodes at the same depth in the factorisation tree might have different
            # factorisation statuses (.refine() is still being called)
            return

        if self.has_children:
            # the heap has been initialized
            # pick the most promising factorisation subtree, factorise it further
            promising_node = self.children.pop()  # pop, not get!
            # print('refining', promising_node.fully_factorized,  promising_node.cost_estimate, promising_node)
            promising_node.refine()
            # print('done', promising_node.fully_factorized,  promising_node.cost_estimate, promising_node)
            self.store_child(promising_node)
        else:
            # no factorisation has been done before
            # initialize heap
            # the cost estimate of less factorised bad factorisations and more factorised good factorisation is similar
            # to reach a fully factorised solution faster, more factorised options have to be favoured
            # -> have a "2D heap" sorted first after the cost estimate and then after the factorisation progress
            self.children = PriorityQueue2D()
            # use all options and store the different factorisation results in heap
            # there might be many options and trying all is often unnecessary,
            # but trying just one is also not efficient, because the unfactorized node most certainly
            # has a lower cost estimate and hence would get picked next anyway
            for dim, exp in self.options:
                self.factorize(dim, exp)

            self.has_children = True

        # print('all children:')
        # for c in self.children.get_all():
        #     print('\t', c.fully_factorized, c.cost_estimate,c)

        # the new properties of this node are equal to the properties of the most promising new subtree
        promising_node = self.get_child()
        # print('most promising:', promising_node.fully_factorized, promising_node.cost_estimate, promising_node)

        self.factorisation_measure = promising_node.factorisation_measure
        self.fully_factorized = promising_node.fully_factorized
        # cost_estimate_prev = self.cost_estimate
        self.cost_estimate = promising_node.cost_estimate
        # the initial heuristic is a lower bound for the true cost
        # the cost estimate should always increase or stay constant (= getting more realistic) with every refinement
        # assert cost_estimate_prev <= self.cost_estimate


class OptimalFactorisationRoot(OptimalPolynomialNode):
    """
    Class for finding optimal factorisations of given multivariate polynomials
    Basic idea: adapted A* search
        allow all meaningful possible factorisation while ranking them according to
        their lowest possible amount of operations needed for evaluation (heuristic)
        iteratively factorize the most promising factorisation further until a full factorisation has been found

    guaranteed to yield a factorisation with the minimal amount of multiplications required during evaluation (optimal)
    NOTE: this does not consider that factors which occur more than once are only being computed once
    memory and time consumption is much higher than with using a heuristic to pick a single factorisation

    TODO improvement: analyse and optimize runtime of optimal factorisation search
    tradeoff between accuracy of the heuristic (-> ignore irrelevant factorisations)
        and time to compute heuristic (-> better to just try factorisations)


    TODO improvement idea: instead of just optimizing for the lowest amount of operations,
    also consider the different costs of the different operations on computer architectures
    (optimize total evaluation time).
    ATTENTION: a completely new heuristic for estimating the lower bound would be required!
    """

    def __init__(self, exponents, *args, **kwargs):
        """
        :param exponents: a numpy array matrix of unsigned integers representing the exponents of the monomials
            the ordering does not matter, but every exponent row has to be unique!
        """
        super().__init__(exponents, *args, **kwargs)

        while not self.fully_factorized:
            # TODO report current search status, verbosity option, not every loop
            # (#total factorisations done, #max depth, #open possibilities, upper bound, lower bound)
            self.refine()
        # the most promising factorisation (lowest cost estimate) is fully factorized now

    def find_all_optimal(self):
        """
        TODO refine and collect all fully factorized optimal solutions until the next best factorisation
            has a higher cost estimate
        Attention: do not remove entire subtree, but just one realisation each time!
        TODO analyse obtained optimal factorisations
        use this data to derive better heuristics for factorizing more optimally a priori
        :return:
        """
        # optimal_factorisations = []
        raise NotImplementedError


def convert_tree(root: BasePolynomialNode) -> Node:
    """converts the (most promising) factorisation of a mutable node into the immutable data classes"""
    return _convert_node(root, np.arange(root.num_monomials))


def _convert_node(node: BasePolynomialNode, coefficient_idxs: np.ndarray) -> Node:
    if not node.has_children:
        return create_polynomial_node(node.exponents, coefficient_idxs)
    child = node.get_child()
    factor = child.factor
    if isinstance(factor, tuple):
        dim, exponent = factor
    else:  # exported by version 3.3.0 or earlier
        dim, exponent = factor.dimension, factor.exponent
    return FactorisedNode(
        factor=ScalarFactor(int(dim), int(exponent)),
        factorised=_convert_node(
            child.node1_fact, coefficient_idxs[child.factorized_rows]
        ),
        remainder=(
            None
            if child.node2 is None
            else _convert_node(child.node2, coefficient_idxs[child.non_factorized_rows])
        ),
    )


def find_optimal_factorisation(exponents: np.ndarray) -> Node:
    """finds a factorisation with the minimal amount of multiplications, cf. ``OptimalFactorisationRoot``

    Args:
        exponents: the exponents of all monomials with shape (num_monomials, dim)
    """
    return convert_tree(OptimalFactorisationRoot(exponents))


# TODO define factorisation taking the numerical stability (coefficients) into account
