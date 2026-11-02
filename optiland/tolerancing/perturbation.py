"""Perturbation Module

This module contains classes for generating perturbations to optical system
variables. Perturbations are used to simulate the effects of manufacturing
errors or other sources of variability in an optical system.

Kramer Harrison, 2024
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import NamedTuple

import optiland.backend as be
from optiland.optimization.scaling.identity import IdentityScaler
from optiland.optimization.variable import Variable
from optiland.tolerancing.base import BasePerturbation


class SamplerMoments(NamedTuple):
    """The first four moments of a sampler about a requested centre.

    Attributes:
        n1 (float): The first moment about the requested centre.
        n2 (float): The second moment about the requested centre.
        n3 (float): The third moment about the requested centre.
        n4 (float): The fourth moment about the requested centre.

    All fields are plain Python floats computed with ``math``-scalar
    arithmetic only (zero backend calls), so every backend returns
    bit-equal values.

    """

    n1: float
    n2: float
    n3: float
    n4: float


def _validate_center(center):
    """Shared centre validation for all sampler families (REQ-011).

    Honoured by every built-in ``moments()`` implementation before any
    family dispatch.

    Args:
        center: The requested centre, or None for raw moments about 0.

    Raises:
        ValueError: If center is neither None nor a finite number.

    """
    if center is not None and not math.isfinite(center):
        raise ValueError(f"moments() center must be finite or None, got {center!r}")


class BaseSampler(ABC):
    """Abstract base class for samplers.

    This class defines the interface for samplers in the optiland.tolerancing
    module.
    """

    @abstractmethod
    def sample(self):
        pass  # pragma: no cover

    def moments(self, center: float | None = None) -> SamplerMoments:
        """Return the first four moments about a centre.

        Args:
            center (float or None): The centre the moments are taken about.
                With ``center=None`` (default) the result holds the raw
                moments about 0, E[x], E[x^2], E[x^3], E[x^4]; with a finite
                centre ``c`` the result holds the offset-space moments
                E[(x-c)], E[(x-c)^2], E[(x-c)^3], E[(x-c)^4].

        Returns:
            SamplerMoments: The first..fourth moment about the requested
                centre, as plain Python floats.

        Raises:
            NotImplementedError: Always, on samplers that do not override
                this method. The default is deliberately concrete, not
                abstract, so third-party samplers keep working.

        The ``center=None`` default (raw moments about 0) is numerically
        hazardous for distributions whose nominal sits far from 0: raw
        moments of a nearly-concentrated distribution are huge-cancelling
        differences in the variance algebra. Library consumers with a
        nominal MUST pass ``center=<nominal>``.

        """
        raise NotImplementedError(f"{type(self).__name__} does not implement moments()")


class ScalarSampler(BaseSampler):
    """A sampler that always returns a fixed scalar value.

    Args:
        value (float or int): The scalar value to be returned by the sampler.

    Attributes:
        value (float or int): The scalar value to be returned by the sampler.
        size (int): The size of the sample, which is always 1 for
            ScalarSampler.

    """

    def __init__(self, value):
        self.value = value
        self.size = 1

    def sample(self):
        """Returns the fixed scalar value.

        Returns:
            float or int: The scalar value.

        """
        return self.value

    def moments(self, center: float | None = None) -> SamplerMoments:
        """Return the first four moments about a centre.

        The k-th moment of a scalar ``v`` is ``(v - center)**k``; with
        ``center=None`` (raw, c = 0) this recovers ``v**k``.

        Args:
            center (float or None): See `BaseSampler.moments`.

        Returns:
            SamplerMoments: ``(v - c, (v - c)**2, (v - c)**3, (v - c)**4)``.

        Raises:
            ValueError: If center is neither None nor a finite number.

        """
        _validate_center(center)
        centre = 0.0 if center is None else float(center)
        delta = float(self.value) - centre
        return SamplerMoments(delta, delta**2, delta**3, delta**4)


class RangeSampler(BaseSampler):
    """A sampler that generates a range of samples over a linear range.

    Args:
        start (float or int): The start of the range.
        end (float or int): The end of the range.
        steps (int): The number of samples to generate.

    Attributes:
        start (float or int): The start of the range.
        end (float or int): The end of the range.
        steps (int): The number of samples to generate.
        size (int): The number of samples to generate.

    """

    def __init__(self, start, end, steps):
        self.start = start
        self.end = end
        self.steps = steps
        self.values = be.linspace(start, end, steps)
        self.index = 0
        self.size = steps

    def sample(self):
        """Return the next value in the range.

        Returns:
            float: The next value in the range.

        """
        if self.index >= len(self.values):
            self.index = 0  # loop over values
        value = self.values[self.index]
        self.index += 1
        return value

    def moments(self, center: float | None = None) -> SamplerMoments:
        """Return the first four moments about a centre.

        The sampler is a discrete uniform over the pure-Python grid
        reconstructed from the stored ``(start, end, steps)``::

            grid_j = start + (end - start) * (j / (steps - 1))  j < steps - 1
            grid_{steps-1} = end

        and the k-th moment is ``(1/m) * sum((grid_j - center)**k)`` summed
        over the reconstructed grid with ``m = size`` (equal to steps at
        construction), accumulated as a plain Python float loop with each
        point shifted before powering. The backend ``values`` array is
        never read on this path, so results are backend-independent by
        construction.

        Args:
            center (float or None): See `BaseSampler.moments`.

        Returns:
            SamplerMoments: The first..fourth grid moment about the
                requested centre.

        Raises:
            ValueError: If center is neither None nor a finite number, or
                if steps < 2 (a one-point grid is a zero-window).

        """
        _validate_center(center)
        steps = int(self.steps)
        if steps < 2:
            raise ValueError(
                "RangeSampler grid is a zero-window: steps must be >= 2, "
                f"got {self.steps}."
            )
        centre = 0.0 if center is None else float(center)
        start = float(self.start)
        end = float(self.end)
        span = end - start
        last = steps - 1
        totals = [0.0, 0.0, 0.0, 0.0]
        for j in range(steps):
            point = end if j == last else start + span * (j / last)
            delta = point - centre
            totals[0] += delta
            totals[1] += delta**2
            totals[2] += delta**3
            totals[3] += delta**4
        inv_m = 1.0 / float(self.size)
        moments = [inv_m * total for total in totals]
        return SamplerMoments(*moments)


class DistributionSampler(BaseSampler):
    """A sampler that generates random samples from a given distribution.

    Options for the distribution include 'normal' and 'uniform' and these
    require keyword arguments as follows:

    - ``"normal"``: ``loc``, ``scale`` (mean and standard deviation)
    - ``"uniform"``: ``low``, ``high``

    Args:
        distribution (str): The type of distribution to sample from. Options
            are 'normal' and 'uniform'.
        *params: Variable length arguments representing the parameters of the
            distribution.
        seed (int, optional): The seed value for random number generation.
            Defaults to None.

    Raises:
        ValueError: If the distribution type is unknown.

    """

    def __init__(self, distribution, seed=None, **params):
        self.generator = be.default_rng(seed)
        self.distribution = distribution
        self.params = params

        valid_params = ["loc", "scale", "low", "high"]
        for param in params:
            if param not in valid_params:
                raise ValueError(f"Invalid parameter: {param}")

    def sample(self):
        """Return a random value from the given distribution.

        Returns:
            float: A random value sampled from the specified distribution.

        """
        # TODO: consider vectorizing this method with 'size' parameter
        if self.distribution == "normal":
            return be.random_normal(**self.params, generator=self.generator)
        if self.distribution == "uniform":
            return be.random_uniform(**self.params, generator=self.generator)
        raise ValueError(f"Unknown distribution: {self.distribution}")

    def moments(self, center: float | None = None) -> SamplerMoments:
        """Return the first four moments about a centre, in closed form.

        Standard closed-form moment expressions for these families,
        evaluated on the shifted quantities only (stability contract: no
        absolute powers are formed and subtracted). With centre ``c``
        (c = 0 for the raw default) and ``delta = loc - c``:

        - ``"normal"``: with sigma = scale,
          m1 = delta
          m2 = delta**2 + sigma**2
          m3 = delta**3 + 3 * delta * sigma**2
          m4 = delta**4 + 6 * delta**2 * sigma**2 + 3 * sigma**4
        - ``"uniform"``: for k = 1..4,
          m_k = ((high - c)**(k+1) - (low - c)**(k+1))
                / ((k + 1) * (high - low))

        Args:
            center (float or None): See `BaseSampler.moments`.

        Returns:
            SamplerMoments: The first..fourth moment about the requested
                centre, as plain Python floats.

        Raises:
            ValueError: If the distribution name is unknown, if a required
                parameter is missing (``loc``/``scale`` for normal,
                ``low``/``high`` for uniform), or if center is neither None
                nor a finite number.

        """
        _validate_center(center)
        centre = 0.0 if center is None else float(center)
        if self.distribution == "normal":
            for name in ("loc", "scale"):
                if name not in self.params:
                    raise ValueError(f"Normal moments require parameter: {name}")
            delta = float(self.params["loc"]) - centre
            var = float(self.params["scale"]) ** 2
            return SamplerMoments(
                delta,
                delta**2 + var,
                delta**3 + 3 * delta * var,
                delta**4 + 6 * delta**2 * var + 3 * var * var,
            )
        if self.distribution == "uniform":
            for name in ("low", "high"):
                if name not in self.params:
                    raise ValueError(f"Uniform moments require parameter: {name}")
            low = float(self.params["low"])
            high = float(self.params["high"])
            lo = low - centre
            hi = high - centre
            moments = [
                (hi ** (k + 1) - lo ** (k + 1)) / ((k + 1) * (high - low))
                for k in range(1, 5)
            ]
            return SamplerMoments(*moments)
        raise ValueError(f"Unknown distribution: {self.distribution}")


class Perturbation(BasePerturbation):
    """A class representing a perturbation to an optic variable. Perturbations
    are used to simulate the effects of manufacturing errors or other sources
    of variability in an optical system.

    Args:
        optic: The optic object to apply the perturbation to.
        variable_type: The type of variable to perturb.
        sampler: The sampler object used to generate perturbation values.
        **kwargs: Additional keyword arguments to be passed to the Variable
            object.

    Attributes:
        optic: The optic object to apply the perturbation to.
        type: The type of variable to perturb.
        sampler: The sampler object used to generate perturbation values.
        variable: The Variable object representing the perturbed variable.
        value: The value of the perturbation.

    """

    def __init__(self, optic, variable_type, sampler, **kwargs):
        self.optic = optic
        self.type = variable_type
        self.sampler = sampler
        self.variable = Variable(
            optic, variable_type, scaler=IdentityScaler(), **kwargs
        )
        self.value = None

    @property
    def label(self) -> str:
        """Return a short, human-readable name used in result tables."""
        return str(self.variable)

    def apply(self):
        """Apply the perturbation to the optic."""
        self.value = self.sampler.sample()
        self.variable.update(self.value)

    def reset(self):
        """Reset the perturbation to its original value."""
        self.variable.reset()
        self.value = self.variable.variable.get_value()

    def rebind(self) -> None:
        """Take the present value of the variable as the new nominal value."""
        take_as_nominal(self.variable)


def take_as_nominal(variable: Variable) -> None:
    """Make the present value of a variable the one that ``reset`` restores."""
    value = variable.value
    # a constant: not part of the graph of the optimization that found it
    variable.initial_value = value.detach() if hasattr(value, "detach") else value
