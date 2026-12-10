"""Permanent tests for the source ceiling of M0. Never deleted.

The ceiling is a statement about M0, so what matters is not that the module
solves two small programmes but that its line is M0's level: below it at
every supply, on it from ``1 - depth`` up, and strictly below it further
down - the last is what makes ``depth`` exact rather than a safe margin.
That is checked on the code's own M0, built from a real plant, in one
test. Everything else here needs a scenario and a delivery operator and
nothing more expensive.

The conditions the proof rests on are checked by the module and not
assumed, so each of them has a test that breaks it and expects a refusal.
"""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache

import numpy as np
import pytest

from lexshortfall.benchmarks import haughton_filter
from lexshortfall.ceiling import (
    CeilingError,
    SourceCeiling,
    reduction_profile,
    restriction_share,
    source_ceiling,
)
from lexshortfall.config import DT_PLANT_S
from lexshortfall.control import control_law
from lexshortfall.delivery import FilterSpec, delivery_operator, hold_matrix
from lexshortfall.geometry import uniform_discharge
from lexshortfall.leximin import max_min_level
from lexshortfall.network import corning_cascade
from lexshortfall.plant import build_plant, horizon_for, response_map
from lexshortfall.programme import assemble
from lexshortfall.scenario import Limits, one_user_per_gate
from lexshortfall.upperbound import order_only_programme

LEAD = 2
SPEC = haughton_filter(3)
#: The level the first stage of M0 is solved to.
LEVEL_TOL = 1.0e-7


def make_limits() -> Limits:
    net = corning_cascade()
    full = [
        uniform_discharge(reach.pool, reach.pool.canal_depth_m) for reach in net.reaches
    ]
    return Limits(
        capacity_m3_s=tuple(full),
        nominal_m3_s=net.steady_discharges,
        level_band_m=tuple(
            (
                -(reach.pool.canal_depth_m - reach.pool.target_level_m),
                reach.pool.canal_depth_m - reach.pool.target_level_m,
            )
            for reach in net.reaches
        ),
        travel_rate_m3_s=tuple(0.25 * value for value in full),
        warm_up_steps=15,
    )


def scenario(fraction: float = 0.5, blocks: int = 8, **kwargs):
    net = corning_cascade()
    return one_user_per_gate(
        net,
        blocks,
        make_limits(),
        source_discharge_m3_s=fraction * net.aggregate_demand,
        lead_blocks=LEAD,
        **kwargs,
    )


def operator(instance, spec: FilterSpec = SPEC) -> np.ndarray:
    return delivery_operator(spec, instance.horizon, instance.blocks, instance.steps_per_block)


# --- the shape of the restriction ------------------------------------------


def test_the_share_is_the_source_profile_read_backwards():
    instance = scenario(0.4)
    sigma = restriction_share(instance)
    nominal = instance.nominal_draw_m3_s
    profile = np.asarray(instance.source_profile())
    assert np.allclose(profile, nominal - 0.6 * nominal * sigma, rtol=0.0, atol=1e-12 * nominal)
    start = instance.source_nominal_until
    last = instance.blocks * instance.steps_per_block
    ramp = instance.source_ramp_steps
    assert np.all(sigma[:start] == 0.0) and np.all(sigma[last:] == 0.0)
    assert np.allclose(sigma[start : start + ramp], np.arange(1, ramp + 1) / ramp)
    assert np.allclose(sigma[start + ramp : last - ramp], 1.0)
    assert np.allclose(sigma[last - ramp : last], np.arange(ramp, 0, -1) / ramp)


# --- the slope without the canal -------------------------------------------


def test_without_a_filter_every_block_the_restriction_touches_is_cut_whole():
    instance = scenario()
    held = hold_matrix(instance.horizon, instance.blocks, instance.steps_per_block)
    found = source_ceiling(instance, held)
    sigma = restriction_share(instance)
    first, last = instance.users[0].window
    per = instance.steps_per_block
    expected = sum(
        per * sigma[block * per : (block + 1) * per].max()
        for block in range(instance.blocks)
        if block * per >= first
    ) / (last - first + 1)
    assert found.beta == pytest.approx(expected, abs=1e-10)
    assert found.beta == pytest.approx(90 / 210, abs=1e-10)


@pytest.mark.parametrize(
    "order,cutoff", [(1, 3.0e-3), (2, 5.0e-3), (3, 3.0e-3), (4, 3.0e-3), (3, 2.0e-3)]
)
def test_the_slope_is_never_below_the_water_balance(order, cutoff):
    instance = scenario()
    found = source_ceiling(instance, operator(instance, FilterSpec(order, cutoff, DT_PLANT_S)))
    # (last block end - restriction start - ramp + 1) / window
    assert found.water_balance == pytest.approx(76 / 210, abs=1e-12)
    assert found.restricted_steps == pytest.approx(76.0, abs=1e-12)
    assert found.beta >= found.water_balance - 1e-12
    assert 0.0 <= found.depth <= 1.0


def test_the_slope_does_not_depend_on_the_supply_or_the_allowance():
    gamma = operator(scenario())
    slopes = [source_ceiling(scenario(fraction), gamma).beta for fraction in (0.3, 0.55, 0.95)]
    slopes.append(source_ceiling(scenario(0.5, overshoot=0.5), gamma).beta)
    assert max(slopes) - min(slopes) <= 1e-12


def test_the_published_filters_give_the_measured_slopes():
    """The three slopes the archive shows, recomputed without the canal.

    0.3985833, 0.4015277 and 0.4038298 are what the scan's M0 levels fall
    on for the third-order filter, the fourth-order one and the slower
    cut-off. The archive carries more digits; these are the ones a reader
    of the tables sees.
    """
    instance = scenario()
    for order, cutoff, slope in [
        (3, 3.0e-3, 0.3985833),
        (4, 3.0e-3, 0.4015277),
        (3, 2.0e-3, 0.4038298),
    ]:
        found = source_ceiling(instance, operator(instance, FilterSpec(order, cutoff, DT_PLANT_S)))
        assert found.beta == pytest.approx(slope, abs=5e-8)


# --- the line on the code's own M0 -----------------------------------------

BLOCKS = 6


@lru_cache(maxsize=1)
def plant():
    return build_plant(corning_cascade(), SPEC)


@lru_cache(maxsize=1)
def mapping():
    steps = horizon_for(BLOCKS)
    return response_map(
        plant(),
        BLOCKS,
        law=control_law(list(plant().design_models), plant().weights, horizon=steps),
    )


def test_the_line_is_m0_above_its_range_and_strictly_above_m0_below_it():
    ceiling = source_ceiling(scenario(0.5, blocks=BLOCKS), mapping().delivery)
    assert 0.0 < ceiling.exact_from < 0.5
    inside = (0.9, 0.55, round(ceiling.exact_from + 0.04, 2))
    below = round(ceiling.exact_from - 0.08, 2)
    for fraction in inside + (below,):
        instance = scenario(fraction, blocks=BLOCKS)
        level = max_min_level(order_only_programme(assemble(instance, mapping())))
        line = ceiling.level(fraction)
        assert level <= line + LEVEL_TOL, fraction
        if fraction in inside:
            assert ceiling.holds(fraction)
            assert level == pytest.approx(line, abs=LEVEL_TOL), fraction
        else:
            assert not ceiling.holds(fraction)
            assert level < line - 1e-6, fraction


# --- the conditions are checked, not assumed --------------------------------


def test_users_measured_over_different_windows_are_refused():
    instance = scenario()
    first, last = instance.users[0].window
    moved = replace(instance.users[0], window=(first + 1, last))
    with pytest.raises(CeilingError, match="different windows"):
        source_ceiling(replace(instance, users=(moved,) + instance.users[1:]), operator(instance))


def test_a_request_other_than_the_nominal_draw_is_refused():
    instance = scenario(demand_scale=0.9)
    with pytest.raises(CeilingError, match="request"):
        source_ceiling(instance, operator(instance))


def test_conveyance_losses_are_refused():
    instance = scenario()
    lossy = replace(instance, loss_factor=tuple(0.95 for _ in range(instance.network.size)))
    with pytest.raises(CeilingError, match="loses water"):
        source_ceiling(lossy, operator(instance))


def test_a_cap_below_one_is_refused():
    instance = scenario()
    with pytest.raises(CeilingError, match="cap"):
        source_ceiling(replace(instance, ratio_cap=0.9), operator(instance))


def test_users_left_out_of_the_objective_are_refused():
    instance = scenario()
    with pytest.raises(CeilingError, match="left out"):
        source_ceiling(replace(instance, excluded=(instance.users[0].name,)), operator(instance))


def test_an_operator_of_the_wrong_size_is_refused():
    instance = scenario()
    with pytest.raises(CeilingError, match="delivery operator"):
        source_ceiling(instance, operator(instance)[:-1])


# --- the profile the figure draws --------------------------------------------


@pytest.mark.parametrize("spec", [SPEC, haughton_filter(4)], ids=["order3", "order4"])
def test_the_profile_is_the_slope_programme_written_out_step_by_step(spec):
    """The three columns are the programme's own solution, not a re-derivation.

    Inside the restriction the delivered reduction covers the cut at every
    step, the held column is the block schedule and nothing after the last
    block, and the delivered column's mean over the window is the slope -
    so a figure drawn from the profile cannot show a schedule the slope did
    not come from.
    """
    instance = scenario()
    gamma = operator(instance, spec)
    ceiling = source_ceiling(instance, gamma)
    assert ceiling.water_balance is not None
    profile = reduction_profile(instance, gamma, ceiling)
    assert profile.shape == (instance.horizon, 3)
    share, held, delivered = profile.T
    first = instance.source_nominal_until
    last = instance.blocks * instance.steps_per_block
    assert np.array_equal(share, restriction_share(instance))
    assert np.all(delivered[first:last] >= share[first:last] - 1.0e-7)
    assert delivered[-ceiling.window_steps :].mean() == pytest.approx(ceiling.beta, abs=1.0e-9)
    assert np.allclose(
        held[:last], -np.repeat(np.asarray(ceiling.reduction), instance.steps_per_block)
    )
    assert np.all(held[last:] == 0.0)


def test_a_profile_for_another_operator_is_refused():
    instance = scenario()
    gamma = operator(instance)
    ceiling = source_ceiling(instance, gamma)
    with pytest.raises(CeilingError, match="operator"):
        reduction_profile(instance, gamma[:, :-1], ceiling)


# --- the record -------------------------------------------------------------


def test_the_line_and_its_range_read_as_stated():
    ceiling = SourceCeiling(
        beta=0.4,
        depth=0.7,
        water_balance=None,
        reduction=(0.0,),
        window_steps=1,
        restricted_steps=1.0,
        method="highs",
        depth_method="highs",
    )
    assert ceiling.level(0.5) == pytest.approx(0.8)
    assert ceiling.level(1.0) == pytest.approx(1.0)
    assert ceiling.exact_from == pytest.approx(0.3)
    assert ceiling.holds(0.3) and ceiling.holds(0.95)
    assert not ceiling.holds(0.29)
