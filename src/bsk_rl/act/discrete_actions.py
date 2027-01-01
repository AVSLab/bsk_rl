"""Discrete actions are indexable by integer."""

import logging
from abc import abstractmethod
from typing import TYPE_CHECKING, Any, Optional, Union

import numpy as np
from Basilisk.utilities import macros as mc
from gymnasium import spaces

from bsk_rl.act.actions import Action, ActionBuilder, ActionNotHandled

if TYPE_CHECKING:  # pragma: no cover
    from bsk_rl.sats import Satellite
    from bsk_rl.scene.targets import Target

logger = logging.getLogger(__name__)


def clean_action(action: Any, hybrid: bool = False) -> tuple[Any, Optional[float]]:
    """Normalize an action to its selection and optional continuous parameter.

    Args:
        action: A selection (integer index, target ID, or Target), or a
            ``(selection, parameter)`` tuple. The parameter may be a scalar or
            an array-like value with shape ``()`` or ``(1,)``.
        hybrid: Whether to retain the continuous parameter. Otherwise, discard it.

    Returns:
        The selection unchanged and the parameter as a Python float, or ``None``
        when absent, explicitly ``None``, or hybrid mode is disabled. The selected
        action defines its meaning: a mode duration or desired capture offset in
        seconds.

    Raises:
        ValueError: If a tuple does not contain two items, or a retained parameter
            has an unsupported shape, cannot be converted to a float, or is
            negative or non-finite.
        TypeError: If the parameter's type does not support conversion to a float.
    """
    selection, value = action if isinstance(action, tuple) else (action, None)

    if not hybrid or value is None:
        return selection, None

    value = np.asarray(value)
    if value.shape not in ((), (1,)):
        raise ValueError("Hybrid action requires a scalar or one-element parameter.")

    value = float(value.item())
    if not np.isfinite(value) or value < 0:
        raise ValueError("Hybrid action parameter must be finite and nonnegative.")

    return selection, value


class DiscreteActionBuilder(ActionBuilder):
    def __init__(self, satellite: "Satellite") -> None:
        """Processes actions for a discrete action space.

        Args:
            satellite: Satellite to create actions for.
        """
        super().__init__(satellite)
        self.prev_action_key = None
        self._prev_action = None
        self.hybrid = any([act.hybrid for act in self.action_spec])

    def reset_post_sim_init(self) -> None:
        """Clear the previous action key after simulator initialization."""
        super().reset_post_sim_init()
        self.prev_action_key = None
        self._prev_action = None

    @property
    def action_space(self) -> spaces.Discrete | spaces.Tuple:
        """Return a discrete space, with a continuous parameter for hybrid actions."""
        n_actions = sum([act.n_actions for act in self.action_spec])
        if self.hybrid:
            return spaces.Tuple(
                (spaces.Discrete(n_actions), spaces.Box(low=0, high=np.inf, shape=(1,)))
            )
        return spaces.Discrete(n_actions)

    @property
    def action_description(self) -> list[str]:
        """Return a list of strings corresponding to action names."""
        actions = []
        for act in self.action_spec:
            if act.n_actions == 1:
                actions.append(act.name)
            else:
                actions.extend([f"{act.name}_{i}" for i in range(act.n_actions)])
        return actions

    def set_action(self, action: Any) -> None:
        """Set a selection with an optional hybrid parameter.

        Non-integer targets are resolved before tasking. Unknown targets may be
        declined with ``ActionNotHandled``; execution errors propagate. A string
        identifying distinct targets is ambiguous and requires a target object.
        Previous keys are forwarded only to the action that produced them, so
        matching IDs in different modes cannot suppress a mode change. Hybrid
        handlers receive the selection and continuous parameter as a tuple.
        """
        action, parameter = clean_action(action, hybrid=self.hybrid)
        override = not np.issubdtype(type(action), np.integer)
        if override:
            candidates, rejections = self._resolve_overrides(action)
        else:
            rejections = []
            index = 0
            for act in self.action_spec:
                if index <= action < index + act.n_actions:
                    candidates = [(act, action - index)]
                    break
                index += act.n_actions
            else:
                raise ValueError(f"Action index {action} out of range.")

        simulator = self.satellite.simulator
        deadline_name = getattr(self.satellite, "_timed_terminal_event_name", None)
        previous_deadline = (
            simulator.eventMap.get(deadline_name) if deadline_name is not None else None
        )
        for act, target in candidates:
            setter = act.set_action_override if override else act.set_action
            try:
                key = setter(
                    (target, parameter) if act.hybrid else target,
                    prev_action_key=self.prev_action_key
                    if self._prev_action is act
                    else None,
                )
            except ActionNotHandled as error:
                if not override:
                    raise
                rejections.append(str(error))
                continue
            # Each handler has its own event names. Only the previously accepted
            # handler needs cleanup, and only after this selection succeeds.
            if self._prev_action is not None and self._prev_action is not act:
                self._prev_action._clear_action_events()
            if (
                previous_deadline is not None
                and simulator.eventMap.get(deadline_name) is previous_deadline
            ):
                simulator.delete_event(deadline_name)
            self.prev_action_key, self._prev_action = key, act
            return
        raise ValueError(
            f"No compatible action can handle target {action!r}. "
            + " ".join(rejections)
        )

    def _resolve_overrides(
        self, action: Any
    ) -> tuple[list[tuple["DiscreteAction", Any]], list[str]]:
        """Collect candidate handlers and reject ambiguous targets before tasking."""
        logger.debug(
            "Resolving target override %r against the action specification.", action
        )
        candidates = []
        rejections = []
        unresolved = object()
        first_target = unresolved
        ambiguous = False
        for act in self.action_spec:
            if not callable(getattr(act, "set_action_override", None)):
                continue
            resolve = getattr(act, "resolve_action_override", None)
            if not callable(resolve):
                candidates.append((act, action))
                continue
            try:
                target = resolve(action)
            except ActionNotHandled as error:
                rejections.append(str(error))
                continue
            candidates.append((act, target))
            if first_target is unresolved:
                first_target = target
            elif target is not first_target:
                ambiguous = True
        if ambiguous:
            raise ValueError(
                f"Ambiguous target {action!r}; pass a target object instead of its ID."
            )
        return candidates, rejections


class DiscreteAction(Action):
    builder_type = DiscreteActionBuilder

    def __init__(
        self, name: str = "discrete_act", n_actions: int = 1, hybrid: bool = False
    ):
        """Base class for discrete, integer-indexable actions.

        A discrete action may represent multiple indexed actions of the same type.

        Optionally, discrete actions may have a ``set_action_override`` function defined.
        If the action passed to the satellite is not an integer, the satellite will iterate
        over the ``action_spec`` and attempt to call ``set_action_override`` on each action
        until one is successful. Raise :class:`~bsk_rl.act.ActionNotHandled` before
        changing state to decline a target; other errors propagate. An optional
        ``resolve_action_override`` resolves targets before tasking, allowing
        ambiguous IDs to be rejected without changing satellite state.

        Args:
            name: Name of the action.
            n_actions: Number of actions available.
            hybrid: If true, accept ``(selection, parameter)`` actions. The action
                subclass defines the meaning of the continuous parameter.
        """
        super().__init__(name=name)
        self.n_actions = n_actions
        self.hybrid = hybrid

    @abstractmethod
    def set_action(
        self, action: Union[int, tuple[int, float]], prev_action_key=None
    ) -> str:
        """Activate an action by local index, optionally with a continuous parameter."""
        pass


class DiscreteFSWAction(DiscreteAction):
    def __init__(
        self,
        fsw_action,
        name=None,
        duration: Optional[float] = None,
        reset_task: bool = False,
        hybrid: bool = False,
    ):
        """Discrete action to task a flight software action function.

        This action executes a function of a :class:`~bsk_rl.sim.fsw.FSWModelABC`
        instance that takes no arguments, typically decorated with ``@action``.

        Args:
            fsw_action: Name of the flight software function to task.
            name: Name of the action. If not specified, defaults to the ``fsw_action`` name.
            duration: Duration of the action in seconds, also used as a cap on a
                hybrid action's requested duration. At least one simulator time step
                is scheduled, even if this cap is smaller. Defaults to a large value so that
                the :class:`~bsk_rl.GeneralSatelliteTasking` ``max_step_duration``
                controls step length.
            reset_task: If true, reset the action if the previous action was the same.
                Generally, this parameter should be false to ensure realistic, continuous
                operation of satellite modes; however, some Basilisk modules may require
                frequent resetting for normal operation.
            hybrid: If true, the action duration can be set with the action.
        """
        if name is None:
            name = fsw_action
        super().__init__(name=name, n_actions=1, hybrid=hybrid)
        self.fsw_action = fsw_action
        self.reset_task = reset_task
        if duration is None:
            duration = 1e9
        self.duration = duration

    def set_action(
        self, action: Union[int, tuple[int, float]], prev_action_key=None
    ) -> str:
        """Activate the ``fsw_action`` function.

        Args:
            action: Local index ``0``, or ``(0, duration)`` in hybrid mode, where
                duration is in seconds and is capped by the configured duration.
            prev_action_key: Previous action key.

        Returns:
            The name of the activated action.
        """
        action_index, requested_duration = clean_action(action, hybrid=self.hybrid)
        assert action_index == 0
        dynamics = getattr(self.satellite, "dynamics", None)
        if getattr(dynamics, "passive_state_provider", False) is True:
            # Passive targets evolve until the environment time limit. A per-target
            # drift deadline would add one Python event check per target each tick
            # without changing target physics or imager decisions.
            if self.fsw_action != "action_drift":
                raise ValueError("Lightweight passive targets support only Drift.")
            self.satellite.fsw.action_drift()
            return self.fsw_action
        action_duration = (
            np.min([self.duration, requested_duration])
            if requested_duration is not None
            else self.duration
        )
        action_duration = max(self.simulator.sim_rate, action_duration)
        self.satellite.logger.info(f"{self.name} tasked for {action_duration} seconds")
        self.satellite.update_timed_terminal_event(
            self.simulator.sim_time + action_duration, info=f"for {self.fsw_action}"
        )

        if self.reset_task or prev_action_key != self.fsw_action:
            getattr(self.satellite.fsw, self.fsw_action)()

        return self.fsw_action


class Charge(DiscreteFSWAction):
    def __init__(
        self,
        name: Optional[str] = None,
        duration: Optional[float] = None,
        hybrid: bool = False,
    ):
        """Action to enter a sun-pointing charging mode (:class:`~bsk_rl.sim.fsw.BasicFSWModel.action_charge`).

        Charging will only occur if the satellite is in sunlight.

        Args:
            name: Action name.
            duration: Time to task action, in seconds.
            hybrid: Whether to use a hybrid action space.
        """
        super().__init__(
            fsw_action="action_charge", name=name, duration=duration, hybrid=hybrid
        )


class Drift(DiscreteFSWAction):
    def __init__(
        self,
        name: Optional[str] = None,
        duration: Optional[float] = None,
        hybrid: bool = False,
    ):
        """Action to disable all FSW tasks (:class:`~bsk_rl.sim.fsw.BaseFSWModel.action_drift`).

        Args:
            name: Action name.
            duration: Time to task action, in seconds.
            hybrid: Whether to use a hybrid action space.
        """
        super().__init__(
            fsw_action="action_drift", name=name, duration=duration, hybrid=hybrid
        )


class NadirPoint(DiscreteFSWAction):
    def __init__(
        self,
        name: Optional[str] = None,
        duration: Optional[float] = None,
        hybrid: bool = False,
    ):
        """Action to point nadir (:class:`~bsk_rl.sim.fsw.BaseFSWModel.action_nadir_point`).

        Args:
            name: Action name.
            duration: Time to task action, in seconds.
            hybrid: Whether to use a hybrid action space.
        """
        super().__init__(
            fsw_action="action_nadir_point", name=name, duration=duration, hybrid=hybrid
        )


class Desat(DiscreteFSWAction):
    def __init__(
        self,
        name: Optional[str] = None,
        duration: Optional[float] = None,
        hybrid: bool = False,
    ):
        """Action to desaturate reaction wheels (:class:`~bsk_rl.sim.fsw.BasicFSWModel.action_desat`).

        This action must be called repeatedly to fully desaturate the reaction wheels.

        Args:
            name: Action name.
            duration: Time to task action, in seconds.
            hybrid: Whether to use a hybrid action space.
        """
        super().__init__(
            fsw_action="action_desat",
            name=name,
            duration=duration,
            reset_task=True,
            hybrid=hybrid,
        )


class Downlink(DiscreteFSWAction):
    def __init__(
        self,
        name: Optional[str] = None,
        duration: Optional[float] = None,
        hybrid: bool = False,
        variable_duration_downlink: bool = False,
        empty_storage_threshold_bits: float = 1.0,
        minimum_duration: float = 10.0,
    ):
        """Action to transmit data from the data buffer (:class:`~bsk_rl.sim.fsw.ImagingFSWModel.action_downlink`).

        If not in range of a ground station (defined in
        :class:`~bsk_rl.sim.world.GroundStationWorldModel`), no data will
        be downlinked.

        Args:
            name: Action name.
            duration: Maximum time to task action, in seconds.
            hybrid: Whether to use a hybrid action space.
            variable_duration_downlink: If true, stop early once storage is empty.
            empty_storage_threshold_bits: Storage level considered empty, in bits.
            minimum_duration: Minimum downlink time in seconds, including when
                the buffer is empty at action start. The configured action
                duration remains a hard maximum if it is shorter.
        """
        super().__init__(
            fsw_action="action_downlink", name=name, duration=duration, hybrid=hybrid
        )
        if (
            not np.isfinite(empty_storage_threshold_bits)
            or empty_storage_threshold_bits < 0
        ):
            raise ValueError(
                "empty_storage_threshold_bits must be finite and non-negative."
            )
        if not np.isfinite(minimum_duration) or minimum_duration < 0:
            raise ValueError("minimum_duration must be finite and non-negative.")
        self.variable_duration_downlink = bool(variable_duration_downlink)
        self.empty_storage_threshold_bits = float(empty_storage_threshold_bits)
        self.minimum_duration = float(minimum_duration)
        self._downlink_empty_event_name = None
        self._downlink_earliest_stop_time = None

    def _storage_is_empty(self) -> bool:
        """Return whether the satellite data buffer is effectively empty."""
        return (
            float(self.satellite.dynamics.storage_level)
            <= self.empty_storage_threshold_bits
        )

    def reset_overwrite_previous(self) -> None:
        """Forget event state from the previous episode."""
        super().reset_overwrite_previous()
        self._downlink_empty_event_name = None
        self._downlink_earliest_stop_time = None

    def _clear_action_events(self) -> None:
        """Delete the active empty-buffer event, if one exists."""
        if (
            self._downlink_empty_event_name is not None
            and self._downlink_empty_event_name in self.simulator.eventMap
        ):
            self.simulator.delete_event(self._downlink_empty_event_name)
        self._downlink_empty_event_name = None
        self._downlink_earliest_stop_time = None

    def _downlink_empty_event_ready(self) -> bool:
        """Wait for the configured minimum duration and an empty buffer."""
        earliest_stop = self._downlink_earliest_stop_time
        return (
            earliest_stop is not None
            and float(self.simulator.sim_time) >= earliest_stop
            and self._storage_is_empty()
        )

    def _finish_downlink_early(self) -> None:
        """Request a new action and keep event state available for cleanup."""
        self.satellite.logger.info("Downlink storage empty")
        self.satellite.requires_retasking = True
        self._downlink_earliest_stop_time = None

    def _enable_downlink_empty_event(self) -> None:
        """Stop the action when its storage buffer is empty."""
        self._clear_action_events()
        # Only require the guard when there is no data to transmit at action start.
        # If a nonempty buffer drains, end as soon as the next FSW event observes it.
        minimum_step = (
            max(self.minimum_duration, float(self.simulator.sim_rate))
            if self._storage_is_empty()
            else 0.0
        )
        self._downlink_earliest_stop_time = (
            float(self.simulator.sim_time) + minimum_step
        )
        self._downlink_empty_event_name = (
            f"downlink_empty_{self.satellite.name}_action_{self._action_id}"
        )
        self.simulator.createNewEvent(
            self._downlink_empty_event_name,
            mc.sec2nano(self.satellite.fsw.fsw_rate),
            True,
            conditionFunction=lambda sim: self._downlink_empty_event_ready(),
            actionFunction=lambda sim: self._finish_downlink_early(),
            terminal=self.satellite.variable_interval,
        )

    def set_action(
        self, action: Union[int, tuple[int, float]], prev_action_key=None
    ) -> str:
        """Activate downlink and optionally stop when storage is empty."""
        action_key = super().set_action(action, prev_action_key=prev_action_key)
        if self.variable_duration_downlink:
            self._enable_downlink_empty_event()
        return action_key


class Scan(DiscreteFSWAction):
    def __init__(
        self,
        name: Optional[str] = None,
        duration: Optional[float] = None,
        hybrid: bool = False,
    ):
        """Action to collect data from a :class:`~bsk_rl.scene.UniformNadirScanning` (:class:`~bsk_rl.sim.fsw.ContinuousImagingFSWModel.action_nadir_scan`).

        Args:
            name: Action name.
            duration: Time to task action, in seconds.
            hybrid: Whether to use a hybrid action space.
        """
        super().__init__(
            fsw_action="action_nadir_scan", name=name, duration=duration, hybrid=hybrid
        )


class Image(DiscreteAction):
    def __init__(
        self,
        n_ahead_image: int,
        max_duration: Optional[float] = None,
        name: str = "action_image",
        hybrid: bool = False,
    ):
        """Actions to image upcoming target (:class:`~bsk_rl.sim.fsw.ImagingFSWModel.action_image`).

        Adds ``n_ahead_image`` actions to the action space, corresponding to the next
        ``n_ahead_image`` unimaged targets. The action may be unsuccessful if the target
        exits the satellite's field of regard before the satellite settles on the target
        and takes an image. The action will stop as soon as the image is successfully
        taken, or when the target exits the field of regard.

        This action implements a ``set_action_override`` that allows a target to be tasked
        based on the target's ID string or the Target object. If an ID names both
        a ground target and an RSO, pass the target object to disambiguate it.

        Args:
            n_ahead_image: Number of unimaged, along-track targets to consider.
            max_duration: Maximum time to task the action, in seconds. If ``None``, tasks until
                the end of the next opportunity.
            name: Action name.
            hybrid: Whether to accept ``(target_index, value)`` actions. With
                either imaging time tolerance enabled, the value is a desired
                capture-time offset from the current simulation time in seconds.
                With both tolerances disabled, it is a maximum action duration
                in seconds, capped by ``max_duration`` and with a minimum of one
                simulator time step. It is not an exposure duration. The mode is
                selected on each reset; tolerances must stay fixed during an episode.
        """
        from bsk_rl.sats import ImagingSatellite

        self.satellite: "ImagingSatellite"
        self.max_duration = max_duration
        super().__init__(name=name, n_actions=n_ahead_image, hybrid=hybrid)

    def reset_post_sim_init(self) -> None:
        """Select the continuous parameter's meaning from the initialized controller."""
        super().reset_post_sim_init()
        controller = getattr(self.satellite.fsw, "insControl", None)
        lower = getattr(controller, "timeToleranceLower", 0)
        upper = getattr(controller, "timeToleranceUpper", 0)
        self._use_capture_time = lower > 0 or upper > 0
        self._time_tolerance_upper = upper * mc.NANO2SEC
        if self.hybrid and self._use_capture_time:
            self.satellite.logger.warning(
                "Imaging time tolerances are enabled; the continuous Image action "
                "value specifies a desired capture-time offset in seconds rather "
                "than a maximum duration as for other hybrid actions."
            )

    def image(
        self,
        target: Union[int, "Target", str],
        prev_action_key: Optional[str] = None,
        imaging_time: Optional[float] = None,
        max_duration: Optional[float] = None,
    ) -> str:
        """Task or retask a satellite for imaging a target.

        Args:
            target: Target to image.
            prev_action_key: Previous action key.
            imaging_time: Desired imaging time relative to the current simulation time,
                in seconds. If ``None``, retain the controller's existing imaging time
                and tolerances. Warn if either time tolerance is enabled.
            max_duration: Per-action duration limit in seconds, capped by the
                configured ``max_duration`` and with a minimum of one simulator
                time step. If ``None``, use the configured limit.

        :meta private:
        """
        target = self.satellite.parse_target_selection(target)

        if imaging_time is None and self._use_capture_time:
            self.satellite.logger.warning(
                "No imaging_time was provided while imaging time tolerances are enabled. "
                "The controller's existing imagingTime and tolerances are retained.",
            )
        if max_duration is None:
            max_duration = self.max_duration
        else:
            if self.max_duration is not None:
                max_duration = np.min([self.max_duration, max_duration])
            max_duration = max(self.simulator.sim_rate, max_duration)
        if imaging_time is not None and self._time_tolerance_upper > 0.0:
            deadline = imaging_time + self._time_tolerance_upper
            max_duration = (
                np.min([max_duration, deadline])
                if max_duration is not None
                else deadline
            )
            max_duration = max(self.simulator.sim_rate, max_duration)
        timing = []
        if imaging_time is not None:
            timing.append(
                f"requested capture at {self.simulator.sim_time + imaging_time:.1f}"
            )
        if max_duration is not None:
            timing.append(f"maximum duration {max_duration:.1f} seconds")
        if timing:
            self.satellite.logger.info(f"{target} imaging timing: " + "; ".join(timing))
        if target.id != prev_action_key:
            kwargs = {}
            if imaging_time is not None:
                kwargs["imaging_time"] = imaging_time
            self.satellite.task_target_for_imaging(
                target, max_duration=max_duration, **kwargs
            )
        else:
            self.satellite.enable_target_window(target, max_duration=max_duration)
            if imaging_time is not None:
                self.satellite.update_imaging_time(imaging_time=imaging_time)

        return target.id

    def set_action(
        self,
        action: Union[int, tuple[int, float]],
        prev_action_key: Optional[str] = None,
    ) -> str:
        """Image a target by local index.

        Args:
            action: Local target index, or ``(index, value)`` in hybrid mode.
                The value is a desired capture-time offset in seconds when either
                time tolerance is enabled, or a maximum action duration otherwise.
            prev_action_key: Previous action key.

        :meta private:
        """
        target_index, value = clean_action(action, hybrid=self.hybrid)
        self.satellite.logger.info(f"target index {target_index} tasked")
        kwargs = (
            {"imaging_time": value}
            if self._use_capture_time
            else {"max_duration": value}
        )
        return self.image(target_index, prev_action_key, **kwargs)

    def set_action_override(
        self,
        action: Union[Union["Target", str], tuple[Union["Target", str], float]],
        prev_action_key: Optional[str] = None,
    ) -> str:
        """Image a target by target index, Target, or ID.

        Args:
            action: Target object, target ID, or target index. In hybrid mode,
                also accepts ``(target, value)``. The value is a desired capture-time
                offset in seconds when either time tolerance is enabled, or a
                maximum action duration otherwise.
            prev_action_key: Previous action key.

        :meta private:
        """
        target, value = clean_action(action, hybrid=self.hybrid)
        kwargs = (
            {"imaging_time": value}
            if self._use_capture_time
            else {"max_duration": value}
        )
        return self.image(
            self.resolve_action_override(target), prev_action_key, **kwargs
        )

    def resolve_action_override(self, action):
        """Resolve a ground target without tasking, or decline another target type."""
        try:
            return self.satellite.parse_target_selection(action)
        except (TypeError, ValueError) as error:
            raise ActionNotHandled(str(error)) from error


class Broadcast(DiscreteAction):
    def __init__(
        self,
        name: str = "action_broadcast",
        duration: Optional[float] = None,
        hybrid: bool = False,
    ):
        """Action to broadcast data to all satellites in the simulation.

        Should be used with a :class:`~bsk_rl.comm.BroadcastCommunication`-derived
        communication method to limit communication to broadcasting satellites.

        Args:
            name: Action name.
            duration: [s] Time to idle before communicating, also used as a cap
                on a hybrid action's requested duration. At least one simulator
                time step is scheduled, even if this cap is smaller.
            hybrid: Whether to use the hybrid action format.
        """
        super().__init__(name=name, n_actions=1, hybrid=hybrid)
        if duration is None:
            duration = 1e9
        self.duration = duration

    def reset_post_sim_init(self) -> None:
        """Clear pending broadcasts after simulator initialization."""
        super().reset_post_sim_init()
        self.broadcast_pending = False

    def set_action(
        self, action: Union[int, tuple[int, float]], prev_action_key=None
    ) -> str:
        """Schedule a broadcast using local index ``0`` or ``(0, duration_seconds)``."""
        action_index, requested_duration = clean_action(action, hybrid=self.hybrid)
        assert action_index == 0
        self.broadcast_pending = True
        action_duration = (
            np.min([self.duration, requested_duration])
            if requested_duration is not None
            else self.duration
        )
        action_duration = max(self.simulator.sim_rate, action_duration)
        self.satellite.logger.info(
            f"{self.name} tasked for {action_duration:.1f} seconds"
        )
        self.satellite.update_timed_terminal_event(
            self.simulator.sim_time + action_duration, info="for broadcast"
        )
        return self.name


__doc_title__ = "Discrete Backend"
__all__ = ["DiscreteActionBuilder"]
