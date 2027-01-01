Release Notes
=============

Development - |version|
-----------------------
.. *Release Date: MMM. DD, YYYY*

* Simulate large groups of drifting RSO targets with less overhead using
  :func:`~bsk_rl.sim.dyn.passive_targets.rso_target_backend`. Choose two-body
  or J2 propagation for passive targets. Full Basilisk dynamics remain the default.

* Fix random orbit initialization with Basilisk 2.13.0 by sampling inclinations
  between 0 and 180 degrees in ``random_orbit`` and ``random_circular_orbit``.

* Restore full thruster pulses during reaction wheel desaturation by reading
  commands after flight software publishes them. Earlier versions could apply
  less impulse than commanded, including missing short pulses on Basilisk 2.13.0.

Version 1.4.0
-------------
*Release Date: Dec. 11, 2026*

* Fix automatic patch releases after merging fork pull requests from external contributors. 
  The release workflow now runs on pushes to ``develop`` and creates the tag that starts PyPI
  publishing. See issue #379.
* Clear ``insControl.deviceCmdOutMsg`` in
  :class:`~bsk_rl.sim.fsw.ImagingFSWModel.LocPointTask.reset_for_action` so a
  previously triggered instrument command does not stay high and image the prior
  target during a subsequent non-imaging action. See issue #233.
* Add an ``AGENTS.md`` guide to help AI coding agents follow BSK-RL's conventions
  for code, tests, examples, and documentation. See issue #376.
* Allow one satellite to image ground and RSO targets with separate pointing
  tasks, combined observations and ID tasking, and shared partitioned storage.
  See :doc:`the combined imaging notebook <examples/mixed_ground_space_imaging>`.

  .. warning::

    If an existing RSO imaging configuration sets ``imageTargetMaximumRange``, move
    that value to ``rsoTargetMaximumRange`` to preserve the RSO range limit. The old
    setting now applies only to ground imaging. RSO range is unlimited by default
    (``-1``), including in RSO-only configurations. RSO imaging configurations with
    a finite ground range and an unlimited RSO range emit a migration warning at reset.
    
* Add opt-in buffer-conditioned termination to :class:`~bsk_rl.act.Downlink` with
  ``variable_duration_downlink=True``. Downlink actions stop once storage is empty,
  subject to a configurable 10-second minimum when the buffer is empty at action
  start. A shorter configured action duration remains the cap. Existing fixed-duration
  behavior remains the default. See issue #370.
* Add optional hybrid action spaces with ``hybrid=True`` on supported discrete
  actions. Mode, broadcast, and ground-imaging actions accept a requested duration.
  Ground imaging instead uses a desired capture-time offset from the current
  simulation time when either ``timeToleranceLower`` or ``timeToleranceUpper`` is
  enabled. Configure these bounds in seconds; each defaults to zero, disabling
  that bound. The imaging mode is selected on each reset, with a warning when
  capture-time offsets are used. Action spaces remain purely discrete by default.
  Mixed discrete/hybrid actions and grouped constellation actions are supported.
  Actions with a requested duration run for at least one simulator time step,
  even when a shorter duration is requested or configured.
  See issue #363.
* Add :doc:`the hybrid imaging and image quality example <examples/hybrid_image_quality>`,
  demonstrating timing wrappers, time-varying acquisition quality and rewards,
  RLlib policy setup, and multi-satellite coordination.
* Add ``block_pending_targets=False`` to :class:`~bsk_rl.scene.RSOTargets`
  to allow reimaging before downlink, preserving cooldowns and image/reward
  bookkeeping. Pending targets remain blocked by default. See issue #364.
* Add :class:`~bsk_rl.scene.MixedScenario` and :class:`~bsk_rl.data.MixedReward`
  to combine independent scenarios and rewarders with different data types.
  Explicit scenario and reward-channel IDs bind named satellite groups, including
  overlapping assignments and passive target spacecraft. Communication shares
  channel data while preserving local data production and reward attribution.
  See :doc:`the mixed ground and space imaging example <examples/mixed_environment>`.
* Add :doc:`the space-to-space imaging example <examples/space_to_space_rso_imaging>`
  for independently orbiting spacecraft:
  replayable RSO catalogs, explicitly named observers, moving-target access,
  continuous and cumulative acquisition holds, optional ground-station downlink,
  independently sized target observations and image actions, owned image ledgers, configurable
  acquisition/delivery rewards, and replayable policy evaluation with plots.
  Acquisition currently uses a temporary BSK-RL gate; adopting the proposed
  Basilisk controller update is tracked in `#358
  <https://github.com/AVSLab/bsk_rl/issues/358>`_.
  Existing RSO surface-point inspection is unchanged.
* Validate satellite names at construction and renaming so simulator events use
  those names directly. Names must be valid Python identifiers, for example
  ``EO_1`` rather than ``EO-1``. Target catalog IDs may still contain punctuation.
  RSO image rewards default to full priority credit after complete downlink;
  acquisition shaping is available through explicit reward callbacks.
* Fix incorrect eclipse-observation test assertions that assumed countdowns could
  not increase across a long step. The tests now use the same simulation start
  date, orbit, and random seed on every run, so the results are repeatable.
  They check shadow entry and countdown rollover to later orbits.
  Eclipse prediction is unchanged.
  See `#359 <https://github.com/AVSLab/bsk_rl/issues/359>`_.
* Fix a bug where condensing ``NO_ACTION`` steps for sMDP discounting dropped the
  final observation and ``d_ts``, and could give the last super-action an empty
  reward. See issue #248.
* Add :func:`~bsk_rl.utils.orbital.orbital_period` and use the satellite orbital
  period for observation time normalization when ``norm`` is ``None``.
  :class:`~bsk_rl.obs.Eclipse` supports this explicitly with ``norm=None``;
  its default remains normalization in seconds. Also,
  :class:`~bsk_rl.data.RSOInspectionReward` uses one orbital period when
  ``min_time_for_completion`` is not set. Example and benchmark orbit metrics
  use the satellite's calculated period; fixed-orbit example durations use
  the period of their configured orbit. Cached orbital elements refresh with
  simulation time so normalization follows changes to the orbit. See issue #225.
* Fix a bug where extending an access opportunity window across a generation seam
  could leave the satellite's ``opportunities`` list out of close-time order, which
  corrupted ``bisect``-based opportunity lookups. See issue #205.
* Fix a bug where taking the charge action would not work properly because of a missing message 
  subscription in the :class:`~bsk_rl.sim.fsw.BasicFSWModel`.
* Update `Cloud Environment with Re-imaging <examples/cloud_environment_with_reimaging.ipynb>`_ example
  adding a new network architecture and example heuristics.
* Add a CI smoke test that builds and steps each benchmark environment. See issue #340.
* Update files for compatibility with Ruff 0.16.0's new default lint rules, excluding C408.
* Update ``np2EigenMatrix3d`` and ``np2EigenVectorXd`` import path to prevent deprecation warning while preserving compatibility with older versions of Basilisk.
* Add support for configurable RSO attitude dynamics and new relative attitude observations, enabling inspection of spinning and tumbling targets. Update the `RSO Inspection <examples/rso_inspection.ipynb>`_ example to demonstrate non-nadir-pointing targets. See issue #355.
* Allow :func:`~bsk_rl.utils.functional.aliveness_checker` to run as a continuous Basilisk
  event that interrupts the environment step on failure. Battery charge and reaction
  wheel speed checks use this behavior by default, at the simulator rate. See issues
  #337 and #59.

Version 1.3.0
-------------
*Release Date: May. 19, 2026*

* Allow communication to be one-way. Adds a :class:`~bsk_rl.act.Broadcast` action
  that can be used with :class:`~bsk_rl.comm.BroadcastCommunication` to only communicate
  data when the action has been called.
* Add example script for shielded training with action replacement and action masking in `Shielded training with action masking and action replacement <examples/training_with_shield.ipynb>`_.
* Add ``bsk`` as a dependency in ``pyproject.toml``.
* Update the CI/CD workflows to build BSK-RL using the new ``bsk`` dependency.
* Optimize performance of AEOS environments, especially for high request counts.
* Allow for the Vizard output path to be specified as a .bin file instead of just a directory.
* Use Vizard 2.3.1 locations for visualization; results in significantly smaller output
  files.
* Add an example script demonstrating target location uncertainty modeling with uncertainty growth over time: `Target Location Uncertainty <examples/target_location_uncertainty.ipynb>`_ example.
* Allow for a simpler Earth model to be used in Vizard by setting ``use_simple_earth=True``
  in the Vizard settings dictionary. This is helpful for when visualizing may Earth-fixed
  targets.
* Allow flight software and dynamics models to be specified as lists of classes. This allows
  for multiple inheritance to be used for easily creating more complex satellite models.
* The inheritance structure of flight software and dynamics models has changed. Most models
  now inherit from :class:`~bsk_rl.sim.fsw.FSWModel` or :class:`~bsk_rl.sim.dyn.DynModel`, 
  which are instantiable versions of the abstract bases :class:`~bsk_rl.sim.fsw.FSWModelABC` and
  :class:`~bsk_rl.sim.dyn.DynModelABC`, instead of from :class:`~bsk_rl.sim.fsw.BasicFSWModel` 
  or :class:`~bsk_rl.sim.dyn.BasicDynModel`. These are lighter-weight base classes that lack
  some functionality that was not always wanted.
* Update support data import paths to allow compatibility with Basilisk's new dataFetcher API.
* Standardize RSO inspection/eclipse naming from ``shadow`` to ``illumination``.
  Custom code should update ``min_shadow_factor`` to ``min_illumination_factor`` and
  ``shadowFactor`` to ``illuminationFactor`` where these names are referenced.
* Fix target angle rate observation. ``r_BN_P`` is now correctly used instead of ``v_BN_P``.
* Relax ``TestAttitudeSetpoint`` test tolerance to account for different initial conditions and avoid eventual failures.

  .. warning::

    If your custom satellite configurations break as a result of this change, add 
    :class:`~bsk_rl.sim.fsw.BasicFSWModel` and :class:`~bsk_rl.sim.dyn.BasicDynModel`
    to your ``fsw_type`` and ``dyn_type`` lists in your satellite classes.

* :class:`~bsk_rl.sim.fsw.FSWModel` implements direct actuator-less attitude control.
  By inheriting from a FSW class that overrides the ``MRPControlTask``, such as
  :class:`~bsk_rl.sim.fsw.BasicFSWModel` or :class:`~bsk_rl.sim.fsw.SteeringFSWModel`,
  users can implement custom attitude control strategies.
* Add a continuous action for setting attitude in :class:`~bsk_rl.act.AttitudeSetpoint`.
* Add :ref:`benchmarks` with training script and four predefined benchmark environments.

Version 1.2.0
-------------
*Release Date: Jul. 23, 2025*

* Add an example script where reward is based on the probability of successfully observing targets covered 
  by clouds in the `Cloud Environment with Re-imaging <examples/cloud_environment_with_reimaging.ipynb>`_ example.
* Add a conjunction checking dynamics model in :class:`ConjunctionDynModel`.
* Add utilities for relative motion state setup, :class:`~bsk_rl.utils.orbital.cd2hill`, :class:`~bsk_rl.utils.orbital.hill2cd`,
  and :class:`~bsk_rl.utils.orbital.relative_to_chief`.
* Add a ``dtype`` argument to the environment (or individual satellites) and sets the default
  dtype to ``np.float64``.
* Add support for continuous action spaces (e.g. for control problems) with :class:`~bsk_rl.act.ContinuousAction`.
* Add models and action for impulsive thrust and drift with a continuous action space (:class:`~bsk_rl.act.ImpulsiveThrust`).
* Changed inconsistent uses of ``datastore`` to ``data_store``.
* Added property ``data_store_kwargs`` to :class:`~bsk_rl.data.GlobalReward` that is unpacked in the
  :class:`DataStore` constructor.
* Implemented :class:`~bsk_rl.data.ResourceReward` to reward based on the level of a property in the satellite
  multiplied by some coefficient.
* Allow rewarders to mark a satellite as truncated or terminated with the ``is_truncated`` and ``is_terminated``
  methods.
* Added example script for using curriculum learning with RLlib in
  `Curriculum Learning <examples/curriculum_learning.ipynb>`_ example.
* Updated the list of `publications <publications.rst>`_
* Added the option to compute value with sMDP rewards at the start of the step in the
  RLlib configuration.
* Add the ability to observe remaining time in :class:`~bsk_rl.obs.Time`.
* Allow for the ``time_limit`` to be randomized.
* Added observation for arbitrary relative states between two satellites in :class:`~bsk_rl.obs.RelativeProperties`.
* Allow for the ``transmitterPacketSize`` to be specified. The default sets it to the instrument's baud rate.
* Add a maximum range checking dynamics model in :class:`~bsk_rl.sim.dyn.MaxRangeDynModel`. Useful for keeping an agent
  in the vicinity of a target early in training.
* Add properties in spacecraft dynamics for orbital element observations.
* Fix an issue with failure penalties in the PettingZoo environment when the rewarder
  does not return a reward for a satellite.
* Allow for per-episode randomization of :class:`~bsk_rl.data.ResourceReward` weights and observation
  of those weights with :class:`~bsk_rl.obs.ResourceRewardWeight`.
* Add :class:`~bsk_rl.act.ImpulsiveThrustHill` for impulsive thrust in the Hill frame.
* Separate :class:`~bsk_rl.utils.orbital.random_circular_orbit` and :class:`~bsk_rl.utils.orbital.random_orbit` to avoid misleading
  altitude argument.
* Add fault modeling example script using four reaction wheels in the `Fault Environment <examples/fault_environment.ipynb>`_ example.
* Introduce a new RSO inspection environment, primarily consisting of :class:`~bsk_rl.data.RSOInspectionReward`,
  :class:`~bsk_rl.scene.RSOPoints`, :class:`~bsk_rl.sim.fsw.RSOInspectorFSWModel`, and
  :class:`~bsk_rl.sim.dyn.RSODynModel`. An example environment setup is described in the
  `RSO Inspection <examples/rso_inspection.ipynb>`_ example.
* Add a maximum duration option to :class:`~bsk_rl.act.Image`.
* Fix a bug where a satellite's initial data was never added to the rewarder.
* Fix a bug where using multiple of the same rewarder would cause some settings to be 
  overwritten.
* Add the ability to define metaagents that concatenate satellite action and observation
  spaces in the environment.
* Add the ability to have the chief also terminate if a deputy violates a maximum range
  constraint in :class:`~bsk_rl.sim.dyn.MaxRangeDynModel`.


Version 1.1.0
-------------
*Release Date: Feb. 26, 2025*

* Add ability in :class:`~bsk_rl.obs.SatProperties` to define new observations with
  a custom function.
* Add ``deepcopy`` to mutable inputs to the environment so that an environment argument
  dictionary can be copied without being affected by things that happen in the environment.
  This fixes compatibility with RLlib 2.33.0+. Note that this means that the satellite
  object passed to the environment is not the same object as the one used in the environment,
  as is the case for rewarders and communication objects.
* Add additional observation properties for satellites and opportunities.
* Add connectors for multiagent semi-MDPs, as demonstrated in a new `single agent <examples/time_discounted_gae.ipynb>`_
  and `multiagent <examples/async_multiagent_training.ipynb>`_ example.
* Add a ``min_period`` option to :class:`~bsk_rl.comm.CommunicationMethod`.
* Cache ``agents`` in the :class:`~bsk_rl.ConstellationTasking` environment to improve 
  performance.
* Add option to ``generate_obs_retasking_only`` to prevent computing observations for
  satellites that are continuing their current action.
* Allow for :class:`~bsk_rl.sats.ImagingSatellite` to default to a different type of
  opportunity than ``target``. Also allows for access filters to include an opportunity
  type.
* Improve performance of :class:`~bsk_rl.obs.Eclipse` observations by about 95%.
* Logs a warning if the initial battery charge or buffer level is incompatible with its capacity.
* Optimize communication when all satellites are communicating with each other.


Version 1.0.1
-------------
*Release Date: Aug. 29, 2024*

* Change the :class:`~bsk_rl.ConstellationTasking` environment info dictionary to include
  all non-agent information in ``info['__common__']``, which is expected by RLlib's 
  multiagent interfaces.
* Rewarder, communication, scenario, and satellites all have standardized ``reset_overwrite_previous``,
  ``reset_pre_sim_init``, and ``reset_post_sim_init`` methods to all for more complex
  initialization dependencies.
* Replace ``get_access_filter`` with :class:`~bsk_rl.sats.AccessSatellite.add_access_filter`,
  which uses boolean functions to determine which opportunity windows to consider.
* Changed the initial data generation to be defined in :class:`~bsk_rl.data.GlobalReward` 
  instead of :class:`~bsk_rl.scene.Scenario`.
* Added a new :ref:`examples` script that demonstrates how to include
  a targets with cloud coverage and a rewarder that accounts for cloud cover.
* Reformat the info dictionary to be more consistent across environments. All satellites now
  have a ``requires_retasking`` key, as opposed to a global list of satellites that require retasking.
  Each satellite also gets ``d_ts`` in its info dictionary. Info and warning messages are no longer
  saved in the info dict.
* ``log_info`` and ``log_warning`` are deprecated by :class:`~bsk_rl.sats.Satellite`, in favor of
  ``logger.info`` and ``logger.warning``.
* Add ability to correlate ``sat_args`` between satellites with the ``sat_arg_randomizer``
  option in :class:`~bsk_rl.GeneralSatelliteTasking`.  This is demonstrated in the setup
  of a constellation in the `multiagent example <examples/multiagent_envs.ipynb>`_.
* The default solar panel normal direction is now the negative z-axis, which is antiparallel
  to the default instrument direction.


Version 1.0.0
-------------
*Release Date: Jun. 12, 2024*

First major release of BSK-RL. 

* Refactored the repository to prioritize use of the :class:`~bsk_rl.GeneralSatelliteTasking` 
  environment. The general environment is now at the base level of ``bsk_rl``.
* Renamed various elements of the environment for simplicity and clarity. See the 
  :ref:`bsk_rl` for further details.
* Refactored the satellite :ref:`bsk_rl.obs` and :ref:`bsk_rl.act` specification 
  to be more clear and avoid conflicting variable names.
* Rewrote the documentation and added useful :ref:`examples`.
* Deprecated one-off environments and training scripts. These are still accessible
  in the `git history of the repository <https://github.com/AVSLab/bsk_rl/>`_.
