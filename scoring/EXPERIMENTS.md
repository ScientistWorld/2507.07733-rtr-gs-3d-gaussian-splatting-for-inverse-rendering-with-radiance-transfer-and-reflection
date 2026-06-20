# Experiment Overview

## nvs_object_level

Tests whether an object-level inverse-rendering system can learn a scene from
training views and render held-out novel views with high image fidelity. This is
the minimum experiment for the paper's central claim because it measures the
visible reconstruction quality that the method must maintain while estimating a
relightable representation. The experiment also records resource-related
constraints so improvements cannot come only from spending substantially more
training time or iterations.
