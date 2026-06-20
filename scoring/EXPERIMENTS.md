# Experiment Overview

## nvs_object_level

Tests whether an object-level inverse-rendering system can learn a scene from
training views and render held-out novel views with high image fidelity. This is
the minimum experiment for the paper's central claim because it measures the
visible reconstruction quality that the method must maintain while estimating a
relightable representation. The experiment also records resource-related
constraints so improvements cannot come only from spending substantially more
training time or iterations.

## relighting_object_level

Tests whether the learned object representation remains useful when illumination
changes after training. The experiment compares rendered relit images against
held-out relighting targets and reports the same image-fidelity metrics used by
the paper's relighting table. This complements novel-view synthesis: a system
that only memorizes training-view appearance can score well on reconstruction
but should not satisfy this target unless it also supports illumination changes.
