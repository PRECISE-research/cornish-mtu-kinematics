"""OpenSim reader, confined to this subpackage (engine isolation).

Nothing outside `cornish_mtu.opensim` imports pyopensim directly: `env` owns the
distribution detail, `parse` reads a model into neutral dataclasses, and `spec`
holds those dataclasses (stdlib only -- importable with no engine present). This
mirrors the parent platform's rule that the engine stays behind one boundary so
the rest of the code runs engine-free from cached outputs.
"""
