# Unpadding refinement status

This branch starts strictly at retention-only f5b2d67a. No GPU measurements are recorded yet.

CPU image: public.ecr.aws/whitecircle/halo:hopper-1.3.0. The first source snapshot passed 193 targeted/regression tests. The next snapshot passed 41 focused tests including BF16 tied-weight loss and gradient parity. The final configuration adds a low-precision-quantization exclusion; its focused CPU run also passed 41 tests. The broader convention suite is running with verbose traces to attribute inherited failures against f5b2d67a. Two earlier broad-suite attempts timed out; they are not recorded as passing full suites.

The native FA3 test is registered under tests/gpu/manifest.py. It covers batch 1/8, retain-all/partial/recompute policies, actual varlen kernel arguments and exact document isolation. It must pass before the H200 launcher starts official measurements.

The external diagnostic replay observes phases and actual body/head row counts; its timing includes launch gaps and its throughput is not used as the clean benchmark result. The official reference kit and model/data config remain unchanged.
