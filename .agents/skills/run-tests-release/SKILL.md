---
name: run-tests-release
description: >-
  Run cargo tests in release mode in this repository because debug-mode tests are slow.
  Use whenever running tests, checking test compilation, or verifying changes with cargo test.
---

# Running Tests in Release Mode

In this project (`hankrs`), numerical tests (Hankel transforms, Bessel functions, 2D round-trip tests) are slow in debug mode.

## Instructions

1. Always pass `--release` when running tests:
   ```sh
   cargo test --release
   ```
2. If you only need to verify compilation of tests and examples without executing them:
   ```sh
   cargo test --release --no-run
   ```
3. When filtering to a specific test or test target, still include `--release`:
   ```sh
   cargo test --release --test test_transformer
   ```
