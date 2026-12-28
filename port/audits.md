# Validation audits

Each line is one audit of the validation itself, as distinct from a port. The dashboard lists these lines.

- 2026-12-23 · D2 resolved. `lvmdap-stellar` grid/grid2 now run the exact `stellar_grid` port (fef7efb, 09600ed). 7/7 D2 cases are bit-exact through the binary, check_stellar grid/grid2 are bit-exact, and real-data replays of 7,766,292 and 1,087 values are bit-exact.
- 2026-12-24 · Empty-input audit of the 178 input-reading checks in tests/extra (bc76822). 47 exited 0 having compared nothing when their input root was empty. The shared frame helpers and two inline globs now fail instead. All 47 now fail on an empty root and still pass on the binned frames. None of the 249 evidence logs cited by the ledger records a zero-count run, so no verified item relied on an empty run.
- 2026-12-24 · Stellar grid replays: check_stellar_grid_fit/parts exit non-zero when no frame is found or nothing is compared (fef7efb).
