# Contributing

One rule above all: **the compiler never guesses.**

- Zero runtime dependencies, standard library only.
- A skill is promoted only when replay proves it on every recorded case.
- Refusals are features: unstable or unexplained behaviour must refuse loudly.
- Every behaviour ships with a test: `python3 -m unittest discover -s tests`
- Honest labels: simulations are simulations, estimates are estimates.
