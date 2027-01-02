# Vision and scope

Turn a request into a small WebAssembly program that you can run again on new inputs. A caller should know what the program does, what was checked and when to ask for review.

- **Create.** In the [recorded demo](../README.md), an execution head selects operations directly. Zero source-code tokens describes that step. Other workflows can generate text.
- **Check.** Validation checks program structure. Tests cover specific inputs. A bounded proof covers the stated property and assumptions for the representation checked. A valid program can still implement the wrong rule.
- **Reuse.** Run the compiled program again without calling the model. The cost of creating it and the cost of running it are separate measurements.

See the [architecture](ARCHITECTURE.md) and [roadmap](ROADMAP.md) for implementation details and evidence.
