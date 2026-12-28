# VectraDB

A modular vector database engine written in Rust, featuring exact and
approximate nearest-neighbor search. VectraDB combines flat vector
storage, HNSW indexing, optional int8 quantization, collection
management, and snapshot/WAL persistence components.

> **Project status:** Core search and storage functionality is
> implemented. Persistence and recovery are not fully release-qualified:
> end-to-end WAL replay and checkpoint recovery remain unverified, and
> the full integration-test suite currently has compilation issues.
> Treat persistence as experimental.

## Features

-   **Exact KNN search** --- reference nearest-neighbor search with
    exact distance ranking.
-   **HNSW search** --- approximate nearest-neighbor search using a
    hierarchical navigable small-world graph.
-   **Vector storage** --- flat `f32` vector storage.
-   **Optional int8 quantization** --- per-vector scalar quantization
    and quantized search paths.
-   **Collections** --- independent collections and collection
    management.
-   **Persistence components** --- snapshot and write-ahead log (WAL)
    implementation work.

## Architecture

At a high level, VectraDB is organized around these components:

-   **Vector / VectorStore:** vector representation and storage.
-   **Search:** exact KNN and quantized linear search.
-   **HNSW:** graph-based approximate nearest-neighbor indexing and
    traversal.
-   **Collection:** combines vector storage, index, configuration, and
    search operations.
-   **CollectionManager:** manages multiple collections.
-   **Quantization:** optional int8 representation and distance
    calculations.
-   **Persistence:** snapshot and WAL components.

The exact KNN path is useful as a correctness baseline. HNSW trades
exactness for faster approximate retrieval, while quantized search
remains opt-in because it can affect recall.

## Build

You need a Rust toolchain compatible with the project's Rust 2024
edition.

Clone the repository and enter the project directory:

``` bash
git clone <repository-url>
cd vectordb
```

Check the library:

``` bash
cargo check --lib
```

Run the library unit tests:

``` bash
cargo test --lib
```

Run the snapshot qualification tests:

``` bash
cargo test --test snapshot_qualification_test
```

Generate the API documentation:

``` bash
cargo doc --lib --open
```

Run benchmarks:

``` bash
cargo bench
```

> The full `cargo test` command currently encounters compilation errors
> in `tests/m63_lifecycle_test.rs`. The library test suite has been
> reported as passing independently. Check the latest repository state
> before relying on these results.

## Use as a Rust dependency

VectraDB is currently structured as a Rust library. To use a local
checkout from another Rust project, add it to the consumer project's
`Cargo.toml`:

``` toml
[dependencies]
vectradb = { path = "../vectordb" }
```

Adjust the path to match your directory layout. Consult the generated
Rust documentation and the repository tests for the current constructor
signatures and usage examples.

## Search approaches

  -----------------------------------------------------------------------
  Approach                Description             Trade-off
  ----------------------- ----------------------- -----------------------
  Exact KNN               Computes exact          Linear scan cost with
                          nearest-neighbor        dataset size
                          rankings                

  HNSW                    Graph-based approximate Faster retrieval in
                          search                  suitable workloads, but
                                                  results are approximate

  Quantized search        Uses optional int8      Lower-precision
                          vector representations  distance calculations;
                                                  recall may decrease
  -----------------------------------------------------------------------

## Current verification status

The latest project-closure report recorded:

-   `cargo check --lib` --- passed, with unused-import warnings.
-   `cargo test --lib` --- 117 passed.
-   `cargo fmt --check` --- passed after formatting.
-   `cargo test` --- blocked by compilation errors in
    `m63_lifecycle_test.rs`.
-   Snapshot round-trip --- basic qualification passed.
-   WAL replay and checkpoint recovery --- not end-to-end qualified.
-   Benchmark coverage --- available, but p95 latency and complete
    memory profiling have not been measured.

These are reported project results, not a guarantee about every checkout
or environment. Re-run the commands above against the commit you intend
to use.

## Roadmap and limitations

The planned implementation roadmap is closed. VectraDB is
**project-complete but not release-qualified**.

Known follow-up work:

1.  Resolve the lifecycle integration-test compilation errors.
2.  Add and pass end-to-end snapshot, WAL replay, and checkpoint
    recovery tests.
3.  Expand benchmark reporting with p95 latency and memory profiling.
4.  Improve API examples and documentation.

Until persistence recovery is fully verified, do not rely on the
WAL/checkpoint path for important production data.

## License

No license has been specified yet. Add a `LICENSE` file before
distributing or accepting external contributions.
