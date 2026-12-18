#pragma once

// Record passes over a compiled step (StepExecutor::set_record_pass; docs/plans/dsv41-step-driver.md step 3): their
// composition, dropping records by name (the INT4 KV round trip when a dense test KV stands in), and a one layer probe
// for teacher forced parity. A probe makes its layer the step's only executed layer, so the layer's "prev." buffers
// scope to the step ("step.hc", "step.ffn_pre"): the driver declares them step inputs and fills them from the golden.

#include "banz/step_executor.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace banz::passes {

// Runs `passes` in order (unset ones skipped); the first refusal stops the step plan with its reason.
StepExecutor::RecordPass compose(std::vector<StepExecutor::RecordPass> passes);

// Drops every record whose op name contains one of `parts`.
StepExecutor::RecordPass drop_named(std::vector<std::string> parts);

// Keeps, in record order, only layer `layer`'s records whose op base name (up to the first '/', so a GEMM's tile
// records go with it) is one of `ops`, and makes `layer` the only executed layer. Refuses, naming it, an op of `ops`
// the layer does not record.
StepExecutor::RecordPass keep_layer_ops(int32_t layer, std::vector<std::string> ops);
// Keeps, in record order, layer `layer`'s records from the first record of op `first` through the last record of op
// `last`, and makes `layer` the only executed layer: a window of a whole layer step (a prefix when `first` is empty,
// to the layer's end when `last` is empty). An op is a base name (up to the first '/', so a GEMM's tile records go
// with it) or one record's full op name. Refuses, naming it, an op the layer does not record, and an empty window.
StepExecutor::RecordPass keep_layer_span(int32_t layer, std::string first, std::string last);

} // namespace banz::passes
