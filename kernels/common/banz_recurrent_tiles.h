// SPDX-License-Identifier: Apache-2.0
#pragma once

// One tile owns a sequence and a complete recurrent head group. Assigning
// contiguous ranges avoids splitting state writes across TPCs. The caller
// filters inactive workers before computing the two boundaries.
static inline int banz_recurrent_worker(int head, int batch_box, int heads) {
  return head + batch_box * heads;
}

static inline int banz_recurrent_boundary(int endpoint, int units, int workers) {
  return (endpoint * units) / workers;
}
