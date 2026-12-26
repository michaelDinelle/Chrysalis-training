#pragma once
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif
// All arrays are host-side, valid until callback returns. Return zero on success.
// cu[0..ndoc] are boundaries in tokens[0..n). For each i in [0,nscore),
// score target[i] from the distribution after token rows[i]. Rows can repeat.
// Return full-vocab NLL (nats) or a 0/1 argmax match when exact=true.
typedef int (*eval_fn)(void *ctx, const uint16_t *tokens, int n, const int *cu, int ndoc,
                       const int *rows, const uint16_t *targets, int nscore, bool exact, float *scores);

// out order: validation BPB, CORE, MMLU BPB, GSM8K BPB, MATH BPB, HumanEval BPB.
// out is assigned only once every reference has been scored successfully.
int run_eval(const char *path, eval_fn score, void *ctx, double out[6]);
#ifdef __cplusplus
}
#endif
